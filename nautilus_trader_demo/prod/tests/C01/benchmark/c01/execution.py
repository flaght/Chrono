"""F06／F08 执行代理：把"目标仓位"落成 NT 限价单并回写执行事实。

职责边界（与 D01／D05 一致）：

- 只读 Cache 中的持仓与在途，不新增第二套订单/持仓账本；
- 通过 ``order_factory.limit`` 生成显式价格订单，平仓腿带 ``reduce_only``；
- 提交前依次过 D06—D09 本地检查，通过后记当日报单次数并提交；
- 限价挂在信号 Bar 收盘价内侧（买低卖高，价差 ``limit_offset_ticks``），能否
  成交取决于后续 Bar；仅 Bar 路径没有盘口，该假设在 readme 中列为已知差异；
- 未终结订单超过 ``order_timeout_bars`` 根 Bar 后撤单，等标准撤单回报再决策；
- 订单终态（成交完/撤单/拒单/本地拒单）释放剩余预留并写审计。

本类不直接发事件：拒单只写本地审计，不伪造 ``OrderDenied``；原生拒单仍由 NT
风险引擎产生，两类原因在审计里用 ``local_risk_denied`` 与 ``native_*`` 区分。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING

from nautilus_trader.model.data import Bar
from nautilus_trader.model.enums import OrderSide, OrderStatus, TimeInForce
from nautilus_trader.model.identifiers import AccountId

from .config import EmaTrendConfig
from .data import ns_text, trade_day_of
from .ledger import DailySendBudget, FundsLedger
from .risk import estimate_requirement, evaluate_intent
from .target import OrderLeg, plan_leg, read_target_basis

if TYPE_CHECKING:
    from nautilus_trader.model.orders import Order


@dataclass
class _WorkingOrder:
    """执行层跟踪的未终结订单（状态仍以 Cache／事件为准）。"""

    order: Order
    leg: OrderLeg
    limit_price: Decimal
    reserved: Decimal
    bars_waited: int = 0
    cancel_requested: bool = False


@dataclass
class ExecutionProxy:
    host: object
    config: EmaTrendConfig
    ledger: FundsLedger
    budget: DailySendBudget
    instrument: object = field(init=False)
    audit: list[dict] = field(default_factory=list, init=False)
    stats: dict = field(default_factory=dict, init=False)
    _working: dict[str, _WorkingOrder] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.instrument = self.host.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            raise RuntimeError(f"Cache 中没有合约 {self.config.instrument_id}")
        self.account_id = AccountId(self.config.account_id)
        self.stats = {
            "bars": 0,
            "intents": 0,
            "risk_denied": 0,
            "wait_inflight": 0,
            "submitted": 0,
            "filled_orders": 0,
            "canceled_timeout": 0,
            "native_rejected": 0,
            "native_denied": 0,
        }

    # ------------------------------------------------------------------ 事件入口

    def on_bar(self, bar: Bar) -> None:
        """每根 Bar 先滚动当日计数，再处理超时撤单。"""
        self.stats["bars"] += 1
        self.budget.roll(trade_day_of(bar.ts_event))
        self._expire_orders(bar)

    def apply_target(self, target: Decimal, bar: Bar) -> None:
        """按 D01 计算差额并提交最多一条调整腿。"""
        self.stats["intents"] += 1
        basis = read_target_basis(self.host.cache, self.instrument.id, self.account_id)
        leg = plan_leg(basis, target, self.limits.max_order_quantity)
        if leg is None:
            if basis.working != 0 and target != basis.net:
                self.stats["wait_inflight"] += 1
                self._record(
                    "wait_inflight",
                    bar,
                    target=target,
                    position=basis.position,
                    working=basis.working,
                    reason="存在在途，按 D01 暂不追加新单",
                )
            return

        price = self._limit_price(leg.side, bar)
        decision = evaluate_intent(
            instrument=self.instrument,
            account=self.account(),
            currency=self.ledger.currency,
            ledger=self.ledger,
            budget=self.budget,
            limits=self.limits,
            side=leg.side,
            quantity=leg.quantity,
            price=price,
            reduce_only=leg.reduce_only,
            position=basis.position,
            working=basis.working,
        )
        if not decision.approved:
            self.stats["risk_denied"] += 1
            self._record(
                "local_risk_denied",
                bar,
                target=target,
                position=basis.position,
                working=basis.working,
                side=leg.side.name,
                quantity=leg.quantity,
                price=price,
                reason=decision.reason,
            )
            return

        requirement = Decimal(decision.detail["requirement"])
        order = self.host.order_factory.limit(
            instrument_id=self.instrument.id,
            order_side=leg.side,
            quantity=self.instrument.make_qty(leg.quantity),
            price=self.instrument.make_price(price),
            time_in_force=TimeInForce.DAY,
            reduce_only=leg.reduce_only,
        )
        key = str(order.client_order_id)
        if not self.ledger.reserve(key, requirement):
            self.stats["risk_denied"] += 1
            self._record(
                "local_risk_denied",
                bar,
                target=target,
                side=leg.side.name,
                quantity=leg.quantity,
                price=price,
                reason="预留失败：可用资金不足（D08）",
            )
            return

        self.budget.record(leg.reduce_only)
        self.stats["submitted"] += 1
        self._working[key] = _WorkingOrder(
            order=order,
            leg=leg,
            limit_price=price,
            reserved=requirement,
        )
        self._record(
            "order_submitted",
            bar,
            target=target,
            position=basis.position,
            working=basis.working,
            side=leg.side.name,
            quantity=leg.quantity,
            price=price,
            reduce_only=leg.reduce_only,
            reason=f"预留 {requirement} {self.ledger.currency.code}",
        )
        self.host.submit_order(order)

    def on_order_event(self, event) -> None:
        """成交/撤单/拒单/过期：按累计成交释放预留，终态释放剩余。

        事件本身不携带订单对象，统一按 ``client_order_id`` 从 Cache 取回，
        以 Cache 与事件为准，不维护第二套订单状态。
        """
        client_order_id = getattr(event, "client_order_id", None)
        if client_order_id is None:
            return
        order = self.host.cache.order(client_order_id)
        if order is None:
            return
        key = str(order.client_order_id)
        state = self._working.get(key)
        filled = Decimal(str(order.filled_qty))
        if state is not None and filled > 0:
            self.ledger.release_filled_fraction(
                key,
                filled,
                Decimal(str(order.quantity)),
            )
        if not order.is_closed:
            return

        released = self.ledger.release(key)
        status = order.status
        reason = getattr(event, "reason", "") or ""
        if status == OrderStatus.FILLED:
            self.stats["filled_orders"] += 1
        elif status == OrderStatus.REJECTED:
            self.stats["native_rejected"] += 1
        elif status == OrderStatus.DENIED:
            self.stats["native_denied"] += 1
        self._record(
            "order_closed",
            None,
            ts_event=int(getattr(order, "ts_last_fill", 0) or 0) or None,
            status=status.name,
            reason=reason,
            released=str(released),
            filled=str(filled),
        )
        self._working.pop(key, None)

    def on_order_denied(self, event) -> None:
        """原生风控拒单（本地检查通过、NT 风险引擎拒绝）。"""
        key = str(event.client_order_id)
        released = self.ledger.release(key)
        self.stats["native_denied"] += 1
        self._working.pop(key, None)
        self._record(
            "native_denied",
            None,
            reason=event.reason,
            released=str(released),
        )

    # ------------------------------------------------------------------ 查询输出

    def position(self) -> Decimal:
        basis = read_target_basis(self.host.cache, self.instrument.id, self.account_id)
        return basis.position

    def shutdown(self) -> None:
        """收尾：释放全部剩余预留。

        回测在区间末尾直接结束，不模拟“收盘统一撤单”；期末仍未终结的挂单
        会以 ACCEPTED 留在订单报告里，其本地预留在这里一次性释放。
        """
        self._working.clear()
        self.ledger.release_all()

    def snapshot(self) -> dict:
        return {
            "stats": dict(self.stats),
            "budget": self.budget.snapshot(),
            "funds": self.ledger.snapshot(),
            "working_orders": [
                {
                    "client_order_id": key,
                    "status": state.order.status.name,
                    "side": state.leg.side.name,
                    "quantity": str(state.leg.quantity),
                    "price": str(state.limit_price),
                    "reduce_only": state.leg.reduce_only,
                    "bars_waited": state.bars_waited,
                }
                for key, state in self._working.items()
            ],
        }

    def audit_frame(self):
        import pandas as pd

        columns = [
            "ts_event",
            "time",
            "event",
            "target",
            "position",
            "working",
            "side",
            "quantity",
            "price",
            "reduce_only",
            "status",
            "released",
            "filled",
            "reason",
        ]
        frame = pd.DataFrame(self.audit, columns=columns)
        for column in ("target", "position", "working", "quantity", "price", "released", "filled"):
            frame[column] = frame[column].astype("object")
        return frame

    # ------------------------------------------------------------------ 内部实现

    @property
    def limits(self):
        return self.config.risk_limits

    def account(self):
        account = self.host.cache.account(self.account_id)
        if account is None:
            raise RuntimeError(f"Cache 中没有账户 {self.account_id}")
        return account

    def _limit_price(self, side: OrderSide, bar: Bar) -> Decimal:
        """被动限价：买单挂在收盘价下方、卖单挂在上方（``limit_offset_ticks`` 个价位）。"""
        increment = Decimal(str(self.instrument.price_increment))
        offset = increment * self.config.limit_offset_ticks
        close = bar.close.as_decimal()
        raw = close - offset if side == OrderSide.BUY else close + offset
        floor = increment
        return Decimal(str(self.instrument.make_price(max(raw, floor))))

    def _expire_orders(self, bar: Bar) -> None:
        for key, state in list(self._working.items()):
            order = state.order
            if order.is_closed:
                self.ledger.release(key)
                self._working.pop(key, None)
                continue
            state.bars_waited += 1
            if state.cancel_requested:
                continue
            if state.bars_waited <= self.config.order_timeout_bars:
                continue
            state.cancel_requested = True
            self.stats["canceled_timeout"] += 1
            self._record(
                "timeout_cancel",
                bar,
                side=state.leg.side.name,
                quantity=state.leg.quantity,
                price=state.limit_price,
                reason=f"挂单 {state.bars_waited} 根 Bar 未终结，按执行模板撤单",
            )
            self.host.cancel_order(order)

    def _record(self, event: str, bar: Bar | None, ts_event: int | None = None, **fields) -> None:
        ts = ts_event if ts_event is not None else (bar.ts_event if bar is not None else None)
        row = {
            "ts_event": ts,
            "time": ns_text(ts) if ts else "",
            "event": event,
        }
        row.update({key: (str(value) if isinstance(value, Decimal) else value) for key, value in fields.items()})
        self.audit.append(row)