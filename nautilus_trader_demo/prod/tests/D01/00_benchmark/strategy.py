"""虚拟户（Sleeve）执行代理：目标差额（D01）、平仓优先（D04）与本户风控（D06—D09）。

一个实例对应一个虚拟户：

- ``StrategyId`` 是本户执行身份，订单、成交和持仓按它归属（D02）；
- ``AccountId`` 是回测引擎为本 Venue 创建的原生账户（D11）；
- 只读 Cache 的持仓和在途，不维护第二套订单或持仓账本；
- 目标差额 → 平仓腿优先 → 单笔上限切分 → D07/D08/D09 检查 → 限价提交；
- 订单受理后原生锁定接管资金，临时预留随即释放（D08）；
- 未终结挂单超过 ``order_timeout_bars`` 根 Bar 撤单，等标准回报后重新决策。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderStatus
from nautilus_trader.model.enums import PositionSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.events import OrderAccepted
from nautilus_trader.trading.strategy import Strategy

from budget import DailyBudget
from sleeve import Sleeve

if TYPE_CHECKING:
    from nautilus_trader.model.data import Bar
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import AccountId
    from nautilus_trader.model.instruments import Instrument
    from nautilus_trader.model.orders import Order


@dataclass
class _WorkingOrder:
    order: Order
    quantity: Decimal
    bars: int = 0
    cancel_sent: bool = False


class SleeveExecutor(Strategy):
    """把 EMA 目标落成本户限价单；一个实例即一个虚拟户。"""

    def __init__(
        self,
        bar_types: list[BarType],
        account_id: AccountId,
        *,
        trade_size: int = 2,
        fast_period: int = 12,
        slow_period: int = 26,
        max_order_quantity: int = 2,
        max_position: int = 2,
        max_daily_sends: int = 200,
        close_reserve: int = 20,
        limit_offset_ticks: int = 1,
        order_timeout_bars: int = 2,
    ):
        super().__init__()
        self.bar_types = bar_types
        self.account_id = account_id
        self.trade_size = trade_size
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.max_order_quantity = max_order_quantity
        self.max_position = max_position
        self.limit_offset_ticks = limit_offset_ticks
        self.order_timeout_bars = order_timeout_bars
        self._max_daily_sends = max_daily_sends
        self._close_reserve = close_reserve
        self._emas = {
            bar_type.instrument_id: (
                ExponentialMovingAverage(fast_period),
                ExponentialMovingAverage(slow_period),
            )
            for bar_type in bar_types
        }
        self._working: dict[str, _WorkingOrder] = {}
        self.denials: Counter = Counter()
        self.stats: Counter = Counter()
        self.sleeve: Sleeve | None = None
        self.budget: DailyBudget | None = None

    def on_start(self):
        for bar_type in self.bar_types:
            self.subscribe_bars(bar_type)
        self.sleeve = Sleeve(self.cache, self.id, self.account_id)
        if self.sleeve.account is None:
            raise RuntimeError(f"本户原生账户不存在：{self.account_id}")
        self.budget = DailyBudget(self._max_daily_sends, self._close_reserve)
        self.log.info(
            f"虚拟户就绪 {self.account_id} 可用={self.sleeve.available()} "
            f"EMA{self.fast_period}/{self.slow_period} 目标={self.trade_size} "
            f"单笔≤{self.max_order_quantity} 持仓≤{self.max_position} "
            f"日限{self._max_daily_sends}(平仓预留{self._close_reserve})",
        )

    def on_bar(self, bar: Bar):
        self.stats["bars"] += 1
        self.budget.roll(bar.trading_day)
        for state in self._working.values():
            state.bars += 1
        self._cancel_expired()

        fast, slow = self._emas[bar.bar_type.instrument_id]
        fast.update_raw(float(bar.close))
        slow.update_raw(float(bar.close))
        if not (fast.initialized and slow.initialized):
            self.stats["warmup"] += 1
            return

        self.stats["signals"] += 1
        target = Decimal(self.trade_size if fast.value >= slow.value else -self.trade_size)
        self.log.debug(
            f"{bar.bar_type.instrument_id} close={bar.close} "
            f"fast={fast.value:.2f} slow={slow.value:.2f} target={target}",
        )
        self._apply_target(bar, target)

    def on_order_event(self, event):
        order = self.cache.order(event.client_order_id)
        if order is None:  # OrderInitialized 在订单进入 Cache 之前发出
            return
        if isinstance(event, OrderAccepted):
            # 原生已锁定保证金，临时预留交接完成（D08）。
            self.sleeve.release(event.client_order_id)
        if not order.is_closed:
            return

        self.sleeve.release(event.client_order_id)
        self._working.pop(str(order.client_order_id), None)
        self.log.info(
            f"订单终结 {order.client_order_id} {order.status.name} "
            f"filled={order.filled_qty} avg_px={order.avg_px}",
        )
        if order.status == OrderStatus.FILLED:
            self.stats["filled"] += 1
        elif order.status == OrderStatus.DENIED:
            self.stats["denied"] += 1
        elif order.status == OrderStatus.REJECTED:
            self.stats["rejected"] += 1
        elif order.status in (OrderStatus.CANCELED, OrderStatus.EXPIRED):
            self.stats["canceled"] += 1

    # ------------------------------------------------------------------ 目标差额

    def _apply_target(self, bar: Bar, target: Decimal) -> None:
        instrument = self.cache.instrument(bar.bar_type.instrument_id)
        positions = self.cache.positions_open(
            strategy_id=self.id,
            instrument_id=instrument.id,
        )
        position = sum(
            (
                p.quantity.as_decimal() * (1 if p.side == PositionSide.LONG else -1)
                for p in positions
            ),
            Decimal(0),
        )
        orders = {
            o.client_order_id: o
            for o in (
                *self.cache.orders_open(strategy_id=self.id, instrument_id=instrument.id),
                *self.cache.orders_inflight(strategy_id=self.id, instrument_id=instrument.id),
            )
        }
        working = sum(
            (
                o.leaves_qty.as_decimal() * (1 if o.side == OrderSide.BUY else -1)
                for o in orders.values()
            ),
            Decimal(0),
        )

        adjustment = target - position - working
        if adjustment == 0:
            return
        if working != 0:
            # D01：已有在途时不追加，等成交或撤单后再按当时状态决策。
            self.stats["waited"] += 1
            self.log.debug(f"在途 {working}，本轮不追加（target={target} position={position}）")
            return

        side, quantity, reduce_only = self._plan_leg(position, adjustment)
        price = self._limit_price(instrument, bar, side)

        if not reduce_only and not self._position_limit_ok(position, side, quantity):
            self._deny("D07 持仓超限")
            return
        requirement = self._requirement(instrument, quantity, price, reduce_only)
        if requirement > self.sleeve.available():
            self._deny("D08 可用资金不足")
            return
        reason = self.budget.try_reserve(reduce_only)
        if reason is not None:
            self._deny(reason)
            return

        order = self.order_factory.limit(
            instrument_id=instrument.id,
            order_side=side,
            quantity=instrument.make_qty(quantity),
            price=price,
            time_in_force=TimeInForce.DAY,
            reduce_only=reduce_only,
        )
        self.sleeve.reserve(order.client_order_id, requirement)
        self._working[str(order.client_order_id)] = _WorkingOrder(order, quantity)
        self.stats["submitted"] += 1
        self.log.info(
            f"提交 {order.client_order_id} {side.name} {quantity} @ {price} "
            f"reduce_only={reduce_only} target={target} position={position} "
            f"预留={requirement} 可用={self.sleeve.available()}",
        )
        if reduce_only:
            self.submit_order(order, position_id=positions[0].id)
        else:
            self.submit_order(order)

    def _plan_leg(
        self,
        position: Decimal,
        adjustment: Decimal,
    ) -> tuple[OrderSide, Decimal, bool]:
        """按 D04 先平后开，再按单笔上限切出本次下单量。"""
        cap = Decimal(self.max_order_quantity)
        if adjustment > 0:
            closing = min(adjustment, max(-position, Decimal(0)), cap)
            if closing > 0:
                return OrderSide.BUY, closing, True
            return OrderSide.BUY, min(adjustment, cap), False
        closing = min(-adjustment, max(position, Decimal(0)), cap)
        if closing > 0:
            return OrderSide.SELL, closing, True
        return OrderSide.SELL, min(-adjustment, cap), False

    def _position_limit_ok(self, position: Decimal, side: OrderSide, quantity: Decimal) -> bool:
        held = max(position, Decimal(0)) if side == OrderSide.BUY else max(-position, Decimal(0))
        return held + quantity <= self.max_position

    # ------------------------------------------------------------------ 资金与价格

    def _requirement(
        self,
        instrument: Instrument,
        quantity: Decimal,
        price,
        reduce_only: bool,
    ) -> Decimal:
        """开仓＝初始保证金＋费用，平仓＝费用；与原生 Account 同一口径。"""
        order_quantity = instrument.make_qty(quantity)
        notional = instrument.notional_value(order_quantity, price).as_decimal()
        fee = notional * Decimal(str(instrument.maker_fee))
        if reduce_only:
            return fee
        margin = self.sleeve.account.calculate_margin_init(
            instrument=instrument,
            quantity=order_quantity,
            price=price,
        )
        return margin.as_decimal() + fee

    def _limit_price(self, instrument: Instrument, bar: Bar, side: OrderSide):
        """被动限价：买在收盘价下方、卖在上方 ``limit_offset_ticks`` 个价位。"""
        offset = Decimal(str(instrument.price_increment)) * self.limit_offset_ticks
        close = bar.close.as_decimal()
        return instrument.make_price(close - offset if side == OrderSide.BUY else close + offset)

    # ------------------------------------------------------------------ 执行维护

    def _cancel_expired(self) -> None:
        for state in list(self._working.values()):
            if state.cancel_sent or state.bars <= self.order_timeout_bars:
                continue
            state.cancel_sent = True
            self.stats["timeout_cancel"] += 1
            self.log.info(f"超时撤单 {state.order.client_order_id}（{state.bars} 根 Bar 未成交）")
            self.cancel_order(state.order)

    def _deny(self, reason: str) -> None:
        self.stats["denied_local"] += 1
        self.denials[reason.split(" ")[0]] += 1
        self.log.warning(f"本地拒单：{reason}")