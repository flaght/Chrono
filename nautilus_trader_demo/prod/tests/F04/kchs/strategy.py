"""R01 虚拟户策略：S1 快照、S2 只读视图、S3 执行面。

视图（C1-C4/D1）只读，供决策、风控和报表共用；执行（open/close/set_target）
统一走 `_submit` 的风控、预算和预留链。默认空策略不调用执行面。
"""

from __future__ import annotations

import os
from collections import defaultdict
from datetime import date
from datetime import datetime
from datetime import time
from datetime import timedelta
from decimal import Decimal
import pdb
from zoneinfo import ZoneInfo

from nautilus_trader.analysis.reporter import ReportProvider
from nautilus_trader.config import StrategyConfig
from nautilus_trader.core.datetime import unix_nanos_to_dt
from nautilus_trader.core.uuid import UUID4
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.data import QuoteTick
from nautilus_trader.model.data import TradeTick
from nautilus_trader.model.enums import LiquiditySide
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import OrderStatus
from nautilus_trader.model.enums import PositionSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.events import OrderAccepted
from nautilus_trader.model.events import OrderCanceled
from nautilus_trader.model.events import OrderDenied
from nautilus_trader.model.events import OrderExpired
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.events import OrderRejected
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import ExecAlgorithmId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.orders import LimitOrder
from nautilus_trader.model.objects import Currency
from nautilus_trader.model.objects import Money
from nautilus_trader.model.objects import Price
from nautilus_trader.trading.strategy import Strategy

from .budget import DailyBudget
from .frames import Frame
from .frames import FrameGate
from .frames import trading_day
from .sleeve import Sleeve


class SleeveConfig(StrategyConfig, frozen=True):
    account_id: AccountId
    bar_types: tuple[BarType, ...] = ()
    tick_instruments: tuple[InstrumentId, ...] = ()
    currency: Currency | None = None
    exec_algorithm: str = "none"
    fill_trade_offset: int = 2
    close_trade_offset: int = -2
    max_order_quantity: int = 35
    max_position_quantity: int = 65
    max_daily_sends: int = 19
    close_reserve: int = 2
    track_orders: bool = False
    settle_time: str = "15:05"
    twap_horizon_secs: float = 240.0
    twap_interval_secs: float = 60.0
    reprice_wait_seconds: float = 60.0
    reprice_max_attempts: int = 3
    reprice_step: int = 1
    reprice_trade_offset: int = 50


def common_config(config, prepared) -> dict:
    """BacktestConfig × Prepared → 四类策略公共配置（与场景无关）。"""
    return dict(
        account_id=AccountId(config.account.account_id),
        bar_types=tuple(prepared.bundle.bars),
        exec_algorithm=config.strategy.exec_algorithm,
        fill_trade_offset=config.strategy.fill_trade_offset,
        close_trade_offset=config.strategy.close_trade_offset,
        max_order_quantity=config.strategy.max_order_quantity,
        max_position_quantity=config.strategy.max_position_quantity,
        max_daily_sends=config.strategy.max_daily_sends,
        close_reserve=config.strategy.close_reserve,
        settle_time=config.strategy.settle_time,
        twap_horizon_secs=config.strategy.twap_horizon_secs,
        twap_interval_secs=config.strategy.twap_interval_secs,
        reprice_wait_seconds=config.strategy.reprice_wait_seconds,
        reprice_max_attempts=config.strategy.reprice_max_attempts,
        reprice_step=config.strategy.reprice_step,
        reprice_trade_offset=config.strategy.reprice_trade_offset,
        track_orders=True,
    )


def bar_key(bar: Bar) -> str:
    """单根 Bar 的计数键（按 bar_type）；单/双合约的每根 Bar 都经过该函数。"""
    return str(bar.bar_type)


def is_actual_order(order) -> bool:
    """实际委托与算法任务区分；S3 不接算法，保留同一谓词供视图去重。"""
    return order.is_spawned or order.status != OrderStatus.INITIALIZED


SHANGHAI = ZoneInfo("Asia/Shanghai")


class SleeveStrategy(Strategy):
    # 类驱动元数据：配置 strategy.class 决定策略，入口不写分支（覆盖见各场景）
    stage = "sleeve"
    full_output = True
    needs_bar = False

    @classmethod
    def from_config(cls, config, prepared: Prepared) -> SleeveStrategy:
        """按公共配置构造策略实例（场景类覆盖并补差异字段）。"""
        tick_ids = tuple(
            sorted(
                {
                    tick.instrument_id
                    for tick in (*prepared.bundle.quotes, *prepared.bundle.trades)
                },
                key=str,
            ),
        )
        return cls(
            SleeveConfig(
                strategy_id="S0",
                tick_instruments=tick_ids,
                **common_config(config, prepared),
            ),
        )

    @classmethod
    def check_params(cls, config) -> None:
        """启动期参数校验（子类覆盖并 super() 链）。"""
        if cls.needs_bar and config.data.bar is None:
            raise ValueError(f"{cls.__name__} 需要 data.bar")

    @classmethod
    def check_legs(cls, day_legs, config) -> None:
        """逐日腿集合结构检查（子类按场景覆盖）。"""

    def report_stats(self, engine) -> None:
        """期末策略专属统计（[PAIR]/[CROSS] 由子类覆盖）。"""

    def __init__(self, config: SleeveConfig):
        super().__init__(config)
        self.bar_counts: dict[str, int] = defaultdict(int)
        self.quote_counts: dict[str, int] = defaultdict(int)
        self.trade_counts: dict[str, int] = defaultdict(int)
        self._last_bars: dict[InstrumentId, Bar] = {}
        self.budget = DailyBudget(
            config.max_daily_sends,
            config.close_reserve,
        )
        self.settlements: tuple = ()
        self._settle_index: dict[tuple[date, str], object] = {}
        self.adjustment_factors: dict[str, Decimal] = {}
        self.decisions = 0
        self.submitted = 0
        self.fills = 0
        self.terminal = 0
        self.denied = 0
        self.same_ts_event_batches = 0

    def on_start(self) -> None:
        for bar_type in self.config.bar_types:
            self.subscribe_bars(bar_type)
        for instrument_id in self.config.tick_instruments:
            self.subscribe_quote_ticks(instrument_id)
            self.subscribe_trade_ticks(instrument_id)

        self.sleeve = Sleeve(
            self.cache,
            self.id,
            self.config.account_id,
            currency=self.config.currency,
        )
        account = self.sleeve.account
        self.log.info(
            f"[B1] 虚拟户 {self.sleeve.strategy_id} 账户 {account.id} type={account.type.name} "
            f"total={account.balance_total(self.sleeve.currency)} "
            f"free={self.sleeve.balance_free()} "
            f"locked={account.balance_locked(self.sleeve.currency)} "
            f"reserved={self.sleeve.balance_reserved()} "
            f"available={self.sleeve.balance_available()}",
        )
        self.log.info(
            f"[S0] subscribe bars={len(self.config.bar_types)} "
            f"tick_instruments={len(self.config.tick_instruments)}",
        )
        if self.settlements:
            self._start_settle_timer()

    def on_bar(self, bar: Bar) -> None:
        key = bar_key(bar)
        self.bar_counts[key] += 1
        self._last_bars[bar.bar_type.instrument_id] = bar
        self.budget.roll(trading_day(bar))
        if self.bar_counts[key] <= 2:
            self.log.info(
                f"[S0] bar {key} close={bar.close} ts_event={bar.ts_event}",
            )

    def on_quote_tick(self, tick: QuoteTick) -> None:
        key = str(tick.instrument_id)
        self.quote_counts[key] += 1
        if self.quote_counts[key] <= 2:
            self.log.info(
                f"[S0] quote {key} bid={tick.bid_price} ask={tick.ask_price}",
            )

    def on_trade_tick(self, tick: TradeTick) -> None:
        key = str(tick.instrument_id)
        self.trade_counts[key] += 1
        if self.trade_counts[key] <= 2:
            self.log.info(
                f"[S0] trade {key} price={tick.price} size={tick.size}",
            )

    def on_order_event(self, event) -> None:
        """S3 预留推进；计数常开，账本推进需 track_orders。"""
        if isinstance(event, OrderFilled):
            self.fills += 1
        elif isinstance(event, (OrderCanceled, OrderExpired, OrderDenied, OrderRejected)):
            self.terminal += 1
        if not self.config.track_orders:
            return
        order = self.cache.order(event.client_order_id)
        if order is None or not isinstance(order, LimitOrder):
            return
        if order.exec_algorithm_id is not None:
            return

        cid = order.client_order_id
        if isinstance(event, OrderFilled):
            instrument = self.cache.instrument(order.instrument_id)
            price = order.price or event.last_px
            _, fee = self._estimate(
                instrument,
                order.quantity,
                price,
                order.is_reduce_only,
            )
            remaining = fee * Decimal(str(order.leaves_qty)) / Decimal(str(order.quantity))
            self.sleeve.update_reserved(cid, remaining)
            self.log.info(
                f"[B4] 成交推进 {event.last_qty}/{order.quantity} @ {event.last_px} "
                f"commission={event.commission}：本单预留 → {remaining}",
            )
            if order.is_closed:
                paid = sum((m.as_decimal() for m in order.commissions()), Decimal(0))
                self.log.info(
                    f"[B4] 全部成交 {cid}：预留清零，释放差额 = "
                    f"估算 fee {fee} − 实际 commission {paid}",
                )
        elif isinstance(event, OrderAccepted):
            instrument = self.cache.instrument(order.instrument_id)
            margin, fee = self._estimate(
                instrument,
                order.quantity,
                order.price,
                order.is_reduce_only,
            )
            self.sleeve.update_reserved(cid, fee)
            self.log.info(
                f"[B4] 受理推进 {cid}：保证金 {margin} 转原生 locked，"
                f"本单预留 = fee {fee}",
            )
        elif isinstance(event, (OrderCanceled, OrderExpired, OrderDenied, OrderRejected)):
            released = self.sleeve.release(cid)
            self.log.info(
                f"[B5] 终态释放 {cid} {order.status.name}：释放剩余预留 {released}",
            )
        if not order.is_closed:
            return
        self.log.info(
            f"订单终结 {cid} {order.status.name} "
            f"filled={order.filled_qty} avg_px={order.avg_px} 归属={order.strategy_id}",
        )

    def on_stop(self) -> None:
        self.log.info(
            f"[EXEC] decisions={self.decisions} submitted={self.submitted} "
            f"fills={self.fills} terminal={self.terminal} denied={self.denied} "
            f"orders={len(self.cache.orders(strategy_id=self.id))}",
        )
        self.log.info(
            f"[S0] stop bars={dict(self.bar_counts)} "
            f"quotes={dict(self.quote_counts)} trades={dict(self.trade_counts)}",
        )

    # ── 结算面：日频只读重估（S5.5），不修改撮合与账务 ──

    def set_settlements(self, settlements) -> None:
        """注入已加载的结算价表（loaders.SettlementPrice 列表）。"""
        self.settlements = tuple(settlements)
        self._settle_index = {
            (item.trade_date, item.contract.upper()): item for item in self.settlements
        }

    def set_adjustment_factors(self, adjustment_factors: dict[str, Decimal]) -> None:
        """注入段乘数表（loaders.load_adjustment_factors）；仅策略信号复权使用。"""
        self.adjustment_factors = adjustment_factors

    def signal_price(self, bar: Bar) -> Price:
        """信号价：按 bar 所属合约查段乘数；未启用或乘数为 1 时返回原始 close。"""
        adjust = self.adjustment_factors.get(bar.bar_type.instrument_id.symbol.value)
        if adjust is None or adjust == 1:
            return bar.close
        return Price(bar.close.as_decimal() * adjust, bar.close.precision)

    def _start_settle_timer(self) -> None:
        """日终结算定时器：每个自然日 settle_time 触发，周末/无数据由 on_settle 跳过。"""
        now = unix_nanos_to_dt(self.clock.timestamp_ns()).astimezone(SHANGHAI)
        hour, minute = (int(part) for part in self.config.settle_time.split(":"))
        self.clock.set_timer(
            name="daily_settle",
            interval=timedelta(days=1),
            start_time=datetime.combine(now.date(), time(hour, minute), tzinfo=SHANGHAI),
            callback=self.on_settle,
            fire_immediately=True,
        )

    def on_settle(self, event) -> None:
        """日终盯市：当日收盘持仓按结算价重估并输出 [SETTLE]。"""
        positions = self.cache.positions_open(strategy_id=self.id)
        if not positions:
            return
        day = unix_nanos_to_dt(event.ts_event).astimezone(SHANGHAI).date()
        total = Decimal(0)
        priced = 0
        for position in positions:
            settlement = self._settle_index.get(
                (day, position.instrument_id.symbol.value),
            )
            if settlement is None:
                continue
            instrument = self.cache.instrument(position.instrument_id)
            price = Price(settlement.settle, instrument.price_precision)
            pnl = position.unrealized_pnl(price).as_decimal()
            total += pnl
            priced += 1
            self.log.info(
                f"[SETTLE] {day} {position.instrument_id} settle={settlement.settle} "
                f"qty={position.signed_decimal_qty()} avg={position.avg_px_open} 盯市盈亏={pnl}",
            )
        if priced:
            self.log.info(f"[SETTLE] {day} 盯市合计={total}")

    def settle_report(self, day: date) -> None:
        """期末结算汇总（D01 20 同口径）：结算盯市合计 / 账户未实现 / 差额 / 结算价权益。"""
        positions = self.cache.positions_open(strategy_id=self.id)
        if not positions:
            self.log.info("[SETTLE] 期末无持仓，跳过结算盯市")
            return
        total = Decimal(0)
        for position in positions:
            settlement = self._settle_index.get(
                (day, position.instrument_id.symbol.value),
            )
            if settlement is None:
                self.log.info(f"[SETTLE] 期末 {position.instrument_id} 无 {day} 结算价，跳过")
                continue
            instrument = self.cache.instrument(position.instrument_id)
            price = Price(settlement.settle, instrument.price_precision)
            pnl = position.unrealized_pnl(price).as_decimal()
            total += pnl
            self.log.info(
                f"[SETTLE] 期末 {position.instrument_id} settle={settlement.settle} "
                f"qty={position.signed_decimal_qty()} avg={position.avg_px_open} 盯市盈亏={pnl}",
            )
        account_unrealized = sum(
            (
                money.as_decimal()
                for money in self.portfolio.unrealized_pnls(
                    account_id=self.config.account_id,
                ).values()
            ),
            Decimal(0),
        )
        diff = total - account_unrealized
        account_total = self.sleeve.account.balance_total(self.sleeve.currency).as_decimal()
        self.log.info(
            f"[SETTLE] 期末 结算盯市合计={total} "
            f"账户未实现(close)={account_unrealized} 差额={diff}",
        )
        self.log.info(
            f"[SETTLE] 期末 结算价权益={account_total + diff}"
            f"（账户 total {account_total} + 差额 {diff}）",
        )

    # ── 视图面：只读，决策、校验、报表共用 ──

    def position_qty(self, instrument_id: InstrumentId) -> Decimal:
        """C1：本户本合约净持仓；多正空负。"""
        return sum(
            (
                position.signed_decimal_qty()
                for position in self.cache.positions_open(
                    strategy_id=self.id,
                    instrument_id=instrument_id,
                )
            ),
            Decimal(0),
        )

    def working_qty(self, instrument_id: InstrumentId) -> Decimal:
        """D1：本户本合约实际委托 leaves_qty 的有符号净量。"""
        orders = {
            order.client_order_id: order
            for order in (
                *self.cache.orders_open(
                    strategy_id=self.id,
                    instrument_id=instrument_id,
                ),
                *self.cache.orders_inflight(
                    strategy_id=self.id,
                    instrument_id=instrument_id,
                ),
            )
            if is_actual_order(order)
        }
        return sum(
            (
                order.leaves_qty.as_decimal()
                * (1 if order.side == OrderSide.BUY else -1)
                for order in orders.values()
            ),
            Decimal(0),
        )

    def closing_qty(self, position) -> Decimal:
        """C2：关联该持仓的平仓在途量。"""
        orders = {
            order.client_order_id: order
            for order in self.cache.orders_for_position(position.id)
            if order.strategy_id == self.id
            and is_actual_order(order)
            and (order.is_open or order.is_inflight)
            and order.is_reduce_only
        }
        return sum(
            (order.leaves_qty.as_decimal() for order in orders.values()),
            Decimal(0),
        )

    def closable_qty(self, position) -> Decimal:
        """C3：可平量 = 持仓 − 平仓在途。"""
        return position.quantity.as_decimal() - self.closing_qty(position)

    def split_today_yesterday(self, position) -> tuple[Decimal, Decimal]:
        """C4：今仓/昨仓；回测按持仓开仓日与当前时钟日期，仅展示。"""
        opened = unix_nanos_to_dt(position.ts_opened).date()
        today = unix_nanos_to_dt(self.clock.timestamp_ns()).date()
        today_qty = position.quantity.as_decimal() if opened == today else Decimal(0)
        return today_qty, position.quantity.as_decimal() - today_qty

    def report(self, kind: str) -> None:
        """S2：只读报表；kind=view/working。"""
        if kind == "working":
            self.report_working()
            return
        if kind != "view":
            self.log.error(f"[S2] 未知报表类型 {kind}")
            return

        positions = self.cache.positions_open(strategy_id=self.id)
        orders = self.cache.orders(strategy_id=self.id)
        fills = ReportProvider.generate_fills_report(orders)
        for instrument_id in self._instrument_ids(positions):
            cache_net = self.position_qty(instrument_id)
            native_net = self.portfolio.net_position(instrument_id, self.config.account_id)
            margins_init = self.portfolio.margins_init(account_id=self.config.account_id) or {}
            margins_maint = self.portfolio.margins_maint(account_id=self.config.account_id) or {}
            self.log.info(f"[C1] {instrument_id} 净持仓={cache_net}（多正空负）")
            self.log.info(f"[C5] {instrument_id} Portfolio 净持仓={native_net} 一致={cache_net == native_net}")
            self.log.info(f"[D1] {instrument_id} 在途净量={self.working_qty(instrument_id)}")
            self.log.info(
                f"[G1] {instrument_id} 已实现盈亏={self.portfolio.realized_pnl(instrument_id, self.config.account_id)} "
                f"未实现盈亏={self.portfolio.unrealized_pnl(instrument_id, account_id=self.config.account_id)}",
            )
            self.log.info(
                f"[G2] {instrument_id} 初始保证金={margins_init.get(instrument_id)} "
                f"维持保证金={margins_maint.get(instrument_id)}",
            )
        for position in positions:
            self.report_position(position)
        account = self.sleeve.account
        currency = self.sleeve.currency
        self.log.info(
            f"[ACC] {account.id} total={account.balance_total(currency)} "
            f"free={self.sleeve.balance_free()} locked={account.balance_locked(currency)} "
            f"reserved={self.sleeve.balance_reserved()} available={self.sleeve.balance_available()}",
        )
        self.log.info(
            f"[G2] 账户锁定余额={self.portfolio.balances_locked(account_id=self.config.account_id).get(currency)}",
        )
        self.log.info(
            f"[S2] positions={len(positions)} orders={len(orders)} fills={len(fills)}",
        )
        for order in orders:
            self.log.info(
                f"[ORD] {order.client_order_id} {order.side.name} {order.status.name} "
                f"price={getattr(order, 'price', None)} qty={order.quantity} "
                f"filled={order.filled_qty}/{order.quantity} "
                f"leaves={order.leaves_qty} reduce={order.is_reduce_only} 归属={order.strategy_id}",
            )
        if not fills.empty:
            self.log.info(f"[S2] fills\n{fills.to_string()}")

    def report_working(self) -> None:
        positions = self.cache.positions_open(strategy_id=self.id)
        for instrument_id in self._instrument_ids(positions):
            self.log.info(
                f"[D1] {instrument_id} 在途净量={self.working_qty(instrument_id)}",
            )
        for order in self.cache.orders(strategy_id=self.id):
            if not (order.is_open or order.is_inflight):
                continue
            self.log.info(
                f"[D2] {order.client_order_id} primary={order.is_primary} "
                f"{order.status.name} filled={order.filled_qty}/{order.quantity} "
                f"leaves={order.leaves_qty} 实际委托={is_actual_order(order)}",
            )

    def report_position(self, position) -> None:
        closing = self.closing_qty(position)
        held = position.quantity.as_decimal()
        today, yesterday = self.split_today_yesterday(position)
        self.log.info(
            f"[C2] 平仓在途 {position.instrument_id} {position.side.name} = {closing}",
        )
        self.log.info(
            f"[C3] {position.instrument_id} 可平量 = {held - closing}",
        )
        self.log.info(
            f"[C4] {position.instrument_id} 今仓={today} 昨仓={yesterday} "
            f"冻结={closing} 可平今={today - closing} 可平昨={yesterday}",
        )

    def _instrument_ids(self, positions) -> list[InstrumentId]:
        ids = [bar_type.instrument_id for bar_type in self.config.bar_types]
        for position in positions:
            if position.instrument_id not in ids:
                ids.append(position.instrument_id)
        return ids

    # ── 执行面：有副作用，统一走 _submit ──

    def submit_open(
        self,
        qty,
        trade_offset: int | None = None,
        instrument_id: InstrumentId | None = None,
    ) -> None:
        """提交开仓限价单（价格 = close ± trade_offset 个 price_increment）。"""
        instrument_id = instrument_id or self._default_instrument_id()
        bar = self._last_bars.get(instrument_id)
        if bar is None:
            return
        offset = self.config.fill_trade_offset if trade_offset is None else trade_offset
        self._submit(bar, qty, offset, OrderSide.BUY)

    def submit_close(
        self,
        qty,
        trade_offset: int | None = None,
        instrument_id: InstrumentId | None = None,
    ) -> None:
        """提交 reduce_only 平仓限价单（价格 = close ± trade_offset 个 price_increment）。"""
        instrument_id = instrument_id or self._default_instrument_id()
        position = self._position(instrument_id)
        if position is None:
            self.log.warning(f"[S3] 无持仓可平 {instrument_id}")
            return
        bar = self._last_bars.get(instrument_id)
        if bar is None:
            return
        side = OrderSide.SELL if position.side == PositionSide.LONG else OrderSide.BUY
        if trade_offset is None:
            trade_offset = self.config.close_trade_offset
            if side == OrderSide.BUY:
                trade_offset = -trade_offset
        self._submit(
            bar,
            qty,
            trade_offset,
            side,
            reduce_only=True,
            position=position,
        )

    def set_target(
        self,
        target,
        instrument_id: InstrumentId | None = None,
    ) -> None:
        """E1-E5：目标是最终净持仓，不是下单量。"""
        instrument_id = instrument_id or self._default_instrument_id()
        bar = self._last_bars.get(instrument_id)
        if bar is None:
            return
        target = Decimal(str(target))
        position = self.position_qty(instrument_id)
        working = self.working_qty(instrument_id)
        adjustment = target - position - working
        self.log.info(
            f"[E1] 目标 {instrument_id} = {target}；"
            f"[E2] 调整 = target:{target} - position:{position} - working:{working} = {adjustment}",
        )
        if adjustment == 0:
            return
        if working != 0:
            self.log.info(f"[E3] 在途 {working} 未清零，本轮等待（不追加）")
            return

        ## 主要逻辑做反手处理
        if position != 0 and target != 0 and (target > 0) != (position > 0):
            # 反手同轮两腿：平旧仓（reduce_only、绑 position_id）+ 开目标新仓。
            # target==0 归单腿平仓路径（reduce_only 判定接管），不进两腿分支——
            # 否则开腿 |target|=0 触发 quantity 非正断言。
            # 开仓腿数量取 |target|，不复用下方 adjustment 符号链——旧仓未平前
            # position<0<adjustment 会把开仓腿误判为平仓单（[C3] 按 closable 拒）。
            # 两腿各自走 _submit 的预算/资金/上限校验；任一腿被拒/漏成由下一轮
            # sync 对着差额重算补发（全量目标语义自我修复）。
            self.log.info(
                f"[E4] 反手：目标 {target} 与持仓 {position} 异号，"
                f"同轮两腿：平 {abs(position)} + 开 {abs(target)}",
            )
            self.submit_close(abs(position), instrument_id=instrument_id)
            flip_side = OrderSide.BUY if target > 0 else OrderSide.SELL
            flip_offset = (
                self.config.fill_trade_offset
                if flip_side == OrderSide.BUY
                else -self.config.fill_trade_offset
            )
            self._submit(bar, abs(target), flip_offset, flip_side)
        else: # 非反手逻辑
            side = OrderSide.BUY if adjustment > 0 else OrderSide.SELL
            reduce_only = (position > 0 > adjustment) or (position < 0 < adjustment)
            aggr = 1 if side == OrderSide.BUY else -1   # 买向上打、卖向下打
            offset = aggr * (-self.config.close_trade_offset if reduce_only
                   else self.config.fill_trade_offset)
            self._submit(
                bar,
                abs(adjustment),
                offset,
                side,
                reduce_only=reduce_only,
                position=self._position(instrument_id) if reduce_only else None,
            )

    def cancel_all(self, instrument_id: InstrumentId | None = None) -> None:
        instrument_id = instrument_id or self._default_instrument_id()
        self.log.info(f"[S3] cancel_all_orders {instrument_id}")
        self.cancel_all_orders(instrument_id)

    def _submit(
        self,
        bar: Bar,
        qty,
        trade_offset: int,
        side: OrderSide,
        reduce_only: bool = False,
        position=None,
    ) -> None:
        instrument = self.cache.instrument(bar.bar_type.instrument_id)
        if instrument is None:
            return
        quantity = instrument.make_qty(qty)
        exec_algorithm = self.config.exec_algorithm
        if exec_algorithm == "twap":
            price = instrument.make_price(bar.close.as_decimal())
            order = self.order_factory.market(
                instrument_id=instrument.id,
                order_side=side,
                quantity=quantity,
                time_in_force=TimeInForce.DAY,
                reduce_only=reduce_only,
                exec_algorithm_id=ExecAlgorithmId("TWAP"),
                exec_algorithm_params={
                    "horizon_secs": self.config.twap_horizon_secs,
                    "interval_secs": self.config.twap_interval_secs,
                },
            )
        elif exec_algorithm == "reprice":
            offset = Decimal(str(instrument.price_increment)) * self.config.reprice_trade_offset
            base = bar.close.as_decimal()
            price = instrument.make_price(base - offset if side == OrderSide.BUY else base + offset)
            order = self.order_factory.limit(
                instrument_id=instrument.id,
                order_side=side,
                quantity=quantity,
                price=price,
                time_in_force=TimeInForce.DAY,
                reduce_only=reduce_only,
                exec_algorithm_id=ExecAlgorithmId("LIMIT-REPRICE"),
                exec_algorithm_params={
                    "reprice_wait_seconds": self.config.reprice_wait_seconds,
                    "reprice_max_attempts": self.config.reprice_max_attempts,
                    "reprice_step": self.config.reprice_step,
                },
            )
        else:
            offset = Decimal(str(instrument.price_increment)) * trade_offset
            price = instrument.make_price(bar.close.as_decimal() + offset)
            order = self.order_factory.limit(
                instrument_id=instrument.id,
                order_side=side,
                quantity=quantity,
                price=price,
                time_in_force=TimeInForce.DAY,
                reduce_only=reduce_only,
            )
        cid = order.client_order_id

        if quantity.as_decimal() > Decimal(self.config.max_order_quantity):
            self._deny_order(
                order,
                f"SLEEVE_ORDER_QUANTITY_EXCEEDED: quantity={quantity}, "
                f"limit={self.config.max_order_quantity}",
            )
            return

        if reduce_only:
            position = position or self._position(instrument.id)
            if position is None:
                self._deny_order(order, "SLEEVE_CLOSE_QUANTITY_EXCEEDED: no open position")
                return
            closing = self.closing_qty(position)
            closable = position.quantity.as_decimal() - closing
            self.log.info(
                f"[C2] 平仓在途 {instrument.id} {position.side.name} = {closing}；"
                f"[C3] 可平量 = {closable}",
            )
            if quantity.as_decimal() > closable:
                self._deny_order(
                    order,
                    f"SLEEVE_CLOSE_QUANTITY_EXCEEDED: quantity={quantity}, "
                    f"closable={closable}",
                )
                return
        else:
            pos_side = PositionSide.LONG if side == OrderSide.BUY else PositionSide.SHORT
            held = sum(
                (
                    item.quantity.as_decimal()
                    for item in self.cache.positions_open(
                        strategy_id=self.id,
                        instrument_id=instrument.id,
                        side=pos_side,
                    )
                ),
                Decimal(0),
            )
            opening = self._opening_qty(instrument.id, side)
            projected = held + opening + quantity.as_decimal()
            self.log.info(
                f"[F2] {pos_side.name} 占用 持仓={held} + 开仓在途={opening} "
                f"+ 本次={quantity} = {projected} / 上限 {self.config.max_position_quantity}",
            )
            if projected > Decimal(self.config.max_position_quantity):
                self._deny_order(
                    order,
                    f"SLEEVE_POSITION_EXCEEDED: projected={projected}, "
                    f"limit={self.config.max_position_quantity}",
                )
                return

        margin, fee = self._estimate(instrument, quantity, price, reduce_only)
        required = margin + fee
        available = self.sleeve.balance_available()
        self.log.info(
            f"[B7] 估算 {'平仓=仅费用' if reduce_only else '开仓=保证金+费用'} "
            f"需求={required} (margin={margin} fee={fee}) 统一币种={self.sleeve.currency}",
        )
        self.log.info(
            f"[B2] 预留前 free={self.sleeve.balance_free()} "
            f"reserved={self.sleeve.balance_reserved()} available={available} 需求={required}",
        )
        if required > available:
            self._deny_order(
                order,
                f"SLEEVE_INSUFFICIENT_FUNDS: required={required}, available={available}",
            )
            return
        reason = self.budget.try_reserve(reduce_only)
        if reason is not None:
            self._deny_order(order, reason)
            return
        self.log.info(
            f"[F4] 当日发送 {self.budget.used}/{self.budget.limit} "
            f"（平仓预留 {self.budget.close_reserve}）",
        )
        if exec_algorithm == "none":
            self.sleeve.reserve(cid, required)
        else:
            self.log.info("[B2] 算法主单不占临时预留，实际资金由子单成交结算")
        self.log.info(
            f"[B2] 预留后 free={self.sleeve.balance_free()} "
            f"reserved={self.sleeve.balance_reserved()} available={self.sleeve.balance_available()}",
        )
        if reduce_only:
            self.submit_order(order, position_id=position.id)
        else:
            self.submit_order(order)
        self.submitted += 1

    def _deny_order(self, order, reason: str) -> None:
        """拒单：计数并生成标准 OrderDenied（1.231.0 原生 `_deny_order` 是 cdef）。"""
        self.denied += 1
        if not self.cache.order_exists(order.client_order_id):
            self.cache.add_order(order)
        event = OrderDenied(
            trader_id=order.trader_id,
            strategy_id=order.strategy_id,
            instrument_id=order.instrument_id,
            client_order_id=order.client_order_id,
            reason=reason,
            event_id=UUID4(),
            ts_init=self.clock.timestamp_ns(),
        )
        order.apply(event)
        self.cache.update_order(order)
        self.msgbus.publish(f"events.order.{order.strategy_id}", event)

    def on_order_denied(self, event) -> None:
        self.log.warning(f"[F6] OrderDenied {event.client_order_id}：{event.reason}")

    def _estimate(self, instrument, quantity, price, reduce_only: bool):
        """B7：开仓=保证金+费用；平仓=仅费用。"""
        margin = (
            Money.from_decimal(Decimal(0), self.sleeve.currency)
            if reduce_only
            else self.sleeve.account.calculate_margin_init(
                instrument=instrument,
                quantity=quantity,
                price=price,
            )
        )
        fee = self.sleeve.account.calculate_commission(
            instrument=instrument,
            last_qty=quantity,
            last_px=price,
            liquidity_side=LiquiditySide.TAKER,
        )
        if not (margin.currency == fee.currency == self.sleeve.currency):
            raise ValueError(
                f"需求估算币种不一致：margin={margin.currency} fee={fee.currency} "
                f"本户={self.sleeve.currency}",
            )
        return margin.as_decimal(), fee.as_decimal()

    def _opening_qty(self, instrument_id: InstrumentId, side: OrderSide) -> Decimal:
        orders = {
            order.client_order_id: order
            for order in (
                *self.cache.orders_open(
                    strategy_id=self.id,
                    instrument_id=instrument_id,
                ),
                *self.cache.orders_inflight(
                    strategy_id=self.id,
                    instrument_id=instrument_id,
                ),
            )
            if is_actual_order(order)
            and order.side == side
            and not order.is_reduce_only
        }
        return sum((order.leaves_qty.as_decimal() for order in orders.values()), Decimal(0))

    def _position(self, instrument_id: InstrumentId):
        positions = self.cache.positions_open(
            strategy_id=self.id,
            instrument_id=instrument_id,
        )
        return positions[0] if positions else None

    def _default_instrument_id(self) -> InstrumentId:
        return self.config.bar_types[0].instrument_id


class UnifiedConfig(SleeveConfig, frozen=True):
    """统一策略模板配置：组标识 + 决策触发参数（纲领 3）。"""

    group: str = "mu"
    decide_every: int = 1  # 有效齐备桶（1 分钟 bar 下即 N 交易分钟）
    anchor: str = "global"  # global 保旧基线；session 每交易日重置相位


class UnifiedStrategy(SleeveStrategy):
    """唯一业务模板：四步在唯一的 on_bar → FrameGate → on_frame 链路上落地。

    - 行情/指标（①）：``SleeveStrategy.on_bar`` 维护 ``_last_bars``，窗口/滚动
      状态在 ``update()`` 内随每个 complete 帧推进（不受触发周期控制）；
    - 统一入口（②）：``_on_frame`` validate → 触发 → ``signal`` → 执行；
    - 依赖齐备（③）：``FrameGate`` 只回答成员齐不齐（水位去重/终态 flush）；
    - 完整目标异步执行（④）：``signal`` 返回全量目标（含 0），逐腿 ``set_target``。

    ``frame_driven=False`` 供直连策略（EMA）继承：不建门控、不走帧链路，
    执行仍走唯一 ``set_target`` 执行面。
    """

    frame_driven: bool = True

    def __init__(self, config: UnifiedConfig):
        super().__init__(config)
        self._gate: FrameGate | None = None
        self._count = 0
        self._session_day = ""

    # ── 策略钩子：子类实现 ──

    def active_legs(self, bar: Bar) -> tuple[InstrumentId, ...]:
        """当日应到齐的腿（子类按结构表实现）。"""
        raise NotImplementedError

    def update(self, frame: Frame) -> None:
        """每 complete 帧推进窗口/滚动状态（默认空）。"""

    def is_force(self, frame: Frame) -> bool:
        """强制决策帧（换月桶等），默认无。"""
        return False

    def signal(self, frame: Frame):
        """决策帧调用：返回 ``{InstrumentId: 目标净持仓}`` 或 None。"""
        raise NotImplementedError

    # ── 生命周期 ──

    def on_start(self) -> None:
        super().on_start()
        if not self.frame_driven:
            return
        self._gate = FrameGate(self.config.group, self.active_legs, self.log)
        self.log.info(
            f"[MU] group={self.config.group} every={self.config.decide_every} "
            f"anchor={self.config.anchor}",
        )

    def on_bar(self, bar: Bar) -> None:
        super().on_bar(bar)
        if not self.frame_driven:
            return
        for frame in self._gate.feed(bar):
            self._on_frame(frame)

    def on_stop(self) -> None:
        if self.frame_driven:
            for frame in self._gate.flush():
                self._on_frame(frame)
            self._gate.log_summary()
        super().on_stop()

    # ── 统一入口（②③）──

    def _on_frame(self, frame: Frame) -> None:
        if not frame.complete:
            self.log.warning(
                f"[MU] incomplete ts={frame.ts_event} got={len(frame.bars)} "
                f"reason={frame.reason}",
            )
            return
        self.update(frame)
        if not self._should_decide(frame):
            return
        targets = self.signal(frame)
        if targets is None:
            return
        self.log.info(
            f"[MU] decision group={frame.group} ts={frame.ts_event} "
            f"version={frame.universe_version} action=targets n={len(targets)}",
        )
        submitted_before = self.submitted
        for instrument_id, target in targets.items():
            self.set_target(target, instrument_id=instrument_id)
        if self.submitted - submitted_before >= 2:
            self.same_ts_event_batches += 1

    def _should_decide(self, frame: Frame) -> bool:
        if self.config.anchor == "session":
            day = trading_day(frame.bars[0])
            if day != self._session_day:
                self._session_day = day
                self._count = 0
        self._count += 1
        if self.is_force(frame):
            return True
        return self._count % self.config.decide_every == 0