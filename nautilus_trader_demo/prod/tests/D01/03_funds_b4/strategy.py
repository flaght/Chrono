"""B4 执行代理：预留推进（部分成交转占用／费用，余量继续预留，全成交释放差额）。

在 02_funds（A1/A2/A3 + B1/B2/B3）基础上增量实现，A2 归属视图原样保留：

- 提交前：预留需求 = 初始保证金 + fee（B3 检查）；
- 受理（OrderAccepted）：原生已锁定保证金 → 本单预留推进为尚未发生的 fee；
- 成交（OrderFilled）：已成交部分的 commission 由原生扣除，预留按未成交数量推进；
- 全部成交：预留清零，释放差额（估算 fee − 实际 commission）；
- 终态（Canceled/Denied/Rejected）：释放剩余预留（B5）。

注意：MarginAccount 只做保证金记录与查询，不做自动强平。
"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import LiquiditySide
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.events import OrderAccepted
from nautilus_trader.model.events import OrderCanceled
from nautilus_trader.model.events import OrderDenied
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.events import OrderRejected
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.trading.strategy import Strategy

from sleeve import Sleeve


class SleeveExecutorConfig(StrategyConfig, frozen=True):
    """一策略 = 一虚拟户（Sleeve）；账户与起始资金由 run 装配，策略只拿本地 AccountId。"""

    bar_type: BarType
    account_id: AccountId
    quantity: int
    fill_offset_ticks: int = 2  # 穿价限价，确保演示中几根 Bar 内成交


class SleeveExecutor(Strategy):
    VIEW_AFTER_BARS = 5  # A2：在第 5 根 Bar 输出本户订单/持仓/账户归属视图

    def __init__(self, config: SleeveExecutorConfig):
        super().__init__(config)
        self.bar_type = config.bar_type
        self.account_id = config.account_id
        self.quantity = config.quantity
        self.bars = 0

    def on_start(self):
        self.subscribe_bars(self.bar_type)
        self.sleeve = Sleeve(self.cache, self.id, self.account_id)
        account = self.sleeve.account
        # B1：账户由回测引擎按 Venue 创建（MarginAccount）；起始资金已在装配时注入
        self.log.info(
            f"[B1] 虚拟户 {self.sleeve.strategy_id} 账户 {account.id} type={account.type.name} "
            f"total={account.balance_total(CNY)} free={self.sleeve.native_free()} "
            f"locked={account.balance_locked(CNY)} reserved={self.sleeve.reserved()} "
            f"available={self.sleeve.available()}",
        )

    def on_bar(self, bar):
        self.bars += 1
        if self.bars == 1:
            self._submit(bar)
        elif self.bars == self.VIEW_AFTER_BARS:
            self._report_view()

    def _submit(self, bar):
        instrument = self.cache.instrument(self.bar_type.instrument_id)
        offset = Decimal(str(instrument.price_increment)) * self.config.fill_offset_ticks
        price = instrument.make_price(bar.close.as_decimal() + offset)  # 穿价买入
        quantity = instrument.make_qty(self.quantity)
        order = self.order_factory.limit(
            instrument_id=instrument.id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            price=price,
            time_in_force=TimeInForce.DAY,
        )

        # B2：需求 = 原生初始保证金 + 费用（都走原生模型），先在本地占位
        fee = self._est_fee(instrument, quantity, price)
        margin = self.sleeve.account.calculate_margin_init(
            instrument=instrument,
            quantity=quantity,
            price=price,
        )
        required = margin.as_decimal() + fee
        available = self.sleeve.available()
        self.log.info(
            f"[B2] 预留前 free={self.sleeve.native_free()} "
            f"reserved={self.sleeve.reserved()} available={available} "
            f"需求={required} (margin={margin} fee={fee})",
        )
        # B3：检查不通过 → 本地拒单，不发送、不预留（全户资金池不被占用）
        if required > available:
            self.log.warning(
                f"[B3] 拒单 {order.client_order_id} 需求={required} > "
                f"可用={available}，不发送（reserved 未增加）",
            )
            return
        self.sleeve.reserve(order.client_order_id, required)
        self.log.info(
            f"[B2] 预留后 free={self.sleeve.native_free()} "
            f"reserved={self.sleeve.reserved()} available={self.sleeve.available()}",
        )
        self.submit_order(order)

    def _est_fee(self, instrument, quantity, price) -> Decimal:
        """费用估算走原生手续费模型（穿价单按 taker 保守口径）。"""
        return self.sleeve.account.calculate_commission(
            instrument=instrument,
            last_qty=quantity,
            last_px=price,
            liquidity_side=LiquiditySide.TAKER,
        ).as_decimal()

    def on_order_event(self, event):
        order = self.cache.order(event.client_order_id)
        if order is None:  # OrderInitialized 在订单进入 Cache 之前发出
            return
        cid = order.client_order_id
        instrument = self.cache.instrument(order.instrument_id)
        if isinstance(event, OrderFilled):
            # A2：成交归属本虚拟户（按 StrategyId）
            self.log.info(
                f"[{self.id}] 本户成交 {event.instrument_id} {event.order_side.name} "
                f"{event.last_qty} @ {event.last_px} cid={cid} 归属={event.strategy_id}",
            )
            # B4：已成交部分的 commission 由原生从余额扣除，预留按未成交数量推进
            fee = self._est_fee(instrument, order.quantity, order.price)
            remaining = fee * Decimal(str(order.leaves_qty)) / Decimal(str(order.quantity))
            self.sleeve.set_reserved(cid, remaining)
            self.log.info(
                f"[B4] 成交推进 {event.last_qty}/{order.quantity} @ {event.last_px} "
                f"commission={event.commission}：本单预留 → {remaining}",
            )
            if order.is_closed:
                # 实际手续费取原生订单聚合（order.commissions()）
                paid = sum((m.as_decimal() for m in order.commissions()), Decimal(0))
                self.log.info(
                    f"[B4] 全部成交 {cid}：预留清零，释放差额 = "
                    f"估算 fee {fee} − 实际 commission {paid}",
                )
        elif isinstance(event, OrderAccepted):
            # B4：保证金已由原生 locked 接管，本单预留推进为尚未发生的 fee
            fee = self._est_fee(instrument, order.quantity, order.price)
            margin = self.sleeve.account.calculate_margin_init(
                instrument=instrument,
                quantity=order.quantity,
                price=order.price,
            )
            self.sleeve.set_reserved(cid, fee)
            self.log.info(
                f"[B4] 受理推进 {cid}：保证金 {margin} 转原生 locked，"
                f"本单预留 = fee {fee}",
            )
        elif isinstance(event, (OrderCanceled, OrderDenied, OrderRejected)):
            # B5：终态释放未成交部分预留
            self.sleeve.release(cid)
            self.log.info(f"[B4] 终态释放 {cid} {order.status.name}：剩余预留已释放")
        if not order.is_closed:
            return
        self.log.info(
            f"订单终结 {order.client_order_id} {order.status.name} "
            f"filled={order.filled_qty} avg_px={order.avg_px} 归属={order.strategy_id}",
        )

    def _report_view(self):
        """A2：本户订单、持仓、账户归属视图（同 identity 口径）。"""
        for order in self.cache.orders(strategy_id=self.id):
            self.log.info(
                f"[{self.id}] 本户订单 {order.client_order_id} {order.side.name} "
                f"{order.status.name} 成交 {order.filled_qty} @ {order.avg_px} "
                f"归属={order.strategy_id}",
            )
        for position in self.cache.positions_open(strategy_id=self.id):
            self.log.info(
                f"[{self.id}] 本户持仓 {position.instrument_id} {position.side.name} "
                f"{position.quantity} @ {position.avg_px_open} 归属={position.strategy_id}",
            )
        account = self.sleeve.account
        self.log.info(
            f"[{self.id}] 本户账户 {account.id} 总余额={account.balance_total(CNY)} "
            f"可用={self.sleeve.available()}",
        )