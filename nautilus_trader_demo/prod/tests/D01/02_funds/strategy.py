"""B1／B2 执行代理：原生 MarginAccount 装配与可用资金查询（D11／D08）。

在 identity 目录（A1 身份、A2 归属、A3 启动表述）基础上增量实现，归属视图原样保留：

- A2：本户订单/成交/持仓一律按 StrategyId 查询并打日志（带 ``归属=``）；
- B1：回测引擎在 ``add_venue`` 时创建 MarginAccount，本户起始资金写入账户余额；
- B2：提交前按"初始保证金 + 费用"做逐单临时预留，可用 = 原生 free − 预留；
- B3：提交前检查全户可用，不足则本地拒单（不发送、不预留）；检查与预留连续完成。
- 订单受理（OrderAccepted）后原生已锁定保证金，临时预留随即释放，同一金额不占两次。

注意：MarginAccount 只做保证金记录与查询，不做自动强平；保证金不足在本回测里
表现为 B3 本地检查拒绝新单（不发送），不会平掉已有持仓。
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
from nautilus_trader.model.events import OrderFilled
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
        fee = self.sleeve.account.calculate_commission(
            instrument=instrument,
            last_qty=quantity,
            last_px=price,
            liquidity_side=LiquiditySide.TAKER,  # 穿价单按 taker 保守估算
        ).as_decimal()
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

    def on_order_event(self, event):
        order = self.cache.order(event.client_order_id)
        if order is None:  # OrderInitialized 在订单进入 Cache 之前发出
            return
        if isinstance(event, OrderFilled):
            # A2：成交归属本虚拟户（按 StrategyId）
            self.log.info(
                f"[{self.id}] 本户成交 {event.instrument_id} {event.order_side.name} "
                f"{event.last_qty} @ {event.last_px} cid={event.client_order_id} "
                f"归属={event.strategy_id}",
            )
        if isinstance(event, OrderAccepted):
            # B2：原生已锁定保证金，临时预留交接完成；同一金额不再占两次
            self.sleeve.release(event.client_order_id)
            self.log.info(
                f"[B2] 受理后 free={self.sleeve.native_free()} "
                f"locked={self.sleeve.account.balance_locked(CNY)} "
                f"reserved={self.sleeve.reserved()} available={self.sleeve.available()}",
            )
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