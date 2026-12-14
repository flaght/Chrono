"""A2 执行代理（SleeveExecutor）：订单按本户 StrategyId 归属，视图全部来自 NT 原生状态。

一个实例对应一个虚拟户（``StrategyId``）。策略只做两件事：

- 提交订单：``submit_order`` 自动带上自身 StrategyId，不手工写归属字段；
- 查询视图：``cache.orders/positions_open(strategy_id=self.id)``，
  不保存订单、持仓或成交的副本。

本示例每个策略只在一根 Bar 上下一笔穿价限价单，几根 Bar 后打印本户视图，
用于验证同账户下两个策略各自只能看到自己的订单、成交和持仓（D02）。
"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.trading.strategy import Strategy

VIEW_AFTER_BARS = 5  # 下单后等几根 Bar 再打印视图，留出撮合与回报时间


class SleeveExecutorConfig(StrategyConfig, frozen=True):
    """一个策略 = 一个虚拟户（Sleeve）；最终 StrategyId = ``strategy_id`` + ``order_id_tag``（A1）。

    两者都要显式给出：缺 ``order_id_tag`` 时 Trader 注册会自动改名（如 VH-000），
    便不再是业务约定的稳定身份。
    ``account_id`` 只是策略可见的本地虚拟账户，真实账户不在配置中出现（A3）；
    本示例两个策略共用同一个回测账户，只验证归属，不验证多户资金隔离。
    """

    bar_type: BarType
    account_id: AccountId
    order_side: str  # 本示例固定方向，让两户方向不同便于区分
    quantity: int
    fill_offset_ticks: int = 2  # 穿价限价，确保演示中几根 Bar 内成交


class SleeveExecutor(Strategy):
    def __init__(self, config: SleeveExecutorConfig):
        super().__init__(config)
        self.bar_type = config.bar_type
        self.account_id = config.account_id
        self.side = OrderSide.BUY if config.order_side == "BUY" else OrderSide.SELL
        self.bars = 0

    def on_start(self):
        self.subscribe_bars(self.bar_type)
        # A1：注册后以 executor.id 为准；account_id 是本地虚拟账户，不是真实柜台号
        self.log.info(f"[{self.id}] 虚拟户就绪 account={self.account_id}")

    def on_order_event(self, event):
        """A2：事件由 NT 按 StrategyId 路由，本户只会收到自己的订单事件。

        日志里显式带出事件自带的 ``strategy_id``，与 ``self.id`` 对照即为归属核对。
        """
        if isinstance(event, OrderFilled):
            self.log.info(
                f"[{self.id}] 本户成交 {event.instrument_id} {event.order_side.name} "
                f"{event.last_qty} @ {event.last_px} cid={event.client_order_id} "
                f"归属={event.strategy_id}",
            )

    def on_bar(self, bar):
        self.bars += 1
        if self.bars == 1:
            self._submit(bar)
        elif self.bars == VIEW_AFTER_BARS:
            self._report_view()

    def _submit(self, bar):
        """提交一笔穿价限价单；归属由 NT 按 StrategyId 自动维护（A2）。"""
        instrument = self.cache.instrument(self.bar_type.instrument_id)
        offset = Decimal(str(instrument.price_increment)) * self.config.fill_offset_ticks
        close = bar.close.as_decimal()
        price = instrument.make_price(
            close + offset if self.side == OrderSide.BUY else close - offset,
        )
        order = self.order_factory.limit(
            instrument_id=instrument.id,
            order_side=self.side,
            quantity=instrument.make_qty(self.config.quantity),
            price=price,
            time_in_force=TimeInForce.DAY,
        )
        self.submit_order(order)
        self.log.info(
            f"[{self.id}] 提交 {self.side.name} {order.quantity} @ {price} "
            f"cid={order.client_order_id}",
        )

    def _report_view(self):
        """A2：全部按 self.id 从 Cache 查询，本策略不保存任何账本副本。"""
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
        account = self.cache.account(self.account_id)
        self.log.info(
            f"[{self.id}] 本户账户 {account.id} 总余额={account.balance_total(CNY)}",
        )