"""B5/B6 演示：终态释放与幂等防重复。

在 03_funds_b4（A1/A2/A3 + B1/B2/B3 + B4 预留推进）基础上增量实现，A2 归属视图原样保留。
本轮变更（相对 03_funds_b4）在代码中以 "# 04 新增" / "# 04 调整" 注释标出，清单见 readme：

- B5：撤单/到期/拒单等确认终态 → 释放该单剩余预留；
  回测无"结果不明/撤单待确认"状态，未发送（本地拒单）在 02 已演示且无预留可释放。
- B6：同一成交只应用一次（trade_id 去重）；成交推进按订单状态（leaves_qty）
  重算而非累加，同一事件重复投递不会重复扣款或返还；释放用 pop，重复释放返回 0。

演示流程（同一虚拟户、两笔订单）：

1. 第 1 根 Bar：提交 30 手穿价买单 → 部分成交 12+18 手（B4 推进，预留清零释放差额）；
2. 第 2 根 Bar：提交 5 手远价买单（不会成交）→ 受理后本单预留推进为 fee；
3. 第 4 根 Bar：撤单 → OrderCanceled → B5 释放剩余预留；
4. 第 5 根 Bar：输出本户订单/持仓/账户归属视图（A2 保留）。

注意：MarginAccount 只做保证金记录与查询，不做自动强平。
"""

from __future__ import annotations
import pdb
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
from nautilus_trader.model.events import OrderExpired  # 04 新增（B5 到期终态）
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
    # 04 新增：B5 撤单演示参数
    cancel_quantity: int = 5  # 撤单演示的挂单手数
    cancel_offset_ticks: int = 150  # 远价挂单（低于市价 30 点），不会成交
    cancel_after_bars: int = 4  # 第几根 Bar 撤单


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
            self._submit(bar, self.quantity, self.config.fill_offset_ticks)
        # 04 新增（B5）：第 2 根 Bar 挂远价单（不会成交），第 4 根 Bar 撤单
        elif self.bars == 2:
            self._submit(
                bar,
                self.config.cancel_quantity,
                -self.config.cancel_offset_ticks,
            )
        elif self.bars == self.config.cancel_after_bars:
            # 待撤订单从原生 Cache 查，不自己保存
            for order in self.cache.orders_open(strategy_id=self.id):
                self.log.info(f"[B5] 撤单请求 {order.client_order_id}")
                self.cancel_order(order)
        elif self.bars == self.VIEW_AFTER_BARS:
            self._report_view()

    # 04 调整：数量与偏移参数化（03 用 self.quantity + 固定穿价）
    def _submit(self, bar, quantity, offset_ticks):
        instrument = self.cache.instrument(self.bar_type.instrument_id)
        offset = Decimal(str(instrument.price_increment)) * offset_ticks
        price = instrument.make_price(bar.close.as_decimal() + offset)  # 正为穿价买入、负为远价挂单
        quantity = instrument.make_qty(quantity)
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
        cid = order.client_order_id
        available = self.sleeve.available()
        self.log.info(
            f"[B2] 预留前 free={self.sleeve.native_free()} "
            f"reserved={self.sleeve.reserved()} available={available} "
            f"需求={required} (margin={margin} fee={fee})",
        )
        # B3：检查不通过 → 本地拒单，不发送、不预留（全户资金池不被占用）
        if required > available:
            self.log.warning(
                f"[B3] 拒单 {cid} 需求={required} > 可用={available}，不发送（reserved 未增加）",
            )
            return
        self.sleeve.reserve(cid, required)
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
            # B6：成交去重由 NT 引擎负责（Order.is_duplicate_fill，重复事件到不了这里）；
            #     预留按订单状态重算，事件重放结果不变
            # A2：成交归属本虚拟户（按 StrategyId）
            self.log.info(
                f"[{self.id}] 本户成交 {event.instrument_id} {event.order_side.name} "
                f"{event.last_qty} @ {event.last_px} cid={cid} 归属={event.strategy_id}",
            )
            # B4：已成交部分的 commission 由原生扣除；预留按未成交数量推进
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
        elif isinstance(event, OrderAccepted): # 接收处理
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
        elif isinstance(event, (OrderCanceled, OrderExpired, OrderDenied, OrderRejected)):#撤销 到期 本地拒绝 交易所拒绝
            # 04 调整（B5）：终态集合加入 OrderExpired，并打印实际释放额（03 仅占位分支）
            # 确认终态释放剩余预留；release 用 pop，重复事件返回 0（B6）
            released = self.sleeve.release(cid)
            self.log.info(
                f"[B5] 终态释放 {cid} {order.status.name}：释放剩余预留 {released}",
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