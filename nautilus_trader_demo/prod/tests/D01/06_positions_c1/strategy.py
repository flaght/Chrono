"""C1 演示：净持仓查询（按本户 StrategyId + 合约，符号求和，D04）。

在 05_funds_b7（A1/A2/A3 + B1/B2/B3 + B4 + B5/B6 + B7）基础上增量实现，前序能力原样保留。
本轮变更（相对 05_funds_b7）在代码中以 "# 06 新增" / "# 06 调整" 注释标出，清单见 readme：

- C1 净持仓：cache.positions_open(strategy_id, instrument_id) 查本户该合约持仓，
  用原生 position.signed_decimal_qty（多正空负）求和，得到有符号净持仓；
- 第 7 根 Bar 在 A2 归属视图后打印 [C1] 净持仓。

演示流程（同一虚拟户、三笔订单，与 05 相同）：

1. 第 1 根 Bar：BUY 30 穿价开仓 → 部分成交 12+18（B4 推进）；
2. 第 2 根 Bar：BUY 5 远价挂单 → 第 4 根 Bar 撤单（B5 释放）；
3. 第 6 根 Bar：SELL 10 reduce_only 穿价平仓 → 持仓 20；
4. 第 7 根 Bar：输出归属视图（A2）+ [C1] 净持仓 = 20。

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
from nautilus_trader.model.events import OrderExpired
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.events import OrderRejected
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.objects import Money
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
    # 05 新增：B7 平仓演示参数
    close_quantity: int = 10  # 平仓手数（持仓 30 手，部分平仓）
    close_offset_ticks: int = 2  # 穿价卖出，确保成交
    close_after_bars: int = 6  # 第几根 Bar 平仓


class SleeveExecutor(Strategy):
    VIEW_AFTER_BARS = 7  # 05 调整：5 → 7（平仓在第 6 根 Bar，归属视图放最后）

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
        # 05 新增（B7）：第 6 根 Bar 平仓（reduce_only），需求 = 仅费用
        elif self.bars == self.config.close_after_bars:
            self._submit(
                bar,
                self.config.close_quantity,
                -self.config.close_offset_ticks,
                reduce_only=True,
            )
        elif self.bars == self.VIEW_AFTER_BARS:
            self._report_view()

    # 04 调整：数量与偏移参数化（03 用 self.quantity + 固定穿价）
    # 05 调整：新增 reduce_only（平仓），需求估算改走 _estimate()
    def _submit(self, bar, quantity, offset_ticks, reduce_only=False):
        instrument = self.cache.instrument(self.bar_type.instrument_id)
        offset = Decimal(str(instrument.price_increment)) * offset_ticks
        price = instrument.make_price(bar.close.as_decimal() + offset)  # 正为穿价买入、负为远价挂单
        quantity = instrument.make_qty(quantity)
        # 05 新增（B7）：平仓用 reduce_only 卖出单
        side = OrderSide.SELL if reduce_only else OrderSide.BUY
        order = self.order_factory.limit(
            instrument_id=instrument.id,
            order_side=side,
            quantity=quantity,
            price=price,
            time_in_force=TimeInForce.DAY,
            reduce_only=reduce_only,
        )

        # B2：需求 = 原生初始保证金 + fee（与原生口径一致），先在本地占位
        margin, fee = self._estimate(instrument, quantity, price, reduce_only)  # 05 调整
        required = margin + fee
        cid = order.client_order_id
        available = self.sleeve.available()
        # 05 新增（B7）：估算口径可见——开仓=保证金+费用，平仓=仅费用
        self.log.info(
            f"[B7] 估算 {'平仓=仅费用' if reduce_only else '开仓=保证金+费用'} "
            f"需求={required} (margin={margin} fee={fee}) 统一币种={self.sleeve.currency}",
        )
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

    def _estimate(self, instrument, quantity, price, reduce_only: bool):
        """B7：需求估算——开仓=保证金+费用，平仓=仅费用，金额统一到本户计量币。"""
        # 05 新增（B7）：平仓单不新增保证金；原生对 reduce_only 挂单同样不锁（manager.rs）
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
            liquidity_side=LiquiditySide.TAKER,  # 穿价单按 taker 保守估算
        )
        # 05 新增（B7）：币种统一——不能直接相加不同币种的 Money（D08）；多币种换算待核验
        if not (margin.currency == fee.currency == self.sleeve.currency):
            raise ValueError(
                f"需求估算币种不一致：margin={margin.currency} fee={fee.currency} "
                f"本户={self.sleeve.currency}",
            )
        return margin.as_decimal(), fee.as_decimal()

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
            _, fee = self._estimate(instrument, order.quantity, order.price, order.is_reduce_only)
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
            # B4：保证金已由原生 locked 接管（平仓单原生不锁），本单预留推进为尚未发生的 fee
            margin, fee = self._estimate(instrument, order.quantity, order.price, order.is_reduce_only)
            self.sleeve.set_reserved(cid, fee)
            self.log.info(
                f"[B4] 受理推进 {cid}：保证金 {margin} 转原生 locked，"
                f"本单预留 = fee {fee}",
            )
        elif isinstance(event, (OrderCanceled, OrderExpired, OrderDenied, OrderRejected)):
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

    # 06 新增（C1）：本户该合约净持仓 = Σ signed_decimal_qty（多正空负）
    def _net_position(self, instrument_id) -> Decimal:
        return sum(
            (
                p.signed_decimal_qty()
                for p in self.cache.positions_open(
                    strategy_id=self.id,
                    instrument_id=instrument_id,
                )
            ),
            Decimal(0),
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
        # 06 新增（C1）：按户+合约汇总有符号净持仓（原生 signed_decimal_qty 求和）
        net = self._net_position(self.bar_type.instrument_id)
        self.log.info(f"[C1] 净持仓 {self.bar_type.instrument_id} = {net}（多正空负）")
        account = self.sleeve.account
        self.log.info(
            f"[{self.id}] 本户账户 {account.id} 总余额={account.balance_total(CNY)} "
            f"可用={self.sleeve.available()}",
        )