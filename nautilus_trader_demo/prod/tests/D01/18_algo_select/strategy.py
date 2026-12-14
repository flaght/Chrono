"""18_algo_select：TWAP / limit_reprice 由参数选择（D01/A2）。

策略、风控、1~52 根 Bar 剧本与 16 完全一致；唯一差异在第 7 根 Bar 的算法主单：

- ``--algorithm twap``：市价主单 + 官方 TWAPExecAlgorithm（时间切片）。
- ``--algorithm limit-reprice``：远价限价主单 + LimitRepriceExecAlgorithm
  （超时撤单、追价重报）。

两种算法的主单都只作任务载体（INITIALIZED），实际委托由算法 spawn 的子单完成。
"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.config import StrategyConfig
from nautilus_trader.core.datetime import unix_nanos_to_dt
from nautilus_trader.core.uuid import UUID4
from nautilus_trader.model.data import BarType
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
from nautilus_trader.model.events import OrderSubmitted
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import ExecAlgorithmId
from nautilus_trader.model.objects import Currency
from nautilus_trader.model.objects import Money
from nautilus_trader.trading.strategy import Strategy

from budget import DailyBudget
from sleeve import Sleeve


def is_actual_order(order) -> bool:
    """D2：实际委托与算法任务区分（D01/D04 参考代码同名回调）。

    子单始终是实际委托；算法主单只是任务载体（INITIALIZED，不计入在途/占用），
    TWAP 最后一笔提交主单剩余量，limit_reprice 不提交；普通订单提交后即实际委托。
    """
    return order.is_spawned or order.status != OrderStatus.INITIALIZED


class SleeveExecutorConfig(StrategyConfig, frozen=True):
    """一策略 = 一虚拟户（Sleeve）；账户与起始资金由 run 装配，策略只拿本地 AccountId。"""

    bar_type: BarType
    account_id: AccountId
    quantity: int
    # 15 新增（D1）：None 时取账户 base_currency；runner 可按 venue 显式覆盖
    currency: Currency | None = None
    fill_offset_ticks: int = 2  # 穿价限价，确保演示中几根 Bar 内成交
    # 04 新增：B5 撤单演示参数
    # 07 调整：挂单改为远价平仓单（reduce_only SELL，高于市价 30 点），用于 C2 占用演示
    cancel_quantity: int = 12  # 挂起平仓单手数（计入 C2 占用）
    cancel_offset_ticks: int = 150  # 远价（高于市价 30 点），不会成交
    cancel_after_bars: int = 5  # 第几根 Bar 撤单（第 4 根先演示 C3 拒单）
    # 07 新增（C3）：可平量不足的平仓腿（本地拒单演示）
    refuse_quantity: int = 25  # 超过可平量 18（持仓 30 − 在途 12）
    refuse_after_bars: int = 4  # 第几根 Bar 提交被拒的平仓腿
    # 05 新增：B7 平仓演示参数
    close_quantity: int = 10  # 平仓手数（持仓 30 手，部分平仓）
    close_offset_ticks: int = 2  # 穿价卖出，确保成交
    close_after_bars: int = 6  # 第几根 Bar 平仓
    # 18 新增（A2）：算法选择——TWAP / LIMIT-REPRICE（由 runner 参数注入）
    exec_algorithm: str = "TWAP"
    algo_after_bars: int = 7  # 第几根 Bar 提交算法主单
    algo_quantity: int = 10  # 算法主单总量
    # TWAP 参数（16 继承）
    twap_horizon_secs: float = 240.0  # 执行时长（秒）
    twap_interval_secs: float = 60.0  # 切片间隔（秒，与 1 分钟 Bar 同步）
    # limit_reprice 参数（17 继承）
    reprice_initial_offset_ticks: int = 20  # 初始限价远离市价（买低 20 tick）
    reprice_wait_seconds: int = 60  # 每笔子单超时撤单（秒，与 1 分钟 Bar 同步）
    reprice_max_attempts: int = 3  # 最多重报次数（含首次）
    reprice_retry_step_ticks: int = 1  # 每次重报追价 tick 数
    # 10 新增（E3）：远价挂单造在途，供"有在途不追加"演示
    park_after_bars: int = 25  # 第几根 Bar 用远价挂单（不成交）
    park_offset_ticks: int = 150  # 远价偏移（高于市价 30 点）
    park_cancel_after_bars: int = 27  # 第几根 Bar 撤掉远价挂单
    # 11 新增（F1/F2）：本户风险数量上限（D06/D07）
    max_order_quantity: int = 35  # 单笔上限（前序最大单 30 手，需高于它）
    max_position_quantity: int = 65  # 12 调整（50 → 65）：bar38 边界 65 通过后由 B3 拒绝
    # 12 新增（F4/F5）：当日报单次数与平仓预留（D09）
    max_daily_sends: int = 19  # 本户当日实际发送上限
    close_reserve: int = 2  # 其中仅供平仓的预留次数
    # 15 新增（D3）：订单有效期由 runner 按 venue 注入
    limit_time_in_force: TimeInForce = TimeInForce.DAY
    market_time_in_force: TimeInForce = TimeInForce.GTC


class SleeveExecutor(Strategy):
    VIEW_AFTER_BARS = 52  # 12 调整：40 → 52（F3~F6 段在 38~50，视图放最后）
    # 09 新增（E1）：目标序列（Bar → 目标净持仓）——目标是最终仓位，不是下单量
    # 10 调整（E3/E4）：新增反手与等待段（负目标 = 空头方向）
    # 11 调整（F1/F2）：新增单笔超限、上限边界与持仓超限段
    # 12 调整（F3~F6）：新增资金不足、次数预留、次数耗尽与平仓耗尽段
    TARGETS = {
        15: Decimal(10), 16: Decimal(10), 17: Decimal(40), 19: Decimal(10),
        23: Decimal(-10), 24: Decimal(-10), 25: Decimal(-30),
        26: Decimal(-40), 28: Decimal(-40),
        32: Decimal(0), 34: Decimal(-20), 36: Decimal(-45), 38: Decimal(-65),
        40: Decimal(-75), 42: Decimal(-30), 44: Decimal(-55), 46: Decimal(-20),
        48: Decimal(-40), 50: Decimal(0),
    }

    def __init__(self, config: SleeveExecutorConfig):
        super().__init__(config)
        self.bar_type = config.bar_type
        self.account_id = config.account_id
        self.quantity = config.quantity
        self.bars = 0


    def on_start(self):
        self.subscribe_bars(self.bar_type)
        self.sleeve = Sleeve(
            self.cache, self.id, self.account_id, currency=self.config.currency,
        )
        # 12 新增（F4/F5）：当日报单次数预算（D09）
        self.budget = DailyBudget(self.config.max_daily_sends, self.config.close_reserve)
        account = self.sleeve.account
        # B1：账户由回测引擎按 Venue 创建（MarginAccount）；起始资金已在装配时注入
        self.log.info(
            f"[B1] 虚拟户 {self.sleeve.strategy_id} 账户 {account.id} type={account.type.name} "
            f"total={account.balance_total(self.sleeve.currency)} free={self.sleeve.native_free()} "
            f"locked={account.balance_locked(self.sleeve.currency)} reserved={self.sleeve.reserved()} "
            f"available={self.sleeve.available()}",
        )

    def on_bar(self, bar):
        self.bars += 1
        # 12 新增（F4）：按交易日换日清零；15 调整（D2）交易日来源解耦
        self.budget.roll(self._trading_day(bar))
        if self.bars == 1:
            self._submit(bar, self.quantity, self.config.fill_offset_ticks)
        # 07 调整（C2）：第 2 根 Bar 挂远价平仓单（reduce_only SELL，不会成交）→ 产生平仓占用
        elif self.bars == 2:
            self._submit(
                bar,
                self.config.cancel_quantity,
                self.config.cancel_offset_ticks,
                reduce_only=True,
            )
        # 07 新增（C3）：第 4 根 Bar 提交超量平仓腿 → 可平量不足，本地拒单
        elif self.bars == self.config.refuse_after_bars:
            self._submit(
                bar,
                self.config.refuse_quantity,
                -self.config.close_offset_ticks,
                reduce_only=True,
            )
        elif self.bars == self.config.cancel_after_bars:
            # 15 调整（B1）：原生批量撤单，替代逐单 cancel_order
            self.log.info(f"[B5] cancel_all_orders {self.bar_type.instrument_id}")
            self.cancel_all_orders(self.bar_type.instrument_id)
        # 05 新增（B7）：第 6 根 Bar 平仓（reduce_only），需求 = 仅费用
        elif self.bars == self.config.close_after_bars:
            self._submit(
                bar,
                self.config.close_quantity,
                -self.config.close_offset_ticks,
                reduce_only=True,
            )
        # 18 调整（A2）：第 7 根 Bar 提交算法主单（TWAP / limit_reprice 由参数选择）
        elif self.bars == self.config.algo_after_bars:
            self._submit_algo(bar)
        # 10 新增（E3）：第 27 根 Bar 撤掉远价挂单，下一轮按当时状态重新决策
        elif self.bars == self.config.park_cancel_after_bars:
            # 15 调整（B1）：原生批量撤单，替代逐单 cancel_order
            self.log.info(f"[E3] cancel_all_orders {self.bar_type.instrument_id}")
            self.cancel_all_orders(self.bar_type.instrument_id)
        elif self.bars == self.VIEW_AFTER_BARS:
            self._report_view()
        # 08 新增（D1/D2）：算法阶段每根 Bar 观察在途与主子单
        if self.config.algo_after_bars <= self.bars < 13:  # 09 调整：观察窗口固定到 13
            self._report_working()
        # 09 新增（E1/E2）：目标仓位驱动段（第 15~19 根 Bar）
        if self.bars in self.TARGETS:
            self._apply_target(bar, self.TARGETS[self.bars])

    # 04 调整：数量与偏移参数化（03 用 self.quantity + 固定穿价）
    # 05 调整：新增 reduce_only（平仓），需求估算改走 _estimate()
    # 10 调整（E4/E5）：新增 side 参数——开空也是 SELL；默认沿用 05 的单方向口径
    def _submit(self, bar, quantity, offset_ticks, reduce_only=False, side=None):
        instrument = self.cache.instrument(self.bar_type.instrument_id)
        offset = Decimal(str(instrument.price_increment)) * offset_ticks
        price = instrument.make_price(bar.close.as_decimal() + offset)  # 正为穿价买入、负为远价挂单
        quantity = instrument.make_qty(quantity)
        # 05 新增（B7）：平仓用 reduce_only 卖出单
        if side is None:
            side = OrderSide.SELL if reduce_only else OrderSide.BUY
        order = self.order_factory.limit(
            instrument_id=instrument.id,
            order_side=side,
            quantity=quantity,
            price=price,
            time_in_force=self.config.limit_time_in_force,
            reduce_only=reduce_only,
        )

        # 11 新增（F1）：单笔实际订单数量上限——超限整笔拒绝，不缩减（D06）
        # 12 调整（F6）：本地拒绝改走标准 OrderDenied
        cid = order.client_order_id
        if quantity.as_decimal() > Decimal(self.config.max_order_quantity):
            self._deny(
                order,
                f"SLEEVE_ORDER_QUANTITY_EXCEEDED: quantity={quantity}, "
                f"limit={self.config.max_order_quantity}",
            )
            return

        # 07 新增（C2/C3/C4）：平仓腿提交前校验可平量；不足则本地拒单（不预留、不发送）
        if reduce_only:
            # 10 调整（E5）：平多=SELL、平空=BUY——按被平持仓方向查（09 固定平多）
            pos_side = PositionSide.LONG if side == OrderSide.SELL else PositionSide.SHORT
            position = self.cache.positions_open(
                strategy_id=self.id,
                instrument_id=instrument.id,
                side=pos_side,
            )[0]
            closing = self._closing_qty(position)
            closable = position.quantity.as_decimal() - closing
            today = self._today_qty(position)
            yesterday = position.quantity.as_decimal() - today
            self.log.info(
                f"[C2] 平仓在途 {instrument.id} {pos_side.name} = {closing}；[C3] 可平量 = {closable}",
            )
            self.log.info(
                f"[C4] {instrument.id} 今仓={today} 昨仓={yesterday} "
                f"冻结={closing} 可平今={today - closing} 可平昨={yesterday}",
            )
            if quantity.as_decimal() > closable:
                # 12 调整（F6）：可平量不足改走标准 OrderDenied
                self._deny(
                    order,
                    f"SLEEVE_CLOSE_QUANTITY_EXCEEDED: quantity={quantity}, closable={closable}",
                )
                return

        # 11 新增（F2）：开仓方向持仓占用——持仓 + 开仓在途 + 本次 ≤ 上限（D07）
        if not reduce_only:
            pos_side = PositionSide.LONG if side == OrderSide.BUY else PositionSide.SHORT
            held = sum(
                (
                    p.quantity.as_decimal()
                    for p in self.cache.positions_open(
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
                f"[F2] {pos_side.name} 占用 持仓={held} + 开仓在途={opening} + 本次={quantity} "
                f"= {projected} / 上限 {self.config.max_position_quantity}",
            )
            if projected > Decimal(self.config.max_position_quantity):
                # 12 调整（F6）：持仓超限改走标准 OrderDenied
                self._deny(
                    order,
                    f"SLEEVE_POSITION_EXCEEDED: projected={projected}, "
                    f"limit={self.config.max_position_quantity}",
                )
                return

        # B2：需求 = 原生初始保证金 + fee（与原生口径一致），先在本地占位
        margin, fee = self._estimate(instrument, quantity, price, reduce_only)  # 05 调整
        required = margin + fee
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
            # 12 调整（F6）：资金不足改走标准 OrderDenied
            self._deny(
                order,
                f"SLEEVE_INSUFFICIENT_FUNDS: required={required}, available={available}",
            )
            return
        # 12 新增（F4/F5）：当日报单次数检查并暂占（D09）——耗尽拒绝所有新委托
        reason = self.budget.try_reserve(reduce_only)
        if reason is not None:
            self._deny(order, reason)
            return
        self.log.info(
            f"[F4] 当日发送 {self.budget.used}/{self.budget.limit} "
            f"（平仓预留 {self.budget.close_reserve}）",
        )
        self.sleeve.reserve(cid, required)
        self.log.info(
            f"[B2] 预留后 free={self.sleeve.native_free()} "
            f"reserved={self.sleeve.reserved()} available={self.sleeve.available()}",
        )
        # 07 调整（C2）：平仓单显式关联原生 Position，使在途占用可被 orders_for_position 查到
        if reduce_only:
            self.submit_order(order, position_id=position.id)
        else:
            self.submit_order(order)

    # 16 调整（F6）：1.231.0 的原生 Strategy._deny_order 是 cdef void
    # （strategy.pxd L194 / strategy.pyx L2031），不在 Python 属性表里，直调会抛
    # AttributeError（readme 有实验记录）。修复：在 Python 层用同名方法补齐同口径
    # 5 步，调用点与原生命名保持一致，后续上游公开 API 时只需替换本方法体。
    def _deny(self, order, reason):
        self._deny_order(order, reason)

    def _deny_order(self, order, reason):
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

    # 12 新增（F6）：标准拒绝回报入口（本地拒绝与原生拒绝共用）
    def on_order_denied(self, event):
        self.log.warning(f"[F6] OrderDenied {event.client_order_id}：{event.reason}")

    # 18 新增（A2）：按配置选择算法——两种主单共用同一提交入口
    def _submit_algo(self, bar):
        instrument = self.cache.instrument(self.bar_type.instrument_id)
        if self.config.exec_algorithm == "TWAP":
            order = self._twap_order(instrument)
        else:
            order = self._reprice_order(instrument, bar)
        price = order.price if order.has_price else None
        self.log.info(
            f"[A2] 提交 {self.config.exec_algorithm} 主单 {order.client_order_id} "
            f"qty={order.quantity} price={price}",
        )
        self.submit_order(order)

    def _twap_order(self, instrument):
        return self.order_factory.market(
            instrument_id=instrument.id,
            order_side=OrderSide.BUY,
            quantity=instrument.make_qty(self.config.algo_quantity),
            time_in_force=self.config.market_time_in_force,
            exec_algorithm_id=ExecAlgorithmId("TWAP"),
            exec_algorithm_params={
                "horizon_secs": self.config.twap_horizon_secs,
                "interval_secs": self.config.twap_interval_secs,
            },
        )

    def _reprice_order(self, instrument, bar):
        offset = instrument.price_increment.as_decimal() * self.config.reprice_initial_offset_ticks
        return self.order_factory.limit(
            instrument_id=instrument.id,
            order_side=OrderSide.BUY,
            quantity=instrument.make_qty(self.config.algo_quantity),
            price=instrument.make_price(bar.close - offset),
            time_in_force=self.config.limit_time_in_force,
            exec_algorithm_id=ExecAlgorithmId("LIMIT-REPRICE"),
            exec_algorithm_params={
                "wait_seconds": str(self.config.reprice_wait_seconds),
                "max_attempts": str(self.config.reprice_max_attempts),
                "retry_step_ticks": str(self.config.reprice_retry_step_ticks),
            },
        )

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
        # 08 新增（D2）：算法主单/子单只观察，不推进本地 B 账（预留衔接属执行层）
        if order.exec_algorithm_id is not None:
            # 12 新增（F4）：算法实际发送逐笔补计（D09；主单任务未发送不计）
            if isinstance(event, OrderSubmitted):
                self.budget.count()
                self.log.info(
                    f"[F4] 算法实际发送 {order.client_order_id} 计 1 次 → "
                    f"当日 {self.budget.used}/{self.budget.limit}",
                )
            self.log.info(
                f"[A2] 算法{'主' if order.is_primary else '子'}单事件 {order.client_order_id} "
                f"{order.status.name} filled={order.filled_qty}/{order.quantity} "
                f"leaves={order.leaves_qty}",
            )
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

    # 09 新增（E1/E2）：目标仓位驱动——目标是最终净持仓，不是本次下单量（D01）
    def _apply_target(self, bar, target):
        instrument_id = self.bar_type.instrument_id
        position = self._net_position(instrument_id)
        working = self._working(instrument_id)
        # E2：调整 = 目标 − 持仓(C1) − 在途(D1)
        adjustment = target - position - working
        self.log.info(
            f"[E1] 目标 {instrument_id} = {target}（最终净持仓）；"
            f"[E2] 调整 = 目标 {target} − 持仓 {position} − 在途 {working} = {adjustment}",
        )
        if adjustment == 0:
            return
        # 10 调整（E3）：有在途不追加——等成交/撤单后按当时状态重新决策，不排队追补
        if working != 0:
            self.log.info(f"[E3] 在途 {working} 未清零，本轮等待（不追加）")
            return
        # 10 新增（E4）：反手（目标与持仓异号）→ 本轮只平仓，下一轮再开
        if position != 0 and (target > 0) != (position > 0):
            self.log.info(
                f"[E4] 反手：目标 {target} 与持仓 {position} 异号，"
                f"先平 {abs(position)}（E5 平仓腿），下一轮再开",
            )
            self._submit(
                bar,
                abs(position),
                -self.config.close_offset_ticks if position > 0 else self.config.fill_offset_ticks,
                reduce_only=True,
                side=OrderSide.SELL if position > 0 else OrderSide.BUY,
            )
            return
        side = OrderSide.BUY if adjustment > 0 else OrderSide.SELL
        # 10 新增（E5）：减仓方向必须 reduce_only（平多=SELL、平空=BUY），开仓方向不带
        reduce_only = (position > 0 > adjustment) or (position < 0 < adjustment)
        # 10 新增（E3）：第 25 根用远价挂单造在途（不成交），供下一轮等待分支演示
        if self.bars == self.config.park_after_bars:
            self.log.info(
                f"[E3] 远价挂单 {abs(adjustment)}（+{self.config.park_offset_ticks} tick ≈ 30 点，不会成交）",
            )
        offset = (
            self.config.park_offset_ticks
            if self.bars == self.config.park_after_bars
            else (self.config.fill_offset_ticks if side == OrderSide.BUY else -self.config.close_offset_ticks)
        )
        self._submit(bar, abs(adjustment), offset, reduce_only=reduce_only, side=side)

    # 11 新增（F2）：本户该合约该方向的开仓在途（去重后实际订单 leaves_qty，平仓不计）
    def _opening_qty(self, instrument_id, side) -> Decimal:
        orders = {
            o.client_order_id: o
            for o in (
                *self.cache.orders_open(strategy_id=self.id, instrument_id=instrument_id),
                *self.cache.orders_inflight(strategy_id=self.id, instrument_id=instrument_id),
            )
            if is_actual_order(o) and o.side == side and not o.is_reduce_only
        }
        return sum((o.leaves_qty.as_decimal() for o in orders.values()), Decimal(0))

    # 08 新增（D1）：本户该合约在途净量 = 去重后实际委托的 leaves_qty 有符号和
    def _working(self, instrument_id) -> Decimal:
        orders = {
            o.client_order_id: o
            for o in (
                *self.cache.orders_open(strategy_id=self.id, instrument_id=instrument_id),
                *self.cache.orders_inflight(strategy_id=self.id, instrument_id=instrument_id),
            )
            if is_actual_order(o)
        }
        return sum(
            (
                o.leaves_qty.as_decimal() * (1 if o.side == OrderSide.BUY else -1)
                for o in orders.values()
            ),
            Decimal(0),
        )

    # 08 新增（D1/D2）：在途与主子单观察（目标差额 = 目标 − 持仓 − 在途）
    def _report_working(self):
        instrument_id = self.bar_type.instrument_id
        self.log.info(
            f"[D1] 在途净量 {instrument_id} = {self._working(instrument_id)}"
            f"（实际委托 leaves_qty 有符号和；持仓 = {self._net_position(instrument_id)}）",
        )
        for order in self.cache.orders(strategy_id=self.id):
            self.log.info(
                f"[D2] {order.client_order_id} primary={order.is_primary} "
                f"spawned={order.is_spawned} spawn={order.exec_spawn_id} "
                f"{order.status.name} filled={order.filled_qty}/{order.quantity} "
                f"leaves={order.leaves_qty} 实际委托={is_actual_order(order)}",
            )
        self._report_net_position()

    # 07 新增（C2）：本户平仓在途 = 关联该持仓的活动订单剩余量（去重求和，D04）
    def _closing_qty(self, position) -> Decimal:
        orders = {
            o.client_order_id: o
            for o in self.cache.orders_for_position(position.id)
            if o.strategy_id == self.id
            and is_actual_order(o)  # 08 调整（D2）：统一实际委托谓词
            and (o.is_open or o.is_inflight)
            and o.is_reduce_only
        }
        return sum((o.leaves_qty.as_decimal() for o in orders.values()), Decimal(0))

    # 15 新增（D2）：交易日来源解耦——CtpBar 用 trading_day，普通 Bar 回退 UTC 日期
    @staticmethod
    def _trading_day(bar) -> str:
        day = getattr(bar, "trading_day", None)
        if day:
            return str(day)[:10].replace("-", "")
        return unix_nanos_to_dt(bar.ts_event).strftime("%Y%m%d")

    # 07 新增（C4）：今仓 = 开仓日等于当前交易日的部分；昨仓 = 持仓 − 今仓（CTP 执行层模型）
    def _today_qty(self, position) -> Decimal:
        opened = unix_nanos_to_dt(position.ts_opened).date()
        today = unix_nanos_to_dt(self.clock.timestamp_ns()).date()
        return position.quantity.as_decimal() if opened == today else Decimal(0)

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

    # 15 新增（B2）：策略口径与账户口径对照；仅校验虚拟户边界，不替换 _net_position
    def _report_net_position(self):
        strategy_net = self._net_position(self.bar_type.instrument_id)
        account_net = self.portfolio.net_position(
            self.bar_type.instrument_id, self.account_id,
        )
        self.log.info(
            f"[C1] 策略口径净持仓={strategy_net} 账户口径净持仓={account_net} "
            f"一致={strategy_net == account_net}",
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
            # 07 新增（C2/C3/C4）：平仓在途、可平量、今昨仓视图
            closing = self._closing_qty(position)
            held = position.quantity.as_decimal()
            today = self._today_qty(position)
            yesterday = held - today
            self.log.info(
                f"[C2] 平仓在途 {position.instrument_id} {position.side.name} = {closing}；"
                f"[C3] 可平量 = {held - closing}",
            )
            self.log.info(
                f"[C4] 今仓={today} 昨仓={yesterday} 冻结={closing} "
                f"可平今={today - closing} 可平昨={yesterday}",
            )
        # 06 新增（C1）：按户+合约汇总有符号净持仓（原生 signed_decimal_qty 求和）
        net = self._net_position(self.bar_type.instrument_id)
        self.log.info(f"[C1] 净持仓 {self.bar_type.instrument_id} = {net}（多正空负）")
        # 12 新增（F4/F6）：当日发送预算与标准拒单汇总
        self.log.info(
            f"[F4] 当日发送 {self.budget.used}/{self.budget.limit} "
            f"（平仓预留 {self.budget.close_reserve}；交易日 {self.budget.trading_day}）",
        )
        denied = [
            order
            for order in self.cache.orders(strategy_id=self.id)
            if order.status == OrderStatus.DENIED
        ]
        self.log.info(f"[F6] 本户 DENIED 订单 {len(denied)} 笔（标准 OrderDenied 进入 Cache）")
        # 08 新增（D1）：在途净量（演示结束时回 0）
        self.log.info(
            f"[D1] 在途净量 {self.bar_type.instrument_id} = {self._working(self.bar_type.instrument_id)}",
        )
        account = self.sleeve.account
        self.log.info(
            f"[{self.id}] 本户账户 {account.id} 总余额={account.balance_total(self.sleeve.currency)} "
            f"可用={self.sleeve.available()}",
        )
        self._report_net_position()
        # 13 新增（G1/G2）：本户盈亏与保证金视图——全部查原生 Portfolio（D11）
        self.log.info(f"[G1] 已实现盈亏 {self.portfolio.realized_pnls(account_id=self.account_id)}")
        self.log.info(f"[G1] 未实现盈亏 {self.portfolio.unrealized_pnls(account_id=self.account_id)}")
        self.log.info(
            f"[G2] 初始保证金 {self.portfolio.margins_init(account_id=self.account_id)} "
            f"维持保证金 {self.portfolio.margins_maint(account_id=self.account_id)}",
        )
        self.log.info(f"[G2] 锁定余额 {self.portfolio.balances_locked(account_id=self.account_id)}")