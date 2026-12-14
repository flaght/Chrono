"""E1/E2 演示：目标仓位输入与调整量（D01）。

在 08_orders_d1d2（A1/A2/A3 + B1~B7 + C1~C4 + D1/D2）基础上增量实现，前序能力原样保留。
本轮变更（相对 08_orders_d1d2）在代码中以 "# 09 新增" / "# 09 调整" 注释标出，清单见 readme：

- E1 目标仓位输入：目标是最终净持仓，不是本次下单量；
- E2 调整量 = 目标 − 持仓(C1) − 在途(D1)，全部复用原生查询与 D2 谓词，不建第二套账；
- E3 有在途不追加（目标循环自带保护）；反手先平后开（E4）不在本轮演示范围。

NT 1.231 无原生目标仓位接口（Strategy/Portfolio 均无），E1/E2 按 confirmed D01 公式
组合原生 C1/D1 实现，与 benchmark `strategy._apply_target` 同构。

演示流程：1~13 根 Bar 与 08 相同（含 TWAP 主/子单段）；第 15~19 根按目标序列驱动：

15. 目标 10（持仓 30）→ 调整 −20 → 平仓 20 成交 → 持仓 10；
16. 目标 10（持仓 10）→ 调整 0 → 不下单；
17. 目标 40（持仓 10）→ 调整 +30 → 开仓 30 成交 → 持仓 40；
19. 目标 10（持仓 40）→ 调整 −30 → 平仓 30 成交 → 持仓 10；
21. 视图：C1 持仓 10、D1 在途 0。

注意：MarginAccount 只做保证金记录与查询，不做自动强平。
"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.config import StrategyConfig
from nautilus_trader.core.datetime import unix_nanos_to_dt
from nautilus_trader.model.currencies import CNY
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
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import ExecAlgorithmId
from nautilus_trader.model.objects import Money
from nautilus_trader.trading.strategy import Strategy

from sleeve import Sleeve


def is_actual_order(order) -> bool:
    """D2：实际委托与算法任务区分（D01/D04 参考代码同名回调）。

    子单始终是实际委托；算法主单派发前只是任务载体（INITIALIZED，不计入在途/占用），
    派出后（TWAP 最后一笔主单）转为实际委托；普通订单提交后即实际委托。
    """
    return order.is_spawned or order.status != OrderStatus.INITIALIZED


class SleeveExecutorConfig(StrategyConfig, frozen=True):
    """一策略 = 一虚拟户（Sleeve）；账户与起始资金由 run 装配，策略只拿本地 AccountId。"""

    bar_type: BarType
    account_id: AccountId
    quantity: int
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
    # 08 新增（D2）：TWAP 执行算法演示参数
    twap_quantity: int = 10  # 算法主单总量（市价；4 切片 → 2×5 笔，最后一笔主单收尾）
    twap_horizon_secs: float = 240.0  # 执行时长（秒）
    twap_interval_secs: float = 60.0  # 切片间隔（秒，与 1 分钟 Bar 同步）
    twap_after_bars: int = 7  # 第几根 Bar 提交算法主单


class SleeveExecutor(Strategy):
    VIEW_AFTER_BARS = 21  # 09 调整：13 → 21（E1/E2 目标驱动段在 15~19，视图放最后）
    # 09 新增（E1）：目标序列（Bar → 目标净持仓）——目标是最终仓位，不是下单量
    TARGETS = {15: Decimal(10), 16: Decimal(10), 17: Decimal(40), 19: Decimal(10)}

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
        # 08 新增（D2）：第 7 根 Bar 提交 TWAP 算法主单，实际委托由算法派生子单
        elif self.bars == self.config.twap_after_bars:
            self._submit_twap()
        elif self.bars == self.VIEW_AFTER_BARS:
            self._report_view()
        # 08 新增（D1/D2）：TWAP 阶段每根 Bar 观察在途与主子单
        if self.config.twap_after_bars <= self.bars < 13:  # 09 调整：观察窗口固定到 13
            self._report_working()
        # 09 新增（E1/E2）：目标仓位驱动段（第 15~19 根 Bar）
        if self.bars in self.TARGETS:
            self._apply_target(bar, self.TARGETS[self.bars])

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

        # 07 新增（C2/C3/C4）：平仓腿提交前校验可平量；不足则本地拒单（不预留、不发送）
        if reduce_only:
            position = self.cache.positions_open(
                strategy_id=self.id,
                instrument_id=instrument.id,
                side=PositionSide.LONG,  # 演示单方向：SELL reduce_only = 平多
            )[0]
            closing = self._closing_qty(position)
            closable = position.quantity.as_decimal() - closing
            today = self._today_qty(position)
            yesterday = position.quantity.as_decimal() - today
            self.log.info(
                f"[C2] 平仓在途 {instrument.id} LONG = {closing}；[C3] 可平量 = {closable}",
            )
            self.log.info(
                f"[C4] {instrument.id} 今仓={today} 昨仓={yesterday} "
                f"冻结={closing} 可平今={today - closing} 可平昨={yesterday}",
            )
            if quantity.as_decimal() > closable:
                self.log.warning(
                    f"[C3] 拒单 平多 {quantity} > 可平量 {closable}，不发送（不预留）",
                )
                return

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
        # 07 调整（C2）：平仓单显式关联原生 Position，使在途占用可被 orders_for_position 查到
        if reduce_only:
            self.submit_order(order, position_id=position.id)
        else:
            self.submit_order(order)

    # 08 新增（D2）：提交 TWAP 算法主单（市价）——实际委托由算法派生子单
    def _submit_twap(self):
        instrument = self.cache.instrument(self.bar_type.instrument_id)
        order = self.order_factory.market(
            instrument_id=instrument.id,
            order_side=OrderSide.BUY,
            quantity=instrument.make_qty(self.config.twap_quantity),
            exec_algorithm_id=ExecAlgorithmId("TWAP"),
            exec_algorithm_params={
                "horizon_secs": self.config.twap_horizon_secs,
                "interval_secs": self.config.twap_interval_secs,
            },
        )
        self.log.info(
            f"[D2] 提交算法主单 {order.client_order_id} qty={order.quantity}（TWAP 派生实际子单）",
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
        # 08 新增（D2）：算法主单/子单只观察，不推进本地 B 账（预留衔接属执行层）
        if order.exec_algorithm_id is not None:
            self.log.info(
                f"[D2] 算法{'主' if order.is_primary else '子'}单事件 {order.client_order_id} "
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
        # E3：有在途不追加，等成交/撤单后按当时状态重新决策（本演示决策时在途均为 0）
        if working != 0:
            self.log.info("[E3] 有在途，本轮不追加")
            return
        self._submit(
            bar,
            abs(adjustment),
            -self.config.close_offset_ticks if adjustment < 0 else self.config.fill_offset_ticks,
            reduce_only=adjustment < 0,
        )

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
        # 08 新增（D1）：在途净量（演示结束时回 0）
        self.log.info(
            f"[D1] 在途净量 {self.bar_type.instrument_id} = {self._working(self.bar_type.instrument_id)}",
        )
        account = self.sleeve.account
        self.log.info(
            f"[{self.id}] 本户账户 {account.id} 总余额={account.balance_total(CNY)} "
            f"可用={self.sleeve.available()}",
        )