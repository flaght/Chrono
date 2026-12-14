"""F02：多腿执行面 + 场景1 IM 跨期价差（研究级，自包含）。

- ``GateMixin`` 之后：``on_bars`` 是唯一数据入口（同一 ts 腿齐备才进信号）；
- 目标仓位驱动：每腿 ``adjustment = target − 持仓 − 在途``，在途未清零不追加；
- 同刻两腿提交（不同 ``instrument_id``），由引擎同一 settle 循环承接；
- 价差只用同刻原始 close 之差（D13 L220：禁止分别复权连续价）。
"""

from __future__ import annotations

from collections import deque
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
from nautilus_trader.model.events import OrderCanceled
from nautilus_trader.model.events import OrderDenied
from nautilus_trader.model.events import OrderExpired
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.events import OrderRejected
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Money
from nautilus_trader.trading.strategy import Strategy

from gate import GateMixin
from multi_loader import VENUE


def is_actual_order(order) -> bool:
    """区分实际委托与算法任务载体（本目录无算法单，保持 20 的谓词口径）。"""
    return order.is_spawned or order.status != OrderStatus.INITIALIZED


class MultiLegConfig(StrategyConfig, frozen=True):
    """多腿配置：腿集合逐日切换。"""

    bar_types: tuple[BarType, ...]
    account_id: AccountId
    # ((YYYYMMDD, (近月, 远月)), ...)：研究级直接用 fut_contract 逐日角色
    legs_by_day: tuple[tuple[str, tuple[str, ...]], ...] = ()
    quantity: int = 2  # 每腿手数（价差组合 = ±quantity）
    fill_offset_ticks: int = 2  # 穿价限价，确保研究级几根 Bar 内成交
    max_order_quantity: int = 20
    max_position_quantity: int = 40
    limit_time_in_force: TimeInForce = TimeInForce.DAY
    # 场景1 参数
    entry_z: float = 1.5
    exit_z: float = 0.5
    lookback_bars: int = 240  # 价差滚动窗口（同时是预热窗口：满窗才计算 z）


class MultiLegExecutor(GateMixin, Strategy):
    """多腿执行面：原生账户资金检查 + 目标仓位驱动下单。"""

    def __init__(self, config: MultiLegConfig):
        super().__init__(config)
        self.account_id = config.account_id
        self._legs_by_day = {
            day: tuple(InstrumentId.from_str(f"{contract}.{VENUE}") for contract in contracts)
            for day, contracts in config.legs_by_day
        }
        self._day_keys = sorted(self._legs_by_day)
        self._decisions = 0
        self._submitted = 0
        self._fill_events = 0
        self._terminal_events = 0
        self._denied = 0

    def on_start(self) -> None:
        for bar_type in self.config.bar_types:
            self.subscribe_bars(bar_type)
        self.account = self.cache.account(self.account_id)
        self._gate_init()
        self.log.info(
            f"[B1] 账户 {self.account.id} "
            f"total={self.account.balance_total(self.account.base_currency)} "
            f"free={self.account.balance_free(self.account.base_currency)}",
        )

    def on_stop(self) -> None:
        self._gate_stop()
        self.log.info(
            f"[EXEC] decisions={self._decisions} submitted={self._submitted} "
            f"fills={self._fill_events} terminal={self._terminal_events} "
            f"denied={self._denied} orders={len(self.cache.orders(strategy_id=self.id))}",
        )

    # -- GateMixin 钩子 -----------------------------------------------

    def _active_legs(self, bar) -> tuple[InstrumentId, ...]:
        return self._legs_by_day.get(self._gate_day_key(bar), ())

    # -- 目标仓位驱动 -------------------------------------------------

    def _sync_legs(self, by_instrument: dict[InstrumentId, object]) -> list:
        """按目标仓位对齐每腿：返回本桶实际提交的订单。"""
        targets = self._leg_targets()
        if targets is None:
            return []
        submitted = []
        for instrument_id, target in targets:
            position = self._net_position(instrument_id)
            working = self._working(instrument_id)
            adjustment = target - position - working
            if adjustment == 0 or working != 0:
                continue  # 在途未清零，本轮等待（不追加）
            reduce_only = (position > 0 > adjustment) or (position < 0 < adjustment)
            side = OrderSide.BUY if adjustment > 0 else OrderSide.SELL
            reference = by_instrument[instrument_id].close.as_decimal()
            order = self._submit_for(instrument_id, side, abs(adjustment), reference, reduce_only)
            if order is not None:
                submitted.append(order)
        return submitted

    def _leg_targets(self):
        """子类给出 [(instrument_id, 目标净持仓 Decimal), ...]。"""
        raise NotImplementedError

    # -- 执行面 -------------------------------------------------------

    def _submit_for(self, instrument_id, side, quantity, reference_price, reduce_only):
        instrument = self.cache.instrument(instrument_id)
        offset = instrument.price_increment.as_decimal() * self.config.fill_offset_ticks
        price = instrument.make_price(
            reference_price + (offset if side == OrderSide.BUY else -offset),
        )
        quantity_obj = instrument.make_qty(quantity)
        order = self.order_factory.limit(
            instrument_id=instrument.id,
            order_side=side,
            quantity=quantity_obj,
            price=price,
            time_in_force=self.config.limit_time_in_force,
            reduce_only=reduce_only,
        )
        if quantity_obj.as_decimal() > Decimal(self.config.max_order_quantity):
            self._deny(order, f"SLEEVE_ORDER_QUANTITY_EXCEEDED: {quantity_obj}")
            return None

        position = None
        if reduce_only:
            pos_side = PositionSide.LONG if side == OrderSide.SELL else PositionSide.SHORT
            positions = self.cache.positions_open(
                strategy_id=self.id, instrument_id=instrument_id, side=pos_side,
            )
            if not positions:
                self._deny(order, "SLEEVE_NO_POSITION_TO_CLOSE")
                return None
            position = positions[0]
            closable = position.quantity.as_decimal() - self._closing_qty(position)
            if quantity_obj.as_decimal() > closable:
                self._deny(
                    order, f"SLEEVE_CLOSE_QUANTITY_EXCEEDED: {quantity_obj} > {closable}",
                )
                return None
        else:
            pos_side = PositionSide.LONG if side == OrderSide.BUY else PositionSide.SHORT
            held = sum(
                (
                    p.quantity.as_decimal()
                    for p in self.cache.positions_open(
                        strategy_id=self.id, instrument_id=instrument_id, side=pos_side,
                    )
                ),
                Decimal(0),
            )
            projected = held + self._opening_qty(instrument_id, side) + quantity_obj.as_decimal()
            if projected > Decimal(self.config.max_position_quantity):
                self._deny(order, f"SLEEVE_POSITION_EXCEEDED: projected={projected}")
                return None

        margin, fee = self._estimate(instrument, quantity_obj, price, reduce_only)
        required = margin + fee
        free = self.account.balance_free(self.account.base_currency).as_decimal()
        if required > free:
            self._deny(
                order, f"SLEEVE_INSUFFICIENT_FUNDS: required={required} available={free}",
            )
            return None
        if reduce_only:
            self.submit_order(order, position_id=position.id)
        else:
            self.submit_order(order)
        self._submitted += 1
        return order

    def _estimate(self, instrument, quantity, price, reduce_only):
        """开仓 = 初始保证金 + 费用；平仓 = 仅费用。"""
        currency = self.account.base_currency
        margin = (
            Money.from_decimal(Decimal(0), currency)
            if reduce_only
            else self.account.calculate_margin_init(
                instrument=instrument, quantity=quantity, price=price,
            )
        )
        fee = self.account.calculate_commission(
            instrument=instrument,
            last_qty=quantity,
            last_px=price,
            liquidity_side=LiquiditySide.TAKER,
        )
        return margin.as_decimal(), fee.as_decimal()

    # 16 调整（F6）：_deny_order 为 cdef，Python 层补齐同口径 5 步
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

    def on_order_denied(self, event) -> None:
        self._denied += 1
        self.log.warning(f"[EXEC] OrderDenied {event.client_order_id}：{event.reason}")

    def on_order_event(self, event) -> None:
        if isinstance(event, OrderFilled):
            self._fill_events += 1
        elif isinstance(event, (OrderCanceled, OrderExpired, OrderDenied, OrderRejected)):
            self._terminal_events += 1

    # -- 持仓/在途视图 ------------------------------------------------

    def _net_position(self, instrument_id) -> Decimal:
        return sum(
            (
                p.signed_decimal_qty()
                for p in self.cache.positions_open(
                    strategy_id=self.id, instrument_id=instrument_id,
                )
            ),
            Decimal(0),
        )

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

    def _closing_qty(self, position) -> Decimal:
        orders = {
            o.client_order_id: o
            for o in self.cache.orders_for_position(position.id)
            if o.strategy_id == self.id and is_actual_order(o) and (o.is_open or o.is_inflight)
            and o.is_reduce_only
        }
        return sum((o.leaves_qty.as_decimal() for o in orders.values()), Decimal(0))


class PairSpreadStrategy(MultiLegExecutor):
    """场景1：同品种近远月原始价价差，z 阈值开平，两腿同批提交。"""

    def __init__(self, config: MultiLegConfig):
        super().__init__(config)
        self._history: deque[float] = deque(maxlen=config.lookback_bars)
        self._spreads: dict[str, list[float]] = {}
        self._state = 0  # +1 = 多近月/空远月；-1 = 空近月/多远月
        self._pair: tuple[InstrumentId, InstrumentId] | None = None
        self._last_day: str | None = None
        self._last_z = 0.0
        self._forced_closes = 0
        self._same_ts_batches = 0
        self._spread_batches = 0

    def on_bars(self, ts_event, bars, complete) -> None:
        if not complete:
            self.log.warning(f"[PAIR] incomplete ts={ts_event} got={len(bars)}")
            return
        day_key = self._gate_day_key(bars[0])
        if day_key != self._last_day:
            self._roll_day(day_key)
        if self._pair is None:
            return
        by_instrument = {bar.bar_type.instrument_id: bar for bar in bars}
        front_id, back_id = self._pair
        if front_id not in by_instrument or back_id not in by_instrument:
            return
        front_bar, back_bar = by_instrument[front_id], by_instrument[back_id]
        spread = front_bar.close.as_decimal() - back_bar.close.as_decimal()
        self._spread_batches += 1
        label = f"{front_id.symbol}-{back_id.symbol}"
        self._spreads.setdefault(label, []).append(float(spread))
        self._history.append(float(spread))

        desired = self._desired_state(day_key, front_bar)
        if desired != self._state:
            self._decisions += 1
            self.log.info(
                f"[PAIR] decision ts={ts_event} day={day_key} pair={label} "
                f"state={self._state}->{desired} z={self._last_z:.3f} spread={spread}",
            )
            self._state = desired
        submitted = self._sync_legs(by_instrument)
        if len(submitted) == 2 and len({o.ts_init for o in submitted}) == 1:
            self._same_ts_batches += 1

    def _leg_targets(self):
        if self._pair is None:
            return None
        quantity = Decimal(self.config.quantity) * self._state
        front_id, back_id = self._pair
        return [(front_id, quantity), (back_id, -quantity)]

    def _desired_state(self, day_key: str, front_bar) -> int:
        desired = self._state
        self._last_z = 0.0
        # 明日腿集合变化：当日只平不开（不足一日的新仓在换月后将失去数据）
        expiring = self._expiring_tomorrow(day_key)
        can_open = not expiring
        if len(self._history) >= self.config.lookback_bars:
            values = list(self._history)
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / len(values)
            std = variance**0.5
            if std > 0:
                z = (values[-1] - mean) / std
                self._last_z = z
                if self._state == 0:
                    if can_open and z >= self.config.entry_z:
                        desired = -1
                    elif can_open and z <= -self.config.entry_z:
                        desired = 1
                elif self._state == 1 and z >= -self.config.exit_z:
                    desired = 0
                elif self._state == -1 and z <= self.config.exit_z:
                    desired = 0
        # D14：策略决定提前换月——换月前最后一日最后一根 Bar 清组合
        if self._state != 0 and expiring and self._is_last_bar(front_bar):
            if desired == self._state:
                self._forced_closes += 1
                self.log.info(
                    f"[PAIR] forced_close day={day_key} pair={self._pair} "
                    f"expiring={','.join(expiring)}",
                )
            desired = 0
        return desired

    def _roll_day(self, day_key: str) -> None:
        legs = self._legs_by_day.get(day_key, ())
        new_pair = (legs[0], legs[1]) if len(legs) >= 2 else None
        if self._last_day is not None and self._pair is not None and new_pair != self._pair:
            if self._state != 0:
                self.log.warning(
                    f"[PAIR] roll day={day_key} 旧组合状态={self._state} 未归零，"
                    f"旧腿残仓留待结算",
                )
                self._state = 0
            # 换月后价差不可比：窗口重开；同 pair 跨日保留窗口（deque 自然滚动）
            self._history.clear()
        self._last_day = day_key
        self._pair = new_pair
        self.log.info(f"[PAIR] roll day={day_key} pair={self._pair}")

    @staticmethod
    def _is_last_bar(bar) -> bool:
        local = unix_nanos_to_dt(bar.ts_event).tz_convert("Asia/Shanghai")
        return (local.hour, local.minute) == (15, 0)

    def _expiring_tomorrow(self, day_key: str) -> tuple[str, ...]:
        try:
            index = self._day_keys.index(day_key)
        except ValueError:
            return ()
        if index + 1 >= len(self._day_keys):
            return ()
        today = {instrument_id.symbol.value for instrument_id in self._legs_by_day[day_key]}
        tomorrow = {
            instrument_id.symbol.value
            for instrument_id in self._legs_by_day[self._day_keys[index + 1]]
        }
        return tuple(sorted(today - tomorrow))

    def on_stop(self) -> None:
        super().on_stop()
        for label, values in sorted(self._spreads.items()):
            mean = sum(values) / len(values)
            self.log.info(
                f"[PAIR] spread pair={label} n={len(values)} mean={mean:.2f} "
                f"min={min(values):.2f} max={max(values):.2f}",
            )
        self.log.info(
            f"[PAIR] batches={self._spread_batches} decisions={self._decisions} "
            f"same_ts_batches={self._same_ts_batches} forced_closes={self._forced_closes}",
        )