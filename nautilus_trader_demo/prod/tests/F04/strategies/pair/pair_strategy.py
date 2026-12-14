"""策略：同品种近远月原始价价差（多合约统一四步，套利场景）。

策略只写 signal/参数/政策：z 阈值开平状态机、换月前最后 bar 清组合
（D14）、明日腿集合变化当日只平不开。执行与门控在 kchs。
"""

from __future__ import annotations

from collections import deque
from decimal import Decimal

from nautilus_trader.core.datetime import unix_nanos_to_dt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.identifiers import InstrumentId

from kchs.frames import Frame
from kchs.frames import trading_day
from kchs.output import VENUE
from kchs.strategy import UnifiedConfig
from kchs.strategy import UnifiedStrategy
from kchs.strategy import common_config


DEFAULT_QUANTITY = 1  # 每腿默认手数（价差组合 = ±quantity）
DEFAULT_ENTRY_Z = 1.5  # 开仓 z 阈值
DEFAULT_EXIT_Z = 0.5  # 平仓 z 阈值
DEFAULT_LOOKBACK = 240  # 价差滚动窗口（同时是预热窗口：满窗才计算 z）


class PairSpreadConfig(UnifiedConfig, frozen=True):
    """场景1 参数：腿集合逐日切换（结构表 main/second）。"""

    legs_by_day: tuple[tuple[str, tuple[str, ...]], ...] = ()
    quantity: int = DEFAULT_QUANTITY  # 每腿手数（价差组合 = ±quantity）
    entry_z: float = DEFAULT_ENTRY_Z
    exit_z: float = DEFAULT_EXIT_Z
    lookback_bars: int = DEFAULT_LOOKBACK


class PairSpreadStrategy(UnifiedStrategy):
    """z 阈值开平；两腿同目标由统一执行面按差额推进。"""

    stage = "pair"
    full_output = False
    needs_bar = True

    @classmethod
    def from_config(cls, config, prepared):
        # 策略私有参数走 params；机制参数 group/decide_every/anchor 走通用字段
        params = config.strategy.params
        return cls(
            PairSpreadConfig(
                strategy_id="F03P",
                order_id_tag="P1",
                legs_by_day=tuple((leg.key, leg.contracts) for leg in prepared.day_legs),
                quantity=int(params.get("quantity", DEFAULT_QUANTITY)),
                entry_z=float(params.get("entry_z", DEFAULT_ENTRY_Z)),
                exit_z=float(params.get("exit_z", DEFAULT_EXIT_Z)),
                lookback_bars=int(params.get("lookback", DEFAULT_LOOKBACK)),
                group=config.strategy.group,
                decide_every=config.strategy.decide_every,
                anchor=config.strategy.anchor,
                **common_config(config, prepared),
            ),
        )

    @classmethod
    def check_params(cls, config) -> None:
        super().check_params(config)
        params = config.strategy.params
        if int(params.get("lookback", DEFAULT_LOOKBACK)) <= 0:
            raise ValueError("strategy.lookback 必须 > 0")
        if int(params.get("quantity", DEFAULT_QUANTITY)) <= 0:
            raise ValueError("strategy.quantity 必须 > 0")
        if config.strategy.decide_every <= 0:
            raise ValueError("strategy.decide_every 必须 > 0")

    @classmethod
    def check_legs(cls, day_legs, config) -> None:
        if not day_legs:
            raise ValueError("pair 需要 products×roles 解析出的逐日腿集合")
        if any(len(leg.contracts) != 2 for leg in day_legs):
            raise ValueError("pair 需要每交易日恰好 2 腿（roles=[main, second]）")

    def report_stats(self, engine) -> None:
        orders = engine.cache.orders(strategy_id=self.id)
        print(
            f"[PAIR] orders={len(orders)} submitted={self.submitted} "
            f"fills={self.fills}",
            flush=True,
        )

    def __init__(self, config: PairSpreadConfig):
        super().__init__(config)
        self._legs_by_day = {
            day: tuple(InstrumentId.from_str(f"{contract}.{VENUE}") for contract in contracts)
            for day, contracts in config.legs_by_day
        }
        self._days = sorted(self._legs_by_day)
        self._history: deque[float] = deque(maxlen=config.lookback_bars)
        self._spreads: dict[str, list[float]] = {}
        self._state = 0  # +1 = 多近月/空远月；-1 = 空近月/多远月
        self._pair: tuple[InstrumentId, InstrumentId] | None = None
        self._last_day: str | None = None
        self._last_z = 0.0
        self._forced_closes = 0
        self._forced_now = False
        self._spread_batches = 0

    def on_bar(self, bar: Bar) -> None:
        """bar 统一入口：转发父类（缓存与门控/帧回调在 kchs）。"""
        super().on_bar(bar)

    def active_legs(self, bar) -> tuple[InstrumentId, ...]:
        return self._legs_by_day.get(trading_day(bar), ())

    # ── 指标状态（①）：每 complete 帧推进，不受触发周期控制 ──

    def update(self, frame: Frame) -> None:
        self._forced_now = False
        day = trading_day(frame.bars[0])
        if day != self._last_day:
            self._roll_day(day)
        if self._pair is None:
            return
        by_instrument = {bar.bar_type.instrument_id: bar for bar in frame.bars}
        front_id, back_id = self._pair
        if front_id not in by_instrument or back_id not in by_instrument:
            return
        front_bar, back_bar = by_instrument[front_id], by_instrument[back_id]
        spread = front_bar.close.as_decimal() - back_bar.close.as_decimal()
        self._spread_batches += 1
        label = f"{front_id.symbol}-{back_id.symbol}"
        self._spreads.setdefault(label, []).append(float(spread))
        self._history.append(float(spread))

        desired = self._desired_state(day, front_bar)
        if desired != self._state:
            self.decisions += 1
            self.log.info(
                f"[PAIR] decision ts={frame.ts_event} day={day} pair={label} "
                f"state={self._state}->{desired} z={self._last_z:.3f} spread={spread}",
            )
            self._state = desired

    def is_force(self, frame: Frame) -> bool:
        # 换月日最后 bar 的 D14 清仓不受触发相位影响（MU-03-4）
        return self._forced_now

    # ── 决策（②）：完整目标，含 0 ──

    def signal(self, frame: Frame):
        if self._pair is None:
            return None
        quantity = Decimal(self.config.quantity) * self._state
        front_id, back_id = self._pair
        return {front_id: quantity, back_id: -quantity}

    # ── 政策 ──

    def _desired_state(self, day: str, front_bar) -> int:
        desired = self._state
        self._last_z = 0.0
        # 明日腿集合变化：当日只平不开（不足一日的新仓在换月后将失去数据）
        expiring = self._expiring_tomorrow(day)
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
            self._forced_now = True
            if desired == self._state:
                self._forced_closes += 1
                self.log.info(
                    f"[PAIR] forced_close day={day} pair={self._pair} "
                    f"expiring={','.join(expiring)}",
                )
            desired = 0
        return desired

    def _roll_day(self, day: str) -> None:
        legs = self._legs_by_day.get(day, ())
        new_pair = (legs[0], legs[1]) if len(legs) >= 2 else None
        if self._last_day is not None and self._pair is not None and new_pair != self._pair:
            if self._state != 0:
                self.log.warning(
                    f"[PAIR] roll day={day} 旧组合状态={self._state} 未归零，"
                    f"旧腿残仓留待结算",
                )
                self._state = 0
            # 换月后价差不可比：窗口重开；同 pair 跨日保留窗口（deque 自然滚动）
            self._history.clear()
        self._last_day = day
        self._pair = new_pair
        self.log.info(f"[PAIR] roll day={day} pair={self._pair}")

    @staticmethod
    def _is_last_bar(bar) -> bool:
        local = unix_nanos_to_dt(bar.ts_event).tz_convert("Asia/Shanghai")
        return (local.hour, local.minute) == (15, 0)

    def _expiring_tomorrow(self, day: str) -> tuple[str, ...]:
        try:
            index = self._days.index(day)
        except ValueError:
            return ()
        if index + 1 >= len(self._days):
            return ()
        today = {instrument_id.symbol.value for instrument_id in self._legs_by_day[day]}
        tomorrow = {
            instrument_id.symbol.value
            for instrument_id in self._legs_by_day[self._days[index + 1]]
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
            f"[PAIR] batches={self._spread_batches} decisions={self.decisions} "
            f"same_ts_event_batches={self.same_ts_event_batches} forced_closes={self._forced_closes}",
        )
