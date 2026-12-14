"""多合约帧与门控：按 ``ts_event`` 分桶的齐备帧（NT 原生无组/成员概念，此处自建）。

``Frame``：只读齐备帧，是多合约策略 ``signal`` 的唯一输入；
``FrameGate``：组桶、腿集合齐备判定、终结水位去重、Live 惰性 flush。

原生对照（为何不用 NT 组件，设计 MU-06-2）：

- ``BarBuilder``/``BarAggregator``（``data/aggregation``）：单合约 tick→bar 聚合；
  输入已是 1 分钟 bar，无跨合约对齐能力。
- ``FuturesSpread``/``SyntheticInstrument``（``model/instruments``）：静态 legs
  合成；F03 每日换腿且要求逐腿真实下单（``set_target``），合成合约不适用。
- ``Actor``/``MessageBus`` 订阅 ``on_bar``：仅分发，齐备判断仍需自写；
  且逐 bar 过总线会降低门控吞吐（MU-07-4）。
- ``Clock``/``Timer``：回测齐备由数据水位决定，timer 不代表齐备（MU-06-3 禁用）。
- ``DataEngine``：按 ``ts_init`` 排序投递，刻意不做跨数据流对齐。

回测（研究级）：数据完整时每条 ``ts_event`` 桶都齐备，``incomplete=0``。
Live：若某腿缺失，下一 ``ts_event`` 的任意 bar 到达时把旧桶按
``complete=False`` 惰性 flush，不阻塞后续处理——回测与 Live 共用同一段代码。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from nautilus_trader.core.datetime import unix_nanos_to_dt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.identifiers import InstrumentId


def trading_day(bar: Bar) -> str:
    """bar 所属交易日（NT 字段 ``trading_day``，形如 20251217）。"""
    day = getattr(bar, "trading_day", None)
    if day:
        return str(day)[:10].replace("-", "")
    return unix_nanos_to_dt(bar.ts_event).strftime("%Y%m%d")


@dataclass(frozen=True)
class Frame:
    """只读齐备帧（发布后不得修改）。"""

    group: str
    universe_version: str
    ts_event: int
    ts_init: int
    bars: tuple
    complete: bool = True
    missing: tuple = ()
    reason: str = "complete"


class FrameGate:
    """按 ``ts_event`` 分桶的齐备状态机；腿集合由外部钩子给出。"""

    def __init__(
        self,
        group: str,
        active_legs: Callable[[Bar], tuple[InstrumentId, ...]],
        log,
    ) -> None:
        self._group = group
        self._active_legs = active_legs
        self._log = log
        self._pending: dict[int, dict[InstrumentId, Bar]] = {}
        self._final_ts = 0
        self.batches = 0
        self.complete = 0
        self.incomplete = 0
        self.duplicates = 0
        self.day_legs: dict[str, tuple[InstrumentId, ...]] = {}
        self._versions: dict[str, str] = {}
        self._last_ts = 0
        self._last_day = ""

    def feed(self, bar: Bar) -> list[Frame]:
        """喂入一条 bar，返回本次应交付的帧（0~N 条；齐备帧按腿序排列）。"""
        frames = []
        ts_event = bar.ts_event
        if ts_event <= self._final_ts:
            self.duplicates += 1  # 已终结桶重放/迟到：不重建、不重放
            return frames
        if self._pending:
            frames.extend(self._flush_stale(ts_event))
        legs = self._active_legs(bar)
        if not legs:
            return frames  # 无腿集合的日期：不进入门控桶
        if ts_event == self._last_ts:
            day = self._last_day  # 同一 ts 的后续腿：复用日键
        else:
            day = trading_day(bar)
            self._last_ts = ts_event
            self._last_day = day
        bucket = self._pending.setdefault(ts_event, {})
        bucket[bar.bar_type.instrument_id] = bar
        if day not in self.day_legs:
            self.day_legs[day] = tuple(legs)
        if len(bucket) >= len(legs) and all(
            instrument_id in bucket for instrument_id in legs
        ):
            del self._pending[ts_event]
            self._final_ts = ts_event
            self.batches += 1
            self.complete += 1
            ordered = [bucket[instrument_id] for instrument_id in legs]
            frames.append(self._frame(ts_event, ordered, legs, day, True, "complete"))
        return frames

    def flush(self) -> list[Frame]:
        """结束时残留桶按不齐备交付（数据完整时应无残留）。"""
        frames = []
        for ts_event in sorted(self._pending):
            bucket = self._pending.pop(ts_event)
            self.batches += 1
            self.incomplete += 1
            self._log.warning(f"[GATE] trailing ts={ts_event} got={len(bucket)}")
            bars = list(bucket.values())
            day = trading_day(bars[0])
            frames.append(self._frame(ts_event, bars, self._legs_of(day), day, False, "trailing"))
        return frames

    def _flush_stale(self, ts_now: int) -> list[Frame]:
        """flush 严格早于当前 ts 的残留桶（Live 惰性路径）。"""
        frames = []
        for ts_event in sorted(ts for ts in self._pending if ts < ts_now):
            bucket = self._pending.pop(ts_event)
            self._final_ts = ts_event
            self.batches += 1
            self.incomplete += 1
            self._log.warning(f"[GATE] incomplete ts={ts_event} got={len(bucket)}")
            bars = list(bucket.values())
            day = trading_day(bars[0])
            frames.append(self._frame(ts_event, bars, self._legs_of(day), day, False, "incomplete"))
        return frames

    def _legs_of(self, day: str) -> tuple[InstrumentId, ...]:
        return self.day_legs.get(day, ())

    def _frame(
        self,
        ts_event: int,
        bars: list[Bar],
        legs: tuple[InstrumentId, ...],
        day: str,
        complete: bool,
        reason: str,
    ) -> Frame:
        if complete:
            missing: tuple = ()
        else:
            received = {bar.bar_type.instrument_id for bar in bars}
            missing = tuple(item for item in legs if item not in received)
        version = self._versions.get(day)
        if version is None:
            version = f"{day}/{','.join(str(item.symbol) for item in legs)}"
            self._versions[day] = version
        return Frame(
            group=self._group,
            universe_version=version,
            ts_event=ts_event,
            ts_init=max(bar.ts_init for bar in bars),
            bars=tuple(bars),
            complete=complete,
            missing=missing,
            reason=reason,
        )

    def log_summary(self) -> None:
        """输出 [GATE] 汇总与逐段换月腿表。"""
        self._log.info(
            f"[GATE] batches={self.batches} complete={self.complete} "
            f"incomplete={self.incomplete} duplicates={self.duplicates} "
            f"days={len(self.day_legs)}",
        )
        previous: tuple[InstrumentId, ...] | None = None
        for day in sorted(self.day_legs):
            legs = self.day_legs[day]
            if legs != previous:
                self._log.info(
                    f"[GATE] day={day} legs={','.join(str(item.symbol) for item in legs)}",
                )
                previous = legs
