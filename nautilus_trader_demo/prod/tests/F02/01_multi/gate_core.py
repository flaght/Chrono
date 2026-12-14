"""F02 门控核心：与载体无关的齐备状态机（候选 A/B 共用同一份实现）。

语义（03_align M5 / F02A-18 已验收）：``ts_event`` 分桶、腿集合齐备判定、
终结水位去重（已终结桶的重放/迟到计 ``duplicates`` 不重放）、
Live 惰性 flush（严格早于当前 ts 的残留桶按 ``complete=False`` 交付）。

输出为帧列表 ``(ts_event, bars, complete)``，由载体交付：
候选 A（``gate.GateMixin``）在策略内直接回调 ``on_bars``；
候选 B（``gate_actor.GateActor``）经原生 ``MessageBus`` 发布只读帧。
"""

from __future__ import annotations

from typing import Callable

from nautilus_trader.model.data import Bar
from nautilus_trader.model.identifiers import InstrumentId


class GateCore:
    """按 ``ts_event`` 分桶的齐备状态机；腿集合由外部钩子给出。"""

    def __init__(
        self,
        legs_for: Callable[[Bar], tuple[InstrumentId, ...]],
        log,
    ) -> None:
        self._legs_for = legs_for
        self._log = log
        self._pending: dict[int, dict[InstrumentId, Bar]] = {}
        self._final_ts = 0
        self.batches = 0
        self.complete = 0
        self.incomplete = 0
        self.duplicates = 0
        self.day_legs: dict[str, tuple[InstrumentId, ...]] = {}

    @staticmethod
    def day_key(bar: Bar) -> str:
        """bar 所属交易日（默认取 CtpBar.trading_day，形如 2025-12-17）。"""
        return str(getattr(bar, "trading_day", "")).replace("-", "")

    def feed(self, bar: Bar) -> list:
        """喂入一条 bar，返回本次应交付的帧（0~N 条；齐备帧按腿序排列）。"""
        frames = []
        ts_event = bar.ts_event
        if ts_event <= self._final_ts:
            self.duplicates += 1  # 已终结桶重放/迟到：不重建、不重放
            return frames
        if self._pending:
            frames.extend(self._flush_stale(ts_event))
        legs = self._legs_for(bar)
        if not legs:
            return frames  # 无腿集合的日期：不进入门控桶
        bucket = self._pending.setdefault(ts_event, {})
        bucket[bar.bar_type.instrument_id] = bar
        self.day_legs.setdefault(self.day_key(bar), tuple(legs))
        if all(instrument_id in bucket for instrument_id in legs):
            del self._pending[ts_event]
            self._final_ts = ts_event
            self.batches += 1
            self.complete += 1
            frames.append(
                (ts_event, [bucket[instrument_id] for instrument_id in legs], True),
            )
        return frames

    def stop(self) -> list:
        """结束时残留桶按不齐备交付（数据完整时应无残留）。"""
        frames = []
        for ts_event in sorted(self._pending):
            bucket = self._pending.pop(ts_event)
            self.batches += 1
            self.incomplete += 1
            self._log.warning(f"[GATE] trailing ts={ts_event} got={len(bucket)}")
            frames.append((ts_event, list(bucket.values()), False))
        return frames

    def _flush_stale(self, ts_now: int) -> list:
        """flush 严格早于当前 ts 的残留桶（Live 惰性路径）。"""
        frames = []
        for ts_event in sorted(ts for ts in self._pending if ts < ts_now):
            bucket = self._pending.pop(ts_event)
            self._final_ts = ts_event
            self.batches += 1
            self.incomplete += 1
            self._log.warning(f"[GATE] incomplete ts={ts_event} got={len(bucket)}")
            frames.append((ts_event, list(bucket.values()), False))
        return frames

    def log_summary(self) -> None:
        """输出 [GATE] 汇总与逐段换月腿表。"""
        self._log.info(
            f"[GATE] batches={self.batches} complete={self.complete} "
            f"incomplete={self.incomplete} duplicates={self.duplicates} "
            f"days={len(self.day_legs)}",
        )
        previous: tuple[InstrumentId, ...] | None = None
        for day_key in sorted(self.day_legs):
            legs = self.day_legs[day_key]
            if legs != previous:
                self._log.info(
                    f"[GATE] day={day_key} legs={','.join(str(i.symbol) for i in legs)}",
                )
                previous = legs
