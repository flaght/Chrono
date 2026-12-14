"""F02：多腿门控（候选 A，Strategy 内）——on_bar 逐条聚合，同 ts 齐备后回调 on_bars。

回测（研究级）：数据完整时每条 ``ts_event`` 桶都齐备，``incomplete=0``。
Live：若某腿缺失，下一 ``ts_event`` 的任意 bar 到达时把旧桶按
``complete=False`` 惰性 flush，不阻塞后续处理——回测与 Live 共用同一段代码。

门控位于指标/窗口更新入口之前（D15）：``on_bars`` 是策略侧唯一数据入口，
只有齐备的腿集合才会进入信号计算。

状态机在 ``gate_core.GateCore``（候选 B 的 GateActor 使用同一份实现）；
本模块仅是 Strategy 内的薄包装（A/B 公平性前提：同一齐备核心，禁止分叉）。
"""

from __future__ import annotations

from gate_core import GateCore

from nautilus_trader.model.data import Bar
from nautilus_trader.model.identifiers import InstrumentId


class GateMixin:
    """按 ``ts_event`` 分桶的多腿门控；腿集合钩子由策略实现。"""

    def _gate_init(self) -> None:
        self._gate_core = GateCore(self._active_legs, self.log)

    # -- 策略钩子 -----------------------------------------------------

    def _gate_day_key(self, bar: Bar) -> str:
        """bar 所属交易日（默认取 CtpBar.trading_day，形如 2025-12-17）。"""
        return GateCore.day_key(bar)

    def _active_legs(self, bar: Bar) -> tuple[InstrumentId, ...]:
        """当日应到齐的腿（子类按结构表实现）。"""
        raise NotImplementedError

    def on_bars(self, ts_event: int, bars: list[Bar], complete: bool) -> None:
        """齐备桶回调（策略唯一数据入口）。"""
        raise NotImplementedError

    # -- 门控 ---------------------------------------------------------

    def on_bar(self, bar: Bar) -> None:
        for ts_event, bars, complete in self._gate_core.feed(bar):
            self.on_bars(ts_event, bars, complete)

    def _gate_stop(self) -> None:
        """结束时残留桶按不齐备 flush，并输出汇总（数据完整时应无残留）。"""
        for ts_event, bars, complete in self._gate_core.stop():
            self.on_bars(ts_event, bars, complete)
        self._gate_core.log_summary()