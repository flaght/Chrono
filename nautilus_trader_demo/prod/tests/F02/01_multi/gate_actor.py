"""F02 候选 B：共享 GateActor——原始 bar 组桶一次，经原生 MessageBus 发布只读帧。

接线（ACTOR_GATE_CANDIDATE_ACCEPTANCE §4）：

    真实合约 Bar → NT DataEngine
      → GateActor.on_bar（订阅所需 BarType）
      → GateCore（与候选 A 同一份齐备核心）
      → msgbus.publish(topic, GateFrame)   # 同步派发，无新队列/线程
      → Strategy 自定义帧回调（复用同一 on_bars 策略逻辑）

边界（评审 §4/§5）：帧只读、发布后不得修改；派生帧不进 ``add_data()``、
不伪装为可撮合 Bar；Actor 先于 Strategy 启动（trader.py:251），消费者在
``on_start`` 中订阅 topic，首帧在 bar 事件时才发布因此不丢失。
"""

from __future__ import annotations

from dataclasses import dataclass

from gate_core import GateCore
from multi_loader import VENUE

from nautilus_trader.common.actor import Actor
from nautilus_trader.config import ActorConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.identifiers import InstrumentId


@dataclass(frozen=True)
class GateFrame:
    """只读齐备帧（发布后不得修改）。"""

    group_id: str
    universe_version: str
    ts_event: int
    ts_init: int
    bar_types: tuple
    bars: tuple
    complete: bool
    missing: tuple


class GateActorConfig(ActorConfig, frozen=True):
    group_id: str
    universe_version: str
    topic: str
    bar_types: tuple
    legs_by_day: tuple[tuple[str, tuple[str, ...]], ...] = ()


class GateActor(Actor):
    """订阅原始 bar、按决策组组桶一次、发布齐备帧。"""

    def __init__(self, config: GateActorConfig):
        super().__init__(config)
        self._legs_by_day = {
            day: tuple(InstrumentId.from_str(f"{contract}.{VENUE}") for contract in contracts)
            for day, contracts in config.legs_by_day
        }
        self._core: GateCore | None = None

    def on_start(self) -> None:
        self._core = GateCore(self._active_legs, self.log)
        for bar_type in self.config.bar_types:
            self.subscribe_bars(bar_type)

    # -- 门控 ---------------------------------------------------------

    def _active_legs(self, bar: Bar) -> tuple[InstrumentId, ...]:
        return self._legs_by_day.get(GateCore.day_key(bar), ())

    def on_bar(self, bar: Bar) -> None:
        for ts_event, bars, complete in self._core.feed(bar):
            self._publish(ts_event, bars, complete)

    def on_stop(self) -> None:
        # 残桶：仅诊断（complete=False，消费者跳过，不得触发新单）
        for ts_event, bars, complete in self._core.stop():
            self._publish(ts_event, bars, complete)
        self._core.log_summary()

    def _publish(self, ts_event: int, bars: list[Bar], complete: bool) -> None:
        received = {bar.bar_type.instrument_id for bar in bars}
        legs = tuple(self._legs_by_day.get(GateCore.day_key(bars[0]), ()))
        frame = GateFrame(
            group_id=self.config.group_id,
            universe_version=self.config.universe_version,
            ts_event=ts_event,
            ts_init=self.clock.timestamp_ns(),
            bar_types=tuple(bar.bar_type for bar in bars),
            bars=tuple(bars),
            complete=complete,
            missing=tuple(i for i in legs if i not in received),
        )
        self.msgbus.publish(self.config.topic, frame)