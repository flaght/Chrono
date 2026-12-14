"""策略：四品种截面动量（多合约统一四步）。

每 ``decide_every`` 个齐备帧按过去 ``lookback`` 帧复权收益率排序：多 top_n、
空 bottom_n；信号复权、撮合原始价。换月前最后桶（15:00）强制平掉次日无行情
的腿，避免幽灵持仓。执行与门控在 kchs。
"""

from __future__ import annotations

from collections import deque
from decimal import Decimal

from nautilus_trader.model.data import Bar
from nautilus_trader.model.identifiers import InstrumentId

from kchs.frames import Frame
from kchs.frames import FrameGate
from kchs.output import VENUE
from kchs.strategy import UnifiedConfig
from kchs.strategy import UnifiedStrategy
from kchs.strategy import build_common

LAST_BUCKET_MINUTE_UTC = 420  # 15:00 CST = 07:00 UTC


class CrossMomentumConfig(UnifiedConfig, frozen=True):
    """场景2 参数：腿集合逐日切换（结构表 main）。"""

    legs_by_day: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = ()
    cum_factors: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = ()
    lookback: int = 240  # 动量窗口（桶，240=1 日）
    quantity: int = 1  # 每品种手数
    long_n: int = 1
    short_n: int = 1


class CrossMomentumStrategy(UnifiedStrategy):
    """截面排名 → 全量目标；换月桶由强制帧只平 stale 腿。"""

    stage = "cross"
    full_output = False
    stats_tag = "cross"
    needs_bar = True
    data_mode = "cum_factors"

    @classmethod
    def from_config(cls, config, prepared):
        return cls(
            CrossMomentumConfig(
                strategy_id="F03C",
                order_id_tag="C1",
                legs_by_day=tuple((leg.key, leg.legs) for leg in prepared.day_legs),
                cum_factors=tuple(
                    (product, tuple(sorted(prepared.cum_factors[product].items())))
                    for product in config.universe.products
                ),
                lookback=config.strategy.lookback,
                quantity=config.strategy.quantity,
                long_n=config.strategy.long_n,
                short_n=config.strategy.short_n,
                group=config.strategy.group,
                decide_every=config.strategy.decide_every,
                anchor=config.strategy.anchor,
                **build_common(config, prepared),
            ),
        )

    @classmethod
    def check_params(cls, config) -> None:
        super().check_params(config)
        if config.reference.adjustment_path is None:
            raise ValueError("cross 需要 reference.adjustment_path（复权因子）")
        if config.strategy.lookback <= 0:
            raise ValueError("strategy.lookback 必须 > 0")
        if config.strategy.quantity <= 0:
            raise ValueError("strategy.quantity 必须 > 0")
        if config.strategy.long_n <= 0 or config.strategy.short_n <= 0:
            raise ValueError("strategy.long_n/short_n 必须 > 0")
        if config.strategy.decide_every <= 0:
            raise ValueError("strategy.decide_every 必须 > 0")

    @classmethod
    def check_legs(cls, day_legs, config) -> None:
        if not day_legs:
            raise ValueError("cross 需要 products×roles 解析出的逐日腿集合")
        if len(config.universe.products) < 2:
            raise ValueError("cross 需要 products 至少 2 个品种")

    def report_stats(self, engine) -> None:
        account_id = self.config.account_id
        realized = sum(
            (
                money.as_decimal()
                for money in self.portfolio.realized_pnls(account_id=account_id).values()
            ),
            Decimal(0),
        )
        unrealized = sum(
            (
                money.as_decimal()
                for money in self.portfolio.unrealized_pnls(account_id=account_id).values()
            ),
            Decimal(0),
        )
        print(
            f"[CROSS] decisions={self.decisions} submitted={self.submitted} "
            f"filled={self.fills} rolls={self._rolls} "
            f"realized={realized:.0f} unrealized={unrealized:.0f} "
            f"total={realized + unrealized:.0f}",
            flush=True,
        )
        positions = engine.cache.positions_open(strategy_id=self.id)
        if positions:
            print(f"[CROSS] open_positions={len(positions)}", flush=True)

    def __init__(self, config: CrossMomentumConfig):
        super().__init__(config)
        self._day_keys = [key for key, _ in config.legs_by_day]
        self._day_index = {key: i for i, key in enumerate(self._day_keys)}
        self._legs = {
            key: {
                product: InstrumentId.from_str(f"{contract}.{VENUE}")
                for product, contract in legs
            }
            for key, legs in config.legs_by_day
        }
        self._products = tuple(product for product, _ in config.cum_factors)
        self._cum = {product: dict(items) for product, items in config.cum_factors}
        self._windows = {
            product: deque(maxlen=config.lookback + 1) for product in self._products
        }
        self._held: dict[str, tuple[InstrumentId, int]] = {}
        self._n = 0
        self._rolls = 0

    def on_bar(self, bar: Bar) -> None:
        """bar 统一入口：转发父类（缓存与门控/帧回调在 kchs）。"""
        super().on_bar(bar)

    def active_legs(self, bar) -> tuple[InstrumentId, ...]:
        return tuple(self._legs.get(FrameGate.day_key(bar), {}).values())

    # ── 指标状态（①）：每 complete 帧推进，不受触发周期控制 ──

    def update(self, frame: Frame) -> None:
        day = FrameGate.day_key(frame.bars[0])
        day_legs = self._legs[day]
        product_of = {instrument_id: product for product, instrument_id in day_legs.items()}
        for bar in frame.bars:
            product = product_of[bar.bar_type.instrument_id]
            self._windows[product].append(float(bar.close) * self._cum[product][day])
        self._n += 1

    def is_force(self, frame: Frame) -> bool:
        return self._is_last_bucket(frame.ts_event)

    # ── 决策（②）：完整目标，含 0 ──

    def signal(self, frame: Frame):
        day = FrameGate.day_key(frame.bars[0])
        if self._is_last_bucket(frame.ts_event):
            return self._roll_targets(day)
        return self._rebalance_targets(day)

    # ── 政策 ──

    def _rebalance_targets(self, day: str) -> dict | None:
        if any(len(window) < self.config.lookback + 1 for window in self._windows.values()):
            return None
        rets = {
            product: window[-1] / window[0] - 1.0
            for product, window in self._windows.items()
        }
        ranked = sorted(rets, key=lambda product: (rets[product], product))
        targets = {product: 1 for product in ranked[-self.config.long_n :]}
        targets.update({product: -1 for product in ranked[: self.config.short_n]})
        self.decisions += 1
        day_legs = self._legs[day]
        out = {}
        for product, (instrument_id, side) in list(self._held.items()):
            if targets.get(product) != side:
                out[instrument_id] = Decimal(0)
                del self._held[product]
        for product, side in targets.items():
            if product not in self._held:
                instrument_id = day_legs[product]
                out[instrument_id] = Decimal(side * self.config.quantity)
                self._held[product] = (instrument_id, side)
        return out

    def _roll_targets(self, day: str) -> dict:
        """换月前最后桶（15:00）：平掉次日腿集合中不存在的持仓。"""
        index = self._day_index[day]
        if index + 1 >= len(self._day_keys):
            return {}
        next_legs = set(self._legs[self._day_keys[index + 1]].values())
        out = {}
        for product, (instrument_id, _) in list(self._held.items()):
            if instrument_id not in next_legs:
                out[instrument_id] = Decimal(0)
                del self._held[product]
                self._rolls += 1
        return out

    @staticmethod
    def _is_last_bucket(ts_event: int) -> bool:
        return (ts_event // 60_000_000_000) % 1440 == LAST_BUCKET_MINUTE_UTC
