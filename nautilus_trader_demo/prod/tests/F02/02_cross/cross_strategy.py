"""F02 场景2：四品种截面动量（研究级；信号复权，撮合原始价）。

每 ``rebalance`` 桶按过去 ``lookback`` 桶复权收益率排序：多 top_n、空 bottom_n。
换月前最后桶（15:00）平掉次日无行情的腿，避免幽灵持仓。
"""

from __future__ import annotations

from collections import deque

from gate import GateMixin
from multi_loader import VENUE

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

LAST_BUCKET_MINUTE_UTC = 420  # 15:00 CST = 07:00 UTC


class CrossMomentumConfig(StrategyConfig, frozen=True):
    bar_types: tuple[object, ...]
    legs_by_day: tuple[tuple[str, tuple[tuple[str, str], ...]], ...]
    cum_factors: tuple[tuple[str, tuple[tuple[str, float], ...]], ...]
    lookback: int = 240
    rebalance: int = 60
    quantity: int = 1
    long_n: int = 1
    short_n: int = 1


class CrossMomentumStrategy(GateMixin, Strategy):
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
        self._decisions = 0
        self._submitted = 0
        self._filled = 0
        self._rolls = 0

    def on_start(self) -> None:
        for bar_type in self.config.bar_types:
            self.subscribe_bars(bar_type)
        self._gate_init()

    def _active_legs(self, bar) -> tuple[InstrumentId, ...]:
        return tuple(self._legs.get(self._gate_day_key(bar), {}).values())

    def on_bars(self, ts_event: int, bars: list, complete: bool) -> None:
        if not complete:
            self.log.warning(f"[CROSS] incomplete ts={ts_event} got={len(bars)}")
            return
        day = self._gate_day_key(bars[0])
        day_legs = self._legs[day]
        prices = {bar.bar_type.instrument_id: float(bar.close) for bar in bars}
        product_of = {instrument_id: product for product, instrument_id in day_legs.items()}
        for bar in bars:
            product = product_of[bar.bar_type.instrument_id]
            self._windows[product].append(
                float(bar.close) * self._cum[product][day],
            )
        self._n += 1
        last = self._is_last_bucket(ts_event)
        if last:
            self._roll_tomorrow(day, prices)
        if not last and self._n % self.config.rebalance == 0:
            self._rebalance(day_legs, prices)

    def _rebalance(self, day_legs, prices) -> None:
        if any(len(window) < self.config.lookback + 1 for window in self._windows.values()):
            return
        rets = {
            product: window[-1] / window[0] - 1.0
            for product, window in self._windows.items()
        }
        ranked = sorted(rets, key=lambda p: (rets[p], p))
        targets = {product: 1 for product in ranked[-self.config.long_n :]}
        targets.update({product: -1 for product in ranked[: self.config.short_n]})
        self._decisions += 1
        for product, (instrument_id, side) in list(self._held.items()):
            if targets.get(product) != side:
                self._close(product, instrument_id, side, prices)
        for product, side in targets.items():
            if product not in self._held:
                self._open(product, day_legs[product], side, prices)

    def _open(self, product: str, instrument_id: InstrumentId, side: int, prices) -> None:
        order_side = OrderSide.BUY if side > 0 else OrderSide.SELL
        self._submit(instrument_id, order_side, prices[instrument_id], False)
        self._held[product] = (instrument_id, side)

    def _close(self, product: str, instrument_id: InstrumentId, side: int, prices) -> None:
        order_side = OrderSide.SELL if side > 0 else OrderSide.BUY
        self._submit(instrument_id, order_side, prices[instrument_id], True)
        del self._held[product]

    def _submit(self, instrument_id, side, price: float, reduce_only: bool) -> None:
        instrument = self.cache.instrument(instrument_id)
        tick = float(instrument.price_increment)
        limit = price + 2 * tick if side == OrderSide.BUY else price - 2 * tick
        order = self.order_factory.limit(
            instrument_id=instrument_id,
            order_side=side,
            quantity=instrument.make_qty(self.config.quantity),
            price=instrument.make_price(limit),
            reduce_only=reduce_only,
        )
        self.submit_order(order)
        self._submitted += 1

    def _roll_tomorrow(self, day: str, prices) -> None:
        """换月前最后桶（15:00）：平掉次日腿集合中不存在的持仓。"""
        index = self._day_index[day]
        if index + 1 >= len(self._day_keys):
            return
        next_legs = set(self._legs[self._day_keys[index + 1]].values())
        stale = {
            product
            for product, (instrument_id, _) in self._held.items()
            if instrument_id not in next_legs
        }
        for product in stale:
            instrument_id, side = self._held[product]
            self._close(product, instrument_id, side, prices)
        self._rolls += len(stale)

    def _is_last_bucket(self, ts_event: int) -> bool:
        return (ts_event // 60_000_000_000) % 1440 == LAST_BUCKET_MINUTE_UTC

    def on_order_filled(self, event) -> None:
        self._filled += 1

    def on_stop(self) -> None:
        self._gate_stop()
        open_positions = self.cache.positions_open(strategy_id=self.id)
        self.log.info(
            f"[CROSS] decisions={self._decisions} submitted={self._submitted} "
            f"filled={self._filled} rolls={self._rolls} open_positions={len(open_positions)}",
        )