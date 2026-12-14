"""R01 策略：EMA 交叉（正常信号）。"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar

from kchs.strategy import SleeveConfig
from kchs.strategy import SleeveStrategy


class EmaCrossConfig(SleeveConfig, frozen=True):
    fast_period: int = 12
    slow_period: int = 26
    trade_size: Decimal = Decimal(1)
    adjust: bool = False


class EmaCrossStrategy(SleeveStrategy):
    """快线上穿慢线做多，下穿做空；目标仓位统一走 S3 执行面。"""

    def __init__(self, config: EmaCrossConfig):
        super().__init__(config)
        self.fast_ema = ExponentialMovingAverage(config.fast_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_period)
        self.bar_type = config.bar_types[0]
        self.instrument_id = self.bar_type.instrument_id
        self.signal = 0
        self.signal_id = 0
        self.target = Decimal(0)
        self.submitted_signal = 0
        self.pending = False
        self.crosses = 0

    def on_start(self) -> None:
        if self.cache.instrument(self.instrument_id) is None:
            self.log.error(f"[EMA] 找不到合约 {self.instrument_id}")
            self.stop()
            return

        if not self.config.adjust:
            self.register_indicator_for_bars(self.bar_type, self.fast_ema)
            self.register_indicator_for_bars(self.bar_type, self.slow_ema)
        super().on_start()
        self.log.info(
            f"[EMA] start {self.instrument_id} fast={self.config.fast_period} "
            f"slow={self.config.slow_period} qty={self.config.trade_size}",
        )

    def on_bar(self, bar: Bar) -> None:
        super().on_bar(bar)
        if bar.bar_type != self.bar_type:
            return
        if self.config.adjust:
            # 信号价按合约段乘数复权；撮合与账务仍用原始 Bar 价格。
            price = float(self.signal_price(bar))
            self.fast_ema.update_raw(price)
            self.slow_ema.update_raw(price)
            if not (self.fast_ema.initialized and self.slow_ema.initialized):
                return
        elif not self.indicators_initialized():
            return

        long = self.fast_ema.value >= self.slow_ema.value
        signal = 1 if long else -1
        if signal != self.signal:
            self.signal = signal
            self.signal_id += 1
            self.crosses += 1
            self.target = Decimal(signal) * self.config.trade_size
            self.pending = True
            self.log.info(
                f"[EMA] cross {'LONG' if long else 'SHORT'} "
                f"fast={self.fast_ema.value:.2f} slow={self.slow_ema.value:.2f} "
                f"close={bar.close} target={self.target}",
            )
            self._sync_target()
        elif self.pending:
            self._sync_target()

    def _sync_target(self) -> None:
        if self.config.algo != "none" and self._algo_active():
            self.log.info("[E3] 算法序列未结束，本轮等待（不追加）")
            return
        position = self.net_position(self.instrument_id)
        if position == self.target:
            self.pending = False
            return
        if (
            self.config.algo != "none"
            and position != 0
            and self.submitted_signal == self.signal_id
        ):
            # 本信号的主单序列已结束仍未成交（如 reprice 远价），不再重开
            self.log.info("[E3] 本信号算法序列已结束仍未成交，本轮放弃（等待下一信号）")
            self.pending = False
            return
        # 在途由 set_target 统一处理（E3 等待），这里不重复拦截。
        self.set_target(self.target)
        self.submitted_signal = self.signal_id
        if position == 0:
            self.pending = False

    def _algo_active(self) -> bool:
        """算法序列是否仍在推进：TWAP 主单跨 Bar 至末片成交；reprice 主单常驻，看子单是否仍挂。"""
        orders = self.cache.orders(
            strategy_id=self.id,
            instrument_id=self.instrument_id,
        )
        if self.config.algo == "reprice":
            return any(o.is_spawned and (o.is_open or o.is_inflight) for o in orders)
        return any(o.exec_algorithm_id is not None and not o.is_closed for o in orders)

    def on_stop(self) -> None:
        super().on_stop()
        self.log.info(
            f"[EMA] stop crosses={self.crosses} signal={self.signal} target={self.target} "
            f"positions={self.cache.positions_open_count(strategy_id=self.id)}",
        )