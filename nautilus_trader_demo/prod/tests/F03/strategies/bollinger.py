from __future__ import annotations

from decimal import Decimal

from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar

from kchs.strategy import UnifiedConfig
from kchs.strategy import UnifiedStrategy
from kchs.strategy import build_common

class BollingerConfig(UnifiedConfig, frozen=True):
    period: int = 20
    num_std: int = 2
    trade_size: Decimal = Decimal(1) ## 下单手数
    adjust: bool = False ## 是否复权


class BollingerStrategy(UnifiedStrategy):
    frame_driven = False # 是否帧驱动
    stage = "bollinger"
    needs_bar = True # 启动期校验配置 bar

    ## 读取参数
    @classmethod
    def from_config(cls, config, prepared):
        common = build_common(config, prepared)
        common["bar_types"] = common["bar_types"][:1]
        return cls(
            EmaCrossConfig(
                strategy_id="Bollinger",
                adjust=config.strategy.adjust,
                fast_period=config.strategy.fast_period,
                slow_period=config.strategy.slow_period,
                trade_size=Decimal(config.strategy.trade_size),
                **common,
            ),
        )

    @classmethod
    def check_params(cls, config) -> None:
        super().check_params(config)
        if config.strategy.period >= 0:
            raise ValueError("strategy.period 必须大于0")
        if config.strategy.num_std <= 0:
            raise ValueError("strategy.num_std 必须大于0")


    def __init__(self, config: BollingerConfig):
        super().__init__(config)
        self.mid_ema = ExponentialMovingAverage(config.period) ## 算中线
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

        if not self.config.adjust: # 如果不复权则自动刷新 如
            self.register_indicator_for_bars(self.bar_type, self.mid_ema)

        super().on_start()
        self.log.info(
            f"[Bollinger] start {self.instrument_id} period={self.config.period} "
            f"num_std={self.config.num_std} qty={self.config.trade_size}",
        )

    def on_bar(self, bar: Bar) -> None:
        super().on_bar(bar)

        if bar.type != self.bar_type:
            return
        
        if self.config.adjust:
            ## 待补充 其他价格复权
            price = float(self.signal_price(bar)) ## 换算close 复权
        