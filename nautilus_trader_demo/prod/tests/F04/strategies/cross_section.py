from kchs.strategy import UnifiedConfig
from kchs.strategy import UnifiedStrategy

class CrossSectionConfig(UnifiedConfig, frozen=True):
    """策略配置:通用执行面字段继承 UnifiedConfig,这里只加场景私有参数。
    """

    lookback: int = DEFAULT_LOOKBACK
    quantity: int = DEFAULT_QUANTITY
    long_n: int = DEFAULT_LONG_N
    short_n: int = DEFAULT_SHORT_N

class CrossSectionMomentumStrategy(UnifiedStrategy):
    frame_driven = False  # 是否帧驱动
    stage = "csm"
    needs_bar = True  # 启动期校验配置 bar

    @classmethod
    def from_config(cls, config, prepared):
        params = config.strategy.params