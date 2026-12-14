"""策略清单：向 ``kchs.registry`` 注册 6 个白名单类。

配置 ``strategy.class`` 只允许写这 6 个全类名（JSON 可直接查看）；
机制（注册/解析）在 ``kchs/registry.py``，kchs 不感知任何业务策略。
"""

from __future__ import annotations

from kchs.registry import register
from kchs.strategy import SleeveStrategy

from strategies.bollinger import BollingerStrategy
from strategies.cross.cross_strategy import CrossMomentumStrategy
from strategies.cross_sectional import CrossSectionalMomentumStrategy
from strategies.ema import EmaCrossStrategy
from strategies.pair.pair_strategy import PairSpreadStrategy

for _cls in (
    SleeveStrategy,
    EmaCrossStrategy,
    PairSpreadStrategy,
    CrossMomentumStrategy,
    BollingerStrategy,
    CrossSectionalMomentumStrategy,
):
    register(_cls)
