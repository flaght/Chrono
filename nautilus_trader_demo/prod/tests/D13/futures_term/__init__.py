"""D13 连续期货与复权：策略行情与真实合约交易分工。

实现按 ``prod/tests/D13/readme.md`` 已确认的口径：

- 文件资料：完整 NT 合约定义、交易日历、昨日统计、复权参考价
- ``FuturesTermActor``：原生 Actor／Clock／Cache／MessageBus，有状态四角色
- 角色变化 → 原生换月记录 → ``request_aggregated_bars``／``subscribe_bars``
- 真实合约 Tick → ``subscribe_quote_ticks``／``OrderFactory.limit``
- ``on_save``／``on_load``：主力 ID 与到期时间的编码校验
"""

from .actor import FuturesTermActor
from .continuous import ContinuousInputMixin
from .continuous import continuous_bar_type
from .continuous import continuous_params
from .execution import ExecutionQuoteMixin
from .files import load_contracts
from .files import load_json
from .files import load_reference
from .files import load_reference_prices
from .files import load_schedule
from .files import visible_reference_prices
from .roles import calculate_roles
from .transitions import build_role_transitions
from .transitions import make_transition
from .wiring import make_term_actor
from .wiring import register_contracts
from .wiring import wire_quote_tick_backtest

__all__ = [
    "ContinuousInputMixin",
    "ExecutionQuoteMixin",
    "FuturesTermActor",
    "build_role_transitions",
    "calculate_roles",
    "continuous_bar_type",
    "continuous_params",
    "load_contracts",
    "load_json",
    "load_reference",
    "load_reference_prices",
    "load_schedule",
    "make_term_actor",
    "make_transition",
    "register_contracts",
    "visible_reference_prices",
    "wire_quote_tick_backtest",
]