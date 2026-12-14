"""C01 配置：策略参数、虚拟户与风控额度。

设计对应：

- D01：策略只提交目标仓位，执行层按本户持仓与在途计算差额
- D06—D09：单笔数量、持仓限额、全合约共享资金、当日报单次数
- D11：每户一份本地虚拟 AccountId，回测每户独立引擎
- D15：``trading_start`` 之前只预热指标，不发单
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta, timezone
from decimal import Decimal

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import StrategyConfig

# 国内期货交易所使用北京时间；CTP 文件的 ``datetime`` 列即该时区。
CN_TZ = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class VirtualAccountConfig:
    """D11：本户原生计算账户的最小配置。

    回测中 NT 模拟交易所创建的账户 ID 为 ``{venue}-001``；本项把它作为
    本策略虚拟户的本地 AccountId，不与真实账户身份混用。
    """

    account_id: str = "SHFE-001"
    base_currency: str = "CNY"
    starting_balance: str = "1_000_000 CNY"

    def validate(self) -> None:
        if Decimal(self.starting_balance.split()[0]) <= 0:
            raise ValueError("虚拟户初始资金必须为正数")


@dataclass(frozen=True)
class RiskLimits:
    """D06—D09：按虚拟户配置的风控额度。

    数量均以合约手数为单位，使用 ``Decimal`` 比较，避免浮点误差。
    """

    max_order_quantity: Decimal = Decimal("5")  # D06 每笔实际订单上限
    max_position_quantity: Decimal = Decimal("2")  # D07 单合约单方向持仓上限
    max_daily_sends: int = 200  # D09 当日报单次数上限
    daily_close_reserve: int = 20  # D09 平仓专用预留次数

    def validate(self) -> None:
        if self.max_order_quantity <= 0 or self.max_position_quantity <= 0:
            raise ValueError("单笔与持仓上限必须为正数")
        if self.max_daily_sends <= 0:
            raise ValueError("当日报单次数上限必须为正数")
        if not 0 <= self.daily_close_reserve < self.max_daily_sends:
            raise ValueError("平仓预留次数必须小于当日报单次数上限")


class EmaTrendConfig(StrategyConfig, frozen=True):
    """EMA 趋势策略配置。

    Parameters
    ----------
    instrument_id : InstrumentId
        固定交易的真实合约，不做主力切换（D13 不在本例范围）。
    bar_type : BarType
        策略计算使用的一分钟 Bar 类型。
    trading_start : str
        正式交易起点的 ISO-8601 时间（北京时间）。之前的 Bar 只预热指标（D15）。
    fast_ema_period, slow_ema_period : int
        EMA 窗口，必须满足 ``fast < slow``。
    trade_size : int
        目标仓位的绝对手数；多空方向由 EMA 状态决定。
    account_id, base_currency : str
        D11 虚拟户账户 ID 与币种。
    max_order_quantity, max_position_quantity : str
        D06／D07 额度，字符串形式便于配置序列化。
    max_daily_sends, daily_close_reserve : int
        D09 当日报单次数上限与平仓预留。
    order_timeout_bars : int
        未成交订单超过该 Bar 数后由执行层撤单，等待标准撤单回报后再决策。
    limit_offset_ticks : int
        可成交限价相对信号 Bar 收盘价的保护价差（最小变动价位倍数）。
    """

    instrument_id: InstrumentId
    bar_type: BarType
    trading_start: str
    fast_ema_period: int = 12
    slow_ema_period: int = 26
    trade_size: int = 2
    account_id: str = "SHFE-001"
    base_currency: str = "CNY"
    max_order_quantity: str = "5"
    max_position_quantity: str = "2"
    max_daily_sends: int = 200
    daily_close_reserve: int = 20
    order_timeout_bars: int = 2
    limit_offset_ticks: int = 1

    def __post_init__(self) -> None:
        if self.fast_ema_period <= 0:
            raise ValueError("快线周期必须为正数")
        if self.fast_ema_period >= self.slow_ema_period:
            raise ValueError("快线周期必须小于慢线周期")
        if self.trade_size <= 0:
            raise ValueError("目标手数必须为正数")
        if self.order_timeout_bars <= 0:
            raise ValueError("订单超时 Bar 数必须为正数")
        if self.limit_offset_ticks < 0:
            raise ValueError("限价保护价差不能为负数")

    @property
    def risk_limits(self) -> RiskLimits:
        limits = RiskLimits(
            max_order_quantity=Decimal(self.max_order_quantity),
            max_position_quantity=Decimal(self.max_position_quantity),
            max_daily_sends=self.max_daily_sends,
            daily_close_reserve=self.daily_close_reserve,
        )
        limits.validate()
        return limits