"""C01：基于确认设计的 EMA 趋势策略回测示例。

按 ``prod/doc`` 的 D00 流程组织为最小可运行切片：

- F02／F03：CTP feather → NT 标准 Bar／合约 → ``ParquetDataCatalog``（D16）
- F04：一分钟 Bar 驱动的 EMA 趋势策略（D15 预热与正式交易起点）
- F05：目标仓位 → 调整需求（D01）
- F06／F07：直接限价执行与按虚拟户的风控／预留（D06—D09）
- F08—F12：NT 标准执行链路、模拟交易所与原生 Order／Position／Account 事实

本包不包含 Live 通道、连续合约切换与期权选约，边界见 ``readme.md``。
"""

from __future__ import annotations

__all__ = [
    "BacktestSpec",
    "CN_TZ",
    "DailySendBudget",
    "EmaTrendConfig",
    "EmaTrendStrategy",
    "ExecutionProxy",
    "FundsLedger",
    "OrderLeg",
    "RiskLimits",
    "TargetBasis",
    "VirtualAccountConfig",
    "plan_leg",
    "read_target_basis",
    "run_backtest",
    "split_adjustment",
]

from .backtest import BacktestSpec, run_backtest
from .config import CN_TZ, EmaTrendConfig, RiskLimits, VirtualAccountConfig
from .execution import ExecutionProxy
from .ledger import DailySendBudget, FundsLedger
from .strategy import EmaTrendStrategy
from .target import OrderLeg, TargetBasis, plan_leg, read_target_basis, split_adjustment