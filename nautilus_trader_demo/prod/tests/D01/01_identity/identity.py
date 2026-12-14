"""虚拟户身份（Sleeve，D11）：策略可见身份与执行层真实身份的边界。

- A1：虚拟户 = 稳定 StrategyId（执行身份）+ 本地虚拟 AccountId（原生账户编号）；
- A2：订单、成交、持仓按 StrategyId 归属，沿用 NT 原生状态，不建第二套账本；
- A3：Live 启动与回测启动分开——回测执行层是 NT 模拟交易所，没有独立的
  真实账户；Live 的真实账户（CTP/BN 等通道）只在执行层适配器持有，
  策略配置与查询接口中永远只见本地 AccountId。

本模块只定义策略可见的身份对象，不含装配逻辑；装配见 ``run_identity.py``。
"""

from __future__ import annotations

from dataclasses import dataclass

from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import StrategyId


@dataclass(frozen=True)
class SleeveIdentity:
    """A1：策略可见的虚拟户（Sleeve）身份。

    ``strategy_id`` 是稳定的业务执行身份，注册后成为 NT ``executor.id``，
    订单、成交和持仓都按它归属（D02）；
    ``account_id`` 是本户原生账户的本地虚拟编号，回测中由引擎按 Venue 创建，
    不要求等于真实柜台账户号（D11）。
    """

    strategy_id: StrategyId
    account_id: AccountId

    def account(self, cache):
        """本户原生账户；资金、保证金与盈亏都以它为准。"""
        return cache.account(self.account_id)