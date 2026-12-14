"""B4 资金视图：本户可用 = 原生 free − 未被原生接管的逐单临时预留（D08）。

一个实例对应一个虚拟户（Sleeve）= 一个策略执行身份（StrategyId）+ 一个本地
账户（AccountId）：账户余额、保证金、盈亏全部查 NT 原生 Account；本地只保存
"提交后、原生受理前"的逐单临时预留，不构成第二套账务。

B4 预留推进口径（D08 L137：预留只含尚未计入原生占用的部分）：

- 提交时预留需求（保证金 + 费用）；
- 受理后保证金已被原生 locked 接管，预留推进为尚未发生的费用；
- 成交后按未成交数量保留费用预留，全部成交时清零并释放差额。
"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import StrategyId


class Sleeve:
    """虚拟户（Sleeve）= 策略执行身份 + 本地账户（D11）。"""

    def __init__(
        self,
        cache,
        strategy_id: StrategyId,
        account_id: AccountId,
        currency=None,
    ):
        self._cache = cache
        self.strategy_id = strategy_id  # 虚拟户与策略关联：订单/成交/持仓按它归属
        self.account_id = account_id
        self._currency = currency  # 15 调整（D1）：为空时取账户 base_currency
        self._reserved: dict[str, Decimal] = {}

    @property
    def account(self):
        """B1：本户原生账户（MarginAccount），起始资金在其余额中。"""
        return self._cache.account(self.account_id)

    @property
    def currency(self):
        """15 调整（D1）：币种优先取显式配置，否则取账户 base_currency。"""
        return self._currency or self.account.base_currency

    def balance_free(self) -> Decimal:
        """原生可用余额（同名于 ``Account.balance_free``）。"""
        return self.account.balance_free(self.currency).as_decimal()

    def balance_reserved(self) -> Decimal:
        """尚未被原生锁定接管的临时预留合计。"""
        return sum(self._reserved.values(), Decimal(0))

    def balance_available(self) -> Decimal:
        """B2：可用 = 原生 balance_free − 临时预留。"""
        return self.balance_free() - self.balance_reserved()

    def reserve(self, client_order_id, amount: Decimal) -> None:
        self._reserved[str(client_order_id)] = amount

    def release(self, client_order_id) -> Decimal:
        """释放该单尚未被原生锁定接管的预留；重复调用返回 0。"""
        return self._reserved.pop(str(client_order_id), Decimal(0))

    def update_reserved(self, client_order_id, amount: Decimal) -> None:
        """B4：把该单预留推进到指定金额（0 即释放）；推进口径同 ``update_*``。"""
        if amount <= 0:
            self._reserved.pop(str(client_order_id), None)
        else:
            self._reserved[str(client_order_id)] = amount