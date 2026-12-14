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

from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import StrategyId


class Sleeve:
    """虚拟户（Sleeve）= 策略执行身份 + 本地账户（D11）。"""

    def __init__(
        self,
        cache,
        strategy_id: StrategyId,
        account_id: AccountId,
        currency=CNY,
    ):
        self._cache = cache
        self.strategy_id = strategy_id  # 虚拟户与策略关联：订单/成交/持仓按它归属
        self.account_id = account_id
        self.currency = currency
        self._reserved: dict[str, Decimal] = {}

    @property
    def account(self):
        """B1：本户原生账户（MarginAccount），起始资金在其余额中。"""
        return self._cache.account(self.account_id)

    def native_free(self) -> Decimal:
        return self.account.balance_free(self.currency).as_decimal()

    def reserved(self) -> Decimal:
        """尚未被原生锁定接管的临时预留合计。"""
        return sum(self._reserved.values(), Decimal(0))

    def available(self) -> Decimal:
        """B2：可用 = 原生 free − 临时预留。"""
        return self.native_free() - self.reserved()

    def reserve(self, client_order_id, amount: Decimal) -> None:
        self._reserved[str(client_order_id)] = amount

    def release(self, client_order_id) -> Decimal:
        """释放该单尚未被原生锁定接管的预留；重复调用返回 0。"""
        return self._reserved.pop(str(client_order_id), Decimal(0))

    def set_reserved(self, client_order_id, amount: Decimal) -> None:
        """B4：把该单预留推进到指定金额（0 即释放）。"""
        if amount <= 0:
            self._reserved.pop(str(client_order_id), None)
        else:
            self._reserved[str(client_order_id)] = amount