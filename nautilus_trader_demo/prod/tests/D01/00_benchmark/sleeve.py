"""虚拟户（Sleeve，D11）：策略执行身份、本地 AccountId、原生账户资金与逐单临时预留（D08）。

策略看到的"资金"统一是当前可用资金：

    可用 = 原生 Account 的 free － 尚未被原生锁定接管的逐单临时预留

预约只在"本地检查通过 → 实际提交"之间占位；订单被原生受理后，保证金已由
AccountsManager 锁定，临时预留随即释放，同一金额不会占用两次。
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
        return self._cache.account(self.account_id)

    def native_free(self) -> Decimal:
        return self.account.balance_free(self.currency).as_decimal()

    def reserved(self) -> Decimal:
        return sum(self._reserved.values(), Decimal(0))

    def available(self) -> Decimal:
        return self.native_free() - self.reserved()

    def reserve(self, client_order_id, amount: Decimal) -> None:
        self._reserved[str(client_order_id)] = amount

    def release(self, client_order_id) -> Decimal:
        """释放该单尚未被原生锁定接管的预留；重复调用返回 0。"""
        return self._reserved.pop(str(client_order_id), Decimal(0))