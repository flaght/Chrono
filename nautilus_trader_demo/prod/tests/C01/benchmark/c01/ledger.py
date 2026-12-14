"""D08 资金预留与 D09 当日报单次数（按虚拟户维护，不替代原生账务）。

D08 口径：

- 同一虚拟户、同一币种只有一份"可用资金"，所有合约共用；本例只交易一个合约，
  但账本接口不携带合约维度，保持与文档一致；
- 下单前按"保证金 + 手续费"估算预留；预留只是本地占用，真正的保证金与手续费
  仍由 NT 原生 Account 计算，两者并存，不新增第二套账务；
- 成交按比例把预留转为实际占用（释放），订单终结（成交完/撤单/拒单）释放剩余。

D09 口径：

- 报单次数按交易日累计，进入新交易日自动清零；
- 开仓不能占用平仓预留次数；本地风控拒单不计次（因为没有真正发出订单）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING

from nautilus_trader.model.identifiers import AccountId

if TYPE_CHECKING:
    from nautilus_trader.cache.base import CacheFacade
    from nautilus_trader.model.objects import Currency


@dataclass
class FundsLedger:
    """单虚拟户、单币种的本地资金预留账本（D08）。"""

    cache: CacheFacade
    account_id: AccountId
    currency: Currency
    _reserved: dict[str, Decimal] = field(default_factory=dict, init=False)
    _initial: dict[str, Decimal] = field(default_factory=dict, init=False)
    _released_by_order: dict[str, Decimal] = field(default_factory=dict, init=False)
    _released_total: Decimal = field(default=Decimal(0), init=False)

    def _account(self):
        account = self.cache.account(self.account_id)
        if account is None:
            raise RuntimeError(f"Cache 中没有账户 {self.account_id}")
        return account

    def native_free(self) -> Decimal:
        """NT 原生账户可用资金（未扣本地预留）。"""
        return Decimal(str(self._account().balance_free(self.currency).as_decimal()))

    def reserved_total(self) -> Decimal:
        return sum(self._reserved.values(), Decimal(0))

    def available(self) -> Decimal:
        """本户可再预留的金额 = 原生可用 − 本地预留。"""
        return self.native_free() - self.reserved_total()

    def reserve(self, client_order_id: str, amount: Decimal) -> bool:
        """为订单预留资金；不足时不建立预留并返回 ``False``。"""
        if amount < 0:
            raise ValueError("预留金额不能为负数")
        if amount == 0:
            self._reserved.setdefault(client_order_id, Decimal(0))
            return True
        if amount > self.available():
            return False
        self._initial[client_order_id] = self._initial.get(client_order_id, Decimal(0)) + amount
        self._reserved[client_order_id] = self._reserved.get(client_order_id, Decimal(0)) + amount
        return True

    def release(self, client_order_id: str) -> Decimal:
        """释放订单剩余预留，返回释放金额。"""
        amount = self._reserved.pop(client_order_id, Decimal(0))
        self._initial.pop(client_order_id, None)
        self._released_by_order.pop(client_order_id, None)
        self._released_total += amount
        return amount

    def release_all(self) -> Decimal:
        """释放全部剩余预留（策略收尾时使用），返回释放总额。"""
        amount = self.reserved_total()
        self._reserved.clear()
        self._initial.clear()
        self._released_by_order.clear()
        self._released_total += amount
        return amount

    def release_filled_fraction(
        self,
        client_order_id: str,
        filled_total: Decimal,
        order_quantity: Decimal,
    ) -> Decimal:
        """按累计成交量比例释放预留（预留 → 实际占用）。

        使用累计成交而不是本次增量，避免多次部分成交时比例失真。
        """
        initial = self._initial.get(client_order_id)
        if initial is None or order_quantity <= 0 or filled_total <= 0:
            return Decimal(0)
        target = initial * min(filled_total, order_quantity) / order_quantity
        already = self._released_by_order.get(client_order_id, Decimal(0))
        amount = min(target - already, self._reserved.get(client_order_id, Decimal(0)))
        if amount <= 0:
            return Decimal(0)
        self._released_by_order[client_order_id] = already + amount
        remain = self._reserved[client_order_id] - amount
        if remain == 0:
            self._reserved.pop(client_order_id, None)
        else:
            self._reserved[client_order_id] = remain
        self._released_total += amount
        return amount

    def snapshot(self) -> dict:
        return {
            "account_id": str(self.account_id),
            "currency": self.currency.code,
            "native_free": str(self.native_free()),
            "reserved_total": str(self.reserved_total()),
            "available": str(self.available()),
            "reservations": {key: str(value) for key, value in self._reserved.items()},
        }


@dataclass
class DailySendBudget:
    """D09：当日报单次数与平仓预留。"""

    max_sends: int
    close_reserve: int
    trade_date: str | None = None
    opening_sends: int = 0
    closing_sends: int = 0

    def __post_init__(self) -> None:
        if self.max_sends <= 0:
            raise ValueError("当日报单次数上限必须为正数")
        if not 0 <= self.close_reserve < self.max_sends:
            raise ValueError("平仓预留次数必须小于当日报单次数上限")

    @property
    def total_sends(self) -> int:
        return self.opening_sends + self.closing_sends

    @property
    def opening_limit(self) -> int:
        """开仓可用次数：上限减去平仓预留（D09 不允许开仓挤占预留）。"""
        return self.max_sends - self.close_reserve

    def roll(self, trade_date: str) -> bool:
        """进入新交易日时清零，返回是否发生了换日。"""
        if self.trade_date == trade_date:
            return False
        self.trade_date = trade_date
        self.opening_sends = 0
        self.closing_sends = 0
        return True

    def check(self, reduce_only: bool) -> tuple[bool, str]:
        if self.total_sends >= self.max_sends:
            return False, f"当日报单次数已达上限 {self.max_sends}（D09）"
        if reduce_only:
            if self.closing_sends >= self.max_sends:
                return False, f"当日平仓报单次数已达上限 {self.max_sends}（D09）"
        elif self.opening_sends >= self.opening_limit:
            return False, (
                f"当日开仓报单次数已达上限 {self.opening_limit}"
                f"（总上限 {self.max_sends} 扣除平仓预留 {self.close_reserve}，D09）"
            )
        return True, ""

    def record(self, reduce_only: bool) -> None:
        if reduce_only:
            self.closing_sends += 1
        else:
            self.opening_sends += 1

    def snapshot(self) -> dict:
        return {
            "trade_date": self.trade_date,
            "opening_sends": self.opening_sends,
            "closing_sends": self.closing_sends,
            "total_sends": self.total_sends,
            "max_sends": self.max_sends,
            "opening_limit": self.opening_limit,
            "daily_close_reserve": self.close_reserve,
        }