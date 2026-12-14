"""D01：目标仓位 → 本户调整需求（差额 = 目标 − 持仓 − 在途）。

口径（与 D01／D07 一致）：

- 持仓取本户在本合约上的净持仓（NETTING 下同一时刻只有一个持仓方向）；
- 在途 = 已提交交易所但未终结的订单剩余手数（含正在提交中的订单）；
- 存在在途时不追加新单，避免同一目标被重复表达；
- 反手拆成"先平后开"：当前在途为零时只先提交平仓腿，待回报清零后再开仓。
  这是 D07"平仓在途不抵扣"口径下的保守做法，也保证 ``reduce_only`` 语义正确。
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import AccountId, InstrumentId

if TYPE_CHECKING:
    from nautilus_trader.cache.base import CacheFacade


@dataclass(frozen=True)
class TargetBasis:
    """本户在本合约上的持仓与在途事实。"""

    position: Decimal = Decimal(0)
    working: Decimal = Decimal(0)

    @property
    def net(self) -> Decimal:
        """目标差额的比较基准（带方向：多正空负）。"""
        return self.position + self.working


@dataclass(frozen=True)
class OrderLeg:
    """一条待提交的调整腿。"""

    side: OrderSide
    quantity: Decimal
    reduce_only: bool

    @property
    def signed_quantity(self) -> Decimal:
        return self.quantity if self.side == OrderSide.BUY else -self.quantity


def read_target_basis(
    cache: CacheFacade,
    instrument_id: InstrumentId,
    account_id: AccountId | None = None,
) -> TargetBasis:
    """从 Cache 读取持仓与在途（D01 的输入事实，不另建账本）。"""
    position = sum(
        (
            Decimal(str(item.signed_decimal_qty()))
            for item in cache.positions_open(
                venue=instrument_id.venue,
                instrument_id=instrument_id,
                account_id=account_id,
            )
        ),
        Decimal(0),
    )
    working = Decimal(0)
    seen: set[str] = set()
    for order in (
        *cache.orders_open(
            venue=instrument_id.venue,
            instrument_id=instrument_id,
            account_id=account_id,
        ),
        *cache.orders_inflight(
            venue=instrument_id.venue,
            instrument_id=instrument_id,
            account_id=account_id,
        ),
    ):
        key = str(order.client_order_id)
        if key in seen:  # 已存在订单保持在开放在途集合中，避免重复计数
            continue
        seen.add(key)
        leaves = Decimal(str(order.leaves_qty))
        working += leaves if order.side == OrderSide.BUY else -leaves
    return TargetBasis(position=position, working=working)


def split_adjustment(
    basis: TargetBasis,
    target: Decimal,
    max_order_quantity: Decimal,
) -> tuple[OrderLeg, ...]:
    """把差额拆成"先平后开"的腿序列，每条腿不超过单笔上限（D06）。"""
    if max_order_quantity <= 0:
        raise ValueError("单笔上限必须为正数")
    adjustment = target - basis.net
    if adjustment == 0:
        return ()

    legs: list[OrderLeg] = []
    remaining = abs(adjustment)
    side = OrderSide.BUY if adjustment > 0 else OrderSide.SELL

    # 先平：与现有持仓方向相反的部分，数量不超过持仓绝对值。
    closable = Decimal(0)
    if basis.position > 0 and side == OrderSide.SELL:
        closable = basis.position
    elif basis.position < 0 and side == OrderSide.BUY:
        closable = -basis.position
    close_quantity = min(remaining, closable)
    if close_quantity > 0:
        legs.append(OrderLeg(side, close_quantity, reduce_only=True))
        remaining -= close_quantity

    # 后开：剩余部分是净开仓，按单笔上限切分。
    while remaining > 0:
        quantity = min(remaining, max_order_quantity)
        legs.append(OrderLeg(side, quantity, reduce_only=False))
        remaining -= quantity
    return tuple(legs)


def plan_leg(
    basis: TargetBasis,
    target: Decimal,
    max_order_quantity: Decimal,
) -> OrderLeg | None:
    """给出本轮唯一需要提交的腿；有在途或无需调整时返回 ``None``。"""
    if basis.working != 0:
        return None
    legs = split_adjustment(basis, target, max_order_quantity)
    return legs[0] if legs else None