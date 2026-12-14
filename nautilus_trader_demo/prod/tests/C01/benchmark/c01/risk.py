"""F07 本地风控：D06 单笔数量、D07 持仓上限、D08 资金预留、D09 当日报单次数。

本层只做"提交前检查"，不修改订单数量：任一检查不通过就拒绝该意图并写明原因，
由调用方记录审计；真正的订单仍只在全部通过后由策略提交，随后由 NT 原生风险
引擎按自身规则再检查一次。拒单原因口径与文档一致，便于和原生拒单区分。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING

from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.objects import Price, Quantity

from .config import RiskLimits
from .ledger import DailySendBudget, FundsLedger

if TYPE_CHECKING:
    from nautilus_trader.model.instruments import Instrument
    from nautilus_trader.model.objects import Currency


@dataclass(frozen=True)
class RiskDecision:
    """提交前检查结果；``reason`` 为空表示通过。"""

    approved: bool
    reason: str = ""
    detail: dict = field(default_factory=dict)


def check_order_quantity(quantity: Decimal, limit: Decimal) -> str | None:
    """D06：单笔实际订单数量不得超过本户单笔上限（超限拒绝而非缩减）。"""
    if quantity <= 0:
        return f"订单数量必须为正数，实际 {quantity}"
    if quantity > limit:
        return f"单笔数量 {quantity} 超过本户上限 {limit}（D06）"
    return None


def check_position_limit(
    position: Decimal,
    working: Decimal,
    side: OrderSide,
    quantity: Decimal,
    limit: Decimal,
) -> str | None:
    """D07：已成交持仓 + 开仓在途 + 本次数量不得超过单合约单方向持仓上限。

    平仓腿（reduce_only）不占用开仓额度；平仓在途也不抵扣开仓额度——这是
    文档确认的保守口径，反手因此拆成先平后开两步。
    """
    if side == OrderSide.BUY:
        held = max(position, Decimal(0))
        opening_inflight = max(working, Decimal(0))
    else:
        held = max(-position, Decimal(0))
        opening_inflight = max(-working, Decimal(0))
    total = held + opening_inflight + quantity
    if total > limit:
        return (
            f"持仓占用 {held}（已成交）+ {opening_inflight}（开仓在途）+ "
            f"{quantity}（本次）={total} 超过单合约单方向上限 {limit}（D07）"
        )
    return None


def estimate_margin(
    account,
    instrument: Instrument,
    quantity: Decimal,
    price: Decimal,
) -> Decimal:
    """使用 NT 原生账户的初始保证金计算，不另立保证金公式。"""
    money = account.calculate_margin_init(
        instrument,
        Quantity(quantity, instrument.size_precision),
        Price(price, instrument.price_precision),
    )
    return Decimal(str(money.as_decimal()))


def estimate_fee(
    instrument: Instrument,
    quantity: Decimal,
    price: Decimal,
    taker: bool = True,
) -> Decimal:
    """按 ``instrument.taker_fee`` 比例估算手续费（本例限价单按吃单口径）。"""
    rate = Decimal(str(instrument.taker_fee if taker else instrument.maker_fee))
    if rate == 0:
        return Decimal(0)
    notional = quantity * price * Decimal(str(instrument.multiplier))
    return notional * rate


def estimate_requirement(
    account,
    instrument: Instrument,
    quantity: Decimal,
    price: Decimal,
    reduce_only: bool,
) -> Decimal:
    """单笔资金需求估算：开仓 = 初始保证金 + 手续费；平仓 = 手续费。"""
    fee = estimate_fee(instrument, quantity, price)
    if reduce_only:
        return fee
    return estimate_margin(account, instrument, quantity, price) + fee


def evaluate_intent(
    *,
    instrument: Instrument,
    account,
    currency: Currency,
    ledger: FundsLedger,
    budget: DailySendBudget,
    limits: RiskLimits,
    side: OrderSide,
    quantity: Decimal,
    price: Decimal,
    reduce_only: bool,
    position: Decimal,
    working: Decimal,
) -> RiskDecision:
    """按 D06 → D07 → D08 → D09 顺序检查一条提交意图。"""
    checks: list[dict] = []

    reason = check_order_quantity(quantity, limits.max_order_quantity)
    checks.append({"check": "D06_order_quantity", "passed": reason is None, "reason": reason})
    if reason is not None:
        return RiskDecision(False, reason, {"checks": checks})

    if reduce_only:
        closeable = max(position, Decimal(0)) if side == OrderSide.SELL else max(-position, Decimal(0))
        if quantity > closeable:
            reason = f"平仓数量 {quantity} 超过可平持仓 {closeable}（D07）"
            checks.append({"check": "D07_position_limit", "passed": False, "reason": reason})
            return RiskDecision(False, reason, {"checks": checks})
    else:
        reason = check_position_limit(position, working, side, quantity, limits.max_position_quantity)
        checks.append({"check": "D07_position_limit", "passed": reason is None, "reason": reason})
        if reason is not None:
            return RiskDecision(False, reason, {"checks": checks})

    requirement = estimate_requirement(account, instrument, quantity, price, reduce_only)
    available = ledger.available()
    funds_ok = requirement <= available
    reason = None
    if not funds_ok:
        reason = (
            f"本户可用资金 {available} 不足以覆盖本笔需求 {requirement}"
            f"（保证金+手续费估算，D08）"
        )
    checks.append(
        {
            "check": "D08_funds",
            "passed": funds_ok,
            "reason": reason,
            "requirement": str(requirement),
            "available": str(available),
        },
    )
    if not funds_ok:
        return RiskDecision(False, reason, {"checks": checks})

    budget_ok, reason = budget.check(reduce_only)
    checks.append({"check": "D09_daily_sends", "passed": budget_ok, "reason": reason})
    if not budget_ok:
        return RiskDecision(False, reason, {"checks": checks})

    return RiskDecision(
        True,
        "",
        {
            "checks": checks,
            "requirement": str(requirement),
            "available": str(available),
            "currency": currency.code,
        },
    )