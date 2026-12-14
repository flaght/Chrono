"""D06—D09 本地风控与预留/次数账本。"""

from __future__ import annotations

import unittest
from decimal import Decimal

from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.objects import Money

from c01.config import RiskLimits
from c01.ledger import DailySendBudget, FundsLedger
from c01.risk import check_order_quantity, check_position_limit, evaluate_intent
from tests.fixtures import instrument


class FakeAccount:
    """只实现 FundsLedger／risk 用到的两个原生账户接口。"""

    def __init__(self, free: str = "100000"):
        self._free = Decimal(free)

    def balance_free(self, currency):
        return Money(self._free, currency)

    def calculate_margin_init(self, instrument, quantity, price):
        notional = quantity.as_decimal() * price.as_decimal() * Decimal(str(instrument.multiplier))
        return Money(notional * Decimal("0.1"), CNY)


class FakeCache:
    def __init__(self, account):
        self._account = account

    def account(self, account_id):
        return self._account


class RiskTests(unittest.TestCase):
    def setUp(self):
        self.instrument = instrument()
        self.account = FakeAccount()
        self.cache = FakeCache(self.account)
        self.ledger = FundsLedger(self.cache, AccountId("SHFE-001"), CNY)
        self.budget = DailySendBudget(max_sends=3, close_reserve=1, trade_date="2026-01-05")
        self.limits = RiskLimits(
            max_order_quantity=Decimal(5),
            max_position_quantity=Decimal(2),
            max_daily_sends=3,
            daily_close_reserve=1,
        )

    def test_D06_单笔超限拒绝且不缩减(self):
        self.assertIsNone(check_order_quantity(Decimal(5), Decimal(5)))
        self.assertIn("D06", check_order_quantity(Decimal(6), Decimal(5)))

        decision = evaluate_intent(
            instrument=self.instrument,
            account=self.account,
            currency=CNY,
            ledger=self.ledger,
            budget=self.budget,
            limits=self.limits,
            side=OrderSide.BUY,
            quantity=Decimal(6),
            price=Decimal(3000),
            reduce_only=False,
            position=Decimal(0),
            working=Decimal(0),
        )
        self.assertFalse(decision.approved)
        self.assertIn("D06", decision.reason)

    def test_D07_持仓占用含开仓在途(self):
        self.assertIsNone(check_position_limit(Decimal(1), Decimal(1), OrderSide.BUY, Decimal(0), Decimal(2)))
        self.assertIn("D07", check_position_limit(Decimal(1), Decimal(1), OrderSide.BUY, Decimal(1), Decimal(2)))

        decision = evaluate_intent(
            instrument=self.instrument,
            account=self.account,
            currency=CNY,
            ledger=self.ledger,
            budget=self.budget,
            limits=self.limits,
            side=OrderSide.BUY,
            quantity=Decimal(2),
            price=Decimal(3000),
            reduce_only=False,
            position=Decimal(0),
            working=Decimal(1),
        )
        self.assertFalse(decision.approved)
        self.assertIn("D07", decision.reason)

    def test_D07_平仓腿不占用开仓额度(self):
        decision = evaluate_intent(
            instrument=self.instrument,
            account=self.account,
            currency=CNY,
            ledger=self.ledger,
            budget=self.budget,
            limits=self.limits,
            side=OrderSide.SELL,
            quantity=Decimal(2),
            price=Decimal(3000),
            reduce_only=True,
            position=Decimal(2),
            working=Decimal(0),
        )
        self.assertTrue(decision.approved, decision.reason)

    def test_D07_平仓不能超过可平持仓(self):
        decision = evaluate_intent(
            instrument=self.instrument,
            account=self.account,
            currency=CNY,
            ledger=self.ledger,
            budget=self.budget,
            limits=self.limits,
            side=OrderSide.SELL,
            quantity=Decimal(5),
            price=Decimal(3000),
            reduce_only=True,
            position=Decimal(2),
            working=Decimal(0),
        )
        self.assertFalse(decision.approved)
        self.assertIn("D07", decision.reason)

    def test_D08_余额不足拒绝(self):
        self.account._free = Decimal("100")
        decision = evaluate_intent(
            instrument=self.instrument,
            account=self.account,
            currency=CNY,
            ledger=self.ledger,
            budget=self.budget,
            limits=self.limits,
            side=OrderSide.BUY,
            quantity=Decimal(2),
            price=Decimal(3000),
            reduce_only=False,
            position=Decimal(0),
            working=Decimal(0),
        )
        self.assertFalse(decision.approved)
        self.assertIn("D08", decision.reason)

    def test_D08_预留占用后可用减少(self):
        self.assertTrue(self.ledger.reserve("o1", Decimal("6000")))
        self.assertEqual(self.ledger.available(), Decimal("94000"))
        self.assertEqual(self.ledger.release("o1"), Decimal("6000"))
        self.assertEqual(self.ledger.available(), Decimal("100000"))

    def test_D08_按累计成交比例释放预留(self):
        self.ledger.reserve("o1", Decimal("1000"))
        released = self.ledger.release_filled_fraction("o1", Decimal(1), Decimal(4))
        self.assertEqual(released, Decimal("250"))
        released = self.ledger.release_filled_fraction("o1", Decimal(4), Decimal(4))
        self.assertEqual(released, Decimal("750"))
        self.assertEqual(self.ledger.reserved_total(), Decimal(0))

    def test_D09_开仓不能占用平仓预留(self):
        self.budget.record(reduce_only=False)
        self.budget.record(reduce_only=False)
        ok, reason = self.budget.check(reduce_only=False)
        self.assertFalse(ok)
        self.assertIn("D09", reason)
        self.assertTrue(self.budget.check(reduce_only=True)[0])

    def test_D09_总次数上限与换日清零(self):
        self.budget.record(reduce_only=True)
        self.budget.record(reduce_only=True)
        self.budget.record(reduce_only=True)
        self.assertFalse(self.budget.check(reduce_only=True)[0])
        self.assertTrue(self.budget.roll("2026-01-06"))
        self.assertEqual(self.budget.total_sends, 0)


if __name__ == "__main__":
    unittest.main()