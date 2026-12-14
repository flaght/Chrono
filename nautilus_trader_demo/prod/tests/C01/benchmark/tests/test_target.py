"""D01 目标差额与先平后开拆分。"""

from __future__ import annotations

import unittest
from decimal import Decimal

from nautilus_trader.model.enums import OrderSide

from c01.target import TargetBasis, OrderLeg, plan_leg, split_adjustment


class TargetTests(unittest.TestCase):
    def test_目标与净额一致时不下单(self):
        basis = TargetBasis(position=Decimal(2), working=Decimal(0))
        self.assertIsNone(plan_leg(basis, Decimal(2), Decimal(5)))
        self.assertEqual(split_adjustment(basis, Decimal(2), Decimal(5)), ())

    def test_空仓开多用普通买单(self):
        leg = plan_leg(TargetBasis(), Decimal(2), Decimal(5))
        self.assertEqual(leg, OrderLeg(OrderSide.BUY, Decimal(2), reduce_only=False))

    def test_持多目标为零时用只平卖单(self):
        leg = plan_leg(TargetBasis(position=Decimal(2)), Decimal(0), Decimal(5))
        self.assertEqual(leg, OrderLeg(OrderSide.SELL, Decimal(2), reduce_only=True))

    def test_反手先平后开(self):
        legs = split_adjustment(TargetBasis(position=Decimal(2)), Decimal(-2), Decimal(5))
        self.assertEqual(len(legs), 2)
        self.assertEqual(legs[0], OrderLeg(OrderSide.SELL, Decimal(2), reduce_only=True))
        self.assertEqual(legs[1], OrderLeg(OrderSide.SELL, Decimal(2), reduce_only=False))
        self.assertEqual(plan_leg(TargetBasis(position=Decimal(2)), Decimal(-2), Decimal(5)), legs[0])

    def test_有在途时不再追加(self):
        basis = TargetBasis(position=Decimal(0), working=Decimal(2))
        self.assertIsNone(plan_leg(basis, Decimal(2), Decimal(5)))

    def test_单笔上限切分(self):
        legs = split_adjustment(TargetBasis(), Decimal(5), Decimal(2))
        self.assertEqual([leg.quantity for leg in legs], [Decimal(2), Decimal(2), Decimal(1)])
        self.assertTrue(all(not leg.reduce_only for leg in legs))

    def test_净额包含在途(self):
        self.assertEqual(TargetBasis(position=Decimal(2), working=Decimal(-2)).net, Decimal(0))


if __name__ == "__main__":
    unittest.main()