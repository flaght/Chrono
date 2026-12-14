"""四角色选择规则：对照 D13 文档的商品／股指例子与边界。"""

from __future__ import annotations

import unittest

from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import FuturesContract

from futures_term.roles import calculate_roles


def contract(instrument_id, expiration_ns, activation_ns=0, underlying="RB"):
    """构造真实 NT ``FuturesContract``；只关心到期、上市时刻与品种。"""
    return FuturesContract.from_dict(
        {
            "id": instrument_id,
            "raw_symbol": instrument_id.split(".")[0],
            "asset_class": "COMMODITY",
            "currency": "CNY",
            "price_precision": 0,
            "price_increment": "1",
            "multiplier": "10",
            "lot_size": "1",
            "underlying": underlying,
            "activation_ns": activation_ns,
            "expiration_ns": expiration_ns,
            "ts_event": 0,
            "ts_init": 0,
            "margin_init": "0.1",
            "margin_maint": "0.1",
            "maker_fee": "0",
            "taker_fee": "0",
            "exchange": "SHFE",
        },
    )


def day(previous_close_ns=100, effective_ns=1):
    return {
        "trade_date": "2026-12-07",
        "previous_trade_date": "2026-12-04",
        "previous_close_ns": previous_close_ns,
        "effective_ns": effective_ns,
    }


def reference(rows, source_trade_date="2026-12-04", available_ns=0):
    return {
        "source_trade_date": source_trade_date,
        "available_ns": available_ns,
        "rows": rows,
    }


def row(instrument_id, volume=100, open_interest=100):
    return {
        "instrument_id": instrument_id,
        "volume": volume,
        "open_interest": open_interest,
    }


class RoleCalculationTests(unittest.TestCase):
    def test_commodity_open_interest_example(self):
        contracts = [
            contract("RB2701.SHFE", 300),
            contract("RB2705.SHFE", 400),
            contract("RB2710.SHFE", 500),
        ]
        roles = calculate_roles(
            contracts,
            day(),
            reference(
                [
                    row("RB2701.SHFE", 50000, 120000),
                    row("RB2705.SHFE", 40000, 200000),
                    row("RB2710.SHFE", 100000, 60000),
                ],
            ),
            200,
            "open_interest",
        )
        self.assertEqual(roles["recent"].value, "RB2701.SHFE")
        self.assertEqual(roles["main"].value, "RB2705.SHFE")
        self.assertEqual(roles["second"].value, "RB2710.SHFE")
        self.assertEqual(roles["far"].value, "RB2710.SHFE")

    def test_commodity_volume_example(self):
        contracts = [
            contract("RB2701.SHFE", 300),
            contract("RB2705.SHFE", 400),
            contract("RB2710.SHFE", 500),
        ]
        roles = calculate_roles(
            contracts,
            day(),
            reference(
                [
                    row("RB2701.SHFE", 50000, 120000),
                    row("RB2705.SHFE", 40000, 200000),
                    row("RB2710.SHFE", 100000, 60000),
                ],
            ),
            200,
            "volume",
        )
        self.assertEqual(roles["main"].value, "RB2710.SHFE")
        self.assertIsNone(roles["second"])

    def test_main_does_not_roll_back(self):
        contracts = [
            contract("RB2701.SHFE", 300),
            contract("RB2705.SHFE", 400),
            contract("RB2710.SHFE", 500),
        ]
        roles = calculate_roles(
            contracts,
            day(),
            reference(
                [
                    row("RB2701.SHFE", 50000, 300000),
                    row("RB2705.SHFE", 40000, 200000),
                    row("RB2710.SHFE", 100000, 60000),
                ],
            ),
            200,
            "open_interest",
            last_main_id=InstrumentId.from_str("RB2705.SHFE"),
            last_main_expiration_ns=400,
        )
        self.assertEqual(roles["main"].value, "RB2705.SHFE")
        self.assertEqual(roles["second"].value, "RB2710.SHFE")

    def test_main_advances_only_to_later_contract(self):
        contracts = [
            contract("RB2701.SHFE", 300),
            contract("RB2705.SHFE", 400),
            contract("RB2710.SHFE", 500),
        ]
        roles = calculate_roles(
            contracts,
            day(),
            reference(
                [
                    row("RB2701.SHFE", 50000, 10000),
                    row("RB2705.SHFE", 40000, 200000),
                    row("RB2710.SHFE", 100000, 300000),
                ],
            ),
            200,
            "open_interest",
            last_main_id=InstrumentId.from_str("RB2705.SHFE"),
            last_main_expiration_ns=400,
        )
        self.assertEqual(roles["main"].value, "RB2710.SHFE")
        self.assertIsNone(roles["second"])

    def test_second_is_selected_after_main_not_overall_second(self):
        contracts = [
            contract("A.SHFE", 300),
            contract("B.SHFE", 400),
            contract("C.SHFE", 500),
            contract("D.SHFE", 600),
        ]
        roles = calculate_roles(
            contracts,
            day(),
            reference(
                [
                    row("A.SHFE", 150, 150),
                    row("B.SHFE", 100, 200),
                    row("C.SHFE", 100, 60),
                    row("D.SHFE", 100, 70),
                ],
            ),
            200,
            "open_interest",
        )
        self.assertEqual(roles["main"].value, "B.SHFE")
        self.assertEqual(roles["second"].value, "D.SHFE")

    def test_new_listing_after_previous_close_is_excluded_from_activity(self):
        contracts = [
            contract("A.SHFE", 300),
            contract("B.SHFE", 400),
            contract("D.SHFE", 600, activation_ns=150),
        ]
        roles = calculate_roles(
            contracts,
            day(previous_close_ns=100),
            reference([row("A.SHFE", open_interest=100), row("B.SHFE", open_interest=200)]),
            300,
            "open_interest",
        )
        self.assertEqual(roles["main"].value, "B.SHFE")
        self.assertEqual(roles["far"].value, "D.SHFE")

    def test_contract_not_yet_active_is_not_listed(self):
        contracts = [
            contract("A.SHFE", 300),
            contract("B.SHFE", 400),
            contract("D.SHFE", 600, activation_ns=350),
        ]
        roles = calculate_roles(
            contracts,
            day(previous_close_ns=100),
            reference([row("A.SHFE"), row("B.SHFE")]),
            300,
            "open_interest",
        )
        self.assertEqual(roles["far"].value, "B.SHFE")

    def test_expired_main_keeps_anchor_and_moves_forward(self):
        contracts = [
            contract("B.SHFE", 400),
            contract("C.SHFE", 500),
            contract("D.SHFE", 600),
        ]
        roles = calculate_roles(
            contracts,
            day(),
            reference(
                [
                    row("C.SHFE", open_interest=20),
                    row("D.SHFE", open_interest=30),
                ],
            ),
            450,
            "open_interest",
            last_main_id=InstrumentId.from_str("B.SHFE"),
            last_main_expiration_ns=400,
        )
        self.assertEqual(roles["recent"].value, "C.SHFE")
        self.assertEqual(roles["main"].value, "D.SHFE")
        self.assertIsNone(roles["second"])
        self.assertEqual(roles["far"].value, "D.SHFE")

    def test_empty_listing_returns_empty_roles(self):
        contracts = [contract("A.SHFE", 100)]
        roles = calculate_roles(
            contracts,
            day(),
            reference([]),
            200,
            "open_interest",
        )
        self.assertEqual(
            roles,
            {"recent": None, "main": None, "second": None, "far": None},
        )

    def test_missing_previous_day_coverage_raises(self):
        with self.assertRaisesRegex(ValueError, "覆盖不完整"):
            calculate_roles(
                [contract("A.SHFE", 300), contract("B.SHFE", 400)],
                day(),
                reference([row("A.SHFE")]),
                200,
                "open_interest",
            )

    def test_reference_must_be_previous_trade_date(self):
        with self.assertRaisesRegex(ValueError, "不是上一交易日"):
            calculate_roles(
                [contract("A.SHFE", 300)],
                day(),
                reference([row("A.SHFE")], source_trade_date="2026-12-03"),
                200,
                "open_interest",
            )

    def test_reference_must_be_available(self):
        with self.assertRaisesRegex(ValueError, "尚未可用"):
            calculate_roles(
                [contract("A.SHFE", 300)],
                day(),
                reference([row("A.SHFE")], available_ns=201),
                200,
                "open_interest",
            )

    def test_duplicate_rows_raise(self):
        with self.assertRaisesRegex(ValueError, "重复"):
            calculate_roles(
                [contract("A.SHFE", 300)],
                day(),
                reference([row("A.SHFE"), row("A.SHFE")]),
                200,
                "open_interest",
            )

    def test_negative_value_raises(self):
        with self.assertRaisesRegex(ValueError, "不能为负数"):
            calculate_roles(
                [contract("A.SHFE", 300)],
                day(),
                reference([row("A.SHFE", open_interest=-1)]),
                200,
                "open_interest",
            )

    def test_anchor_requires_expiration(self):
        with self.assertRaisesRegex(ValueError, "缺少有效到期时间"):
            calculate_roles(
                [contract("A.SHFE", 300)],
                day(),
                reference([row("A.SHFE")]),
                200,
                "open_interest",
                last_main_id=InstrumentId.from_str("A.SHFE"),
                last_main_expiration_ns=0,
            )

    def test_anchor_expiration_conflict_raises(self):
        with self.assertRaisesRegex(ValueError, "到期信息冲突"):
            calculate_roles(
                [contract("A.SHFE", 300)],
                day(),
                reference([row("A.SHFE")]),
                200,
                "open_interest",
                last_main_id=InstrumentId.from_str("A.SHFE"),
                last_main_expiration_ns=999,
            )

    def test_active_anchor_missing_raises(self):
        with self.assertRaisesRegex(ValueError, "历史主力资料缺失"):
            calculate_roles(
                [contract("A.SHFE", 300)],
                day(),
                reference([row("A.SHFE")]),
                200,
                "open_interest",
                last_main_id=InstrumentId.from_str("X.SHFE"),
                last_main_expiration_ns=999,
            )

    def test_non_positive_values_are_not_candidates(self):
        contracts = [contract("A.SHFE", 300), contract("B.SHFE", 400)]
        roles = calculate_roles(
            contracts,
            day(),
            reference(
                [
                    row("A.SHFE", open_interest=0),
                    row("B.SHFE", open_interest=0),
                ],
            ),
            200,
            "open_interest",
        )
        self.assertIsNone(roles["main"])
        self.assertIsNone(roles["second"])
        self.assertEqual(roles["recent"].value, "A.SHFE")
        self.assertEqual(roles["far"].value, "B.SHFE")

    def test_tie_prefers_earlier_expiration(self):
        contracts = [contract("A.SHFE", 300), contract("B.SHFE", 400)]
        roles = calculate_roles(
            contracts,
            day(),
            reference(
                [
                    row("A.SHFE", open_interest=100),
                    row("B.SHFE", open_interest=100),
                ],
            ),
            200,
            "open_interest",
        )
        self.assertEqual(roles["main"].value, "A.SHFE")
        self.assertEqual(roles["second"].value, "B.SHFE")

    def test_main_can_equal_far_with_empty_second(self):
        contracts = [contract("A.SHFE", 300)]
        roles = calculate_roles(
            contracts,
            day(),
            reference([row("A.SHFE", open_interest=100)]),
            200,
            "open_interest",
        )
        self.assertEqual(roles["recent"].value, "A.SHFE")
        self.assertEqual(roles["main"].value, "A.SHFE")
        self.assertIsNone(roles["second"])
        self.assertEqual(roles["far"].value, "A.SHFE")


if __name__ == "__main__":
    unittest.main()