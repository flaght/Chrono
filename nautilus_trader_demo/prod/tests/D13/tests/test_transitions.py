"""角色变化转 NT 原生换月记录，以及按角色维护换月链。"""

from __future__ import annotations

import unittest
from decimal import Decimal

from nautilus_trader.model.identifiers import InstrumentId

from futures_term.transitions import build_role_transitions, make_transition


def instrument_id(value):
    return InstrumentId.from_str(value)


def snapshot(effective_ns, main, ready=True):
    return {"ready": ready, "effective_ns": effective_ns, "main": main}


def price_row(value, price, available_ns):
    return {
        "instrument_id": instrument_id(value),
        "price": Decimal(str(price)),
        "available_ns": available_ns,
    }


class MakeTransitionTests(unittest.TestCase):
    def test_returns_none_without_real_change(self):
        prices = {instrument_id("A.SHFE"): Decimal("3500")}
        self.assertIsNone(make_transition(None, instrument_id("A.SHFE"), 100, prices))
        self.assertIsNone(make_transition(instrument_id("A.SHFE"), None, 100, prices))
        self.assertIsNone(
            make_transition(
                instrument_id("A.SHFE"),
                instrument_id("A.SHFE"),
                100,
                prices,
            ),
        )

    def test_builds_native_transition_record(self):
        transition = make_transition(
            instrument_id("RB2705.SHFE"),
            instrument_id("RB2710.SHFE"),
            1796777700000000000,
            {
                instrument_id("RB2705.SHFE"): Decimal("3500"),
                instrument_id("RB2710.SHFE"): Decimal("3550"),
            },
        )
        self.assertEqual(
            transition,
            {
                "transition_time_ns": 1796777700000000000,
                "pre_instrument_id": "RB2705.SHFE",
                "post_instrument_id": "RB2710.SHFE",
                "pre_price": "3500",
                "post_price": "3550",
            },
        )

    def test_missing_price_raises(self):
        with self.assertRaisesRegex(ValueError, "缺少切换时点已可用的参考价"):
            make_transition(
                instrument_id("A.SHFE"),
                instrument_id("B.SHFE"),
                100,
                {instrument_id("A.SHFE"): Decimal("3500")},
            )

    def test_non_positive_price_raises(self):
        with self.assertRaisesRegex(ValueError, "必须为正数"):
            make_transition(
                instrument_id("A.SHFE"),
                instrument_id("B.SHFE"),
                100,
                {
                    instrument_id("A.SHFE"): Decimal("3500"),
                    instrument_id("B.SHFE"): Decimal("0"),
                },
            )


class RoleChainTests(unittest.TestCase):
    def test_first_segment_emits_no_transition(self):
        transitions = build_role_transitions(
            [snapshot(100, instrument_id("A.SHFE"))],
            "main",
            [],
        )
        self.assertEqual(transitions, [])

    def test_role_change_emits_transition_with_visible_prices(self):
        rows = [
            price_row("A.SHFE", 3500, 50),
            price_row("B.SHFE", 3550, 50),
        ]
        transitions = build_role_transitions(
            [
                snapshot(100, instrument_id("A.SHFE")),
                snapshot(200, instrument_id("A.SHFE")),
                snapshot(300, instrument_id("B.SHFE")),
            ],
            "main",
            rows,
        )
        self.assertEqual(len(transitions), 1)
        self.assertEqual(transitions[0]["pre_instrument_id"], "A.SHFE")
        self.assertEqual(transitions[0]["post_instrument_id"], "B.SHFE")
        self.assertEqual(transitions[0]["transition_time_ns"], 300)
        self.assertEqual(transitions[0]["pre_price"], "3500")
        self.assertEqual(transitions[0]["post_price"], "3550")

    def test_role_gap_breaks_chain_without_fake_transition(self):
        rows = [
            price_row("A.SHFE", 3500, 50),
            price_row("B.SHFE", 3550, 50),
        ]
        transitions = build_role_transitions(
            [
                snapshot(100, instrument_id("A.SHFE")),
                snapshot(200, None, ready=False),
                snapshot(300, instrument_id("A.SHFE")),
                snapshot(400, instrument_id("B.SHFE")),
            ],
            "main",
            rows,
        )
        self.assertEqual(len(transitions), 1)
        self.assertEqual(transitions[0]["transition_time_ns"], 400)

    def test_missing_role_value_breaks_chain(self):
        rows = [
            price_row("A.SHFE", 3500, 50),
            price_row("B.SHFE", 3550, 50),
        ]
        transitions = build_role_transitions(
            [
                snapshot(100, instrument_id("A.SHFE")),
                snapshot(200, None),
                snapshot(300, instrument_id("B.SHFE")),
            ],
            "main",
            rows,
        )
        self.assertEqual(transitions, [])

    def test_future_snapshot_is_ignored(self):
        rows = [
            price_row("A.SHFE", 3500, 50),
            price_row("B.SHFE", 3550, 50),
        ]
        transitions = build_role_transitions(
            [
                snapshot(100, instrument_id("A.SHFE")),
                snapshot(300, instrument_id("B.SHFE")),
            ],
            "main",
            rows,
            now_ns=250,
        )
        self.assertEqual(transitions, [])

    def test_invisible_price_at_transition_time_raises(self):
        rows = [
            price_row("A.SHFE", 3500, 50),
            price_row("B.SHFE", 3550, 350),
        ]
        with self.assertRaisesRegex(ValueError, "缺少切换时点已可用的参考价"):
            build_role_transitions(
                [
                    snapshot(100, instrument_id("A.SHFE")),
                    snapshot(300, instrument_id("B.SHFE")),
                ],
                "main",
                rows,
            )

    def test_duplicate_snapshot_time_raises(self):
        with self.assertRaisesRegex(ValueError, "严格递增"):
            build_role_transitions(
                [
                    snapshot(100, instrument_id("A.SHFE")),
                    snapshot(100, instrument_id("B.SHFE")),
                ],
                "main",
                [],
            )

    def test_role_value_may_be_text(self):
        rows = [
            price_row("A.SHFE", 3500, 50),
            price_row("B.SHFE", 3550, 50),
        ]
        transitions = build_role_transitions(
            [
                snapshot(100, "A.SHFE"),
                snapshot(200, "B.SHFE"),
            ],
            "main",
            rows,
        )
        self.assertEqual(transitions[0]["post_instrument_id"], "B.SHFE")


if __name__ == "__main__":
    unittest.main()