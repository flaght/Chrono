"""example_data 与文档角色链路的一致性。

同一个 Actor 实例连续经过 2026-12-07／12-08／12-09 三个交易日：
首日按昨日持仓量选出主力，次日不回退，第三日前移；换月记录取切换时点
已可用的参考价，字段与 NT 连续期货要求一致。
"""

from __future__ import annotations

import unittest
from pathlib import Path

from futures_term import (
    FuturesTermActor,
    build_role_transitions,
    load_contracts,
    load_reference_prices,
)

from ._harness import ComponentHarness

DATA_DIR = Path(__file__).resolve().parent.parent / "example_data"

DAY_2026_12_07 = 1796604900000000000
DAY_2026_12_08 = 1796691300000000000
DAY_2026_12_09 = 1796777700000000000


class ExampleRoleChainTests(unittest.TestCase):
    def setUp(self):
        self.components = ComponentHarness()
        for contract in load_contracts(DATA_DIR / "contracts.json"):
            self.components.cache.add_instrument(contract)
        self.actor = self.components.register(
            FuturesTermActor(
                venue="SHFE",
                product="RB",
                kind="commodity",
                schedule_file=DATA_DIR / "commodity_sessions.json",
                reference_dir=DATA_DIR / "daily_stats",
            ),
        )

    def _advance(self, boundary_ns):
        self.components.advance(boundary_ns)
        self.assertTrue(self.actor.current["ready"])
        return dict(self.actor.current)

    def _snapshots(self):
        self.components.set_time(1796500000000000000)  # 2026-12-05，首个交易日生效前
        self.actor.on_start()
        self.assertFalse(self.actor.current["ready"])
        return [
            self._advance(DAY_2026_12_07),
            self._advance(DAY_2026_12_08),
            self._advance(DAY_2026_12_09),
        ]

    def test_three_day_role_progression(self):
        first, second, third = self._snapshots()

        self.assertEqual(first["trade_date"], "2026-12-07")
        self.assertEqual(first["main"].value, "RB2705.SHFE")
        self.assertEqual(first["recent"].value, "RB2701.SHFE")
        self.assertEqual(first["second"].value, "RB2710.SHFE")
        self.assertEqual(first["far"].value, "RB2710.SHFE")

        self.assertEqual(second["trade_date"], "2026-12-08")
        self.assertEqual(second["main"].value, "RB2705.SHFE")  # RB2701 持仓量更大但不回退
        self.assertEqual(second["second"].value, "RB2710.SHFE")

        self.assertEqual(third["trade_date"], "2026-12-09")
        self.assertEqual(third["main"].value, "RB2710.SHFE")  # RB2710 持仓量最大，允许前移
        self.assertIsNone(third["second"])
        self.assertEqual(third["far"].value, "RB2710.SHFE")

    def test_anchor_follows_new_main(self):
        self._snapshots()
        self.assertEqual(self.actor.last_main_id.value, "RB2710.SHFE")
        self.assertEqual(self.actor.last_main_expiration_ns, 1823583600000000000)

    def test_main_rollover_becomes_native_transition(self):
        snapshots = self._snapshots()
        transitions = build_role_transitions(
            snapshots,
            "main",
            load_reference_prices(DATA_DIR / "reference_prices.json"),
        )
        self.assertEqual(
            transitions,
            [
                {
                    "transition_time_ns": DAY_2026_12_09,
                    "pre_instrument_id": "RB2705.SHFE",
                    "post_instrument_id": "RB2710.SHFE",
                    "pre_price": "3500",
                    "post_price": "3550",
                },
            ],
        )

    def test_transitions_are_time_bounded(self):
        snapshots = self._snapshots()
        prices = load_reference_prices(DATA_DIR / "reference_prices.json")
        self.assertEqual(
            build_role_transitions(snapshots, "main", prices, now_ns=DAY_2026_12_08),
            [],
        )


if __name__ == "__main__":
    unittest.main()