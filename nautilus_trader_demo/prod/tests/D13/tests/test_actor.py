"""FuturesTermActor：边界刷新、快照发布与锚点保存／恢复。

使用 NT 原生 ``TestClock``／``MessageBus``／``Cache``／``Portfolio`` 注册
Actor；边界由 ``TestClock.advance_time`` 推进并执行到期的定时回调。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from futures_term.actor import FuturesTermActor

from ._harness import ComponentHarness
from .test_roles import contract


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def day_record(trade_date, previous_trade_date, effective_ns, previous_close_ns):
    return {
        "trade_date": trade_date,
        "previous_trade_date": previous_trade_date,
        "previous_close_ns": previous_close_ns,
        "effective_ns": effective_ns,
    }


def reference(source_trade_date, available_ns, rows):
    return {
        "source_trade_date": source_trade_date,
        "available_ns": available_ns,
        "rows": rows,
    }


def row(instrument_id, open_interest, volume=100):
    return {
        "instrument_id": instrument_id,
        "volume": volume,
        "open_interest": open_interest,
    }


class ActorHarness:
    def __init__(self, kind="commodity", commodity_metric="open_interest", with_day2=True):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.schedule_file = write_json(
            root / "sessions.json",
            [
                day_record("2026-12-07", "2026-12-04", 1000, 900),
                day_record("2026-12-08", "2026-12-07", 2000, 1900),
            ],
        )
        self.reference_dir = root / "daily_stats"
        write_json(
            self.reference_dir / "2026-12-04.json",
            reference(
                "2026-12-04",
                0,
                [
                    row("A.SHFE", 120000),
                    row("B.SHFE", 200000),
                    row("C.SHFE", 60000),
                ],
            ),
        )
        if with_day2:
            write_json(
                self.reference_dir / "2026-12-07.json",
                reference(
                    "2026-12-07",
                    1500,
                    [
                        row("A.SHFE", 300000),
                        row("B.SHFE", 220000),
                        row("C.SHFE", 80000),
                    ],
                ),
            )
        self.components = ComponentHarness()
        for c in (
            contract("A.SHFE", 5000),
            contract("B.SHFE", 6000),
            contract("C.SHFE", 7000),
        ):
            self.components.cache.add_instrument(c)

        self.actor = self.components.register(
            FuturesTermActor(
                venue="SHFE",
                product="RB",
                kind=kind,
                schedule_file=self.schedule_file,
                reference_dir=self.reference_dir,
                commodity_metric=commodity_metric,
            ),
        )
        self.published = []
        self.components.subscribe(self.actor.topic, self.published.append)

    @property
    def clock(self):
        return self.components.clock

    def start(self):
        self.components.set_time(1000)
        self.actor.on_start()
        return self.actor

    def advance(self, to_time_ns):
        return self.components.advance(to_time_ns)

    def cleanup(self):
        self.tmp.cleanup()


class ActorLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.harness = ActorHarness()

    def tearDown(self):
        self.harness.cleanup()

    def test_on_start_publishes_ready_snapshot(self):
        actor = self.harness.start()
        self.assertTrue(actor.current["ready"])
        self.assertEqual(actor.current["trade_date"], "2026-12-07")
        self.assertEqual(actor.current["recent"].value, "A.SHFE")
        self.assertEqual(actor.current["main"].value, "B.SHFE")
        self.assertEqual(actor.current["second"].value, "C.SHFE")
        self.assertEqual(actor.current["far"].value, "C.SHFE")
        self.assertEqual(actor.topic, "futures.term.SHFE.RB")
        self.assertTrue(self.harness.published)
        self.assertTrue(self.harness.published[-1]["ready"])

    def test_on_start_schedules_future_boundaries(self):
        self.harness.start()
        alert_times = {
            self.harness.clock.next_time_ns(name)
            for name in self.harness.clock.timer_names
        }
        self.assertIn(2000, alert_times)
        self.assertIn(5000, alert_times)
        self.assertIn(6000, alert_times)
        self.assertIn(7000, alert_times)
        self.assertNotIn(1000, alert_times)

    def test_next_day_keeps_anchor_and_does_not_roll_back(self):
        actor = self.harness.start()
        fired = self.harness.advance(2000)
        self.assertTrue(fired)
        self.assertTrue(actor.current["ready"])
        self.assertEqual(actor.current["trade_date"], "2026-12-08")
        self.assertEqual(actor.current["main"].value, "B.SHFE")
        self.assertEqual(actor.last_main_id.value, "B.SHFE")
        self.assertEqual(actor.last_main_expiration_ns, 6000)

    def test_missing_reference_publishes_not_ready_and_keeps_anchor(self):
        actor = self.harness.start()
        (self.harness.reference_dir / "2026-12-07.json").unlink()
        self.harness.advance(2000)
        self.assertFalse(actor.current["ready"])
        self.assertFalse(self.harness.published[-1]["ready"])
        self.assertEqual(actor.last_main_id.value, "B.SHFE")
        self.assertEqual(actor.last_main_expiration_ns, 6000)

    def test_no_effective_day_publishes_not_ready(self):
        actor = self.harness.actor
        self.harness.components.set_time(500)
        actor.on_start()
        self.assertFalse(actor.current["ready"])

    def test_on_stop_cancels_timers(self):
        actor = self.harness.start()
        self.assertTrue(self.harness.clock.timer_names)
        actor.on_stop()
        self.assertEqual(self.harness.clock.timer_names, [])

    def test_stock_index_forces_volume_metric(self):
        actor = FuturesTermActor(
            venue="SHFE",
            product="RB",
            kind="stock_index",
            schedule_file=self.harness.schedule_file,
            reference_dir=self.harness.reference_dir,
            commodity_metric="open_interest",
        )
        self.assertEqual(actor.metric, "volume")

    def test_invalid_kind_raises(self):
        with self.assertRaisesRegex(ValueError, "品种类型"):
            FuturesTermActor(
                venue="SHFE",
                product="RB",
                kind="option",
                schedule_file=self.harness.schedule_file,
                reference_dir=self.harness.reference_dir,
            )

    def test_invalid_commodity_metric_raises(self):
        with self.assertRaisesRegex(ValueError, "排名依据"):
            FuturesTermActor(
                venue="SHFE",
                product="RB",
                kind="commodity",
                schedule_file=self.harness.schedule_file,
                reference_dir=self.harness.reference_dir,
                commodity_metric="close",
            )


class ActorStateTests(unittest.TestCase):
    def setUp(self):
        self.harness = ActorHarness()
        self.actor = self.harness.start()
        self.harness.advance(2000)

    def tearDown(self):
        self.harness.cleanup()

    def test_save_load_roundtrip(self):
        state = self.actor.on_save()
        self.assertIn("term_anchor", state)

        restored = FuturesTermActor(
            venue="SHFE",
            product="RB",
            kind="commodity",
            schedule_file=self.harness.schedule_file,
            reference_dir=self.harness.reference_dir,
        )
        restored.on_load(state)
        self.assertEqual(restored.last_main_id.value, "B.SHFE")
        self.assertEqual(restored.last_main_expiration_ns, 6000)

    def test_load_rejects_config_mismatch(self):
        state = self.actor.on_save()
        other = FuturesTermActor(
            venue="SHFE",
            product="RB",
            kind="commodity",
            schedule_file=self.harness.schedule_file,
            reference_dir=self.harness.reference_dir,
            commodity_metric="volume",
        )
        with self.assertRaisesRegex(ValueError, "不匹配"):
            other.on_load(state)

    def test_load_rejects_incomplete_anchor(self):
        state = {
            "term_anchor": json.dumps(
                {
                    "venue": "SHFE",
                    "product": "RB",
                    "metric": "open_interest",
                    "main_id": None,
                    "expiration_ns": 6000,
                },
            ).encode("utf-8"),
        }
        with self.assertRaisesRegex(ValueError, "不完整"):
            self.actor.on_load(state)

    def test_anchor_payload_is_config_bound(self):
        payload = json.loads(self.actor.on_save()["term_anchor"].decode("utf-8"))
        self.assertEqual(
            (payload["venue"], payload["product"], payload["metric"]),
            ("SHFE", "RB", "open_interest"),
        )
        self.assertEqual(payload["main_id"], "B.SHFE")
        self.assertEqual(payload["expiration_ns"], 6000)

    def test_loaded_anchor_keeps_main_after_restart(self):
        restored = FuturesTermActor(
            venue="SHFE",
            product="RB",
            kind="commodity",
            schedule_file=self.harness.schedule_file,
            reference_dir=self.harness.reference_dir,
        )
        restored.on_load(self.actor.on_save())

        # 新实例在同一市场资料下继续运行，必须沿用锚点而不是重新初始化。
        fresh = ComponentHarness(trader_id="TESTER-002")
        for c in self.harness.components.cache.instruments():
            fresh.cache.add_instrument(c)
        fresh.register(restored)
        fresh.set_time(2000)
        restored.on_start()
        self.assertTrue(restored.current["ready"])
        self.assertEqual(restored.current["main"].value, "B.SHFE")


if __name__ == "__main__":
    unittest.main()