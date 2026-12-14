"""回测装配：合约注册、行情输入与 Actor 构造。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from futures_term.actor import FuturesTermActor
from futures_term.wiring import (
    make_term_actor,
    register_contracts,
    wire_quote_tick_backtest,
)


class FakeEngine:
    def __init__(self):
        self.instruments = []
        self.venues = []
        self.data = []

    def add_instrument(self, instrument):
        self.instruments.append(instrument)

    def add_venue(self, **settings):
        self.venues.append(settings)

    def add_data(self, data):
        self.data.append(data)


class WiringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.schedule_file = self.root / "sessions.json"
        self.schedule_file.write_text("[]", encoding="utf-8")
        self.reference_dir = self.root / "daily_stats"
        self.reference_dir.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_make_term_actor_binds_config(self):
        actor = make_term_actor(
            venue="SHFE",
            product="RB",
            kind="commodity",
            schedule_file=self.schedule_file,
            reference_dir=self.reference_dir,
            commodity_metric="volume",
        )
        self.assertIsInstance(actor, FuturesTermActor)
        self.assertEqual(actor.venue.value, "SHFE")
        self.assertEqual(actor.product, "RB")
        self.assertEqual(actor.metric, "volume")

    def test_register_contracts_uses_native_add_instrument(self):
        from nautilus_trader.model.instruments import FuturesContract

        engine = FakeEngine()
        contracts = [
            FuturesContract.from_dict(
                {
                    "id": f"{raw}.SHFE",
                    "raw_symbol": raw,
                    "asset_class": "COMMODITY",
                    "currency": "CNY",
                    "price_precision": 0,
                    "price_increment": "1",
                    "multiplier": "10",
                    "lot_size": "1",
                    "underlying": "RB",
                    "activation_ns": 1,
                    "expiration_ns": 100,
                    "ts_event": 1,
                    "ts_init": 1,
                    "margin_init": "0.1",
                    "margin_maint": "0.1",
                    "maker_fee": "0",
                    "taker_fee": "0",
                    "exchange": "SHFE",
                },
            )
            for raw in ("RB2701", "RB2705")
        ]
        register_contracts(engine, contracts)
        self.assertEqual(engine.instruments, contracts)

    def test_quote_tick_backtest_disables_engine_execution(self):
        engine = FakeEngine()
        bars = ["minute-bars"]
        quotes = ["quote-ticks"]
        wire_quote_tick_backtest(
            engine,
            {"name": "SHFE", "venue": "SHFE", "starting_balances": ["1000000 USD"]},
            bars,
            quotes,
        )
        self.assertEqual(len(engine.venues), 1)
        settings = engine.venues[0]
        self.assertFalse(settings["bar_execution"])
        self.assertFalse(settings["trade_execution"])
        self.assertEqual(settings["name"], "SHFE")
        self.assertEqual(engine.data, [bars, quotes])


if __name__ == "__main__":
    unittest.main()