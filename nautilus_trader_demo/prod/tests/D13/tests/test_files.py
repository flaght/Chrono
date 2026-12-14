"""文件适配：合约定义、交易日历、昨日统计与复权参考价。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from futures_term.files import (
    load_contracts,
    load_reference,
    load_reference_prices,
    load_schedule,
    visible_reference_prices,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "example_data"


def write_json(directory, name, payload):
    path = Path(directory) / name
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


class ContractFileTests(unittest.TestCase):
    def test_load_example_contracts(self):
        contracts = load_contracts(DATA_DIR / "contracts.json")
        self.assertEqual(len(contracts), 3)
        self.assertEqual(
            {contract.id.value for contract in contracts},
            {"RB2701.SHFE", "RB2705.SHFE", "RB2710.SHFE"},
        )
        self.assertTrue(all(contract.expiration_ns > contract.activation_ns for contract in contracts))

    def test_contract_missing_field_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json(tmp, "contracts.json", [{"id": "A.SHFE"}])
            with self.assertRaises(KeyError):
                load_contracts(path)

    def test_contract_file_must_be_non_empty_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json(tmp, "contracts.json", [])
            with self.assertRaisesRegex(ValueError, "非空记录列表"):
                load_contracts(path)


class ScheduleFileTests(unittest.TestCase):
    def _day(self, trade_date, previous_trade_date, effective_ns, previous_close_ns=0):
        return {
            "trade_date": trade_date,
            "previous_trade_date": previous_trade_date,
            "previous_close_ns": previous_close_ns,
            "effective_ns": effective_ns,
        }

    def test_schedule_is_sorted_by_effective_ns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json(
                tmp,
                "sessions.json",
                [
                    self._day("2026-12-08", "2026-12-07", 200),
                    self._day("2026-12-07", "2026-12-04", 100),
                ],
            )
            days = load_schedule(path)
            self.assertEqual([day["trade_date"] for day in days], ["2026-12-07", "2026-12-08"])

    def test_schedule_missing_field_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json(tmp, "sessions.json", [{"trade_date": "2026-12-07"}])
            with self.assertRaisesRegex(ValueError, "缺少字段"):
                load_schedule(path)

    def test_schedule_rejects_boolean_ns(self):
        with tempfile.TemporaryDirectory() as tmp:
            day = self._day("2026-12-07", "2026-12-04", 100)
            day["effective_ns"] = True
            path = write_json(tmp, "sessions.json", [day])
            with self.assertRaisesRegex(ValueError, "非负整数纳秒"):
                load_schedule(path)

    def test_schedule_rejects_non_increasing_effective_ns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json(
                tmp,
                "sessions.json",
                [
                    self._day("2026-12-07", "2026-12-04", 100),
                    self._day("2026-12-08", "2026-12-07", 100),
                ],
            )
            with self.assertRaisesRegex(ValueError, "严格递增"):
                load_schedule(path)

    def test_schedule_rejects_broken_trade_date_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json(
                tmp,
                "sessions.json",
                [
                    self._day("2026-12-07", "2026-12-04", 100),
                    self._day("2026-12-08", "2026-12-04", 200),
                ],
            )
            with self.assertRaisesRegex(ValueError, "交易日历不连续"):
                load_schedule(path)

    def test_load_example_schedule(self):
        days = load_schedule(DATA_DIR / "commodity_sessions.json")
        self.assertEqual(len(days), 3)
        self.assertEqual(days[0]["trade_date"], "2026-12-07")
        self.assertEqual(days[-1]["previous_trade_date"], "2026-12-08")


class ReferenceFileTests(unittest.TestCase):
    def test_reference_requires_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json(tmp, "2026-12-04.json", {"available_ns": 1, "rows": []})
            with self.assertRaisesRegex(ValueError, "缺少字段"):
                load_reference(path)

    def test_reference_rejects_non_list_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json(
                tmp,
                "2026-12-04.json",
                {"source_trade_date": "2026-12-04", "available_ns": 1, "rows": {}},
            )
            with self.assertRaisesRegex(ValueError, "rows"):
                load_reference(path)

    def test_load_example_reference(self):
        reference = load_reference(DATA_DIR / "daily_stats" / "2026-12-04.json")
        self.assertEqual(reference["source_trade_date"], "2026-12-04")
        self.assertEqual(len(reference["rows"]), 3)


class ReferencePriceTests(unittest.TestCase):
    def test_prices_are_sorted_and_parsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json(
                tmp,
                "prices.json",
                [
                    {"instrument_id": "B.SHFE", "price": "3560", "available_ns": 200},
                    {"instrument_id": "A.SHFE", "price": "3500", "available_ns": 100},
                ],
            )
            rows = load_reference_prices(path)
            self.assertEqual([row["available_ns"] for row in rows], [100, 200])
            self.assertEqual(str(rows[0]["price"]), "3500")

    def test_duplicate_price_row_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = {"instrument_id": "A.SHFE", "price": "3500", "available_ns": 100}
            path = write_json(tmp, "prices.json", [row, dict(row)])
            with self.assertRaisesRegex(ValueError, "重复"):
                load_reference_prices(path)

    def test_non_positive_price_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json(
                tmp,
                "prices.json",
                [{"instrument_id": "A.SHFE", "price": "0", "available_ns": 100}],
            )
            with self.assertRaisesRegex(ValueError, "必须为正数"):
                load_reference_prices(path)

    def test_visibility_uses_latest_available_row(self):
        rows = [
            {"instrument_id": "A.SHFE", "price": "3500", "available_ns": 100},
            {"instrument_id": "A.SHFE", "price": "3510", "available_ns": 300},
            {"instrument_id": "B.SHFE", "price": "3550", "available_ns": 500},
        ]
        from nautilus_trader.model.identifiers import InstrumentId

        for row in rows:
            row["instrument_id"] = InstrumentId.from_str(row["instrument_id"])
        visible = visible_reference_prices(rows, 200)
        self.assertEqual(str(visible[InstrumentId.from_str("A.SHFE")]), "3500")
        self.assertNotIn(InstrumentId.from_str("B.SHFE"), visible)

        visible = visible_reference_prices(rows, 300)
        self.assertEqual(str(visible[InstrumentId.from_str("A.SHFE")]), "3510")

    def test_visibility_filters_requested_instruments(self):
        from nautilus_trader.model.identifiers import InstrumentId

        rows = [
            {"instrument_id": InstrumentId.from_str("A.SHFE"), "price": "3500", "available_ns": 100},
            {"instrument_id": InstrumentId.from_str("B.SHFE"), "price": "3550", "available_ns": 100},
        ]
        visible = visible_reference_prices(rows, 200, {InstrumentId.from_str("A.SHFE")})
        self.assertEqual(set(visible), {InstrumentId.from_str("A.SHFE")})


if __name__ == "__main__":
    unittest.main()