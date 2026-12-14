"""CTP feather → 合约／Bar／Catalog 的数据层校验（D16）。"""

from __future__ import annotations

import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

import pandas as pd

from c01.data import (
    DATA_DIR,
    bar_type_for,
    build_contract,
    catalog_summary,
    contract_row,
    data_inventory,
    fee_rate,
    frame_to_bars,
    load_minute_bars,
    write_catalog,
)
from tests.fixtures import basic_frame, instrument, kline_frame


class ContractTests(unittest.TestCase):
    def test_fut_basic映射到期权乘数与精度(self):
        row = contract_row(basic_frame(), "rb2605")
        contract = build_contract(row)
        self.assertEqual(contract.id.value, "rb2605.SHFE")
        self.assertEqual(contract.price_precision, 0)
        self.assertEqual(str(contract.price_increment), "1")
        self.assertEqual(str(contract.multiplier), "10")
        self.assertEqual(contract.activation_ns, 1747324800000000000)  # 2025-05-16 00:00 CST
        self.assertEqual(contract.expiration_ns, 1778828400000000000)  # 2026-05-15 15:00 CST
        self.assertEqual(str(contract.taker_fee), "0.0001")

    def test_按手固定费用不伪装成比例费用(self):
        row = contract_row(basic_frame(), "rb2605").copy()
        row["tradeCommiUnit"] = "元/手"
        rate, note = fee_rate(row)
        self.assertEqual(rate, "0")
        self.assertIn("元/手", note)

    def test_未知合约直接报错(self):
        with self.assertRaises(ValueError):
            contract_row(basic_frame(), "rb9999")


class BarTests(unittest.TestCase):
    def test_只保留日盘并丢弃零成交补点(self):
        frame = pd.DataFrame(
            [
                {
                    "datetime": "2026-01-05 08:59:00",
                    "open": 3000,
                    "high": 3001,
                    "low": 2999,
                    "close": 3000,
                    "volume": 10,
                },
                {
                    "datetime": "2026-01-05 09:00:00",
                    "open": 3000,
                    "high": 3001,
                    "low": 2999,
                    "close": 3000,
                    "volume": 10,
                },
                {
                    "datetime": "2026-01-05 15:17:00",
                    "open": 3000,
                    "high": 3000,
                    "low": 3000,
                    "close": 3000,
                    "volume": 0,
                },
            ],
        )
        bars, days = load_minute_bars(instrument(), start_day="2026-01-05", end_day="2026-01-05", kline_dir="/nonexistent")
        self.assertEqual(bars, [])
        self.assertEqual(days, [])

        built = frame_to_bars(frame, bar_type_for(instrument()), price_precision=0)
        self.assertEqual(len(built), 1)
        self.assertEqual(built[0].ts_event, 1767574800000000000)  # 2026-01-05 09:00 CST

        with tempfile.TemporaryDirectory() as tmp:
            day_dir = Path(tmp) / "20260105"
            day_dir.mkdir()
            frame.to_feather(day_dir / "rb2605_20260105.feather")
            loaded, used = load_minute_bars(
                instrument(),
                start_day="2026-01-05",
                end_day="2026-01-05",
                kline_dir=tmp,
            )
            self.assertEqual(used, ["20260105"])
            self.assertEqual([bar.close.as_decimal() for bar in loaded], [Decimal(3000)])


class CatalogTests(unittest.TestCase):
    def test_写入后读回并给出概要(self):
        contract = instrument()
        frame = kline_frame([3000, 3001, 3002], day="2026-01-05")
        bars = frame_to_bars(frame, bar_type_for(contract), price_precision=0)
        with tempfile.TemporaryDirectory() as tmp:
            catalog = write_catalog(Path(tmp) / "catalog", contract, bars)
            summary = catalog_summary(catalog, contract)
            self.assertEqual(summary["bar_count"], 3)
            self.assertEqual(summary["first_bar"], "2026-01-05 09:00")
            self.assertEqual(summary["last_bar"], "2026-01-05 09:02")

    def test_原始目录缺失时清点不抛错(self):
        with tempfile.TemporaryDirectory() as tmp:
            inventory = data_inventory(Path(tmp))
            self.assertEqual(inventory["daily_fut"]["entries"], 0)
            self.assertEqual(inventory["kline_opt"]["entries"], 0)

    def test_真实数据目录存在rb2605合约(self):
        basic_file = DATA_DIR / "role" / "fut_basic.feather"
        if not basic_file.exists():
            self.skipTest("本机没有 CTP 原始数据")
        row = contract_row(pd.read_feather(basic_file), "rb2605")
        self.assertEqual(row.exchangeCD, "XSGE")
        self.assertEqual(Decimal(str(row.contMultNum)), Decimal(10))


if __name__ == "__main__":
    unittest.main()