"""D16 装配冒烟测试：合成 CTP 目录 → Catalog → BacktestNode → 报告。

不依赖真实数据，验证"预热 → 正式段 → 目标差额 → 风控 → 标准订单/成交"
整条链路可跑通，且预留、当日报单次数与订单数量约束成立。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from c01.backtest import BacktestSpec, run_backtest
from c01.data import bar_type_for
from tests.fixtures import basic_frame, instrument, kline_frame, wave_prices


class BacktestSmokeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "role").mkdir()
        (self.root / "daily" / "fut").mkdir(parents=True)
        basic_frame().to_feather(self.root / "role" / "fut_basic.feather")
        prices = wave_prices(180)
        for index, day in enumerate(("20260105", "20260106", "20260107")):
            day_dir = self.root / "kline" / "fut" / day
            day_dir.mkdir(parents=True)
            frame = kline_frame(prices[index * 60 : (index + 1) * 60], day=f"{day[:4]}-{day[4:6]}-{day[6:]}")
            frame.to_feather(day_dir / f"rb2605_{day}.feather")
        self.spec = BacktestSpec(
            start_day="2026-01-05",
            end_day="2026-01-07",
            trading_start="2026-01-06T09:00:00+08:00",
            fast_ema_period=3,
            slow_ema_period=5,
            trade_size=2,
            chunk_size=40,
            catalog_dir=self.root / "catalog",
            output_dir=self.root / "output",
            data_dir=self.root,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_合成行情跑通并满足约束(self):
        summary = run_backtest(self.spec)
        counts = summary["counts"]
        stats = summary["execution"]["stats"]

        self.assertEqual(counts["bars"], 180)
        self.assertGreater(counts["warmup_bars"], 0)  # 2026-01-05 全天预热
        self.assertGreater(counts["signals"], 0)
        self.assertGreater(stats["submitted"], 0)
        self.assertGreater(stats["filled_orders"], 0)
        self.assertEqual(summary["reserved_at_end"], "0")

        orders = pd.read_csv(self.spec.output_dir / "orders.csv")
        self.assertGreater(len(orders), 0)
        self.assertTrue((orders["quantity"] <= 2).all())
        self.assertTrue(set(orders["side"]) == {"BUY", "SELL"})
        self.assertTrue(orders["is_reduce_only"].any())

        # 每笔已提交订单都有审计；终态订单应有对应的 order_closed 审计
        audit = pd.read_csv(self.spec.output_dir / "audit.csv")
        self.assertEqual((audit["event"] == "order_submitted").sum(), len(orders))
        terminal = orders["status"].isin(["FILLED", "CANCELED", "EXPIRED", "REJECTED", "DENIED"]).sum()
        self.assertEqual((audit["event"] == "order_closed").sum(), terminal)

        # 当日开仓次数不超过上限（总上限减去平仓预留）
        budget = summary["execution"]["budget"]
        self.assertLessEqual(budget["opening_sends"], budget["opening_limit"])
        self.assertLessEqual(budget["total_sends"], budget["max_sends"])

    def test_合约与Bar类型一致(self):
        contract = instrument()
        self.assertEqual(bar_type_for(contract).instrument_id, contract.id)
        self.assertEqual(str(bar_type_for(contract)), "rb2605.SHFE-1-MINUTE-LAST-EXTERNAL")
        self.assertEqual(contract.expiration_ns, 1778828400000000000)


if __name__ == "__main__":
    unittest.main()