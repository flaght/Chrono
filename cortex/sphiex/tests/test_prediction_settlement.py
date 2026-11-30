"""离线核对结算口径、交易日边界和 JSON 写回，不访问行情服务。"""
import copy
import json
import math
from pathlib import Path
import runpy
import tempfile
import types
import unittest
import warnings
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
review = runpy.run_path(str(ROOT / 'z10_live/1.0.6.prediction_review.py'))
settle = review['settle_predict']
settle_files = review['settle_predict_files']


class SettlementTests(unittest.TestCase):
    def setUp(self):
        # 跨国庆假期和周末，不能用自然日加四天。
        self.days = ['2026-09-30', '2026-10-08', '2026-10-09',
                     '2026-10-12', '2026-10-13', '2026-10-14']
        self.snapshot = {
            'sample_id': 'SMP-000852-2026-09-30',
            'trade_date': self.days[0], 'ticker': '000852',
            'holding_period': 'T+1开盘 ~ T+4开盘',
            'trader_prediction': {'predict_direction': 'DOWN'},
            'status': 'SETTLED', 'forward_return': -0.0172,
            'reviewer_result': {'existing': '已有复盘不变'},
        }
        self.market = pd.DataFrame({
            'trade_date': self.days,
            'code': '000852',
            'open': [999, 100, 80, 150, 110, 888],
            'close': [999, 900, 900, 900, 20, 888],
        })

    def run_settlement(self, market=None, **kwargs):
        options = {'as_of': '2026-10-13 10:00', 'trading_days': self.days}
        options.update(kwargs)
        return settle([self.snapshot], self.market if market is None else market,
                      **options)[0]

    def test_open_log_return_dates_and_preservation(self):
        original = copy.deepcopy(self.snapshot)
        result = self.run_settlement(self.market.sample(frac=1, random_state=1))
        self.assertAlmostEqual(result['forward_return'], math.log(110 / 100))
        self.assertEqual(result['status'], 'SETTLED')
        self.assertEqual(result['forward_return_original'], -0.0172)
        self.assertEqual(result['status_original'], 'SETTLED')
        self.assertEqual(result['reviewer_result'], original['reviewer_result'])
        self.assertEqual(result['settlement']['entry_date'], '2026-10-08')
        self.assertEqual(result['settlement']['exit_date'], '2026-10-13')
        self.assertEqual(self.snapshot, original)

    def test_not_due_even_if_future_quotes_are_present(self):
        result = self.run_settlement(as_of='2026-10-13 09:29:59')
        self.assertEqual(result['status'], 'PENDING_SETTLEMENT')
        self.assertIsNone(result['forward_return'])
        self.assertEqual(result['settlement']['reason'], 'NOT_DUE')

    def test_exit_open_and_timezone_boundary(self):
        for instant in ['2026-10-13 09:30', '2026-10-13T01:30:00+00:00']:
            with self.subTest(instant=instant):
                self.assertEqual(self.run_settlement(as_of=instant)['status'], 'SETTLED')

    def test_invalid_or_missing_endpoints_do_not_shift_dates(self):
        for bad in [None, float('nan'), float('inf'), 0, -10, True, 'bad']:
            with self.subTest(price=bad):
                market = self.market.astype({'open': 'object'})
                market.loc[4, 'open'] = bad
                result = self.run_settlement(market)
                self.assertIsNone(result['forward_return'])
                self.assertEqual(result['status'], 'PENDING_SETTLEMENT')
                self.assertEqual(result['settlement']['missing_dates'], ['2026-10-13'])
        result = self.run_settlement(self.market.drop(index=1))
        self.assertEqual(result['settlement']['missing_dates'], ['2026-10-08'])

    def test_only_endpoints_are_required(self):
        result = self.run_settlement(self.market.iloc[[1, 4]])
        self.assertAlmostEqual(result['forward_return'], math.log(1.1))

    def test_zero_and_negative_returns_and_repeat_audit(self):
        for price in [100, 90]:
            with self.subTest(price=price):
                market = self.market.copy()
                market.loc[4, 'open'] = price
                result = self.run_settlement(market)
                self.assertEqual(result['status'], 'SETTLED')
                self.assertAlmostEqual(result['forward_return'], math.log(price / 100))
                repeated = settle([result], market, as_of='2026-10-14 10:00',
                                  trading_days=self.days)[0]
                self.assertEqual(repeated['forward_return_original'], -0.0172)
                self.assertEqual(repeated['reviewer_result'], self.snapshot['reviewer_result'])

    def test_invalid_calendar_duplicates_and_period_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, '覆盖'):
            self.run_settlement(trading_days=self.days[:4])
        with self.assertRaisesRegex(ValueError, '有序且唯一'):
            self.run_settlement(trading_days=self.days[::-1])
        with self.assertRaisesRegex(ValueError, '重复'):
            self.run_settlement(pd.concat([self.market, self.market.iloc[[1]]]))
        self.snapshot['holding_period'] = 'T+1开盘 ~ T+6开盘'
        with self.assertRaisesRegex(ValueError, '仅支持'):
            self.run_settlement()

    def test_default_calendar_and_shared_fetch(self):
        api = types.ModuleType('alphacopilot.calendars.api')
        api.advanceDateByCalendar = lambda calendar, day, offset: pd.Timestamp(
            self.days[int(offset[:-1])])
        with patch.dict('sys.modules', {'alphacopilot.calendars.api': api}):
            with patch('kdutils.returns.fetch_spot_daily', return_value=self.market) as fetch:
                result = settle([self.snapshot], as_of='2026-10-13 10:00')[0]
                fetch.assert_called_once_with('2026-09-30', '2026-10-13', '000852')
                self.assertEqual(result['status'], 'SETTLED')
            with patch('kdutils.returns.fetch_spot_daily') as fetch:
                result = settle([self.snapshot], as_of='2026-10-12 15:00')[0]
                fetch.assert_not_called()
                self.assertEqual(result['settlement']['reason'], 'NOT_DUE')

    def test_both_file_layouts_preview_and_writeback(self):
        for live in [False, True]:
            with self.subTest(live=live), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = root / self.days[0] / 'predict' if live else root
                folder.mkdir(parents=True, exist_ok=True)
                filename = folder / '2026-09-30_000852.json'
                filename.write_text(json.dumps(self.snapshot, ensure_ascii=False))
                original_bytes = filename.read_bytes()
                options = dict(live=live, market_data=self.market,
                               trading_days=self.days, as_of='2026-10-13 10:00')
                preview = settle_files(root, **options)
                self.assertEqual(filename.read_bytes(), original_bytes)
                written = settle_files(root, write_back=True, **options)
                self.assertEqual(json.loads(filename.read_text()), written[0])
                self.assertEqual(preview, written)
                self.assertEqual(len(list(folder.iterdir())), 1)

    def test_empty_batch(self):
        self.assertEqual(settle([], self.market, trading_days=self.days), [])

    def test_shared_helpers_keep_existing_forward_return_alignment(self):
        from kdutils.returns import create_chg, create_yields

        market = self.market.copy()
        market['trade_date'] = pd.to_datetime(market['trade_date'])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', FutureWarning)
            for field in ['open', 'close']:
                changes = create_chg(market, name=field)
                yields = create_yields(changes, horizon=3)
                expected = math.log(market.loc[4, field] / market.loc[1, field])
                self.assertAlmostEqual(
                    yields.loc[(pd.Timestamp(self.days[0]), '000852')], expected)

    def test_multiple_codes_are_matched_by_date_and_code(self):
        other = copy.deepcopy(self.snapshot)
        other['ticker'] = '000300'
        other['forward_return'] = None
        quotes = self.market.copy()
        quotes['code'] = '000300'
        quotes.loc[4, 'open'] = 95
        results = settle([self.snapshot, other], pd.concat([quotes, self.market]),
                         as_of='2026-10-13 10:00', trading_days=self.days)
        self.assertAlmostEqual(results[0]['forward_return'], math.log(1.1))
        self.assertAlmostEqual(results[1]['forward_return'], math.log(.95))
        self.assertIsNone(results[1]['forward_return_original'])


if __name__ == '__main__':
    unittest.main()
