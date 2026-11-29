"""使用真实 Reviewer 输出结构和本地假 Agent 验证批处理，不访问服务。"""
import asyncio
import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
script = runpy.run_path(str(ROOT / 'z10_live/1.0.7.generate_reviews.py'))
run = script['reviews']
params_for = script['build_export_params']


def prediction():
    return {
        'sample_id': 'SMP-000852-2026-06-04', 'trade_date': '2026-06-04',
        'ticker': '000852', 'name': '中证1000',
        'holding_period': 'T+1开盘 ~ T+4开盘',
        'created_at': '2026-09-25T15:33:08',
        'input_context': {'regime_features_table': '冻结的环境表',
                          'predictive_signals_table': '冻结的信号表',
                          'textual_events_timeline': ''},
        'trader_prediction': {'predict_direction': 'UP', 'confidence': .7},
        'status': 'SETTLED', 'forward_return': .02,
        'forward_return_original': .01, 'reviewer_result': '',
    }


def output(params):
    return {
        'case_id': params['case_id'], 'data_quality_flags': ['未提供持有期路径'],
        'prediction_attribution': {
            'prediction_outcome': params['prediction_outcome'],
            'root_cause_analysis': '仅据事前输入与收益评价，缺少事后证据。',
            'logic_flaws': [], 'missed_pre_t_evidences': []},
        'experience_summary': {
            'implied_direction': 'UP',
            'evidence_units': [{'evidence_id': 'EV1',
                                'feature_refs': ['main_flow_ratio'],
                                'feature_layer': 'PREDICT',
                                'interpretation': '只引用原始输入',
                                'evidence_role': 'DIRECTIONAL'}],
            'decision_rule': {'required_evidence': ['EV1'],
                              'supporting_evidence': [], 'conclusion': '待验证'},
            'invalidation_rules': [], 'validation_status': 'UNVALIDATED_SINGLE_CASE'},
    }


class FakeAgent:
    name = 'reflection1'

    def __init__(self, behavior=None):
        self.calls = []
        self.behavior = behavior
        self.active = 0
        self.max_active = 0

    async def agenerate_message(self, human_message, params, response_schema):
        self.calls.append(copy.deepcopy(params))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0)
            result = output(params)
            if self.behavior:
                self.behavior(result, params)
            return response_schema.model_validate(result)
        finally:
            self.active -= 1


class ReviewerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def save(self, name, snapshot=None):
        filename = self.folder / name
        filename.write_text(json.dumps(prediction() if snapshot is None else snapshot,
                                       ensure_ascii=False), encoding='utf-8')
        return filename

    def execute(self, agent=None, **options):
        agent = agent or FakeAgent()
        creator = AsyncMock(return_value=(agent, {'reviewer': {'cot': '已有复盘提示词'}},
                                         'reviewer'))
        with patch.dict(run.__globals__, create_train_agent=creator), \
                patch('pdb.set_trace'), redirect_stdout(io.StringIO()):
            result = asyncio.run(run(self.folder, **options))
        return result, agent, creator

    def test_params_use_frozen_inputs_exact_return_and_truthful_post_summary(self):
        snapshot = prediction()
        params = params_for(snapshot)
        self.assertEqual(params['regime_features_time_series'], '冻结的环境表')
        self.assertEqual(params['predictive_signals_time_series'], '冻结的信号表')
        self.assertEqual(json.loads(params['pre_prediction_json']), snapshot['trader_prediction'])
        self.assertEqual(params['prediction_time'], snapshot['created_at'])
        self.assertIn('UNAVAILABLE', params['pre_t_textual_events_data'])
        self.assertIn('未提供持有期', params['post_t_market_and_event_data'])
        self.assertEqual(params['fwd_ret'], '0.02（对数收益）')
        self.assertEqual(params['prediction_outcome'], 'WIN')

    def test_success_only_changes_reviewer_result_and_rerun_skips(self):
        filename = self.save('one.json')
        before = json.loads(filename.read_text())
        summary, agent, creator = self.execute()
        after = json.loads(filename.read_text())
        self.assertEqual(summary['processed'], 1)
        self.assertEqual(summary['failed'], 0)
        self.assertEqual(after['reviewer_result']['case_id'], 'CASE-000852-2026-06-04')
        self.assertEqual(after['reviewer_result']['name'], 'reflection1')
        after['reviewer_result'] = before['reviewer_result']
        self.assertEqual(after, before)
        self.assertEqual(len(list(self.folder.iterdir())), 1)
        summary, agent, creator = self.execute()
        self.assertEqual(summary['skipped'], 1)
        creator.assert_not_awaited()

    def test_empty_and_unsettled_records_do_not_create_agent(self):
        summary, _, creator = self.execute()
        creator.assert_not_awaited()
        for index, value in enumerate([None, float('nan'), float('inf'), True, '.02']):
            snapshot = prediction()
            snapshot['forward_return'] = value
            self.save(f'invalid{index}.json', snapshot)
        snapshot = prediction()
        snapshot['status'] = 'PENDING_SETTLEMENT'
        self.save('pending.json', snapshot)
        snapshot = prediction()
        snapshot['reviewer_result'] = {'existing': True}
        filename = self.save('reviewed.json', snapshot)
        original = filename.read_bytes()
        summary, _, creator = self.execute()
        self.assertEqual(summary['skipped'], 7)
        self.assertEqual(filename.read_bytes(), original)
        creator.assert_not_awaited()

    def test_failure_isolated_and_retry_is_possible(self):
        first = self.save('a.json')
        second_snapshot = prediction()
        second_snapshot['ticker'] = '000300'
        second = self.save('b.json', second_snapshot)
        original = first.read_bytes()

        def fail_first(result, params):
            if params['ticker'] == '000852':
                raise RuntimeError('模拟模型故障')

        summary, _, _ = self.execute(FakeAgent(fail_first))
        self.assertEqual((summary['processed'], summary['failed']), (1, 1))
        self.assertEqual(first.read_bytes(), original)
        self.assertTrue(json.loads(second.read_text())['reviewer_result'])
        summary, _, _ = self.execute()
        self.assertEqual((summary['processed'], summary['skipped']), (1, 1))

    def test_wrong_identity_outcome_or_schema_never_writes(self):
        behaviors = [
            lambda result, params: result.update(case_id='wrong'),
            lambda result, params: result['prediction_attribution'].update(prediction_outcome='LOSS'),
            lambda result, params: result.pop('experience_summary'),
        ]
        filename = self.save('one.json')
        original = filename.read_bytes()
        for behavior in behaviors:
            with self.subTest(behavior=behavior):
                summary, _, _ = self.execute(FakeAgent(behavior))
                self.assertEqual(summary['failed'], 1)
                self.assertEqual(filename.read_bytes(), original)

    def test_unavailable_text_rejects_invented_textual_evidence(self):
        filename = self.save('one.json')
        original = filename.read_bytes()

        def invent_text(result, params):
            evidence = result['experience_summary']['evidence_units'][0]
            evidence.update(feature_layer='TEXTUAL', feature_refs=['domestic_policy'])

        summary, _, _ = self.execute(FakeAgent(invent_text))
        self.assertEqual(summary['failed'], 1)
        self.assertEqual(filename.read_bytes(), original)

    def test_limit_and_concurrency(self):
        for i in range(5):
            self.save(f'{i}.json')
        summary, agent, _ = self.execute(limit=3, concurrency=2)
        self.assertEqual(summary['processed'], 3)
        self.assertEqual(len(agent.calls), 3)
        self.assertLessEqual(agent.max_active, 2)
        self.assertGreater(agent.max_active, 1)

    def test_bad_json_or_context_does_not_block_valid_record(self):
        (self.folder / 'bad.json').write_text('{')
        snapshot = prediction()
        snapshot['input_context'] = {}
        self.save('bad_context.json', snapshot)
        self.save('good.json')
        summary, _, _ = self.execute()
        self.assertEqual((summary['processed'], summary['failed']), (1, 2))

    def test_file_changed_during_generation_is_not_overwritten(self):
        filename = self.save('one.json')
        changed = dict(prediction(), reviewer_result={'written_elsewhere': True})

        def change_file(result, params):
            filename.write_text(json.dumps(changed))

        summary, _, _ = self.execute(FakeAgent(change_file))
        self.assertEqual(summary['failed'], 1)
        self.assertEqual(json.loads(filename.read_text()), changed)

    def test_date_range_includes_both_boundaries_and_uses_trade_date(self):
        for index, day in enumerate(['2026-06-03', '2026-06-04', '2026-06-05',
                                     '2026-06-06', '2026-06-07']):
            snapshot = prediction()
            snapshot['trade_date'] = day
            self.save(f'unrelated_name_{index}.json', snapshot)
        summary, agent, _ = self.execute(begin_date='2026-06-04', end_date='2026-06-06')
        self.assertEqual((summary['processed'], summary['skipped']), (3, 2))
        self.assertEqual([p['case_id'] for p in agent.calls], [
            f'CASE-000852-2026-06-0{n}' for n in [4, 5, 6]])

    def test_single_day_and_limit_apply_after_date_and_review_filters(self):
        before = prediction()
        before['trade_date'] = '2026-06-03'
        outside = self.save('a.json', before)
        reviewed = prediction()
        reviewed['reviewer_result'] = {'existing': True}
        existing = self.save('b.json', reviewed)
        self.save('c.json')
        untouched = self.save('d.json')
        original_bytes = [p.read_bytes() for p in [outside, existing, untouched]]
        summary, agent, _ = self.execute(begin_date='2026-06-04', end_date='2026-06-04',
                                       limit=1)
        self.assertEqual((summary['processed'], summary['skipped']), (1, 2))
        self.assertEqual(len(agent.calls), 1)
        self.assertEqual([p.read_bytes() for p in [outside, existing, untouched]], original_bytes)

    def test_one_sided_date_bounds(self):
        self.save('one.json')
        summary, _, creator = self.execute(begin_date='2026-06-05')
        self.assertEqual(summary['skipped'], 1)
        creator.assert_not_awaited()
        summary, _, creator = self.execute(end_date='2026-06-03')
        self.assertEqual(summary['skipped'], 1)
        creator.assert_not_awaited()
        summary, _, _ = self.execute(end_date='2026-06-04')
        self.assertEqual(summary['processed'], 1)

    def test_bad_date_arguments_fail_before_processing(self):
        filename = self.save('one.json')
        original = filename.read_bytes()
        for options in [dict(begin_date='2026-06-05', end_date='2026-06-04'),
                        dict(begin_date='2026-02-30'), dict(end_date='20260604')]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.execute(**options)
        self.assertEqual(filename.read_bytes(), original)

    def test_no_matching_date_never_creates_agent(self):
        filename = self.save('one.json')
        original = filename.read_bytes()
        summary, _, creator = self.execute(begin_date='2026-10-08', end_date='2026-10-09')
        self.assertEqual((summary['processed'], summary['skipped']), (0, 1))
        creator.assert_not_awaited()
        self.assertEqual(filename.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
