"""读取已结算的导出预测，复用 Reviewer 流程并原地填充 reviewer_result。

从项目根目录运行：python z10_live/1.0.7.generate_reviews.py
可通过 --begin-date/--end-date 指定 trade_date 的闭区间。
不重新计算收益；已有复盘跳过，单条失败不影响其他文件，重跑可继续。
"""
import argparse,pdb
import asyncio
from datetime import date
import json
import math
import os
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(PROJECT_ROOT))

from lib.rvw001 import (build_reviewer_params, create_train_agent,
                          generate_with_semaphore)
from lib.text001 import text_instruction, UNAVAILABLE


def has_review(snapshot):
    value = snapshot.get('reviewer_result')
    return bool(value.strip()) if isinstance(value, str) else bool(value)


def is_settled(snapshot):
    value = snapshot.get('forward_return')
    return (snapshot.get('status') == 'SETTLED'
            and not isinstance(value, bool)
            and isinstance(value, (int, float)) and math.isfinite(value))


def build_export_params(snapshot):
    """直接使用冻结的输入快照，不从当前特征文件重建历史输入。"""
    if not is_settled(snapshot):
        raise ValueError('需要 SETTLED 状态及有效的 forward_return')
    date.fromisoformat(snapshot['trade_date'])
    for key in ('ticker', 'name', 'holding_period'):
        if not isinstance(snapshot.get(key), str) or not snapshot[key].strip():
            raise ValueError(f'{key} 必须为非空字符串')
    context = snapshot.get('input_context')
    if not isinstance(context, dict):
        raise ValueError('input_context 必须为对象')
    for key in ('regime_features_table', 'predictive_signals_table'):
        if not isinstance(context.get(key), str) or not context[key].strip():
            raise ValueError(f'input_context.{key} 必须为非空字符串')
    prediction = snapshot.get('trader_prediction')
    if not isinstance(prediction, dict) or prediction.get('predict_direction') not in {
            'UP', 'DOWN', 'FLAT'}:
        raise ValueError('trader_prediction 缺少有效预测方向')
    confidence = prediction.get('confidence')
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence) or not 0 <= confidence <= 1):
        raise ValueError('预测 confidence 必须为 [0, 1] 内的有限数值')
    textual = context.get('textual_events_timeline')
    if textual is None or (isinstance(textual, str) and not textual.strip()):
        textual = text_instruction(UNAVAILABLE)
    if not isinstance(textual, str):
        raise ValueError('textual_events_timeline 必须为字符串或 null')

    value = snapshot['forward_return']
    params = build_reviewer_params(
        trade_date=snapshot['trade_date'], ticker=snapshot['ticker'],
        name=snapshot['name'], holding_period=snapshot['holding_period'],
        regime_str=context['regime_features_table'],
        predictive_str=context['predictive_signals_table'], textual_str=textual,
        trader_output_dict=prediction, fwd_ret=value,
        feature_context=context.get("feature_context"),
        post_t_summary=(
            f"持有期声明：{snapshot['holding_period']}；导出记录的已结算对数收益：{value!r}。"
            '本次未提供持有期价格路径、特征变化和事后事件。'
            '只能根据原始事前输入和收益标签评价预测，不能据此断言某个事件导致涨跌、'
            '某项失效条件已触发，或未发生数据修正；缺少证据时应明确注明。'))
    # 旧函数默认写 T 日 15:00，此处不补造实际生成时刻。
    params['prediction_time'] = snapshot.get('created_at') or (
        f"{snapshot['trade_date']}（预测归属交易日，实际生成时刻未记录）")
    params['fwd_ret'] = f'{value!r}（对数收益）'
    return params


def save_review(filename, original_bytes, snapshot, output):
    """只更新 reviewer_result；文件已被其他进程改动时拒绝覆盖。"""
    if filename.read_bytes() != original_bytes:
        raise ValueError('模型运行期间文件已变化，未写回，请重新运行')
    updated = dict(snapshot, reviewer_result=output)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=filename.parent,
                prefix=f'.{filename.name}.', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(updated, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, filename)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


async def reviews(base_dirs,
              concurrency=4, limit=None, begin_date=None, end_date=None):
    """按 trade_date 筛选并复盘，返回计数和错误列表；成功结果逐条写回。

    begin_date/end_date 为 YYYY-MM-DD，包含首尾日期；None 表示不限该侧。
    两者相同即仅处理当天。limit 只计入区间内、未复盘且已结算的记录。
    """
    def parse_date(value, name):
        if value is None:
            return None
        try:
            parsed = date.fromisoformat(value)
            if parsed.isoformat() != value:
                raise ValueError
            return parsed
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{name} 必须为 YYYY-MM-DD 格式的有效日期') from exc

    begin = parse_date(begin_date, 'begin_date')
    end = parse_date(end_date, 'end_date')
    if begin is not None and end is not None and begin > end:
        raise ValueError('begin_date 不能晚于 end_date')
    if concurrency < 1 or (limit is not None and limit < 1):
        raise ValueError('concurrency 和 limit 必须为正整数')
    pdb.set_trace()
    directory = Path(base_dirs)
    if not directory.is_dir():
        raise NotADirectoryError(f'导出目录不存在或不是目录: {directory}')
    summary = {'processed': 0, 'skipped': 0, 'failed': 0, 'errors': []}

    def failed(filename, error):
        summary['failed'] += 1
        summary['errors'].append({'file': str(filename), 'error': str(error)})
        print(f'[失败] {filename.name}: {error}')

    pending = []
    for filename in sorted(directory.glob('*.json')):
        if not filename.is_file():
            continue
        try:
            original = filename.read_bytes()
            snapshot = json.loads(original)
            if not isinstance(snapshot, dict):
                raise ValueError('JSON 顶层必须为对象')
            if begin is not None or end is not None:
                trade_day = parse_date(snapshot['trade_date'], 'trade_date')
                if trade_day is None:
                    raise ValueError('trade_date 不能为空')
                if ((begin is not None and trade_day < begin)
                        or (end is not None and trade_day > end)):
                    summary['skipped'] += 1
                    print(f"[跳过] {filename.name}: {snapshot['trade_date']} 不在指定日期区间")
                    continue
            if has_review(snapshot):
                summary['skipped'] += 1
                print(f'[跳过] {filename.name}: 已有复盘内容')
                continue
            if  not is_settled(snapshot):
                summary['skipped'] += 1
                print(f'[跳过] {filename.name}: 收益尚未有效结算')
                continue
            params = build_export_params(snapshot)
            pending.append((filename, original, snapshot, params))
        except Exception as exc:
            failed(filename, exc)
        if limit is not None and len(pending) >= limit:
            break
    if not pending:
        return summary
    pdb.set_trace()
    # 无待处理记录时不加载 SDK、不连接 MongoDB，也不创建模型客户端。
    from features.text.mode import CaseMemoryReviewResult
    from lib.inkits.utils import get_fewshot_template2
    
    agent, thoughts, thoughts_name = await create_train_agent()
    prompt = thoughts[thoughts_name]['cot'] + (
        '\n\n本次复盘仅使用提供的证据。实际方向、预测胜负和置信度评价以输入的冻结标签为准，'
        '不得改写。事后数据未提供时明确说明归因局限，不得虚构持有期事件或失效触发。'
        '\n\n输出格式必须为:\n{json_structure}')
    json_structure = get_fewshot_template2(CaseMemoryReviewResult)
    semaphore = asyncio.Semaphore(concurrency)

    async def process(filename, original, snapshot, params):
        try:
            params['json_structure'] = json_structure
            result = await generate_with_semaphore(
                agent_instance=agent, trade_time=snapshot['trade_date'],
                semaphore=semaphore, human_message=prompt,
                params_dict=params, schema_cls=CaseMemoryReviewResult)
            if result['status'] != 0:
                raise ValueError('Reviewer 生成失败；原文件保留，可重跑')
            output = result['output']
            validated = CaseMemoryReviewResult.model_validate(output)
            if validated.case_id != params['case_id']:
                raise ValueError('Reviewer 返回的 case_id 与当前记录不一致')
            if validated.prediction_attribution.prediction_outcome != params['prediction_outcome']:
                raise ValueError('Reviewer 修改了冻结的 prediction_outcome')
            save_review(filename, original, snapshot, output)
            summary['processed'] += 1
            print(f'[完成] {filename.name}')
        except Exception as exc:
            failed(filename, exc)
    await asyncio.gather(*(process(*item) for item in pending))
    return summary


if __name__ == '__main__':
    base_dirs = 'records/reviews/export'
    limit = 10
    # 可直接在此设置日期，也可通过命令行覆盖；None 表示不限制。
    begin_date = None
    end_date = None
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--begin-date', default=begin_date, help='起始交易日期，YYYY-MM-DD，包含当天')
    parser.add_argument('--end-date', default=end_date, help='结束交易日期，YYYY-MM-DD，包含当天')
    args = parser.parse_args()
    result = asyncio.run(reviews(base_dirs, concurrency=2, limit=limit,
                                begin_date=args.begin_date, end_date=args.end_date))
