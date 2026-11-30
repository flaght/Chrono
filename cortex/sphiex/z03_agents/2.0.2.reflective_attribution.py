import pdb, itertools, os, toml, asyncio, math, json
from pathlib import Path
from datetime import datetime
import pandas as pd
# 修改：文本状态，缺失文本文件不阻止数值流程。
from lib.text001 import read_optional_text_data
import numpy as np
from dotenv import load_dotenv

load_dotenv()

from kdutils.macro import base_path
from lib.inkits.utils import build_dynamic_schema, get_fewshot_template2
from lib.rvw001 import (build_reviewer_params, generate_with_semaphore,
                          create_train_agent)
from lib.pdb001 import PromptDataBuilder
from features.text.mode import CaseMemoryReviewResult


## 统一文件命名 路径+ 文件名
def create_file(save_path, trade_date, ticker):
    file_path = Path(save_path) / f"{trade_date}_{ticker}.json"
    return file_path


def save_attribution_snapshot(trade_date, ticker, name, holding_period,
                              attribution_output, save_path):
    snapshot = {
        "sample_id": f"SMP-{ticker}-{trade_date}",
        "trade_date": trade_date,
        "ticker": ticker,
        "name": name,
        "holding_period": holding_period,
        "created_at": datetime.now().isoformat(),
        "trader_attribution": attribution_output
    }
    Path(save_path).mkdir(parents=True, exist_ok=True)
    file_path = create_file(save_path, trade_date, ticker)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)

    return str(file_path)


def load_data(method, period):
    ### 需要进行标准化处理
    predict_data = pd.read_feather(
        os.path.join("records", "normal", str(method), "train_predict_data.feather"))
    regime_data = pd.read_feather(
        os.path.join("records", "normal", str(method), "train_regime_data.feather"))
    textuals_data = read_optional_text_data(
        os.path.join("records", "normal", str(method),
                     "textuals_data.feather"))
    returns_data = pd.read_feather(
        os.path.join("records", "normal", str(method), "train_returns_data.feather"))
    returns_data = returns_data[[
        'trade_date', 'code', "nxt1_ret_{0}h".format(period)
    ]]
    predict_data['trade_date'] = pd.to_datetime(predict_data['trade_date'])
    regime_data['trade_date'] = pd.to_datetime(regime_data['trade_date'])
    textuals_data['trade_date'] = pd.to_datetime(textuals_data['trade_date'])
    return predict_data, regime_data, textuals_data, returns_data


def load_foward(method, period):
    dir_path = Path(os.path.join(base_path, "prod", method, str(period)))
    snapshot_dict = {}
    for json_file in dir_path.glob("*.json"):
        date_str = json_file.stem.split("_")[0]
        with open(json_file, "r", encoding="utf-8") as f:
            snapshot = json.load(f)
            snapshot_dict[date_str] = snapshot
    return snapshot_dict


async def train(method, period, lookback=3, is_refresh=False):

    async def run_task(tasks):
        batch_results = await asyncio.gather(*tasks)
        for result in batch_results:
            if result.get('status') != 0:
                print("⚠️ [未保存输出] 请求或Schema校验失败，请查看上方错误；该条不写入快照。")
                continue
            save_attribution_snapshot(
                trade_date=result['output']['trade_time'],
                ticker=ticker,
                name=name,
                holding_period=holding_period,
                attribution_output=result['output'],
                save_path=save_path)

    snapshot_dict = load_foward(method=method, period=period)
    predict_data, regime_data, textuals_data, returns_data = await asyncio.to_thread(
        load_data, method=method, period=period)
    train_agent, train_thoughts, train_thoughts_name = await create_train_agent(
    )
    ## 日期交集
    dates = set(predict_data['trade_date']).intersection(
        regime_data['trade_date'])  # 修改：运行日期不依赖文本覆盖。
    dates = [d.strftime('%Y-%m-%d') for d in dates]
    dates.sort()
    #dates = dates[0:lookback + 5]

    ticker = "000852"
    name = '中证1000指数 (000852.SH / IM)'
    holding_period = "T+1开盘 ~ T+{}开盘".format(period + 1)
    semaphore = asyncio.Semaphore(4)
    json_structure = get_fewshot_template2(CaseMemoryReviewResult)
    tasks = []
    save_path = os.path.join(base_path, "attribution", str(method),
                             str(period))
    os.makedirs(save_path, exist_ok=True)
    for index, date in enumerate(dates):
        if index < lookback:
            continue
        # pdb.set_trace()
        # date = '2025-01-23'
        # index = dates.index(date)
        
        
        end_date = date
        start_date = dates[index - lookback]

        filename = create_file(save_path=save_path,
                               trade_date=end_date,
                               ticker=ticker)
        if (os.path.exists(filename) and not is_refresh):
            continue

        pdata = predict_data[(predict_data['trade_date'] >= start_date)
                             & (predict_data['trade_date'] <= end_date)]
        rdata = regime_data[(regime_data['trade_date'] >= start_date)
                            & (regime_data['trade_date'] <= end_date)]
        tdata = textuals_data[(textuals_data['trade_date'] >= start_date)
                              & (textuals_data['trade_date'] <= end_date)]

        predictive_str = PromptDataBuilder.build_predictive_signals(pdata)
        regime_str = PromptDataBuilder.build_regime_features(rdata)
        textual_str = PromptDataBuilder.build_textual_events(tdata)

        fwd_ret_val = returns_data[returns_data['trade_date'] == end_date][
            'nxt1_ret_{0}h'.format(period)].values[0]
        params = build_reviewer_params(
            trade_date=date,
            ticker=ticker,
            name=name,
            holding_period=holding_period,
            regime_str=regime_str,
            predictive_str=predictive_str,
            textual_str=textual_str,
            trader_output_dict=snapshot_dict[date]
            ['trader_prediction'],  # 上一步从 Trader 获得的 output dict
            feature_context=snapshot_dict[date].get("input_context", {}).get("feature_context"),
            fwd_ret=fwd_ret_val  # 真实结算收益率
        )
        params["json_structure"] = json_structure

        thought = train_thoughts[train_thoughts_name]
        thougths_cot = thought["cot"]
        prompt = f"""
            {thougths_cot}
            \n\n输出格式必须为:\n
            {{json_structure}}
            """

        tasks.append(
            generate_with_semaphore(trade_time=end_date,
                                    agent_instance=train_agent,
                                    semaphore=semaphore,
                                    human_message=prompt,
                                    params_dict=params,
                                    schema_cls=CaseMemoryReviewResult))
        if len(tasks) >= 1:
            await run_task(tasks)
            tasks = []

    if len(tasks) > 0:
        await run_task(tasks)

    # batch_results = await asyncio.gather(*tasks)
    # for result in batch_results:
    #     save_attribution_snapshot(trade_date=result['output']['trade_time'],
    #                               ticker=ticker,
    #                               name=name,
    #                               holding_period=holding_period,
    #                               attribution_output=result['output'],
    #                               save_path=save_path)


if __name__ == '__main__':
    method = 'train1'
    asyncio.run(train(method=method, period=3, lookback=3))
