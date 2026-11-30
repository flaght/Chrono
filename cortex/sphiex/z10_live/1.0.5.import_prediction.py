import os, pdb, pytz, json, re, math
from datetime import datetime
from datetime import date
import pandas as pd
from kdutils.dolphindb1 import DolphinDBAdapter
from kdutils.macro import base_path

from dotenv import load_dotenv

load_dotenv()

data_client = DolphinDBAdapter(uri=os.environ['DDB_URL'])

MAIN_SCHEMA = {
    "date": "DATE",
    "Code": "SYMBOL",
    "sample_id": "STRING",
    "direction": "STRING",
    "confidence": "DOUBLE",
    "holding_period": "STRING",
    "dominant_regime": "STRING",
    "invalid_conditions_text": "STRING",
    "raw_json": "STRING",
}
LOGIC_SCHEMA = {
    "date": "DATE",
    "Code": "SYMBOL",
    "sample_id": "STRING",
    "logic_no": "INT",
    "feature": "STRING",
    "feature_layer": "STRING",
    "observation": "STRING",
    "inference": "STRING",
}


def text_field(value, field, required=False):
    if not isinstance(value, str) or (required and not value.strip()):
        raise ValueError(f"{field} 必须为{'非空' if required else ''}字符串")
    return value


def reject_constant(value):
    raise ValueError(f"JSON 不支持非有限数值 {value}")


def build_rows(data):
    """Map one snapshot to the user's exact column names/order; preserve source."""
    if not isinstance(data, dict):
        raise ValueError("JSON 顶层必须为单份预测对象")
    day_text = text_field(data.get("trade_date"), "trade_date", required=True)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day_text):
        raise ValueError("trade_date 必须为 YYYY-MM-DD")
    day = date.fromisoformat(day_text).isoformat()
    code = text_field(data.get("ticker"), "ticker", required=True)
    sample_id = text_field(data.get("sample_id"), "sample_id", required=True)
    prediction = data.get("trader_prediction")
    if not isinstance(prediction, dict):
        raise ValueError("trader_prediction 必须为对象")
    direction = prediction.get("predict_direction")
    if direction not in {"UP", "DOWN", "FLAT"}:
        raise ValueError("predict_direction 必须为 UP、DOWN 或 FLAT")
    confidence = prediction.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence,
                                                      (int, float)):
        raise ValueError("confidence 必须为 [0, 1] 内的数值")
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("confidence 必须为 [0, 1] 内的有限数值")
    conditions = prediction.get("invalid_conditions", [])
    if not isinstance(conditions, list):
        raise ValueError("invalid_conditions 必须为字符串数组")
    condition_text = "\n\n".join(
        f"{i}. {text_field(item, 'invalid_conditions')}"
        for i, item in enumerate(conditions, 1))
    main_row = {
        "date":
        day,
        "Code":
        code,
        "sample_id":
        sample_id,
        "direction":
        direction,
        "confidence":
        float(confidence),
        "holding_period":
        text_field(data.get("holding_period"), "holding_period",
                   required=True),
        "dominant_regime":
        text_field(prediction.get("dominant_regime", ""), "dominant_regime"),
        "invalid_conditions_text":
        condition_text,
        # Full JSON preserves inputs, used memories, original status and other fields.
        "raw_json":
        json.dumps(data, ensure_ascii=False, allow_nan=False)
    }
    items = prediction.get("predict_logic", [])
    if not isinstance(items, list):
        raise ValueError("predict_logic 必须为对象数组")
    logic_rows = []
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"predict_logic 第 {i} 条必须为对象")
        logic_rows.append({
            "date": day,
            "Code": code,
            "sample_id": sample_id,
            "logic_no": i,
            **{
                key: text_field(item.get(key, ""), f"predict_logic[{i}].{key}")
                for key in ("feature", "feature_layer", "observation", "inference")
            },
        })
    return main_row, logic_rows


def _run(date):
    pdb.set_trace()
    filename = os.path.join(base_path, "live", "temp", date, "predict",
                            "{0}_000852.json".format(date))
    with open(filename, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
        main_row, logic_rows = build_rows(snapshot)
    return main_row, logic_rows

def run(dates):
    main_list = []
    logic_list = []
    for date in dates:
        pdb.set_trace()
        date1 = date.strftime('%Y-%m-%d')
        main_row, logic_rows = _run(date1)
        main_list.append(main_row)
        logic_list += (logic_rows)
    main_data = pd.DataFrame(main_list)
    logic_data = pd.DataFrame(logic_list)
    data_client.refresh_data(method='full',
                             table_name='sphiex_main',
                             db_name='metrics_daily',
                             total_data=main_data)
    data_client.refresh_data(method='full',
                             table_name='sphiex_logic',
                             db_name='metrics_daily',
                             total_data=logic_data)
    

if __name__ == '__main__':
    from ultron.tradingday import *
    begin_date = advanceDateByCalendar(
        'china.sse', datetime.now(pytz.timezone('Asia/Shanghai')),
        '-2b').strftime('%Y-%m-%d')
    end_date = advanceDateByCalendar(
        'china.sse', datetime.now(pytz.timezone('Asia/Shanghai')),
        '-1b').strftime('%Y-%m-%d')
    dates = makeSchedule(begin_date, end_date, '1b', 'china.sse',
                         BizDayConventions.Preceding)
    pdb.set_trace()
    run(dates=dates)

    
