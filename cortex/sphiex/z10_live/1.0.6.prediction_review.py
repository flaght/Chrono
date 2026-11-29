import json
import pdb
from datetime import date, datetime, time
from pathlib import Path
from alphacopilot.calendars.api import advanceDateByCalendar
from lib.rets001 import fetch_spot_daily, create_chg, create_yields


def _load_predict(base_dirs, pattern):
    directory = Path(base_dirs)
    if not directory.exists():
        raise FileNotFoundError(f"预测结果目录不存在: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"预测结果路径不是目录: {directory}")

    snapshots = []
    for filename in sorted(directory.glob(pattern)):
        if not filename.is_file():
            continue
        with filename.open("r", encoding="utf-8") as stream:
            try:
                snapshot = json.load(stream)
            except json.JSONDecodeError as exc:
                raise ValueError(f"预测结果 JSON 解析失败: {filename}: {exc}") from exc
        if not isinstance(snapshot, dict):
            raise ValueError(f"预测结果 JSON 顶层必须为对象: {filename}")
        snapshots.append(snapshot)
    return snapshots


def load_data(begin_date, end_date, code, max_window):
    start_date = advanceDateByCalendar('china.sse', begin_date, '-4b')
    end_date1 = advanceDateByCalendar('china.sse', end_date,
                                      '{0}b'.format(max_window))
    market_data = fetch_spot_daily(begin_date=start_date.strftime('%Y-%m-%d'),
                                   end_date=end_date1.strftime('%Y-%m-%d'),
                                   code=code)
    return market_data.sort_values(by=['trade_date'])


def load_train_predict(base_dirs):
    """加载样本外目录（如 records/outofsam/train1/3）下的 *.json。

    base_dirs 为目录路径（字符串或 Path）。按文件名排序返回原始对象列表，
    保留嵌套字段；空目录返回 []，不递归读取其他周期目录。
    """
    return _load_predict(base_dirs, "*.json")


def load_live_predict(base_dirs):
    """加载实盘根目录（如 records/live/temp）下 日期/predict/*.json。

    base_dirs 为目录路径（字符串或 Path）。按日期目录和文件名排序返回
    原始对象列表，保留嵌套字段；无预测文件的日期自动跳过，空目录返回 []。
    """
    return _load_predict(base_dirs, "????-??-??/predict/*.json")
    

def create_returns(snapshots, horizon=3):
    max_date = '1990-01-01'
    min_date = '2990-01-01'
    for snapshot in snapshots:
        max_date = max(max_date, snapshot['trade_date'])
        min_date = min(min_date, snapshot['trade_date'])
    market_data = load_data(begin_date=min_date,
                            end_date=max_date,
                            code='000852',
                            max_window=10)
    
    chg_data = create_chg(market_data=market_data, name='close')
    return_data = create_yields(data=chg_data.copy(), horizon=horizon)
    return_data = return_data.reset_index()
    return_data = return_data[(return_data['trade_date'] >= min_date)
                              & (return_data['trade_date'] <= max_date)]

    return return_data

def settlement(snapshots):
    returns_data = create_returns(snapshots=snapshots)
    pdb.set_trace()
    print()

if __name__ == '__main__':
    train_snapshots = load_train_predict(base_dirs="records/outofsam/train1/3")
    live_snapshots = load_live_predict(base_dirs="records/live/temp")
    settlement(snapshots=train_snapshots)
