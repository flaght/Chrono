import json
import pdb
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo


SETTLEMENT_VERSION = "open_t1_t4_log_v1"
SHANGHAI = ZoneInfo("Asia/Shanghai")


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



def settlement(snapshot):
    pdb.set_trace()
    print('-->')



if __name__ == '__main__':
    train_snapshots = load_train_predict(base_dirs="records/outofsam/train1/3")
    live_snapshots = load_live_predict(base_dirs="records/live/temp")
