"""演示资料：读取 ``example_data`` 下的文件适配结果。

文件内容与 D13 文档的接线示例一致：完整 NT 合约定义、交易日历、昨日统计
``<previous_trade_date>.json``、复权参考价。演示只做装配，不另建数据平台。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.objects import Price, Quantity

from futures_term import FuturesTermActor, load_contracts, load_reference_prices, load_schedule

DATA_DIR = Path(__file__).resolve().parent.parent / "example_data"
CONTRACTS_FILE = DATA_DIR / "contracts.json"
SCHEDULE_FILE = DATA_DIR / "commodity_sessions.json"
REFERENCE_DIR = DATA_DIR / "daily_stats"
REFERENCE_PRICES_FILE = DATA_DIR / "reference_prices.json"


def iso_to_datetime(value):
    """把带 ``Z`` 的 ISO-8601 文本转为 UTC ``datetime``。"""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def iso_to_ns(value):
    """把带 ``Z`` 的 ISO-8601 文本转为 UNIX 纳秒时间戳。"""
    return int(iso_to_datetime(value).timestamp() * 1_000_000_000)


def load_example_contracts():
    return load_contracts(CONTRACTS_FILE)


def load_example_schedule():
    return load_schedule(SCHEDULE_FILE)


def load_example_reference_prices():
    return load_reference_prices(REFERENCE_PRICES_FILE)


def make_example_actor():
    return FuturesTermActor(
        venue="SHFE",
        product="RB",
        kind="commodity",
        schedule_file=SCHEDULE_FILE,
        reference_dir=REFERENCE_DIR,
        commodity_metric="open_interest",
    )


def make_minute_bar(instrument_id, ts_ns, close):
    """构造一根真实合约的外部一分钟 Bar。"""
    bar_type = BarType.from_str(f"{instrument_id}-1-MINUTE-LAST-EXTERNAL")
    price = Price.from_str(str(close))
    return Bar(
        bar_type,
        price,
        price,
        price,
        price,
        Quantity.from_int(1),
        ts_ns,
        ts_ns,
    )


def make_clock_bars():
    """三个交易日各一根 Bar，用于推进回测时钟并触发角色边界。"""
    return [
        make_minute_bar("RB2701.SHFE", 1796604960000000000, 3450),
        make_minute_bar("RB2701.SHFE", 1796691360000000000, 3450),
        make_minute_bar("RB2701.SHFE", 1796777760000000000, 3450),
    ]