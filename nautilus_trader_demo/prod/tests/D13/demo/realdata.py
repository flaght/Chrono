"""CTP feather 真实数据 → D13 的 NT 输入（合约、交易日历、昨日统计、分钟 Bar）。

数据位置（默认）：

    /workspace/data/temp_bomber1/ctp/role/fut_basic.feather      合约定义
    /workspace/data/temp_bomber1/ctp/daily/fut/<date>.feather    日频统计
    /workspace/data/temp_bomber1/ctp/kline/fut/<YYYYMMDD>/<symbol>_<YYYYMMDD>.feather

本层只做字段映射与时间口径转换，不改写 D13 规则：

- 合约：上市日 00:00、最后交易日 15:00（北京时间）；最小变动价位决定价格精度，
  乘数取 ``contMultNum``；``fut_basic`` 的 ``X`` 前缀交易所映射为 NT venue。
- 交易日历：日频文件集合即交易日；``effective_ns`` 取 D 日 08:30（日盘前），
  ``previous_close_ns`` 取 P 日 15:00，``available_ns`` 取 P 日 16:00（结算资料可用）。
- 分钟 Bar：只取日盘 09:00—15:00，``ts_event`` 取 Bar 结束时刻；
  夜盘归属交易日的约定不在本例范围。
"""

from __future__ import annotations

import json
import os
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.instruments import FuturesContract
from nautilus_trader.model.objects import Price, Quantity

DATA_DIR = Path(os.environ.get("D13_CTP_DIR", "/workspace/data/temp_bomber1/ctp"))
BASIC_FILE = DATA_DIR / "role" / "fut_basic.feather"
DAILY_DIR = DATA_DIR / "daily" / "fut"
KLINE_DIR = DATA_DIR / "kline" / "fut"
LEGACY_ROLES_FILE = DATA_DIR / "role" / "fut_contract.feather"

CTP_VENUES = {
    "XSGE": "SHFE",
    "XDCE": "DCE",
    "XZCE": "CZCE",
    "CCFX": "CFFEX",
    "XGFE": "GFEX",
    "XSIE": "INE",
}
INDEX_PRODUCTS = {"IF", "IH", "IC", "IM"}
CN_TZ = timezone(timedelta(hours=8))


def ts_ns(day, hour=0, minute=0):
    """北京时间的交易日时刻 → UNIX 纳秒；``day`` 支持文本或日期对象。"""
    if isinstance(day, str):
        day = datetime.strptime(day, "%Y-%m-%d")
    moment = day.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return int(moment.replace(tzinfo=CN_TZ).timestamp() * 1_000_000_000)


def iso_utc(day, hour=0, minute=0):
    """北京时间的交易日时刻 → 供 NT 配置使用的 UTC ISO-8601 文本。"""
    moment = datetime.fromtimestamp(ts_ns(day, hour, minute) / 1_000_000_000, tz=timezone.utc)
    return moment.isoformat().replace("+00:00", "Z")


def ns_to_text(value):
    """UNIX 纳秒 → 北京时间 ``YYYY-MM-DD HH:MM`` 文本。"""
    return datetime.fromtimestamp(value / 1_000_000_000, tz=CN_TZ).strftime("%Y-%m-%d %H:%M")


def trading_days(daily_dir=DAILY_DIR):
    """按日频文件名返回交易日升序列表。"""
    return sorted(path.stem for path in Path(daily_dir).glob("*.feather"))


def previous_trade_date(days, trade_date):
    """返回 ``trade_date`` 的上一交易日；首日没有上一交易日时抛出。"""
    index = days.index(trade_date)
    if index == 0:
        raise ValueError(f"{trade_date} 之前没有交易日，无法给出上一交易日")
    return days[index - 1]


def load_basic(path=BASIC_FILE):
    """读取 ``fut_basic.feather``（合约定义）。"""
    return pd.read_feather(path)


def venue_of(exchange_cd):
    """``fut_basic.exchangeCD`` → NT venue 文本。"""
    try:
        return CTP_VENUES[str(exchange_cd)]
    except KeyError as exc:
        raise ValueError(f"未知交易所代码：{exchange_cd!r}") from exc


def build_contracts(basic, product):
    """把 ``fut_basic`` 中某品种的全部合约转成 NT ``FuturesContract``。"""
    rows = basic[basic["code"] == product]
    if rows.empty:
        raise ValueError(f"fut_basic 中没有品种 {product}")
    contracts = []
    for row in rows.itertuples():
        venue = venue_of(row.exchangeCD)
        increment = _plain(row.minChgPriceNum)
        precision = max(0, -Decimal(increment).as_tuple().exponent)
        contracts.append(
            FuturesContract.from_dict(
                {
                    "id": f"{row.symbol}.{venue}",
                    "raw_symbol": row.symbol,
                    "asset_class": "INDEX" if product in INDEX_PRODUCTS else "COMMODITY",
                    "currency": "CNY",
                    "price_precision": precision,
                    "price_increment": increment,
                    "multiplier": _plain(row.contMultNum),
                    "lot_size": "1",
                    "underlying": product,
                    "activation_ns": ts_ns(row.listDate),
                    "expiration_ns": ts_ns(row.lastTradeDate, 15),
                    "ts_event": 0,
                    "ts_init": 0,
                    "margin_init": "0.1",
                    "margin_maint": "0.1",
                    "maker_fee": "0",
                    "taker_fee": "0",
                    "exchange": venue,
                },
            ),
        )
    return contracts


def build_schedule(days, start, end):
    """区间内每个交易日一条日历记录（D 日 08:30 生效）。"""
    schedule = []
    for trade_date in (day for day in days if start <= day <= end):
        previous = previous_trade_date(days, trade_date)
        schedule.append(
            {
                "trade_date": trade_date,
                "previous_trade_date": previous,
                "previous_close_ns": ts_ns(previous, 15),
                "effective_ns": ts_ns(trade_date, 8, 30),
            },
        )
    return schedule


def build_reference(product, trade_date, venue):
    """某一交易日的日频统计 → D13 昨日统计对象（整数手）。"""
    frame = pd.read_feather(DAILY_DIR / f"{trade_date}.feather")
    rows = frame[frame["contractObject"] == product]
    return {
        "source_trade_date": trade_date,
        "available_ns": ts_ns(trade_date, 16),
        "rows": [
            {
                "instrument_id": f"{row.code}.{venue}",
                "volume": int(row.turnoverVol),
                "open_interest": int(row.openInt),
            }
            for row in rows.itertuples()
        ],
    }


def daily_closes(product, trade_date):
    """某一交易日各合约收盘价 ``{symbol: Decimal}``。"""
    frame = pd.read_feather(DAILY_DIR / f"{trade_date}.feather")
    rows = frame[frame["contractObject"] == product]
    return {row.code: Decimal(str(row.closePrice)) for row in rows.itertuples()}


def write_file_inputs(root, schedule, references):
    """把交易日历与昨日统计写成 D13 约定的 JSON 文件，返回 ``(文件, 目录)``。"""
    root = Path(root)
    reference_dir = root / "daily_stats"
    reference_dir.mkdir(parents=True, exist_ok=True)
    schedule_file = root / "trading_calendar.json"
    schedule_file.write_text(
        json.dumps(schedule, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for reference in references:
        path = reference_dir / f"{reference['source_trade_date']}.json"
        path.write_text(json.dumps(reference, ensure_ascii=False, indent=2), encoding="utf-8")
    return schedule_file, reference_dir


def load_minute_bars(trading_day, symbol, venue, price_precision, day_session_only=True):
    """读取某交易日某合约的分钟 Bar（``trading_day`` 形如 ``20260402``）。"""
    path = KLINE_DIR / trading_day / f"{symbol}_{trading_day}.feather"
    frame = pd.read_feather(path)
    bar_type = BarType.from_str(f"{symbol}.{venue}-1-MINUTE-LAST-EXTERNAL")
    bars = []
    for row in frame.itertuples():
        moment = datetime.strptime(row.datetime, "%Y-%m-%d %H:%M:%S")
        if day_session_only and not (time(9, 0) <= moment.time() <= time(15, 0)):
            continue
        ts_event = int(moment.replace(tzinfo=CN_TZ).timestamp() * 1_000_000_000)
        bars.append(
            Bar(
                bar_type=bar_type,
                open=Price(float(row.open), price_precision),
                high=Price(float(row.high), price_precision),
                low=Price(float(row.low), price_precision),
                close=Price(float(row.close), price_precision),
                volume=Quantity.from_int(int(row.volume)),
                ts_event=ts_event,
                ts_init=ts_event,
            ),
        )
    return bars


def legacy_roles(product, start, end, path=LEGACY_ROLES_FILE):
    """旧版 ``fut_contract.feather`` 的角色输出，键为交易日文本。"""
    frame = pd.read_feather(path)
    frame["trade_date"] = frame["trade_date"].dt.strftime("%Y-%m-%d")
    frame = frame[frame["code"] == product]
    frame = frame[(frame["trade_date"] >= start) & (frame["trade_date"] <= end)]
    return {
        row.trade_date: {
            "recent": row.recent,
            "main": row.main,
            "second": row.second,
            "far": row.far,
        }
        for row in frame.itertuples()
    }


def _plain(value):
    """``300.0`` → ``"300"``、``0.2`` → ``"0.2"`` 这样的无多余零文本。"""
    return format(Decimal(str(value)).normalize(), "f")