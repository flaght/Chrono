"""C01 单元测试与回测冒烟测试共享的合成数据。"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import pandas as pd

from c01.config import CN_TZ
from c01.data import build_contract, contract_row

BASIC_COLUMNS = [
    "listDate",
    "symbol",
    "code",
    "exchangeCD",
    "contMultUnit",
    "minChgPriceNum",
    "contMultNum",
    "secShortName",
    "lastTradeDate",
    "tradeCommiNum",
    "tradeCommiUnit",
]


def basic_frame(symbol: str = "rb2605") -> pd.DataFrame:
    """与 ``fut_basic.feather`` 同列的合成合约定义（rb 螺纹钢口径）。"""
    return pd.DataFrame(
        [
            {
                "listDate": "2025-05-16",
                "symbol": symbol,
                "code": "RB",
                "exchangeCD": "XSGE",
                "contMultUnit": "吨/手",
                "minChgPriceNum": 1.0,
                "contMultNum": 10.0,
                "secShortName": "沪螺钢2605",
                "lastTradeDate": "2026-05-15",
                "tradeCommiNum": 0.01,
                "tradeCommiUnit": "%",
            },
        ],
        columns=BASIC_COLUMNS,
    )


def instrument(symbol: str = "rb2605"):
    return build_contract(contract_row(basic_frame(symbol), symbol))


def kline_frame(prices: list[float], day: str = "2026-01-05") -> pd.DataFrame:
    """09:00 起的连续一分钟 K 线；high/low 各扩 1 个最小变动价位。"""
    start = datetime.strptime(day, "%Y-%m-%d").replace(hour=9, minute=0, tzinfo=CN_TZ)
    rows = []
    for index, price in enumerate(prices):
        moment = start + timedelta(minutes=index)
        rows.append(
            {
                "datetime": moment.strftime("%Y-%m-%d %H:%M:%S"),
                "open": price,
                "high": price + 1,
                "low": price - 1,
                "close": price,
                "volume": 100.0,
            },
        )
    return pd.DataFrame(rows)


def wave_prices(count: int, base: float = 3000.0, amplitude: float = 20.0) -> list[float]:
    """确定性的正弦价格序列，便于在短样本里制造多次 EMA 交叉。"""
    return [base + round(amplitude * math.sin(index / 8.0)) for index in range(count)]