"""复权因子：文件加载与「期限结构 + 日行情」换算两种来源。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd

from daily_bars import DailyBars
from structure import Structure, parse_day


@dataclass(frozen=True)
class Factor:
    trade_date: date
    product: str
    symbol: str
    pcr: Decimal
    cumulative: Decimal
    source: str


class FactorFile:
    """fut_adjustment_factors 旧格式（仅一条链），按品种与日期 as-of 取最后一行。"""

    def __init__(self, path: str | Path):
        frame = pd.read_feather(path)
        frame["day"] = pd.to_datetime(frame.trade_date).dt.date
        frame["code"] = frame.code.astype(str).str.upper()
        frame["symbol"] = frame.symbol.astype(str).str.upper()
        self._frame = frame.sort_values("day")

    def asof(self, product, day) -> Factor:
        day = parse_day(day)
        rows = self._frame[(self._frame.code == product.upper()) & (self._frame.day <= day)]
        if rows.empty:
            raise ValueError(f"复权因子缺失: {product} <= {day}")
        row = rows.iloc[-1]
        return Factor(row["day"], row["code"], row["symbol"],
                      Decimal(str(row["pcr_factor"])), Decimal(str(row["pcr_cumfactor"])), "file")

    def series(self, product, start=None, end=None) -> list[Factor]:
        rows = self._frame[self._frame.code == product.upper()]
        if start is not None:
            rows = rows[rows.day >= parse_day(start)]
        if end is not None:
            rows = rows[rows.day <= parse_day(end)]
        return [Factor(r.day, r.code, r.symbol, Decimal(str(r.pcr_factor)),
                       Decimal(str(r.pcr_cumfactor)), "file")
                for r in rows.itertuples(index=False)]


def compute_factors(structures: list[Structure], closes: DailyBars, roll: str = "recent") -> list[Factor]:
    """按角色合约链与日收盘换算累计因子：首日 cum=1，换月日 cum *= 旧合约收盘 / 新合约收盘。"""
    result: list[Factor] = []
    cumulative = Decimal(1)
    pcr = Decimal(1)
    previous: Structure | None = None
    for current in structures:
        contract = current.contract(roll)
        if previous is not None:
            old = previous.contract(roll)
            if contract != old:
                anchor = previous.trade_date
                pcr = closes.close(anchor, old) / closes.close(anchor, contract)
                cumulative *= pcr
        result.append(Factor(current.trade_date, current.product, contract, pcr, cumulative, f"calc:{roll}"))
        previous = current
    return result