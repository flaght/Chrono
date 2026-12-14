"""期限结构：读取 fut_contract.feather，按交易日返回 main/second/far/recent。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

ROLES = ("main", "second", "far", "recent")


def parse_day(value: str | date) -> date:
    text = str(value)
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:]))
    return pd.Timestamp(value).date()


@dataclass(frozen=True)
class Structure:
    trade_date: date
    product: str
    main: str
    second: str
    far: str
    recent: str

    def contract(self, role: str) -> str:
        if role not in ROLES:
            raise ValueError(f"未知期限结构角色: {role}")
        return getattr(self, role)


class StructureTable:
    """一次读入 fut_contract，按 (交易日, 品种) 查询。"""

    def __init__(self, path: str | Path):
        frame = pd.read_feather(path)
        frame["day"] = pd.to_datetime(frame.trade_date).dt.date
        for column in ("code", *ROLES):
            frame[column] = frame[column].astype(str).str.upper()
        self._frame = frame.sort_values("day")

    def on(self, day, product) -> Structure:
        day = parse_day(day)
        rows = self._frame[(self._frame.day == day) & (self._frame.code == product.upper())]
        if len(rows) != 1:
            raise ValueError(f"期限结构缺失或重复: {day} {product} rows={len(rows)}")
        row = rows.iloc[0]
        return Structure(day, row["code"], row["main"], row["second"], row["far"], row["recent"])

    def series(self, product, start=None, end=None) -> list[Structure]:
        rows = self._frame[self._frame.code == product.upper()]
        if start is not None:
            rows = rows[rows.day >= parse_day(start)]
        if end is not None:
            rows = rows[rows.day <= parse_day(end)]
        return [Structure(r.day, r.code, r.main, r.second, r.far, r.recent)
                for r in rows.itertuples(index=False)]