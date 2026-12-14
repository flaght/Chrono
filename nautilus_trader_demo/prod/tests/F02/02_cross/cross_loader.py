"""F02 场景2：IM/IF/IH/IC 四品种主连加载 + 复权因子索引（复用 01_multi）。

结构表 main 角色逐日主连（无前视）；``pcr_cumfactor`` 后复权累计因子只用于
信号层收益率（换月拼接），撮合仍用原始价（与场景1 一致）。
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from dataclasses import field
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_multi"))

from multi_loader import DATA_DIR  # noqa: E402
from multi_loader import build_instrument  # noqa: E402
from multi_loader import load_file  # noqa: E402
from universe import STRUCTURE_PATH  # noqa: E402

FACTOR_PATH = Path("/workspace/data/temp_bomber1/ctp/role/fut_adjustment_factors.feather")
PRODUCTS = ("IM", "IF", "IH", "IC")


@dataclass(frozen=True)
class CrossDay:
    """某交易日四品种应到齐的主连腿。"""

    day: date
    legs: tuple[tuple[str, str], ...]  # ((product, contract), ...)

    @property
    def key(self) -> str:
        return self.day.strftime("%Y%m%d")

    @property
    def contracts(self) -> tuple[str, ...]:
        return tuple(contract for _, contract in self.legs)


@dataclass
class CrossLoad:
    bars: dict[str, list] = field(default_factory=dict)
    instruments: dict[str, object] = field(default_factory=dict)
    elapsed: float = 0.0

    @property
    def total_bars(self) -> int:
        return sum(len(items) for items in self.bars.values())


def cross_days(product_list: tuple[str, ...], start: str, end: str) -> list[CrossDay]:
    """结构表 main 角色 → 逐日主连（品种顺序固定，缺失品种当日跳过）。"""
    frame = pd.read_feather(STRUCTURE_PATH)
    frame["day"] = pd.to_datetime(frame.trade_date).dt.date
    frame["code"] = frame.code.astype(str).str.upper()
    frame["main"] = frame["main"].astype(str).str.upper()
    rows = frame[
        frame.code.isin(product_list)
        & (frame.day >= _parse(start))
        & (frame.day <= _parse(end))
    ]
    by_day: dict[date, dict[str, str]] = {}
    for row in rows.itertuples(index=False):
        by_day.setdefault(row.day, {})[row.code] = row.main
    return [
        CrossDay(day, tuple((p, by_day[day][p]) for p in product_list if p in by_day[day]))
        for day in sorted(by_day)
    ]


def cum_factors(
    product_list: tuple[str, ...],
    day_keys: list[str],
) -> dict[str, dict[str, float]]:
    """(code, day) → pcr_cumfactor（后复权累计因子），按交易日 as-of 前向填充。

    因子表存在缺日（如 20250522、20250527），缺失日沿用最近一条因子。
    """
    frame = pd.read_feather(FACTOR_PATH)
    frame["day"] = pd.to_datetime(frame.trade_date).dt.strftime("%Y%m%d")
    frame["code"] = frame.code.astype(str).str.upper()
    rows = frame[
        frame.code.isin(product_list)
        & (frame.day >= day_keys[0])
        & (frame.day <= day_keys[-1])
    ].drop_duplicates(["code", "day"], keep="last")
    result: dict[str, dict[str, float]] = {}
    for product in product_list:
        series = (
            rows[rows.code == product]
            .sort_values("day")
            .set_index("day")["pcr_cumfactor"]
        )
        result[product] = dict(series.reindex(day_keys).ffill())
    return result


def load_cross(days: list[CrossDay]) -> CrossLoad:
    """逐日读取四品种主连 feather（文件缺失自然抛异常）。"""
    started = time.perf_counter()
    result = CrossLoad()
    for day in days:
        for contract in day.contracts:
            if contract not in result.instruments:
                result.instruments[contract] = build_instrument(contract)
            path = DATA_DIR / day.key / f"{contract}_{day.key}.feather"
            result.bars.setdefault(contract, []).extend(
                load_file(path, result.instruments[contract]),
            )
    result.elapsed = time.perf_counter() - started
    return result


def _parse(text: str) -> date:
    return date(int(text[:4]), int(text[4:6]), int(text[6:]))
