"""F02：fut_contract 期限结构 → 逐日腿集合。

研究级直接用结构表逐日角色（确定性、无前视捷径）；正式路径由 D13 四角色规则函数替换。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

STRUCTURE_PATH = Path("/workspace/data/temp_bomber1/ctp/role/fut_contract.feather")
ROLES = ("main", "second")


@dataclass(frozen=True)
class DayLegs:
    """某交易日应到齐的活跃腿（默认 main + second，去空）。"""

    day: date
    product: str
    contracts: tuple[str, ...]

    @property
    def key(self) -> str:
        return self.day.strftime("%Y%m%d")

    @property
    def label(self) -> str:
        return ",".join(self.contracts)


def series(product: str, start: str, end: str, roles: tuple[str, ...] = ROLES) -> list[DayLegs]:
    """按交易日区间取逐日腿集合（YYYYMMDD 起止，含端点）。"""
    frame = pd.read_feather(STRUCTURE_PATH)
    frame["day"] = pd.to_datetime(frame.trade_date).dt.date
    for column in ("code", *roles):
        frame[column] = frame[column].astype(str).str.upper()
    rows = frame[
        (frame.code == product.upper())
        & (frame.day >= _parse(start))
        & (frame.day <= _parse(end))
    ].sort_values("day")
    # 20 只对 close 以外的字段做结果构建；空角色（如无 second）不进入腿集合。
    return [
        DayLegs(
            row.day,
            product.upper(),
            tuple(c for c in (getattr(row, role) for role in roles) if c),
        )
        for row in rows.itertuples(index=False)
    ]


def active_contracts(days: list[DayLegs]) -> list[str]:
    """区间内出现过的全部合约（装配与加载用）。"""
    return sorted({contract for day in days for contract in day.contracts})


def _parse(text: str) -> date:
    return date(int(text[:4]), int(text[4:6]), int(text[6:]))