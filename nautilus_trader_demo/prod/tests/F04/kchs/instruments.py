"""参考数据：fut_basic 合约规格、fut_contract 期限结构、universe 解析。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd

from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.enums import AssetClass
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import Symbol
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.instruments import FuturesContract
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from .config import BacktestConfig
from .config import parse_day

ROLES = ("main", "second", "far", "recent")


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
    """fut_contract.feather：按 (交易日, 品种) 查询 main/second/far/recent。"""

    def __init__(self, path: str | Path):
        frame = pd.read_feather(path)
        frame["day"] = pd.to_datetime(frame.trade_date).dt.date
        for column in ("code", *ROLES):
            frame[column] = frame[column].astype(str).str.upper()
        self._frame = frame.sort_values("day")

    def at(self, day, product) -> Structure:
        day = parse_day(day)
        rows = self._frame[
            (self._frame.day == day) & (self._frame.code == product.upper())
        ]
        if len(rows) != 1:
            raise ValueError(f"期限结构缺失或重复: {day} {product} rows={len(rows)}")
        row = rows.iloc[0]
        return Structure(
            day,
            row["code"],
            row["main"],
            row["second"],
            row["far"],
            row["recent"],
        )

    def series(self, product, start, end) -> list[Structure]:
        rows = self._frame[self._frame.code == product.upper()]
        rows = rows[(rows.day >= parse_day(start)) & (rows.day <= parse_day(end))]
        return [
            Structure(
                row.day,
                row.code,
                row.main,
                row.second,
                row.far,
                row.recent,
            )
            for row in rows.itertuples(index=False)
        ]


@dataclass(frozen=True)
class ProductLegs:
    """某交易日应到齐的产品与合约（多品种 universe）。"""

    day: date
    legs: tuple[tuple[str, str], ...]  # ((product, contract), ...)

    @property
    def key(self) -> str:
        return self.day.strftime("%Y%m%d")

    @property
    def contracts(self) -> tuple[str, ...]:
        return tuple(contract for _, contract in self.legs)


def series_multi(
    structure: StructureTable,
    products: tuple[str, ...],
    roles: tuple[str, ...],
    start,
    end,
) -> list[ProductLegs]:
    """多品种逐日腿集合：按 products/roles 顺序展开，缺产品当日跳过。"""
    tables = {
        product.upper(): {
            row.trade_date: row for row in structure.series(product, start, end)
        }
        for product in products
    }
    days = sorted(set().union(*(set(table) for table in tables.values())))
    result = []
    for day in days:
        legs = []
        for product, table in tables.items():
            row = table.get(day)
            if row is None:
                continue
            for role in roles:
                contract = row.contract(role)
                if contract:
                    legs.append((product, contract))
        result.append(ProductLegs(day, tuple(legs)))
    return result


def dates_by_contract(day_legs: list[ProductLegs]) -> dict[str, frozenset[date]]:
    """合约 → 应加载日期集合（避免加载非角色期行情）。"""
    dates: dict[str, set[date]] = {}
    for row in day_legs:
        for contract in row.contracts:
            dates.setdefault(contract, set()).add(row.day)
    return {contract: frozenset(days) for contract, days in dates.items()}


def load_basic(path: str | Path) -> pd.DataFrame:
    basic = pd.read_feather(path)
    basic["symbol"] = basic.symbol.astype(str).str.upper()
    basic["code"] = basic.code.astype(str).str.upper()
    basic["listDate"] = pd.to_datetime(basic.listDate)
    basic["lastTradeDate"] = pd.to_datetime(basic.lastTradeDate)
    return basic.set_index("symbol")


def load_structure(path: str | Path) -> StructureTable:
    return StructureTable(path)


def resolve_legs(
    config: BacktestConfig,
    structure: StructureTable,
    start_day,
    end_day,
) -> tuple[list[ProductLegs], dict[str, frozenset[date]] | None]:
    """解析 universe：products×roles → 逐日腿；all/explicit 返回整段加载。"""
    universe = config.universe
    if universe.contracts or universe.roles == ("all",):
        return [], None
    day_legs = series_multi(
        structure,
        universe.products,
        universe.roles,
        start_day,
        end_day,
    )
    if not day_legs:
        raise ValueError(
            f"期限结构没有 {universe.products} {universe.roles} {start_day}..{end_day}",
        )
    return day_legs, dates_by_contract(day_legs)


def all_contracts(
    basic: pd.DataFrame,
    products: tuple[str, ...],
    day,
) -> tuple[str, ...]:
    """all：start 日各品种有效合约（固定集合，整段加载）。"""
    stamp = pd.Timestamp(parse_day(day))
    active = basic[
        basic.code.isin(products)
        & (basic.listDate <= stamp)
        & (basic.lastTradeDate >= stamp)
    ]
    contracts = tuple(sorted(active.index.astype(str).str.upper()))
    if not contracts:
        raise ValueError(f"fut_basic 没有 {products} 在 {day} 的有效合约")
    return contracts


def _check_basic(contracts: tuple[str, ...], basic: pd.DataFrame) -> None:
    missing = [item for item in contracts if item not in basic.index]
    if missing:
        raise ValueError(f"fut_basic 缺少合约: {missing}")


def build_instruments(
    contracts: tuple[str, ...] | list[str],
    basic: pd.DataFrame,
    venue: str = "CCFX",
) -> list[FuturesContract]:
    _check_basic(tuple(contracts), basic)
    return [_build_instrument(contract, basic.loc[contract], venue) for contract in contracts]


def _build_instrument(contract: str, row, venue: str) -> FuturesContract:
    root = "".join(ch for ch in contract if ch.isalpha())
    increment = Decimal(str(row.minChgPriceNum))
    precision = max(0, -increment.as_tuple().exponent)
    expiration = pd.Timestamp(row.lastTradeDate)
    if expiration.tzinfo is None:
        expiration = expiration.tz_localize("UTC")

    return FuturesContract(
        instrument_id=InstrumentId(Symbol(contract), Venue(venue)),
        raw_symbol=Symbol(contract),
        asset_class=_asset_class(root),
        currency=CNY,
        price_precision=precision,
        price_increment=Price(increment, precision),
        multiplier=Quantity.from_int(int(row.contMultNum)),
        lot_size=Quantity.from_int(1),
        underlying=root,
        activation_ns=0,
        expiration_ns=expiration.value,
        margin_init=Decimal("0.1"),
        margin_maint=Decimal("0.1"),
        maker_fee=Decimal("0.000023"),
        taker_fee=Decimal("0.000023"),
        ts_event=0,
        ts_init=0,
    )


def _asset_class(root: str) -> AssetClass:
    if root in {"IH", "IF", "IC", "IM"}:
        return AssetClass.INDEX
    if root in {"T", "TF", "TS", "TL"}:
        return AssetClass.DEBT
    return AssetClass.COMMODITY


def format_instrument_specs(instruments: list[FuturesContract]) -> list[str]:
    return [
        f"{instrument.id} multiplier={instrument.multiplier} "
        f"tick={instrument.price_increment} expiry_ns={instrument.expiration_ns}"
        for instrument in instruments
    ]