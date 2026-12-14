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
class Universe:
    """选中的合约；dates_by_contract 为 None 表示整段区间都加载。"""

    contracts: tuple[str, ...]
    dates_by_contract: dict[str, frozenset[date]] | None = None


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

    def on(self, day, product) -> Structure:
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


def load_basic(path: str | Path) -> pd.DataFrame:
    basic = pd.read_feather(path)
    basic["symbol"] = basic.symbol.astype(str).str.upper()
    basic["code"] = basic.code.astype(str).str.upper()
    basic["listDate"] = pd.to_datetime(basic.listDate)
    basic["lastTradeDate"] = pd.to_datetime(basic.lastTradeDate)
    return basic.set_index("symbol")


def load_structure(path: str | Path) -> StructureTable:
    return StructureTable(path)


def resolve_contracts(
    config: BacktestConfig,
    basic: pd.DataFrame,
    structure: StructureTable,
) -> list[str]:
    return list(resolve_universe(config, basic, structure).contracts)


def resolve_universe(
    config: BacktestConfig,
    basic: pd.DataFrame,
    structure: StructureTable,
) -> Universe:
    """解析合约；main/second/main_second 同时返回逐日角色日期。

    main_second 表示每个交易日同时加载当日主力和次主力；
    all 以 start 日有效合约口径；explicit 为调用方显式指定。
    """
    universe = config.universe
    product = universe.product.upper()

    if universe.selection in {"main", "second", "main_second"}:
        rows = structure.series(product, config.start_date, config.end_date)
        selected_roles = (
            ("main", "second")
            if universe.selection == "main_second"
            else (universe.selection,)
        )
        dates: dict[str, set[date]] = {}
        for row in rows:
            for role in selected_roles:
                contract = row.contract(role)
                dates.setdefault(contract, set()).add(row.trade_date)
        if not dates:
            raise ValueError(
                f"期限结构没有 {product} {universe.selection} "
                f"{config.start_date}..{config.end_date}",
            )
        contracts = tuple(sorted(dates))
        _check_basic(contracts, basic)
        return Universe(
            contracts,
            {contract: frozenset(days) for contract, days in dates.items()},
        )

    if universe.selection == "all":
        day = pd.Timestamp(config.start_date)
        active = basic[
            (basic.code == product)
            & (basic.listDate <= day)
            & (basic.lastTradeDate >= day)
        ]
        contracts = tuple(sorted(active.index.astype(str).str.upper()))
        if not contracts:
            raise ValueError(f"fut_basic 没有 {product} 在 {config.start_date} 的有效合约")
        return Universe(contracts)

    contracts = tuple(sorted({item.upper() for item in universe.contracts}))
    _check_basic(contracts, basic)
    return Universe(contracts)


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


def instrument_specs(instruments: list[FuturesContract]) -> list[str]:
    return [
        f"{instrument.id} multiplier={instrument.multiplier} "
        f"tick={instrument.price_increment} expiry_ns={instrument.expiration_ns}"
        for instrument in instruments
    ]