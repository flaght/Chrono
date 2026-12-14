"""R01/S0 数据加载：1分钟 Bar、Tick、Daily Bar、结算价、复权因子。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np

from nautilus_trader.adapters.ctp import CtpBar  # noqa: F401  注册 CtpBar codec
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.data import QuoteTick
from nautilus_trader.model.data import TradeTick
from nautilus_trader.model.enums import AggressorSide
from nautilus_trader.model.identifiers import TradeId
from nautilus_trader.model.instruments import FuturesContract
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity
from nautilus_trader.persistence.wranglers import BarDataWrangler

from .config import BacktestConfig


@dataclass(frozen=True)
class SettlementPrice:
    trade_date: date
    contract: str
    settle: Decimal
    pre_settle: Decimal


@dataclass(frozen=True)
class AdjustmentFactor:
    trade_date: date
    product: str
    symbol: str
    pcr: Decimal
    cumulative: Decimal


@dataclass
class DataBundle:
    bars: dict[BarType, list[Bar]]
    quotes: list[QuoteTick]
    trades: list[TradeTick]
    settlements: list[SettlementPrice]

    @property
    def bar_count(self) -> int:
        return sum(len(bars) for bars in self.bars.values())

    @property
    def quote_count(self) -> int:
        return len(self.quotes)

    @property
    def trade_count(self) -> int:
        return len(self.trades)


def load_data(
    config: BacktestConfig,
    instruments: list[FuturesContract],
    dates_by_contract: dict[str, frozenset[date]] | None = None,
) -> tuple[DataBundle, dict[str, float]]:
    """按配置加载全部行情；返回数据和分段耗时。"""
    timings: dict[str, float] = {}
    bars: dict[BarType, list[Bar]] = {}
    quotes: list[QuoteTick] = []
    trades: list[TradeTick] = []
    settlements: list[SettlementPrice] = []
    daily_cache: dict[Path, pd.DataFrame] = {}
    data_start = perf_counter()

    if config.data.bar:
        start = perf_counter()
        for instrument in instruments:
            bars.update(_load_bars(config, instrument, dates_by_contract))
        timings["bar"] = perf_counter() - start

    if config.data.tick:
        start = perf_counter()
        for instrument in instruments:
            instrument_quotes, instrument_trades = _load_ticks(
                config,
                instrument,
                dates_by_contract,
            )
            quotes.extend(instrument_quotes)
            trades.extend(instrument_trades)
        timings["tick"] = perf_counter() - start

    if config.data.daily:
        start = perf_counter()
        bars.update(_load_daily(config, instruments, daily_cache, dates_by_contract))
        timings["daily"] = perf_counter() - start

    if config.data.settlement_path:
        start = perf_counter()
        settlements = _load_settlements(
            config,
            instruments,
            daily_cache,
            dates_by_contract,
        )
        timings["settlement"] = perf_counter() - start

    timings["data_total"] = perf_counter() - data_start
    bundle = DataBundle(bars, quotes, trades, settlements)
    if not bundle.bars and not bundle.quotes and not bundle.trades:
        raise SystemExit("没有加载到任何行情数据")
    return bundle, timings


def load_adjustment_factor(config: BacktestConfig) -> AdjustmentFactor | None:
    path = config.reference.adjustment_path
    if not path:
        return None

    frame = pd.read_feather(path)
    frame["day"] = pd.to_datetime(frame.trade_date).dt.date
    frame["code"] = frame.code.astype(str).str.upper()
    frame["symbol"] = frame.symbol.astype(str).str.upper()
    product = config.universe.products[0].upper()
    rows = frame[(frame.code == product) & (frame.day <= config.start_date)]
    if rows.empty:
        raise ValueError(f"复权因子缺失: {product} <= {config.start_date}")
    row = rows.sort_values("day").iloc[-1]
    return AdjustmentFactor(
        row["day"],
        row["code"],
        row["symbol"],
        Decimal(str(row["pcr_factor"])),
        Decimal(str(row["pcr_cumfactor"])),
    )


def load_cum_factors(
    path: str | Path,
    products: tuple[str, ...],
    days: list[str],
) -> dict[str, dict[str, float]]:
    """(product, day) → pcr_cumfactor（后复权累计因子），按交易日 as-of 前向填充。

    因子表存在缺日，缺失日沿用最近一条因子；仅信号层收益率使用。
    """
    frame = pd.read_feather(path)
    frame["day"] = pd.to_datetime(frame.trade_date).dt.strftime("%Y%m%d")
    frame["code"] = frame.code.astype(str).str.upper()
    rows = frame[
        frame.code.isin(products)
        & (frame.day >= days[0])
        & (frame.day <= days[-1])
    ].drop_duplicates(["code", "day"], keep="last")
    result: dict[str, dict[str, float]] = {}
    for product in products:
        series = (
            rows[rows.code == product]
            .sort_values("day")
            .set_index("day")["pcr_cumfactor"]
        )
        result[product] = dict(series.reindex(days).ffill())
    return result


def load_adjustment_factors(
    config: BacktestConfig,
    contracts: list[str],
) -> dict[str, Decimal]:
    """段乘数表（BACKWARD_RATIO，最新段=1）：{symbol: cum_k/cum_last}。

    仅策略信号复权使用；行情、撮合、账务一律原始价格。
    """
    path = config.reference.adjustment_path
    if not path:
        return {}

    frame = pd.read_feather(path)
    frame["day"] = pd.to_datetime(frame.trade_date).dt.date
    frame["code"] = frame.code.astype(str).str.upper()
    frame["symbol"] = frame.symbol.astype(str).str.upper()
    product = config.universe.products[0].upper()
    rows = frame[
        (frame.code == product)
        & (frame.day >= config.start_date)
        & (frame.day <= config.end_date)
    ]
    cums: dict[str, Decimal] = {}
    for symbol in contracts:
        segment = rows[rows.symbol == symbol.upper()]
        if not segment.empty:
            segment = segment.sort_values("day")
            cums[symbol.upper()] = Decimal(str(segment.pcr_cumfactor.iloc[-1]))
    if not cums:
        return {}
    # 锚点=表中最新的有因子合约（contracts 按代码排序插入）。不能用
    # contracts[-1]：all/explicit 腿集可能含表里没有因子行的合约（KeyError）。
    last = list(cums.values())[-1]
    return {symbol: cum / last for symbol, cum in cums.items()}


def _load_bars(
    config: BacktestConfig,
    instrument: FuturesContract,
    dates_by_contract: dict[str, frozenset[date]] | None,
) -> dict[BarType, list[Bar]]:
    source = config.data.bar
    assert source is not None
    contract = instrument.id.symbol.value
    bar_type = BarType.from_str(f"{instrument.id}-{source.bar_spec}-EXTERNAL")
    bars: list[Bar] = []

    for path in _bar_paths(
        Path(source.path),
        contract,
        config.start_date,
        config.end_date,
        dates_by_contract,
    ):
        frame = pd.read_feather(path)
        if frame.empty:
            continue
        ends = (
            pd.to_datetime(frame["datetime"])
            .dt.tz_localize("Asia/Shanghai")
            .dt.tz_convert("UTC")
            .dt.as_unit("ns")
            .astype("int64")
        )
        mask = (ends >= config.start_ns) & (ends <= config.end_ns)
        if not mask.any():
            continue
        selected = frame[mask]
        selected_ends = ends[mask]
        source_json = json.dumps(
            {
                "source": "dx1_kline_feather",
                "date": path.parent.name,
                "file": path.name,
            },
        )
        for ts, row in zip(selected_ends, selected.itertuples(index=False)):
            bars.append(
                CtpBar(
                    bar_type=bar_type,
                    open=Price(float(row.open), instrument.price_precision),
                    high=Price(float(row.high), instrument.price_precision),
                    low=Price(float(row.low), instrument.price_precision),
                    close=Price(float(row.close), instrument.price_precision),
                    volume=Quantity(float(row.volume), instrument.size_precision),
                    value=Decimal(str(row.value)),
                    open_interest=Decimal(str(int(row.open_interest))),
                    vwap=None if pd.isna(row.vwap) else Decimal(str(row.vwap)),
                    trading_day=str(row.date),
                    source_json=source_json,
                    ts_event=int(ts),
                    ts_init=int(ts),
                ),
            )

    print(f"[LOAD] bar {instrument.id} {len(bars)}")
    return {bar_type: bars} if bars else {}


def _load_ticks(
    config: BacktestConfig,
    instrument: FuturesContract,
    dates_by_contract: dict[str, frozenset[date]] | None,
) -> tuple[list[QuoteTick], list[TradeTick]]:
    source = config.data.tick
    assert source is not None
    contract = instrument.id.symbol.value
    quotes: list[QuoteTick] = []
    trades: list[TradeTick] = []

    for path in _tick_paths(
        Path(source.path),
        contract,
        config.start_date,
        config.end_date,
        dates_by_contract,
    ):
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        stamps = _tick_timestamps(frame)
        mask = (stamps >= config.start_ns) & (stamps <= config.end_ns)
        if not mask.any():
            continue
        selected = frame[mask]
        selected_stamps = stamps[mask]

        for ts, row in zip(selected_stamps, selected.itertuples(index=False)):
            if pd.isna(row.BidPrice1) or pd.isna(row.AskPrice1):
                continue
            quotes.append(
                QuoteTick(
                    instrument_id=instrument.id,
                    bid_price=Price(float(row.BidPrice1), instrument.price_precision),
                    ask_price=Price(float(row.AskPrice1), instrument.price_precision),
                    bid_size=Quantity(float(row.BidVolume1), instrument.size_precision),
                    ask_size=Quantity(float(row.AskVolume1), instrument.size_precision),
                    ts_event=int(ts),
                    ts_init=int(ts),
                ),
            )

        volume = pd.to_numeric(selected["Volume"], errors="coerce")
        deltas = volume.diff()
        for ts, row, delta in zip(selected_stamps, selected.itertuples(index=False), deltas):
            if pd.isna(delta) or delta <= 0 or pd.isna(row.LastPrice):
                continue
            trades.append(
                TradeTick(
                    instrument_id=instrument.id,
                    price=Price(float(row.LastPrice), instrument.price_precision),
                    size=Quantity(float(delta), instrument.size_precision),
                    aggressor_side=AggressorSide.NO_AGGRESSOR,
                    trade_id=TradeId(f"{contract}-{len(trades) + 1}"),
                    ts_event=int(ts),
                    ts_init=int(ts),
                ),
            )

    print(f"[LOAD] tick {instrument.id} quotes={len(quotes)} trades={len(trades)}")
    return quotes, trades


def _load_daily(
    config: BacktestConfig,
    instruments: list[FuturesContract],
    cache: dict[Path, pd.DataFrame],
    dates_by_contract: dict[str, frozenset[date]] | None,
) -> dict[BarType, list[Bar]]:
    source = config.data.daily
    assert source is not None
    frames: list[pd.DataFrame] = []

    for day in _days(config.start_date, config.end_date):
        path = Path(source.path) / f"{day.isoformat()}.feather"
        if not path.exists():
            continue
        frame = _daily_frame(path, cache)
        frames.append(frame[frame.code.isin({item.id.symbol.value for item in instruments})])

    if not frames:
        return {}

    daily = pd.concat(frames, ignore_index=True)
    result: dict[BarType, list[Bar]] = {}
    for instrument in instruments:
        contract = instrument.id.symbol.value
        rows = daily[daily.code == contract].copy()
        if dates_by_contract is not None:
            allowed = dates_by_contract.get(contract, frozenset())
            rows = rows[pd.to_datetime(rows["trade_date"]).dt.date.isin(allowed)]
        if rows.empty:
            continue
        stamps = (
            pd.to_datetime(rows["trade_date"])
            .dt.tz_localize("Asia/Shanghai")
            + pd.Timedelta(hours=15)
        )
        stamp_ns = stamps.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64")
        mask = (stamp_ns >= config.start_ns) & (stamp_ns <= config.end_ns)
        if not mask.any():
            continue
        rows = rows[mask]
        stamp_ns = stamp_ns[mask]
        data = pd.DataFrame(
            {
                "open": rows["openPrice"].astype(float).to_numpy(),
                "high": rows["highestPrice"].astype(float).to_numpy(),
                "low": rows["lowestPrice"].astype(float).to_numpy(),
                "close": rows["closePrice"].astype(float).to_numpy(),
                "volume": rows["turnoverVol"].astype(float).to_numpy(),
            },
            index=pd.DatetimeIndex(pd.to_datetime(stamp_ns, unit="ns", utc=True)),
        )
        bar_type = BarType.from_str(f"{instrument.id}-{source.bar_spec}-EXTERNAL")
        wrangler = BarDataWrangler(bar_type, instrument)
        # pandas 3.1 的 DataFrame.values 是只读视图，process() 的 memoryview 会报错；
        # 逐行交给原生 _build_bar，语义仍是 BarDataWrangler 的 Bar 构造。
        bars = [
            wrangler._build_bar(
                np.array(row, dtype=float, copy=True),
                int(ts),
                int(ts),
            )
            for row, ts in zip(data.to_numpy(dtype=float), stamp_ns)
        ]
        print(f"[LOAD] daily {instrument.id} {len(bars)}")
        if bars:
            result[bar_type] = bars
    return result


def _load_settlements(
    config: BacktestConfig,
    instruments: list[FuturesContract],
    cache: dict[Path, pd.DataFrame],
    dates_by_contract: dict[str, frozenset[date]] | None,
) -> list[SettlementPrice]:
    path = config.data.settlement_path
    assert path
    contracts = {item.id.symbol.value for item in instruments}
    settlements: list[SettlementPrice] = []

    for day in _days(config.start_date, config.end_date):
        daily_path = Path(path) / f"{day.isoformat()}.feather"
        if not daily_path.exists():
            continue
        frame = _daily_frame(daily_path, cache)
        if dates_by_contract is None:
            allowed_contracts = contracts
        else:
            allowed_contracts = {
                contract
                for contract in contracts
                if day in dates_by_contract.get(contract, frozenset())
            }
        rows = frame[frame.code.isin(allowed_contracts)]
        for row in rows.itertuples(index=False):
            settlements.append(
                SettlementPrice(
                    trade_date=day,
                    contract=row.code,
                    settle=Decimal(str(row.settlePrice)),
                    pre_settle=Decimal(str(row.preSettlePrice)),
                ),
            )

    print(f"[LOAD] settlement {len(settlements)}")
    return settlements


def _bar_paths(
    root: Path,
    contract: str,
    start: date,
    end: date,
    dates_by_contract: dict[str, frozenset[date]] | None,
) -> list[Path]:
    paths: list[Path] = []
    days = _days(start, end) if dates_by_contract is None else sorted(
        dates_by_contract.get(contract, frozenset()),
    )
    for day in days:
        text = day.strftime("%Y%m%d")
        path = root / text / f"{contract}_{text}.feather"
        if path.exists():
            paths.append(path)
    return paths


def _tick_paths(
    root: Path,
    contract: str,
    start: date,
    end: date,
    dates_by_contract: dict[str, frozenset[date]] | None,
) -> list[Path]:
    paths: list[Path] = []
    days = _days(start, end) if dates_by_contract is None else sorted(
        dates_by_contract.get(contract, frozenset()),
    )
    for day in days:
        text = day.strftime("%Y%m%d")
        path = root / text[:4] / text / f"{contract}_{text}.csv"
        if path.exists():
            paths.append(path)
    return paths


def _tick_timestamps(frame: pd.DataFrame) -> pd.Series:
    stamps = pd.to_datetime(
        frame["TradingDay"].astype(str) + " " + frame["UpdateTime"].astype(str),
    )
    stamps = stamps + pd.to_timedelta(frame["UpdateMillisec"], unit="ms")
    return (
        stamps.dt.tz_localize("Asia/Shanghai")
        .dt.tz_convert("UTC")
        .dt.as_unit("ns")
        .astype("int64")
    )


def _days(start: date, end: date) -> list[date]:
    return [stamp.date() for stamp in pd.date_range(start, end, freq="D")]


def _daily_frame(path: Path, cache: dict[Path, pd.DataFrame]) -> pd.DataFrame:
    if path not in cache:
        frame = pd.read_feather(path)
        frame["code"] = frame.code.astype(str).str.upper()
        cache[path] = frame
    return cache[path]