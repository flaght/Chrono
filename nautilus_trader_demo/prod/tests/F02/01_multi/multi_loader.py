"""F02：多合约多日 feather → 按合约分组的 CtpBar（自包含）。"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from dataclasses import field
from datetime import date
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd

from nautilus_trader.adapters.ctp import CtpBar
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AssetClass
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import Symbol
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.instruments import FuturesContract
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

from universe import DayLegs
from universe import active_contracts

VENUE = "CCFX"
DATA_DIR = Path("/workspace/data/temp_bomber1/dx1/data/kline/fut")

# CFFEX 股指期货合约规格：(资产类别, 合约乘数, 最小变动价位)
INDEX_FUTURES = {
    "IM": (AssetClass.INDEX, 200, "0.2"),
    "IF": (AssetClass.INDEX, 300, "0.2"),
    "IH": (AssetClass.INDEX, 300, "0.2"),
    "IC": (AssetClass.INDEX, 200, "0.2"),
}


@dataclass
class MultiLoadResult:
    """加载结果：按合约分组的 bars、合约对象、逐日统计与缺口。"""

    bars: dict[str, list[CtpBar]] = field(default_factory=dict)
    instruments: dict[str, FuturesContract] = field(default_factory=dict)
    day_bars: dict[str, int] = field(default_factory=dict)
    day_legs: dict[str, tuple[str, ...]] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    elapsed: float = 0.0

    @property
    def total_bars(self) -> int:
        return sum(len(items) for items in self.bars.values())

    @property
    def expected_bars(self) -> int:
        """240 根/日 × 每日腿数（数据完整时的期望值）。"""
        return sum(240 * len(legs) for legs in self.day_legs.values())


def load_multi(days: list[DayLegs]) -> MultiLoadResult:
    """逐日读取 ``{YYYYMMDD}/{contract}_{YYYYMMDD}.feather``，缺失记入 missing。"""
    started = time.perf_counter()
    result = MultiLoadResult(bars={contract: [] for contract in active_contracts(days)})
    for day in days:
        result.day_legs[day.key] = day.contracts
        loaded = 0
        for contract in day.contracts:
            path = DATA_DIR / day.key / f"{contract}_{day.key}.feather"
            if not path.exists():
                result.missing.append(str(path))
                continue
            if contract not in result.instruments:
                result.instruments[contract] = build_instrument(contract)
            batch = load_file(path, result.instruments[contract])
            result.bars[contract].extend(batch)
            loaded += len(batch)
        result.day_bars[day.key] = loaded
    result.elapsed = time.perf_counter() - started
    return result


def build_instrument(contract: str) -> FuturesContract:
    """按合约代码构建原生股指期货合约对象。"""
    root = "".join(ch for ch in contract if ch.isalpha())
    if root not in INDEX_FUTURES:
        raise SystemExit(f"unsupported symbol root {root!r}")
    asset_class, multiplier, price_increment = INDEX_FUTURES[root]
    expiration = contract_expiration(contract)
    return FuturesContract(
        instrument_id=InstrumentId(Symbol(contract), Venue(VENUE)),
        raw_symbol=Symbol(contract),
        asset_class=asset_class,
        currency=CNY,
        price_precision=1,  # 与 price_increment 小数位一致
        price_increment=Price.from_str(price_increment),
        multiplier=Quantity.from_int(multiplier),
        lot_size=Quantity.from_int(1),
        underlying=root,
        activation_ns=0,
        # 到期时间必须晚于数据时间，否则撮合引擎判定合约到期、订单静默不成交
        expiration_ns=pd.Timestamp(expiration, tz="UTC").value,
        margin_init=Decimal("0.1"),
        margin_maint=Decimal("0.1"),
        maker_fee=Decimal("0.000023"),
        taker_fee=Decimal("0.000023"),
        ts_event=0,
        ts_init=0,
    )


def contract_expiration(contract: str) -> str:
    """由合约代码推导到期日：交割月第三个周五（未处理节假日顺延）。"""
    root = "".join(ch for ch in contract if ch.isalpha())
    digits = contract[len(root) :]
    year, month = 2000 + int(digits[:2]), int(digits[2:])
    first = date(year, month, 1)
    first_friday = first + timedelta(days=(4 - first.weekday()) % 7)
    return (first_friday + timedelta(days=14)).strftime("%Y-%m-%d")


def load_file(path: Path, instrument: FuturesContract) -> list[CtpBar]:
    """feather → CtpBar；datetime 已是 bar 结束标签，直接转 UTC。"""
    frame = pd.read_feather(path)
    ends_utc = (
        pd.to_datetime(frame["datetime"]).dt.tz_localize("Asia/Shanghai").dt.tz_convert("UTC")
    )
    ends_ns = ends_utc.dt.as_unit("ns").astype("int64")
    bar_type = BarType.from_str(f"{instrument.id}-1-MINUTE-LAST-EXTERNAL")
    source_json = json.dumps(
        {"source": "dx1_kline_feather", "date": path.parent.name, "file": path.name},
    )
    return [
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
        )
        for ts, row in zip(ends_ns, frame.itertuples(index=False))
    ]