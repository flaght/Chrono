"""dx1 分钟数据：单日单合约 → CtpBar。

精简自 ``D01/00_benchmark/loader.py``，只保留本目录演示所需：选定某日第
``pick`` 小合约，加载全天分钟 Bar 与对应合约对象。
"""

import json
from datetime import date
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd

from nautilus_trader.adapters.ctp import CtpBar  # 注册 CtpBar codec
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AssetClass
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import Symbol
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.instruments import FuturesContract
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

VENUE = "CCFX"
DATA_DIR = Path("/workspace/data/temp_bomber1/dx1/data/kline/fut")

# CFFEX 股指期货合约规格：(资产类别, 合约乘数, 最小变动价位)
INDEX_FUTURES = {
    "IM": (AssetClass.INDEX, 200, "0.2"),
    "IF": (AssetClass.INDEX, 300, "0.2"),
    "IH": (AssetClass.INDEX, 300, "0.2"),
    "IC": (AssetClass.INDEX, 200, "0.2"),
}


def load_day(day: str, root: str = "IH", pick: int = 3) -> tuple[list[CtpBar], FuturesContract]:
    """加载某日第 ``pick`` 小合约的全天分钟 Bar。"""
    paths = sorted(
        path
        for path in (DATA_DIR / day).glob(f"{root}*.feather")
        if path.stem.endswith(f"_{day}")
        and path.stem.rsplit("_", 1)[0][len(root) :].isdigit()
    )
    if len(paths) < pick:
        raise SystemExit(f"{day}: {root} 合约不足 {pick} 个")

    contract = paths[pick - 1].stem.rsplit("_", 1)[0]
    instrument = build_instrument(contract, contract_expiration(contract))
    return _load_file(paths[pick - 1], instrument), instrument


def build_instrument(contract: str, expiration: str) -> FuturesContract:
    """按合约代码构建原生合约对象（仅支持股指期货）。"""
    root = "".join(ch for ch in contract if ch.isalpha())
    if root not in INDEX_FUTURES:
        raise SystemExit(f"unsupported symbol root {root!r}")

    asset_class, multiplier, price_increment = INDEX_FUTURES[root]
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
    """由合约代码推导到期日：交割月第三个周五（未处理法定节假日顺延）。"""
    root = "".join(ch for ch in contract if ch.isalpha())
    digits = contract[len(root) :]
    year, month = 2000 + int(digits[:2]), int(digits[2:])
    first = date(year, month, 1)
    first_friday = first + timedelta(days=(4 - first.weekday()) % 7)
    return (first_friday + timedelta(days=14)).strftime("%Y-%m-%d")


def _load_file(path: Path, instrument: FuturesContract) -> list[CtpBar]:
    """feather → CtpBar；datetime 已是 bar 结束标签，直接转 UTC。"""
    df = pd.read_feather(path)
    ends_utc = (
        pd.to_datetime(df["datetime"]).dt.tz_localize("Asia/Shanghai").dt.tz_convert("UTC")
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
        for ts, row in zip(ends_ns, df.itertuples(index=False))
    ]