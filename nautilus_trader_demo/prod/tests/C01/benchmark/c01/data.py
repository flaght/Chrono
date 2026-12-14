"""CTP feather 原始数据 → C01 的 NT 标准输入（合约、Bar、Catalog）。

数据位置（默认，可用 ``C01_CTP_DIR`` 覆盖根目录）：

    <root>/role/fut_basic.feather                    合约定义
    <root>/daily/fut/<YYYY-MM-DD>.feather            日频期货行情（本例只用于清点交易日）
    <root>/kline/fut/<YYYYMMDD>/<symbol>_<YYYYMMDD>.feather   一分钟期货 Bar

口径与 D13 保持一致（同一批 CTP 数据）：

- 合约：``lastTradeDate`` 15:00（北京时间）到期；``minChgPriceNum`` 决定价格精度；
  乘数取 ``contMultNum``；``X`` 前缀交易所映射为 NT venue。
- 分钟 Bar：只取日盘 09:00—15:00，``ts_event`` 为 Bar 结束时刻；成交量为 0 的
  收盘后补点（如 15:17）直接丢弃——它不是可交易行情，也不能拿来补造 Tick。
- 日频与期权目录只做清点（``data_inventory``），不进入本例的撮合路径。
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path

import pandas as pd

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import FuturesContract
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.persistence.catalog.parquet import ParquetDataCatalog

from .config import CN_TZ

DATA_DIR = Path(os.environ.get("C01_CTP_DIR", "/workspace/data/temp_bomber1/ctp"))
BASIC_FILE = DATA_DIR / "role" / "fut_basic.feather"
DAILY_FUT_DIR = DATA_DIR / "daily" / "fut"
DAILY_OPT_DIR = DATA_DIR / "daily" / "opt"
KLINE_FUT_DIR = DATA_DIR / "kline" / "fut"
KLINE_OPT_DIR = DATA_DIR / "kline" / "opt"

CTP_VENUES = {
    "XSGE": "SHFE",
    "XDCE": "DCE",
    "XZCE": "CZCE",
    "CCFX": "CFFEX",
    "XGFE": "GFEX",
    "XSIE": "INE",
}
INDEX_PRODUCTS = {"IF", "IH", "IC", "IM"}
BAR_SPEC = "1-MINUTE-LAST"
DAY_OPEN = time(9, 0)
DAY_CLOSE = time(15, 0)


def ts_ns(day: str | date, hour: int = 0, minute: int = 0) -> int:
    """北京时间的交易日时刻 → UNIX 纳秒。"""
    if isinstance(day, str):
        moment = datetime.strptime(day, "%Y-%m-%d")
    else:
        moment = datetime(day.year, day.month, day.day)
    moment = moment.replace(hour=hour, minute=minute, second=0, microsecond=0, tzinfo=CN_TZ)
    return int(moment.timestamp() * 1_000_000_000)


def ns_text(ts_event: int) -> str:
    """UNIX 纳秒 → 北京时间 ``YYYY-MM-DD HH:MM``。"""
    return datetime.fromtimestamp(ts_event / 1_000_000_000, tz=CN_TZ).strftime("%Y-%m-%d %H:%M")


def trade_day_of(ts_event: int) -> str:
    """UNIX 纳秒 → 北京时间交易日文本（仅日盘数据，无需处理夜盘归属）。"""
    return datetime.fromtimestamp(ts_event / 1_000_000_000, tz=CN_TZ).date().isoformat()


def load_basic(path: Path | str = BASIC_FILE) -> pd.DataFrame:
    return pd.read_feather(path)


def contract_row(basic: pd.DataFrame, symbol: str) -> pd.Series:
    """按合约代码取 ``fut_basic`` 行，缺失时直接报错而不是猜合约参数。"""
    rows = basic[basic["symbol"].astype(str) == symbol]
    if rows.empty:
        raise ValueError(f"fut_basic 中没有合约 {symbol}")
    if len(rows) > 1:
        raise ValueError(f"fut_basic 中合约 {symbol} 有多行定义")
    return rows.iloc[0]


def venue_of(exchange_cd: str) -> str:
    try:
        return CTP_VENUES[str(exchange_cd)]
    except KeyError as exc:
        raise ValueError(f"未知交易所代码：{exchange_cd!r}") from exc


def _plain(value) -> str:
    """``300.0`` → ``"300"``、``0.2`` → ``"0.2"``。"""
    return format(Decimal(str(value)).normalize(), "f")


def fee_rate(row: pd.Series) -> tuple[str, str]:
    """``tradeCommiNum`` + 单位 → ``(费率文本, 口径说明)``。

    NT 的 ``MakerTakerFeeModel`` 只支持按成交金额比例计费；按手数计费的品种
    （单位为 ``元/手``）无法在本例中如实表达，返回 0 费率并给出说明，避免把
    固定费用伪装成比例费用。
    """
    unit = str(row.tradeCommiUnit)
    number = Decimal(str(row.tradeCommiNum))
    if unit == "%":
        return _plain(number / Decimal(100)), "按成交金额比例"
    if unit == "元/手":
        return "0", f"按手固定 { _plain(number) } 元/手，本例未建模"
    return "0", f"未识别的费用单位 {unit!r}，本例未建模"


def build_contract(row: pd.Series) -> FuturesContract:
    """``fut_basic`` 行 → NT ``FuturesContract``（固定真实合约，不做主力切换）。"""
    symbol = str(row.symbol)
    product = str(row.code)
    venue = venue_of(row.exchangeCD)
    increment = _plain(row.minChgPriceNum)
    precision = max(0, -Decimal(increment).as_tuple().exponent)
    rate, _ = fee_rate(row)
    return FuturesContract.from_dict(
        {
            "id": f"{symbol}.{venue}",
            "raw_symbol": symbol,
            "asset_class": "INDEX" if product.upper() in INDEX_PRODUCTS else "COMMODITY",
            "currency": "CNY",
            "price_precision": precision,
            "price_increment": increment,
            "multiplier": _plain(row.contMultNum),
            "lot_size": "1",
            "underlying": product.upper(),
            "activation_ns": ts_ns(row.listDate),
            "expiration_ns": ts_ns(row.lastTradeDate, 15),
            "ts_event": 0,
            "ts_init": 0,
            "margin_init": "0.1",
            "margin_maint": "0.1",
            "maker_fee": rate,
            "taker_fee": rate,
            "exchange": venue,
        },
    )


def bar_type_for(instrument: FuturesContract) -> BarType:
    return BarType.from_str(f"{instrument.id.value}-{BAR_SPEC}-EXTERNAL")


def trading_days(daily_fut_dir: Path | str = DAILY_FUT_DIR) -> list[str]:
    """日频文件集合即交易日（与 D13 一致）。"""
    return sorted(path.stem for path in Path(daily_fut_dir).glob("*.feather"))


def minute_files(
    symbol: str,
    start_day: str | None = None,
    end_day: str | None = None,
    kline_dir: Path | str = KLINE_FUT_DIR,
) -> list[Path]:
    """按交易日升序返回 ``<kline>/<YYYYMMDD>/<symbol>_<YYYYMMDD>.feather``。"""
    files = []
    root = Path(kline_dir)
    if not root.exists():
        return files
    for day_dir in sorted(root.iterdir()):
        if not day_dir.is_dir():
            continue
        day = day_dir.name
        if start_day and day < start_day.replace("-", ""):
            continue
        if end_day and day > end_day.replace("-", ""):
            continue
        path = day_dir / f"{symbol}_{day}.feather"
        if path.exists():
            files.append(path)
    return files


def frame_to_bars(
    frame: pd.DataFrame,
    bar_type: BarType,
    price_precision: int,
    day_session_only: bool = True,
    drop_empty: bool = True,
) -> list[Bar]:
    """分钟 K 线 DataFrame → NT ``Bar`` 列表。

    ``ts_event`` 取文件里的 Bar 时间标签（Bar 结束时刻），与 D13 一致；仅保留
    日盘时段，并默认丢弃成交量不大于 0 的补点行。
    """
    bars: list[Bar] = []
    for row in frame.itertuples():
        moment = datetime.strptime(row.datetime, "%Y-%m-%d %H:%M:%S")
        if day_session_only and not (DAY_OPEN <= moment.time() <= DAY_CLOSE):
            continue
        if drop_empty and int(row.volume) <= 0:
            continue
        ts_event = int(moment.replace(tzinfo=CN_TZ).timestamp() * 1_000_000_000)
        bars.append(
            Bar(
                bar_type=bar_type,
                open=Price(float(row.open), price_precision),
                high=Price(float(row.high), price_precision),
                low=Price(float(row.low), price_precision),
                close=Price(float(row.close), price_precision),
                volume=Quantity.from_int(int(row.volume)),
                ts_event=ts_event,
                ts_init=ts_event,
            ),
        )
    return bars


def load_minute_bars(
    instrument: FuturesContract,
    start_day: str | None = None,
    end_day: str | None = None,
    kline_dir: Path | str = KLINE_FUT_DIR,
    day_session_only: bool = True,
) -> tuple[list[Bar], list[str]]:
    """读取区间内一分钟 Bar，返回 ``(bars, 实际使用的交易日目录)``。"""
    bar_type = bar_type_for(instrument)
    precision = instrument.price_precision
    bars: list[Bar] = []
    used_days: list[str] = []
    for path in minute_files(instrument.raw_symbol, start_day, end_day, kline_dir):
        frame = pd.read_feather(path)
        day_bars = frame_to_bars(frame, bar_type, precision, day_session_only)
        if day_bars:
            bars.extend(day_bars)
            used_days.append(path.parent.name)
    bars.sort(key=lambda bar: bar.ts_event)
    return bars, used_days


def write_catalog(
    catalog_root: Path | str,
    instrument: FuturesContract,
    bars: list[Bar],
    wipe: bool = True,
) -> ParquetDataCatalog:
    """按 D16 重建标准目录（默认先清空，避免重复写入），随后读回核对。"""
    root = Path(catalog_root)
    if wipe and root.exists():
        import shutil

        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    catalog = ParquetDataCatalog(str(root))
    catalog.write_data([instrument])
    catalog.write_data(bars)

    expected = {bar.ts_event for bar in bars}
    loaded = catalog.bars(bar_types=[str(bar_type_for(instrument))])
    if {bar.ts_event for bar in loaded} != expected:
        raise RuntimeError("Catalog 读回与写入的 Bar 不一致")
    if not any(item.id == instrument.id for item in catalog.instruments()):
        raise RuntimeError(f"Catalog 中缺少合约 {instrument.id}")
    return catalog


def catalog_summary(catalog: ParquetDataCatalog, instrument: FuturesContract) -> dict:
    bars = catalog.bars(bar_types=[str(bar_type_for(instrument))])
    return {
        "catalog_path": str(catalog.path),
        "instrument_id": instrument.id.value,
        "bar_type": str(bar_type_for(instrument)),
        "bar_count": len(bars),
        "first_bar": ns_text(bars[0].ts_event) if bars else None,
        "last_bar": ns_text(bars[-1].ts_event) if bars else None,
        "first_bar_close": str(bars[0].close) if bars else None,
        "last_bar_close": str(bars[-1].close) if bars else None,
    }


def _count_and_range(directory: Path, pattern: str, fmt: str) -> dict:
    if not directory.exists():
        return {"path": str(directory), "entries": 0, "first": None, "last": None}
    stems = sorted(path.stem for path in directory.glob(pattern))
    if not stems:
        return {"path": str(directory), "entries": 0, "first": None, "last": None}
    return {
        "path": str(directory),
        "entries": len(stems),
        "first": datetime.strptime(stems[0], fmt).strftime("%Y-%m-%d"),
        "last": datetime.strptime(stems[-1], fmt).strftime("%Y-%m-%d"),
    }


def data_inventory(ctp_dir: Path | str = DATA_DIR) -> dict:
    """清点四个原始目录；期权数据在本例中不参与撮合（见 readme 边界）。"""
    root = Path(ctp_dir)
    return {
        "daily_fut": _count_and_range(root / "daily" / "fut", "*.feather", "%Y-%m-%d"),
        "daily_opt": _count_and_range(root / "daily" / "opt", "*.feather", "%Y-%m-%d"),
        "kline_fut": _count_and_range(root / "kline" / "fut", "[0-9]" * 8, "%Y%m%d"),
        "kline_opt": _count_and_range(root / "kline" / "opt", "[0-9]" * 8, "%Y%m%d"),
    }


def write_meta(directory: Path | str, payload: dict) -> Path:
    path = Path(directory) / "meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def instrument_id_of(symbol: str, basic: pd.DataFrame | None = None) -> InstrumentId:
    row = contract_row(load_basic() if basic is None else basic, symbol)
    return InstrumentId.from_str(f"{symbol}.{venue_of(row.exchangeCD)}")