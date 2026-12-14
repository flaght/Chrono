"""CTP 分钟 K 线 feather 文件 -> 原生 `CtpBar` 对象 + 对应的 `FuturesContract`。

依赖分层（详见 README「依赖来源」）：
- NT 原生：Price / Quantity / BarType / FuturesContract / AssetClass / InstrumentId
- DD1 补丁新增：nautilus_trader.adapters.ctp.CtpBar（Bar 子类，携带成交额/持仓量/vwap）
- 本文件：仅做字段映射与时间规范化，不新增任何数据类或第三方依赖

"""

import json
from decimal import Decimal
from pathlib import Path

import pandas as pd

from nautilus_trader.adapters.ctp import CtpBar  # DD1 新增：import 时同时注册序列化/Arrow codec
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AssetClass
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import Symbol
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.instruments import FuturesContract
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity

# 交易所与数据根目录：数据来自 bomber 导出的 CTP 分钟线
VENUE = "CFFEX"
DATA_DIR = Path("/workspace/data/temp_bomber1/ctp/kline/fut")

# CFFEX 股指期货合约规格：(资产类别, 合约乘数, 最小变动价位)
# 只收录股指；商品期货的 tick/乘数不同，故意不收录以免用错规格产生错误结论
INDEX_FUTURES = {
    "IM": (AssetClass.INDEX, 200, "0.2"),  # 中证1000
    "IF": (AssetClass.INDEX, 300, "0.2"),  # 沪深300
    "IH": (AssetClass.INDEX, 300, "0.2"),  # 上证50
    "IC": (AssetClass.INDEX, 200, "0.2"),  # 中证500
    "rb": (AssetClass.COMMODITY, 10, "0.1"),  # RB
}


def build_instrument(symbol: str, expiration: str) -> FuturesContract:
    """按合约代码构建原生合约对象（loader 与回测引擎共用同一份规格）。"""
    root = "".join(ch for ch in symbol if ch.isalpha())  # "IM2603" -> "IM"
    if root not in INDEX_FUTURES:
        raise ValueError(f"unsupported symbol root {root!r}: add its contract spec to INDEX_FUTURES")

    asset_class, multiplier, price_increment = INDEX_FUTURES[root]
    return FuturesContract(
        instrument_id=InstrumentId(Symbol(symbol), Venue(VENUE)),
        raw_symbol=Symbol(symbol),
        asset_class=asset_class,
        currency=CNY,
        price_precision=1,  # 股指报价 1 位小数，须与 price_increment 的小数位一致
        price_increment=Price.from_str(price_increment),
        multiplier=Quantity.from_int(multiplier),
        lot_size=Quantity.from_int(1),
        underlying=root,
        activation_ns=0,
        # 到期时间必须晚于数据时间，否则撮合引擎判定合约到期、订单静默不成交
        expiration_ns=pd.Timestamp(expiration, tz="UTC").value,
        ts_event=0,
        ts_init=0,
    )


def feather_path(symbol: str, date: str, data_dir: Path = DATA_DIR) -> Path:
    """定位单合约单日文件：{根目录}/{YYYYMMDD}/{symbol}_{YYYYMMDD}.feather。"""
    return data_dir / date / f"{symbol}_{date}.feather"


def trading_days(begin: str, end: str, data_dir: Path = DATA_DIR) -> list[str]:
    """列出 [begin, end] 区间内实际存在的数据日期目录。

    目录名形如 YYYYMMDD，字典序即时间序；节假日/未导出的日期自然缺席。

    """
    days = []
    for path in data_dir.iterdir():
        name = path.name
        if path.is_dir() and len(name) == 8 and name.isdigit() and begin <= name <= end:
            days.append(name)
    return sorted(days)


def load_bars(path: Path, instrument: FuturesContract, bar_type: BarType) -> list[CtpBar]:
    """把一份 CTP 分钟线文件转换成原生 `CtpBar` 列表。

    关键约定：
    - 丢弃 volume==0 的占位行（如 15:00/15:30）——本 demo 的显式规则，
      不是转换器/加载器的隐式行为
    - CTP 的 `datetime` 是 bar 的「起始」标签（Asia/Shanghai），而 NT 的 bar
      以「结束」时间打戳，因此统一 +1 分钟后转 UTC 纳秒
    - 扩展字段保持 Decimal（成交额/持仓量/vwap），与 CtpBar 的精度约束一致

    """
    df = pd.read_feather(path)
    df = df[df["volume"] > 0].copy()  # 剔除零成交占位分钟

    # 本地起始时间 -> bar 结束时间 -> UTC。
    # as_unit("ns") 必须显式调用：pandas 3 默认微秒分辨率，
    # 直接取 asi8 会得到微秒值，导致时间轴整体缩小 1000 倍（且静默不报错）
    starts = pd.to_datetime(df["datetime"]).dt.tz_localize("Asia/Shanghai")
    ends_utc = (starts + pd.Timedelta(minutes=1)).dt.tz_convert("UTC")
    ends_ns = ends_utc.dt.as_unit("ns").astype("int64")

    price_precision = instrument.price_precision
    size_precision = instrument.size_precision

    # 原始来源留档：CtpBar 要求 source_json 编码为 JSON 对象，便于回溯数据出处
    source_json = json.dumps(
        {"source": "ctp_kline_feather", "date": path.parent.name, "file": path.name},
    )

    # 逐行构造 CtpBar：OHLCV 用原生 Price/Quantity，扩展字段转 Decimal
    return [
        CtpBar(
            bar_type=bar_type,
            open=Price(float(row.open), price_precision),
            high=Price(float(row.high), price_precision),
            low=Price(float(row.low), price_precision),
            close=Price(float(row.close), price_precision),
            volume=Quantity(float(row.volume), size_precision),
            value=Decimal(str(row.value)),  # 分钟成交额（非日内累计）
            open_interest=Decimal(str(int(row.open_interest))),  # 时点持仓量
            vwap=None if pd.isna(row.vwap) else Decimal(str(row.vwap)),
            trading_day=str(row.date),  # 直接采用数据源的交易日列（夜盘口径未单独验证）
            source_json=source_json,
            ts_event=int(ts),
            ts_init=int(ts),
        )
        for ts, row in zip(ends_ns, df.itertuples(index=False))
    ]


def load_bars_range(
    symbol: str,
    begin: str,
    end: str,
    instrument: FuturesContract,
    bar_type: BarType,
    data_dir: Path = DATA_DIR,
) -> tuple[list[CtpBar], list[str]]:
    """加载 [begin, end] 内所有存在该合约文件的交易日。

    返回 (bars, 命中的日期列表)：日期列表用于日志确认实际覆盖范围；
    区间内缺失的日期（节假日、未导出）会被静默跳过。
    输出顺序依赖「日目录升序 + 单文件内时间升序」；股指无夜盘，不会出现跨日乱序。

    """
    days = [
        day
        for day in trading_days(begin, end, data_dir)
        if feather_path(symbol, day, data_dir).exists()
    ]
    bars: list[CtpBar] = []
    for day in days:
        bars.extend(load_bars(feather_path(symbol, day, data_dir), instrument, bar_type))
    return bars, days