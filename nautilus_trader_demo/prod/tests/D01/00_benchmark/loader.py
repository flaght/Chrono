"""dx1 CTP 分钟数据：先规划文件（默认取合约第 3 小），再加载为原生 `CtpBar`。

取自 ``prod/tests/DD1/ctpbar_demo_dx1/loader.py``，只补了股指保证金与手续费字段。

与 bomber ctp 数据源的关键差异：
- `datetime` 已经是 bar 的「结束」标签（09:31..11:30 + 13:01..15:00 共 240 根），
  因此直接转 UTC 纳秒，不再 +1 分钟
- 交易所代码为 `CCFX`
- 每个日期目录包含全市场合约（约 750 个文件），必须先按品种前缀筛选再排序取序号；
  区间内逐日选合约（换月自动滚动），而不是锁定 begin 当天的合约

"""

import json
from datetime import date
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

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

VENUE = "CCFX"
DATA_DIR = Path("/workspace/data/temp_bomber1/dx1/data/kline/fut")
DEFAULT_PICK = 3  # 默认取合约序号第 3 小

# CFFEX 股指期货合约规格：(资产类别, 合约乘数, 最小变动价位)
INDEX_FUTURES = {
    "IM": (AssetClass.INDEX, 200, "0.2"),  # 中证1000
    "IF": (AssetClass.INDEX, 300, "0.2"),  # 沪深300
    "IH": (AssetClass.INDEX, 300, "0.2"),  # 上证50
    "IC": (AssetClass.INDEX, 200, "0.2"),  # 中证500
}


class DayPick(NamedTuple):
    """某个交易日选中的合约文件。"""

    day: str
    contract: str
    path: Path


class LoadPlan(NamedTuple):
    """规划阶段产物：每日选中的合约文件，不含任何 parquet 内容。"""

    root: str
    begin: str
    end: str
    picks: list[DayPick]
    rolls: list[tuple[str, str, str, int]]  # (contract, first_day, last_day, files)
    skipped: list[str]  # 当日合约数不足 pick 而被跳过的日期


def trading_days(begin: str, end: str, data_dir: Path = DATA_DIR) -> list[str]:
    """列出 [begin, end] 内实际存在的数据日期目录（YYYYMMDD，字典序即时间序）。"""
    days = []
    for path in data_dir.iterdir():
        name = path.name
        if path.is_dir() and len(name) == 8 and name.isdigit() and begin <= name <= end:
            days.append(name)
    return sorted(days)


def day_contracts(root: str, date: str, data_dir: Path = DATA_DIR) -> list[tuple[str, Path]]:
    """列出某日该品种的全部合约文件，按合约代码升序。

    过滤条件：文件名形如 `{root}{月份}_{date}.feather`，且品种后缀必须是纯数字，
    这样 `root="I"` 不会误收 IH/IC/IF/IM，`root="IH"` 不会收 IHXX 之类的异形名。

    """
    day_dir = data_dir / date
    if not day_dir.is_dir():
        raise SystemExit(f"no data directory: {day_dir}")

    contracts = []
    for path in day_dir.glob(f"{root}*.feather"):
        contract = path.stem.rsplit("_", 1)[0]  # IH2703_20261028 -> IH2703
        if not path.stem.endswith(f"_{date}") or not contract[len(root) :].isdigit():
            continue
        contracts.append((contract, path))
    contracts.sort()
    return contracts


def plan_load(
    root: str,
    begin: str,
    end: str | None = None,
    data_dir: Path = DATA_DIR,
    pick: int = DEFAULT_PICK,
) -> LoadPlan:
    """规划阶段：逐日筛出该品种合约取第 pick 小，全程只遍历文件系统。

    逐日选择意味着换月时自动滚动到下一支合约（比如 pick=2 按
    IH2602 -> IH2603 -> ... 滚动），区间因此能覆盖任意长度的历史。
    当日合约数不足 pick 的日期会被跳过并记录在 skipped 中。

    """
    end = end or begin
    picks: list[DayPick] = []
    skipped: list[str] = []
    for day in trading_days(begin, end, data_dir):
        contracts = day_contracts(root, day, data_dir)
        if len(contracts) < pick:
            skipped.append(day)
            continue
        contract, path = contracts[pick - 1]
        picks.append(DayPick(day, contract, path))

    if not picks:
        raise SystemExit(f"no {root} contracts picked in {begin}..{end} (pick #{pick})")

    return LoadPlan(root, begin, end, picks, _rolls(picks), skipped)


def _rolls(picks: list[DayPick]) -> list[tuple[str, str, str, int]]:
    """把连续的同一合约合并为一段：(contract, first_day, last_day, files)。"""
    rolls: list[tuple[str, str, str, int]] = []
    for pick in picks:
        if rolls and rolls[-1][0] == pick.contract:
            contract, first, _, count = rolls[-1]
            rolls[-1] = (contract, first, pick.day, count + 1)
        else:
            rolls.append((pick.contract, pick.day, pick.day, 1))
    return rolls


def build_instrument(contract: str, expiration: str) -> FuturesContract:
    """按合约代码构建原生合约对象（仅支持股指期货）。"""
    root = "".join(ch for ch in contract if ch.isalpha())
    if root not in INDEX_FUTURES:
        raise SystemExit(f"unsupported symbol root {root!r}: add its spec to INDEX_FUTURES")

    asset_class, multiplier, price_increment = INDEX_FUTURES[root]
    return FuturesContract(
        instrument_id=InstrumentId(Symbol(contract), Venue(VENUE)),
        raw_symbol=Symbol(contract),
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
        margin_init=Decimal("0.1"),
        margin_maint=Decimal("0.1"),
        maker_fee=Decimal("0.000023"),
        taker_fee=Decimal("0.000023"),
        ts_event=0,
        ts_init=0,
    )


def contract_expiration(contract: str) -> str:
    """由合约代码推导到期日：交割月第三个周五（未处理法定节假日顺延）。

    支持 4 位月份（IH2703 -> 2027-03）与 3 位月份（AP611 -> 2026-11）。

    """
    root = "".join(ch for ch in contract if ch.isalpha())
    digits = contract[len(root) :]
    if len(digits) == 4:
        year, month = 2000 + int(digits[:2]), int(digits[2:])
    elif len(digits) == 3:
        year, month = 2000 + int(digits[0]), int(digits[1:])
    else:
        raise SystemExit(f"cannot parse contract month from {contract!r}")

    first = date(year, month, 1)
    first_friday = first + timedelta(days=(4 - first.weekday()) % 7)  # weekday(): 周五 = 4
    return (first_friday + timedelta(days=14)).strftime("%Y-%m-%d")


def load_bars(picks: list[DayPick]) -> tuple[list[CtpBar], dict[str, FuturesContract]]:
    """按规划顺序加载；每个合约按代码独立构建 instrument 与 bar_type。"""
    cache: dict[str, tuple[FuturesContract, BarType]] = {}
    bars: list[CtpBar] = []
    for pick in picks:
        entry = cache.get(pick.contract)
        if entry is None:
            instrument = build_instrument(pick.contract, contract_expiration(pick.contract))
            entry = (instrument, BarType.from_str(f"{instrument.id}-1-MINUTE-LAST-EXTERNAL"))
            cache[pick.contract] = entry
        bars.extend(_load_file(pick.path, *entry))
    return bars, {contract: item[0] for contract, item in cache.items()}


def _load_file(path: Path, instrument: FuturesContract, bar_type: BarType) -> list[CtpBar]:
    df = pd.read_feather(path)
    df = df[df["volume"] > 0].copy()  # 剔除零成交占位分钟（本数据源当日无，防御性保留）

    # datetime 已是 bar 结束标签（09:31 覆盖 09:30-09:31），直接转 UTC。
    # as_unit("ns") 必须显式调用：pandas 3 默认微秒分辨率，直接取 asi8 会缩小 1000 倍
    ends_utc = (
        pd.to_datetime(df["datetime"]).dt.tz_localize("Asia/Shanghai").dt.tz_convert("UTC")
    )
    ends_ns = ends_utc.dt.as_unit("ns").astype("int64")

    price_precision = instrument.price_precision
    size_precision = instrument.size_precision
    source_json = json.dumps(
        {"source": "dx1_kline_feather", "date": path.parent.name, "file": path.name},
    )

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
            trading_day=str(row.date),  # 直接采用数据源的交易日列
            source_json=source_json,
            ts_event=int(ts),
            ts_init=int(ts),
        )
        for ts, row in zip(ends_ns, df.itertuples(index=False))
    ]