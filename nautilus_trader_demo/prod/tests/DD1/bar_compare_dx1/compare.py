"""CtpBar vs NT 原生 Bar：相同数据范围下的加载与回放耗时对比。

两条链路共用同一批 feather 文件、同一套文件规划（loader.plan_load）和同一段
「读取 + 时间规范化」代码（_rows），唯一差异是 bar 的构造：

    ctpbar  nautilus_trader.adapters.ctp.CtpBar
            OHLCV + 成交额/持仓量/vwap（Decimal）+ trading_day/source_json
    native  nautilus_trader.model.data.Bar
            仅 OHLCV

回放阶段两条链路各建一个独立 BacktestEngine，策略只统计 on_bar 次数、不下单，
避免撮合与成交事件干扰计时。

运行（在 bar_compare_dx1 目录下）：
    python compare.py
    python compare.py --begin-date 20261028 --end-date 20261031 --pick 3
    python compare.py --repeat 3         # 每条链路跑 3 轮取最快一次

"""

import argparse
import json
import sys
import time
from decimal import Decimal
from pathlib import Path

import pandas as pd

# 复用 ctpbar_demo_dx1 的文件规划与合约构建（同一数据源，避免重复实现）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ctpbar_demo_dx1"))

# 以下 import 依赖上面的 sys.path 注入
from loader import DEFAULT_PICK
from loader import VENUE
from loader import build_instrument
from loader import contract_expiration
from loader import plan_load

from nautilus_trader.adapters.ctp import CtpBar
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.core.datetime import unix_nanos_to_dt
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AccountType
from nautilus_trader.model.enums import OmsType
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Money
from nautilus_trader.model.objects import Price
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


def build_market(picks) -> tuple[dict, dict]:
    """按合约代码构建 instrument 与 bar_type（两条链路共用）。"""
    instruments, bar_types = {}, {}
    for pick in picks:
        if pick.contract in instruments:
            continue
        instrument = build_instrument(pick.contract, contract_expiration(pick.contract))
        instruments[pick.contract] = instrument
        bar_types[pick.contract] = BarType.from_str(f"{instrument.id}-1-MINUTE-LAST-EXTERNAL")
    return instruments, bar_types


def _rows(path: Path):
    """统一的读取 + 时间规范化，两条链路共用，保证差异只来自 bar 构造。"""
    df = pd.read_feather(path)
    df = df[df["volume"] > 0]
    ends_ns = (
        pd.to_datetime(df["datetime"]).dt.tz_localize("Asia/Shanghai").dt.tz_convert("UTC")
    ).dt.as_unit("ns").astype("int64")
    return zip(ends_ns, df.itertuples(index=False))


def build_ctp_bars(picks, instruments, bar_types) -> list[CtpBar]:
    bars: list[CtpBar] = []
    for pick in picks:
        instrument = instruments[pick.contract]
        price_precision = instrument.price_precision
        size_precision = instrument.size_precision
        source_json = json.dumps({"source": "dx1", "date": pick.day, "file": pick.path.name})
        for ts, row in _rows(pick.path):
            bars.append(
                CtpBar(
                    bar_type=bar_types[pick.contract],
                    open=Price(float(row.open), price_precision),
                    high=Price(float(row.high), price_precision),
                    low=Price(float(row.low), price_precision),
                    close=Price(float(row.close), price_precision),
                    volume=Quantity(float(row.volume), size_precision),
                    value=Decimal(str(row.value)),
                    open_interest=Decimal(str(int(row.open_interest))),
                    vwap=None if pd.isna(row.vwap) else Decimal(str(row.vwap)),
                    trading_day=str(row.date),
                    source_json=source_json,
                    ts_event=int(ts),
                    ts_init=int(ts),
                ),
            )
    return bars


def build_native_bars(picks, instruments, bar_types) -> list[Bar]:
    bars: list[Bar] = []
    for pick in picks:
        instrument = instruments[pick.contract]
        price_precision = instrument.price_precision
        size_precision = instrument.size_precision
        for ts, row in _rows(pick.path):
            bars.append(
                Bar(
                    bar_types[pick.contract],
                    Price(float(row.open), price_precision),
                    Price(float(row.high), price_precision),
                    Price(float(row.low), price_precision),
                    Price(float(row.close), price_precision),
                    Quantity(float(row.volume), size_precision),
                    int(ts),
                    int(ts),
                ),
            )
    return bars


class CountStrategy(Strategy):
    """只统计 on_bar 次数，不下单，避免撮合开销干扰计时。"""

    def __init__(self, bar_types: list[BarType]):
        super().__init__()
        self.bar_types = bar_types
        self.count = 0

    def on_start(self):
        for bar_type in self.bar_types:
            self.subscribe_bars(bar_type)

    def on_bar(self, bar):
        self.count += 1


def run_replay(bars, instruments, bar_types) -> float:
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("BAR-COMPARE"),
            logging=LoggingConfig(bypass_logging=True),
        ),
    )
    engine.add_venue(
        venue=Venue(VENUE),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=CNY,
        starting_balances=[Money(1_000_000, CNY)],
        default_leverage=Decimal(10),
        bar_execution=True,
    )
    for instrument in instruments.values():
        engine.add_instrument(instrument)

    strategy = CountStrategy(list(bar_types.values()))
    engine.add_strategy(strategy)
    engine.add_data(bars, validate=True)

    started = time.perf_counter()
    engine.run()
    elapsed = time.perf_counter() - started
    engine.dispose()

    if strategy.count != len(bars):
        raise SystemExit(f"replay mismatch: on_bar={strategy.count} != bars={len(bars)}")
    return elapsed


def measure(build_fn, picks, instruments, bar_types) -> tuple[float, float, int, int, int]:
    """返回 (加载秒, 回放秒, bar 数, 首根 ts, 末根 ts)。"""
    started = time.perf_counter()
    bars = build_fn(picks, instruments, bar_types)
    load_seconds = time.perf_counter() - started

    replay_seconds = run_replay(bars, instruments, bar_types)
    result = (load_seconds, replay_seconds, len(bars), bars[0].ts_event, bars[-1].ts_event)
    del bars  # 及时释放，避免两条链路同时占用内存
    return result


def pct(value: float, base: float) -> str:
    return f"{(value - base) / base * 100:+.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="IH", help="product root, e.g. IH")
    parser.add_argument("--begin-date", default="20250106", help="YYYYMMDD")
    parser.add_argument("--end-date", default="20261201", help="YYYYMMDD")
    parser.add_argument(
        "--pick",
        type=int,
        default=DEFAULT_PICK,
        help=f"1-based contract rank per day (default: {DEFAULT_PICK})",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=2,
        help="runs per pipeline, keep the fastest (default: 2)",
    )
    args = parser.parse_args()

    # 文件规划：只遍历文件系统，两条链路共用
    plan_started = time.perf_counter()
    plan = plan_load(args.symbol, args.begin_date, args.end_date, pick=args.pick)
    plan_ms = (time.perf_counter() - plan_started) * 1000
    instruments, bar_types = build_market(plan.picks)

    print(
        f"[plan] {plan.root} {plan.begin}..{plan.end} pick #{args.pick}: "
        f"{len(plan.picks)} day(s), {len(plan.rolls)} contract segment(s), "
        f"{plan_ms:.1f} ms",
    )

    pipelines = {
        "ctpbar": build_ctp_bars,
        "native": build_native_bars,
    }
    best: dict[str, tuple[float, float, int, int, int]] = {}
    for _ in range(max(args.repeat, 1)):
        for name, build_fn in pipelines.items():
            result = measure(build_fn, plan.picks, instruments, bar_types)
            current = best.get(name)
            if current is None or result[0] + result[1] < current[0] + current[1]:
                best[name] = result

    _, _, count, first_ns, last_ns = best["native"]
    print(
        f"[data] {count} bars, "
        f"{unix_nanos_to_dt(first_ns).tz_convert('Asia/Shanghai'):%Y-%m-%d %H:%M} .. "
        f"{unix_nanos_to_dt(last_ns).tz_convert('Asia/Shanghai'):%Y-%m-%d %H:%M} CST",
    )

    for name in pipelines:
        load_seconds, replay_seconds, bars_count, _, _ = best[name]
        print(
            f"[{name:^6}] load={load_seconds:6.2f}s replay={replay_seconds:6.2f}s "
            f"total={load_seconds + replay_seconds:6.2f}s bars={bars_count}",
        )

    ctp_load, ctp_replay = best["ctpbar"][0], best["ctpbar"][1]
    nat_load, nat_replay = best["native"][0], best["native"][1]
    print(
        f"[diff]  load {pct(ctp_load, nat_load)}  replay {pct(ctp_replay, nat_replay)}  "
        f"total {pct(ctp_load + ctp_replay, nat_load + nat_replay)}  (ctpbar vs native)",
    )


if __name__ == "__main__":
    main()