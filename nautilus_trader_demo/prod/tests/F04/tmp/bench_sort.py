"""临时基准：add_data 逐数据集排序 vs sort=False + 一次 sort_data（不属产品代码）。"""

from __future__ import annotations

import statistics
import sys
import time
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kchs.config import load_config, parse_day
from kchs.instruments import (
    build_instruments,
    dates_by_contract,
    load_basic,
    load_structure,
    series_multi,
)
from kchs.loaders import load_data
from kchs.output import VENUE

from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggingConfig
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.identifiers import Venue as V
from nautilus_trader.model.objects import Money


def prepare(cfg_path, products, roles):
    config = load_config(cfg_path)
    start_day, end_day = parse_day("20250102"), parse_day("20261201")
    basic = load_basic(config.reference.basic_path)
    structure = load_structure(config.reference.structure_path)
    day_legs = series_multi(structure, products, roles, start_day, end_day)
    dates = dates_by_contract(day_legs)
    instruments = build_instruments(tuple(sorted(dates)), basic, VENUE)
    bundle, _ = load_data(config, instruments, dates)
    bars = {
        bt.instrument_id.symbol.value: items for bt, items in bundle.bars.items()
    }
    return instruments, bars


def build(instruments, bars, mode):
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("BENCH-001"), logging=LoggingConfig(log_level="ERROR")
        )
    )
    engine.add_venue(
        venue=V(VENUE),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=CNY,
        starting_balances=[Money.from_str("5000000 CNY")],
        default_leverage=Decimal(1),
        bar_execution=True,
        trade_execution=False,
        liquidity_consumption=False,
    )
    for inst in instruments:
        engine.add_instrument(inst)
    if mode == "persort":
        for contract in sorted(bars):
            engine.add_data(bars[contract])
    else:
        for contract in sorted(bars):
            engine.add_data(bars[contract], sort=False)
        engine.sort_data()
    engine.dispose()


def bench(name, instruments, bars):
    total = sum(len(items) for items in bars.values())
    print(f"== {name} contracts={len(bars)} bars={total}")
    for mode in ("persort", "onesort"):
        samples = []
        for _ in range(5):
            started = time.perf_counter()
            build(instruments, bars, mode)
            samples.append(time.perf_counter() - started)
        print(
            f"{mode:8s} median={statistics.median(samples) * 1000:8.1f}ms "
            f"min={min(samples) * 1000:7.1f}ms "
            f"samples={[round(x * 1000, 1) for x in samples]}",
        )


if __name__ == "__main__":
    pair_instruments, pair_bars = prepare(
        "configs/pair.json", ("IM",), ("main", "second")
    )
    bench("pair", pair_instruments, pair_bars)
    cross_instruments, cross_bars = prepare(
        "configs/cross.json", ("IM", "IF", "IH", "IC"), ("main",)
    )
    bench("cross", cross_instruments, cross_bars)
