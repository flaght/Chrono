"""R02 回测装配：配置 → 参考数据 → 行情 → 引擎 → 输出（S0 纯搬迁）。"""

from __future__ import annotations

import argparse
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from time import perf_counter

from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.examples.algorithms.twap import TWAPExecAlgorithm
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.enums import AccountType
from nautilus_trader.model.enums import OmsType
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Money

from strategies.ema import EmaCrossConfig
from strategies.ema import EmaCrossStrategy

from .algorithms import LimitRepriceExecAlgorithm
from .config import BacktestConfig
from .config import load_config
from .config import parse_ts
from .instruments import build_instruments
from .instruments import load_basic
from .instruments import load_structure
from .instruments import resolve_universe
from .loaders import DataBundle
from .loaders import load_adjustments
from .loaders import load_data
from .loaders import load_factor
from .output import VENUE
from .output import print_data
from .output import print_engine
from .output import print_header
from .output import print_load_metric
from .output import print_perf
from .output import print_reference
from .output import write_tearsheet
from .strategy import SleeveConfig
from .strategy import SleeveStrategy

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "s0_bar.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R01 标准回测框架（Sleeve / EMA）")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="JSON 配置")
    parser.add_argument(
        "--selection",
        choices=["main", "second", "main_second", "all", "explicit"],
        help="覆盖 universe.selection",
    )
    parser.add_argument("--start", help="覆盖开始时间（含）")
    parser.add_argument("--end", help="覆盖结束时间（含）")
    parser.add_argument("--verbose", action="store_true", help="DEBUG 日志")
    parser.add_argument("--report", action="store_true", help="期末打开报表（view/working 与明细）")
    parser.add_argument(
        "--no-tearsheet",
        dest="tearsheet",
        action="store_false",
        help="关闭期末 tearsheet（默认生成到 reports/）",
    )
    return parser.parse_args()


def main() -> None:
    total_start = perf_counter()
    args = parse_args()
    config = load_config(args.config)
    config = _apply_overrides(config, args)
    timings: dict[str, float] = {}
    print_header(config)

    start = perf_counter()
    basic = load_basic(config.reference.basic_path)
    structure = load_structure(config.reference.structure_path)
    timings["reference"] = perf_counter() - start

    model_start = perf_counter()
    universe = resolve_universe(config, basic, structure)
    contracts = list(universe.contracts)
    instruments = build_instruments(contracts, basic, VENUE)
    timings["universe"] = perf_counter() - model_start

    factor_start = perf_counter()
    factor = load_factor(config)
    adjustments = load_adjustments(config, contracts) if config.strategy.adjust else {}
    timings["factor"] = perf_counter() - factor_start
    print_reference(config, structure, contracts, instruments, factor)
    if config.strategy.adjust:
        print(f"[ADJ] mode=backward_ratio segments={len(adjustments)}")

    bundle, data_timings = load_data(config, instruments, universe.dates_by_contract)
    timings.update(data_timings)
    timings["prepare"] = (
        timings["reference"]
        + timings["factor"]
        + timings["universe"]
        + timings["data_total"]
    )
    # 先输出加载指标：即使后续引擎失败，S0 核心数据也保留。
    print_load_metric(timings, bundle)

    engine_start = perf_counter()
    engine, strategy = _build_engine(config, instruments, bundle, adjustments)
    timings["engine_setup"] = perf_counter() - engine_start

    run_start = perf_counter()
    engine.run(start=config.start_ts, end=config.end_ts)
    timings["run"] = perf_counter() - run_start

    report_start = perf_counter()
    if bundle.settlements:
        strategy.settle_report(config.end_date)
    if config.strategy.view:
        strategy.report("view")
        strategy.report("working")
    timings["report"] = perf_counter() - report_start

    if args.tearsheet:
        write_tearsheet(engine, config, timings)
    else:
        print("[TEARSHEET] disabled: --no-tearsheet")

    print_data(bundle, factor)
    print_engine(engine, strategy, config)
    engine.dispose()
    timings["total"] = perf_counter() - total_start
    print_perf(timings)


def _apply_overrides(config: BacktestConfig, args: argparse.Namespace) -> BacktestConfig:
    universe = config.universe
    if args.selection:
        universe = replace(universe, selection=args.selection)
    if universe.selection == "explicit" and not universe.contracts:
        raise SystemExit("selection=explicit 需要 config.universe.contracts")
    strategy = replace(config.strategy, view=True) if args.report else config.strategy
    config = replace(
        config,
        universe=universe,
        strategy=strategy,
        start=args.start or config.start,
        end=args.end or config.end,
        log_level="DEBUG" if args.verbose else config.log_level,
    )
    if parse_ts(config.start) > parse_ts(config.end):
        raise SystemExit(f"start > end: {config.start} > {config.end}")
    return config


def _build_engine(
    config: BacktestConfig,
    instruments,
    bundle: DataBundle,
    adjustments: dict[str, Decimal],
) -> tuple[BacktestEngine, SleeveStrategy]:
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId(config.trader_id),
            logging=LoggingConfig(log_level=config.log_level),
        ),
    )
    has_ticks = bool(bundle.quotes or bundle.trades)
    bar_execution = bool(bundle.bars) and not has_ticks
    engine.add_venue(
        venue=Venue(VENUE),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=CNY,
        starting_balances=[Money.from_str(config.account.starting_balance)],
        default_leverage=Decimal(1),
        bar_execution=bar_execution,
        trade_execution=has_ticks,
        liquidity_consumption=bar_execution,
    )
    print(
        f"[VENUE] bar_execution={bar_execution} trade_execution={has_ticks} "
        f"liquidity_consumption={bar_execution}",
    )
    for instrument in instruments:
        engine.add_instrument(instrument)

    if config.strategy.algo == "twap":
        engine.add_exec_algorithm(TWAPExecAlgorithm())
    elif config.strategy.algo == "reprice":
        engine.add_exec_algorithm(LimitRepriceExecAlgorithm())

    tick_ids = tuple(
        sorted(
            {
                InstrumentId.from_str(str(tick.instrument_id))
                for tick in [*bundle.quotes, *bundle.trades]
            },
            key=str,
        ),
    )
    strategy = _make_strategy(config, bundle, tick_ids, adjustments)
    engine.add_strategy(strategy)

    for bars in bundle.bars.values():
        engine.add_data(bars, validate=True)
    if bundle.quotes:
        engine.add_data(bundle.quotes, validate=True)
    if bundle.trades:
        engine.add_data(bundle.trades, validate=True)
    return engine, strategy


def _make_strategy(
    config: BacktestConfig,
    bundle: DataBundle,
    tick_ids,
    adjustments: dict[str, Decimal],
) -> SleeveStrategy:
    account_id = AccountId(config.account.account_id)
    if config.strategy.kind == "ema":
        bar_types = tuple(bundle.bars)[:1]
        strategy = EmaCrossStrategy(
            EmaCrossConfig(
                strategy_id="EMA",
                account_id=account_id,
                bar_types=bar_types,
                algo=config.strategy.algo,
                adjust=config.strategy.adjust,
                fast_period=config.strategy.fast_period,
                slow_period=config.strategy.slow_period,
                trade_size=Decimal(config.strategy.trade_size),
                fill_offset_ticks=config.strategy.fill_offset_ticks,
                close_offset_ticks=config.strategy.close_offset_ticks,
                max_order_quantity=config.strategy.max_order_quantity,
                max_position_quantity=config.strategy.max_position_quantity,
                max_daily_sends=config.strategy.max_daily_sends,
                close_reserve=config.strategy.close_reserve,
                twap_horizon_secs=config.strategy.twap_horizon_secs,
                twap_interval_secs=config.strategy.twap_interval_secs,
                reprice_wait_seconds=config.strategy.reprice_wait_seconds,
                reprice_max_attempts=config.strategy.reprice_max_attempts,
                reprice_step_ticks=config.strategy.reprice_step_ticks,
                reprice_offset_ticks=config.strategy.reprice_offset_ticks,
                settle_time=config.strategy.settle_time,
                track_orders=True,
            ),
        )
        strategy.set_settlements(bundle.settlements)
        strategy.set_adjustments(adjustments)
        return strategy
    strategy = SleeveStrategy(
        SleeveConfig(
            strategy_id="S0",
            account_id=account_id,
            bar_types=tuple(bundle.bars.keys()),
            tick_instruments=tick_ids,
            fill_offset_ticks=config.strategy.fill_offset_ticks,
            close_offset_ticks=config.strategy.close_offset_ticks,
            max_order_quantity=config.strategy.max_order_quantity,
            max_position_quantity=config.strategy.max_position_quantity,
            max_daily_sends=config.strategy.max_daily_sends,
            close_reserve=config.strategy.close_reserve,
            settle_time=config.strategy.settle_time,
        ),
    )
    strategy.set_settlements(bundle.settlements)
    return strategy