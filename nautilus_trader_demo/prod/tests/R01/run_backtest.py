"""R01/S2-S3：标准区间回测入口，输出 S0 指标、S2 视图与 S3 执行链路。"""

from __future__ import annotations

import argparse
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from time import perf_counter

from algorithms import LimitRepriceExecAlgorithm
from config import BacktestConfig
from config import load_config
from config import parse_ts
from instruments import build_instruments
from instruments import instrument_specs
from instruments import load_basic
from instruments import load_structure
from instruments import resolve_universe
from loaders import DataBundle
from loaders import load_data
from loaders import load_factor
from strategy import SleeveConfig
from strategy import SleeveStrategy
from strategies import EmaCrossConfig
from strategies import EmaCrossStrategy

from nautilus_trader.analysis.reporter import ReportProvider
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

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "s0_bar.json"
VENUE = "CCFX"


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
    _print_header(config)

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
    timings["factor"] = perf_counter() - factor_start
    _print_reference(config, structure, contracts, instruments, factor)

    bundle, data_timings = load_data(config, instruments, universe.dates_by_contract)
    timings.update(data_timings)
    timings["prepare"] = (
        timings["reference"]
        + timings["factor"]
        + timings["universe"]
        + timings["data_total"]
    )
    # 先输出加载指标：即使后续引擎失败，S0 核心数据也保留。
    _print_load_metric(timings, bundle)

    engine_start = perf_counter()
    engine, strategy = _build_engine(config, instruments, bundle)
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
        _write_tearsheet(engine, config, timings)
    else:
        print("[TEARSHEET] disabled: --no-tearsheet")

    _print_data(bundle, factor)
    _print_engine(engine, strategy, config)
    engine.dispose()
    timings["total"] = perf_counter() - total_start
    _print_perf(timings)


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


def _print_header(config: BacktestConfig) -> None:
    print(
        f"[R01] version={config.version} product={config.universe.product} "
        f"selection={config.universe.selection} "
        f"range={config.start}..{config.end} log_level={config.log_level}",
    )
    print(f"[R01] sources={','.join(config.data.enabled)} venue={VENUE}")
    print(
        f"[R01] algo={config.strategy.algo} trade_size={config.strategy.trade_size} "
        f"twap={config.strategy.twap_horizon_secs}/{config.strategy.twap_interval_secs}s "
        f"reprice={config.strategy.reprice_wait_seconds}s"
        f"/{config.strategy.reprice_max_attempts}次"
        f"/{config.strategy.reprice_step_ticks}tick"
        f"/{config.strategy.reprice_offset_ticks}tick",
    )


def _print_reference(config, structure, contracts, instruments, factor) -> None:
    try:
        roles = structure.on(config.start_date, config.universe.product)
        print(
            f"[REF] roles@{config.start_date}: main={roles.main} second={roles.second} "
            f"far={roles.far} recent={roles.recent}",
        )
    except ValueError:
        print(f"[REF] roles@{config.start_date}: 无当日结构行，按区间并集解析")
    print(f"[REF] contracts={','.join(contracts)}")
    for spec in instrument_specs(instruments):
        print(f"[REF] {spec}")
    if factor is None:
        print("[REF] adjustment=disabled")
    else:
        print(
            f"[REF] adjustment asof={factor.trade_date} product={factor.product} "
            f"symbol={factor.symbol} pcr={factor.pcr} cum={factor.cumulative}",
        )


def _print_data(bundle: DataBundle, factor) -> None:
    print(
        f"[DATA] bars={bundle.bar_count} bar_types={len(bundle.bars)} "
        f"quotes={bundle.quote_count} trades={bundle.trade_count} "
        f"settlements={len(bundle.settlements)}",
    )
    for bar_type, bars in bundle.bars.items():
        print(f"[DATA] bar_type={bar_type} n={len(bars)}")
    if factor is not None:
        print(f"[DATA] factor_symbol={factor.symbol} cum={factor.cumulative}")


def _print_load_metric(timings: dict[str, float], bundle: DataBundle) -> None:
    print(
        f"[S0-METRIC] data_load_seconds={timings['data_total']:.6f} "
        f"prepare_seconds={timings['prepare']:.6f} "
        f"bars={bundle.bar_count} quotes={bundle.quote_count} "
        f"trades={bundle.trade_count} settlements={len(bundle.settlements)}",
    )


def _print_perf(timings: dict[str, float]) -> None:
    def value(name: str) -> str:
        return f"{timings[name]:.6f}" if name in timings else "-"

    print(
        "[PERF] "
        f"reference={value('reference')} factor={value('factor')} "
        f"universe={value('universe')} bar={value('bar')} tick={value('tick')} "
        f"daily={value('daily')} settlement={value('settlement')} "
        f"data_total={value('data_total')} engine_setup={value('engine_setup')} "
        f"run={value('run')} report={value('report')} "
        f"tearsheet={value('tearsheet')} total={value('total')}",
    )


def _write_tearsheet(
    engine: BacktestEngine,
    config: BacktestConfig,
    timings: dict[str, float],
) -> None:
    """期末 tearsheet（NT 原生 analysis.tearsheet），默认开启。"""
    path = Path(__file__).parent / "reports" / f"{config.version}.html"
    path.parent.mkdir(exist_ok=True)
    start = perf_counter()
    try:
        from nautilus_trader.analysis.tearsheet import create_tearsheet

        create_tearsheet(engine=engine, output_path=str(path), title=config.version)
    except ImportError:
        print("[TEARSHEET] disabled: plotly 未安装（uv pip install 'plotly>=6.3.1'）")
        return
    timings["tearsheet"] = perf_counter() - start
    print(
        f"[TEARSHEET] path={path.relative_to(Path(__file__).parent)} "
        f"bytes={path.stat().st_size} seconds={timings['tearsheet']:.3f}",
    )


def _print_engine(engine: BacktestEngine, strategy: SleeveStrategy, config) -> None:
    try:
        account = engine.cache.account_for_venue(Venue(VENUE))
    except (KeyError, ValueError):
        account = None
    if account is not None:
        print(
            f"[ACCOUNT] id={account.id} type={account.type.name} "
            f"base={account.base_currency} balances={account.balances()}",
        )
    _print_sleeve_state(engine, strategy, config.strategy.view)
    print(
        f"[ENGINE] accounts={len(engine.cache.accounts())} "
        f"orders={len(engine.cache.orders())} positions={len(engine.cache.positions())} "
        f"positions_open={len(engine.cache.positions_open())} "
        f"strategy_orders={len(engine.cache.orders(strategy_id=strategy.id))}",
    )
    print(
        f"[S0] observed bars={dict(strategy.bar_counts)} "
        f"quotes={dict(strategy.quote_counts)} trades={dict(strategy.trade_counts)}",
    )
    print(f"[S0] account_config={config.account.account_id} config={config.version}")


def _print_sleeve_state(
    engine: BacktestEngine,
    strategy: SleeveStrategy,
    view: bool,
) -> None:
    """虚拟户计数常开；明细报表只在 view/--report 打开时生成。"""
    positions = engine.cache.positions_open(strategy_id=strategy.id)
    orders = engine.cache.orders(strategy_id=strategy.id)
    fills_count = sum(len(order.trade_ids) for order in orders)
    print(
        f"[S1] positions={len(positions)} orders={len(orders)} fills={fills_count}",
    )
    if not view:
        return
    fills = ReportProvider.generate_fills_report(orders)
    for label, report in (
        ("positions", ReportProvider.generate_positions_report(positions)),
        ("orders", ReportProvider.generate_orders_report(orders)),
        ("fills", fills),
    ):
        if not report.empty:
            print(f"[S1] {label}\n{report.to_string()}")


def _build_engine(
    config: BacktestConfig,
    instruments,
    bundle: DataBundle,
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
    strategy = _make_strategy(config, bundle, tick_ids)
    engine.add_strategy(strategy)

    for bars in bundle.bars.values():
        engine.add_data(bars, validate=True)
    if bundle.quotes:
        engine.add_data(bundle.quotes, validate=True)
    if bundle.trades:
        engine.add_data(bundle.trades, validate=True)
    return engine, strategy


def _make_strategy(config: BacktestConfig, bundle: DataBundle, tick_ids) -> SleeveStrategy:
    account_id = AccountId(config.account.account_id)
    if config.strategy.kind == "ema":
        bar_types = tuple(bundle.bars)[:1]
        strategy = EmaCrossStrategy(
            EmaCrossConfig(
                strategy_id="EMA",
                account_id=account_id,
                bar_types=bar_types,
                algo=config.strategy.algo,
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


if __name__ == "__main__":
    main()