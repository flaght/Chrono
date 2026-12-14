"""R02 输出：控制台标签行与期末 tearsheet（S0 原样搬迁）。"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

from nautilus_trader.analysis.reporter import ReportProvider
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.model.identifiers import Venue

from .config import BacktestConfig
from .instruments import instrument_specs
from .loaders import DataBundle
from .strategy import SleeveStrategy

ROOT = Path(__file__).resolve().parent.parent
VENUE = "CCFX"


def print_header(config: BacktestConfig) -> None:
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


def print_reference(config, structure, contracts, instruments, factor) -> None:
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


def print_data(bundle: DataBundle, factor) -> None:
    print(
        f"[DATA] bars={bundle.bar_count} bar_types={len(bundle.bars)} "
        f"quotes={bundle.quote_count} trades={bundle.trade_count} "
        f"settlements={len(bundle.settlements)}",
    )
    for bar_type, bars in bundle.bars.items():
        print(f"[DATA] bar_type={bar_type} n={len(bars)}")
    if factor is not None:
        print(f"[DATA] factor_symbol={factor.symbol} cum={factor.cumulative}")


def print_load_metric(timings: dict[str, float], bundle: DataBundle) -> None:
    print(
        f"[S0-METRIC] data_load_seconds={timings['data_total']:.6f} "
        f"prepare_seconds={timings['prepare']:.6f} "
        f"bars={bundle.bar_count} quotes={bundle.quote_count} "
        f"trades={bundle.trade_count} settlements={len(bundle.settlements)}",
    )


def print_perf(timings: dict[str, float]) -> None:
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


def write_tearsheet(
    engine: BacktestEngine,
    config: BacktestConfig,
    timings: dict[str, float],
) -> None:
    """期末 tearsheet（NT 原生 analysis.tearsheet），默认开启。"""
    path = ROOT / "reports" / f"{config.version}.html"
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
        f"[TEARSHEET] path={path.relative_to(ROOT)} "
        f"bytes={path.stat().st_size} seconds={timings['tearsheet']:.3f}",
    )


def print_engine(engine: BacktestEngine, strategy: SleeveStrategy, config) -> None:
    try:
        account = engine.cache.account_for_venue(Venue(VENUE))
    except (KeyError, ValueError):
        account = None
    if account is not None:
        print(
            f"[ACCOUNT] id={account.id} type={account.type.name} "
            f"base={account.base_currency} balances={account.balances()}",
        )
    print_sleeve_state(engine, strategy, config.strategy.view)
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


def print_sleeve_state(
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