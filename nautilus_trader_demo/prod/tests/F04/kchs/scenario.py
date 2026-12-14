"""F03 场景装配：prepare（参考→universe→行情）→ build_engine → finish。

唯一装配入口，全场景一致：``liquidity_consumption = bar_execution``，
数据一次加入后 ``sort_data`` 一次；``[LOAD]`` 在 prepare 返回后统一输出。
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from datetime import date
from decimal import Decimal
from time import perf_counter

from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.enums import AccountType
from nautilus_trader.model.enums import OmsType
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Money

from .config import BacktestConfig
from .instruments import ProductLegs
from .instruments import StructureTable
from .instruments import all_contracts
from .instruments import build_instruments
from .instruments import load_basic
from .instruments import load_structure
from .instruments import resolve_legs
from .loaders import AdjustmentFactor
from .loaders import DataBundle
from .loaders import load_adjustment_factor
from .loaders import load_adjustment_factors
from .loaders import load_cum_factors
from .loaders import load_data
from .output import VENUE
from .strategy import SleeveStrategy


@dataclass
class Prepared:
    """一次运行的全部加载结果（策略与引擎装配的唯一输入）。"""

    config: BacktestConfig
    structure: StructureTable
    day_legs: list[ProductLegs]
    dates: dict[str, frozenset[date]] | None
    contracts: tuple[str, ...]
    instruments: list
    bundle: DataBundle
    expected_bars: int
    timings: dict[str, float]
    adjustment_factor: AdjustmentFactor | None = None
    adjustment_factors: dict[str, Decimal] = field(default_factory=dict)
    cum_factors: dict[str, dict[str, float]] = field(default_factory=dict)


def prepare(config: BacktestConfig, strategy_cls) -> Prepared:
    """参考数据 → resolve_legs → instruments → 行情/因子；不打印。"""
    timings: dict[str, float] = {}
    started = perf_counter()
    basic = load_basic(config.reference.basic_path)
    structure = load_structure(config.reference.structure_path)
    timings["reference"] = perf_counter() - started

    started = perf_counter()
    day_legs, dates = resolve_legs(config, structure, config.start_date, config.end_date)
    strategy_cls.check_legs(day_legs, config)
    if config.universe.contracts:
        contracts = tuple(sorted(config.universe.contracts))
    elif config.universe.roles == ("all",):
        contracts = all_contracts(basic, config.universe.products, config.start_date)
    else:
        contracts = tuple(sorted(dates))
    instruments = build_instruments(contracts, basic, VENUE)
    timings["universe"] = perf_counter() - started

    adjustment_factor = None
    adjustment_factors: dict[str, Decimal] = {}
    cum_factors: dict[str, dict[str, float]] = {}
    started = perf_counter()
    if config.reference.adjustment_path:
        # 复权数据一律加载（feather 很小，实测 +0.1s 量级）：
        #   adjustment_factor   锚点单值（print_reference 的 [REF] 行）
        #   adjustment_factors  合约段乘数 {symbol: k}——单腿信号复权用
        #   cum_factors         品种×交易日累计因子——连续序列/截面用
        # 用不用是策略政策（strategy.adjust、from_config 取表），与加载无关；
        # 原 data_mode / adjust 两处加载开关退役（入口统一注入，策略无从漏接）。
        adjustment_factor = load_adjustment_factor(config)
        adjustment_factors = load_adjustment_factors(config, list(contracts))
        if day_legs:  # all/explicit 无逐日角色表，品种日度序列无从谈起 → 留空
            cum_factors = load_cum_factors(
                config.reference.adjustment_path,
                config.universe.products,
                [leg.key for leg in day_legs],
            )
        timings["factors"] = perf_counter() - started

    bundle, data_timings = load_data(config, instruments, dates)
    timings.update(data_timings)
    timings["prepare"] = (
        timings["reference"]
        + timings["universe"]
        + timings.get("factors", 0.0)
        + timings["data_total"]
    )
    if day_legs and config.data.bar:
        expected = 240 * sum(len(leg.contracts) for leg in day_legs)
    else:
        expected = bundle.bar_count
    return Prepared(
        config=config,
        structure=structure,
        day_legs=day_legs,
        dates=dates,
        contracts=contracts,
        instruments=instruments,
        bundle=bundle,
        expected_bars=expected,
        timings=timings,
        adjustment_factor=adjustment_factor,
        adjustment_factors=adjustment_factors,
        cum_factors=cum_factors,
    )


def print_load(prepared: Prepared) -> None:
    """统一 [LOAD]：一个标签，字段按场景参数裁剪。"""
    timings = prepared.timings
    factors = f"{timings['factors']:.3f}s" if "factors" in timings else "-"
    settlement = prepared.bundle.settlements
    extra = f" settlement={len(settlement)}" if settlement else ""
    print(
        f"[LOAD] days={len(prepared.day_legs)} contracts={len(prepared.bundle.bars)} "
        f"bars={prepared.bundle.bar_count} expected={prepared.expected_bars} "
        f"ok={prepared.bundle.bar_count == prepared.expected_bars} "
        f"bar={timings.get('bar', 0.0):.3f}s universe={timings['universe']:.3f}s "
        f"factors={factors} data_total={timings['data_total']:.3f}s{extra}",
        flush=True,
    )


def build_engine(
    config: BacktestConfig,
    bundle: DataBundle,
    instruments: list,
    strategy: SleeveStrategy,
    exec_algorithms: tuple = (),
) -> BacktestEngine:
    """唯一装配：bar/tick 执行模式、liquidity 固定、一次排序。"""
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
        flush=True,
    )
    for instrument in instruments:
        engine.add_instrument(instrument)
    for algorithm in exec_algorithms:
        engine.add_exec_algorithm(algorithm)
    engine.add_strategy(strategy)
    for bars in bundle.bars.values():
        engine.add_data(bars, validate=True, sort=False)
    if bundle.quotes:
        engine.add_data(bundle.quotes, validate=True, sort=False)
    if bundle.trades:
        engine.add_data(bundle.trades, validate=True, sort=False)
    engine.sort_data()
    return engine


def finish(strategy: SleeveStrategy, engine: BacktestEngine, config: BacktestConfig) -> None:
    """期末：有结算价时按最后结算日重估，然后释放引擎。"""
    if strategy.settlements:
        settle_day = max(
            item.trade_date
            for item in strategy.settlements
            if item.trade_date <= config.end_date
        )
        strategy.settle_report(settle_day)
    engine.dispose()

