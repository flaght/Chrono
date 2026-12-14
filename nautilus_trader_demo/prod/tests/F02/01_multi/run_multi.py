"""F02：多合约装配与分阶段验收（研究级）。

stage=load  M1：加载断言 + 新/legacy 排序方式耗时对比
stage=gate  M2/M3：同 ts 到齐门控 + 换月腿集合
stage=pair  M4：场景1 IM 跨期价差 + 期末结算

运行（工作目录 prod/tests/F02）：

    python run_multi.py --stage load --start 20251201 --end 20260131 --product IM
    python run_multi.py --stage load --start 20251201 --end 20260131 --product IM --legacy-sort
    python run_multi.py --stage gate --start 20251201 --end 20260131 --product IM
    python run_multi.py --stage pair --start 20251201 --end 20260131 --product IM --entry-z 1.5
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pandas as pd

from gate import GateMixin
from multi_loader import VENUE
from multi_loader import load_multi
from multi_strategy import MultiLegConfig
from multi_strategy import PairSpreadStrategy
from universe import STRUCTURE_PATH
from universe import series

from nautilus_trader.adapters.ctp import CtpBar  # noqa: F401  注册 CtpBar codec
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AccountType
from nautilus_trader.model.enums import OmsType
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Money
from nautilus_trader.model.objects import Price
from nautilus_trader.trading.strategy import Strategy


DAILY_DIR = Path("/workspace/data/temp_bomber1/dx1/data/daily/fut")


class GateProbeConfig(StrategyConfig, frozen=True):
    bar_types: tuple[BarType, ...]
    legs_by_day: tuple[tuple[str, tuple[str, ...]], ...] = ()


class GateProbeStrategy(GateMixin, Strategy):
    """只做门控统计（不交易）：验证同 ts 到齐与逐日腿集合。"""

    def __init__(self, config: GateProbeConfig):
        super().__init__(config)
        self._legs_by_day = {
            day: tuple(InstrumentId.from_str(f"{contract}.{VENUE}") for contract in contracts)
            for day, contracts in config.legs_by_day
        }
        self._batches = 0
        self._bars = 0
        self._incomplete = 0

    def on_start(self) -> None:
        for bar_type in self.config.bar_types:
            self.subscribe_bars(bar_type)
        self._gate_init()

    def _active_legs(self, bar) -> tuple[InstrumentId, ...]:
        return self._legs_by_day.get(self._gate_day_key(bar), ())

    def on_bars(self, ts_event, bars, complete) -> None:
        self._batches += 1
        self._bars += len(bars)
        if not complete:
            self._incomplete += 1

    def on_stop(self) -> None:
        self._gate_stop()
        self.log.info(
            f"[PROBE] batches={self._batches} bars={self._bars} incomplete={self._incomplete}",
        )


def run_bench(days, result, args) -> dict:
    """门控微基准：不经引擎、不订阅，直接逐根过门控（零引擎开销）。"""
    bars = [bar for items in result.bars.values() for bar in items]
    bars.sort(key=lambda bar: bar.ts_init)
    strategy = GateProbeStrategy(
        GateProbeConfig(
            strategy_id="F02B",
            order_id_tag="B1",
            bar_types=(),
            legs_by_day=tuple((day.key, day.contracts) for day in days),
        ),
    )
    strategy._gate_init()
    started = time.perf_counter()
    for bar in bars:
        strategy.on_bar(bar)
    elapsed = time.perf_counter() - started
    buckets = strategy._batches
    print(
        f"[BENCH] gate bars={len(bars)} buckets={buckets} incomplete={strategy._incomplete} "
        f"elapsed={elapsed:.4f}s throughput={len(bars) / elapsed:,.0f} bars/s "
        f"per_bar={elapsed / len(bars) * 1e6:.2f}us per_bucket={elapsed / buckets * 1e6:.2f}us",
    )
    return {"gate": elapsed, "bars": len(bars), "buckets": buckets}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="F02 多合约数据与对齐验收（研究级）")
    parser.add_argument("--stage", choices=["load", "gate", "pair", "bench"], default="load")
    parser.add_argument("--start", default="20250102", help="YYYYMMDD（含）")
    parser.add_argument("--end", default="20261201", help="YYYYMMDD（含）")
    parser.add_argument("--product", default="IM", help="品种根")
    parser.add_argument("--entry-z", type=float, default=1.5)
    parser.add_argument("--exit-z", type=float, default=0.5)
    parser.add_argument("--lookback", type=int, default=240, help="价差滚动窗口（Bar 数）")
    parser.add_argument("--quantity", type=int, default=2, help="每腿手数")
    parser.add_argument("--starting-balance", default="5000000 CNY")
    parser.add_argument("--daily-dir", default=str(DAILY_DIR))
    parser.add_argument("--legacy-sort", action="store_true", help="load 阶段只跑 legacy 排序")
    parser.add_argument("--verbose", action="store_true", help="输出 DEBUG 日志")
    return parser.parse_args()


def build_engine(bars_by_contract, instruments, strategy, legacy_sort, starting, verbose, trader_id):
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId(trader_id),
            logging=LoggingConfig(log_level="DEBUG" if verbose else "INFO"),
        ),
    )
    engine.add_venue(
        venue=Venue(VENUE),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=CNY,
        starting_balances=[Money.from_str(starting)],
        default_leverage=Decimal(1),
        bar_execution=True,
        liquidity_consumption=False,
    )
    for instrument in instruments.values():
        engine.add_instrument(instrument)
    engine.add_strategy(strategy)
    assert len(engine.trader.strategies()) == 1, "one strategy per engine"
    if legacy_sort:
        for contract in sorted(bars_by_contract):
            engine.add_data(bars_by_contract[contract], validate=True)
    else:
        for contract in sorted(bars_by_contract):
            engine.add_data(bars_by_contract[contract], sort=False)
        engine.sort_data()
    return engine


def warmup() -> None:
    """一次性初始化预热：首个引擎构造含 ~50ms 全局初始化，不预热会让计时对比失真。"""
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("F02-WARM"),
            logging=LoggingConfig(log_level="INFO"),
        ),
    )
    engine.add_venue(
        venue=Venue(VENUE),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=CNY,
        starting_balances=[Money.from_str("1000000 CNY")],
        default_leverage=Decimal(1),
    )
    engine.dispose()


def report_settlement(engine, strategy, tag, day, daily_dir) -> None:
    """期末持仓按 daily/fut settlePrice 盯市（结算价不参与撮合）。"""
    positions = engine.cache.positions_open(strategy_id=strategy.id)
    if not positions:
        print(f"[SETTLE] {tag} 无持仓，跳过结算盯市")
        return
    text = str(day).replace("-", "")
    path = Path(daily_dir) / f"{text[:4]}-{text[4:6]}-{text[6:]}.feather"
    if not path.exists():
        print(f"[SETTLE] {tag} 结算文件不存在 {path}，跳过")
        return
    frame = pd.read_feather(path)
    frame["code"] = frame.code.astype(str).str.upper()
    prices = frame.set_index("code")
    account = strategy.portfolio.unrealized_pnls(account_id=strategy.account_id)
    account_unrealized = sum((money.as_decimal() for money in account.values()), Decimal(0))
    total = Decimal(0)
    for position in positions:
        instrument = engine.cache.instrument(position.instrument_id)
        settle = Decimal(str(prices.loc[position.instrument_id.symbol.value]["settlePrice"]))
        pnl = position.unrealized_pnl(Price(settle, instrument.price_precision)).as_decimal()
        total += pnl
        print(
            f"[SETTLE] {tag} {position.instrument_id} settle={settle} "
            f"qty={position.signed_decimal_qty()} avg={position.avg_px_open} "
            f"盯市盈亏={pnl}",
        )
    print(
        f"[SETTLE] {tag} 结算盯市合计={total} 账户未实现(close)={account_unrealized} "
        f"差额={total - account_unrealized}",
    )
    account_total = engine.cache.account(strategy.account_id).balance_total(CNY)
    print(
        f"[SETTLE] {tag} 结算价权益={account_total + (total - account_unrealized)}"
        f"（账户 total {account_total} + 差额 {total - account_unrealized}）",
    )


def assert_loaded(result) -> bool:
    ok = not result.missing and result.total_bars == result.expected_bars
    print(
        f"[LOAD] days={len(result.day_bars)} legs={len(result.bars)} "
        f"bars={result.total_bars} expected={result.expected_bars} "
        f"missing={len(result.missing)} ok={ok}",
    )
    for contract, items in sorted(result.bars.items()):
        ts = [bar.ts_init for bar in items]
        print(
            f"[LOAD] contract={contract} bars={len(items)} "
            f"monotonic={ts == sorted(ts)} dup={len(ts) - len(set(ts))} "
            f"first_close={items[0].close} second_close={items[1].close}",
        )
    for path in result.missing:
        print(f"[LOAD] missing {path}")
    return ok


def perf_line(stage, mode, reference, universe, load_elapsed, setup, run) -> None:
    data_total = reference + universe + load_elapsed
    total = data_total + setup + run
    print(
        f"[PERF] stage={stage} mode={mode} reference={reference:.3f}s "
        f"universe={universe:.3f}s bar={load_elapsed:.3f}s "
        f"data_total={data_total:.3f}s engine_setup={setup:.3f}s "
        f"run={run:.3f}s total={total:.3f}s",
    )


def run_probe(days, result, args, legacy_sort) -> dict:
    bar_types = tuple(
        BarType.from_str(f"{contract}.{VENUE}-1-MINUTE-LAST-EXTERNAL")
        for contract in sorted(result.bars)
    )
    strategy = GateProbeStrategy(
        GateProbeConfig(
            strategy_id="F02G",
            order_id_tag="G1",
            bar_types=bar_types,
            legs_by_day=tuple((day.key, day.contracts) for day in days),
        ),
    )
    started = time.perf_counter()
    engine = build_engine(
        result.bars,
        result.instruments,
        strategy,
        legacy_sort,
        args.starting_balance,
        args.verbose,
        "F02-GLEG" if legacy_sort else "F02-GNEW",
    )
    setup = time.perf_counter() - started
    started = time.perf_counter()
    engine.run()
    run = time.perf_counter() - started
    engine.dispose()
    return {"setup": setup, "run": run}


def run_pair(days, result, args) -> dict:
    bar_types = tuple(
        BarType.from_str(f"{contract}.{VENUE}-1-MINUTE-LAST-EXTERNAL")
        for contract in sorted(result.bars)
    )
    strategy = PairSpreadStrategy(
        MultiLegConfig(
            strategy_id="F02P",
            order_id_tag="P1",
            bar_types=bar_types,
            account_id=AccountId(f"{VENUE}-001"),
            legs_by_day=tuple((day.key, day.contracts) for day in days),
            quantity=args.quantity,
            entry_z=args.entry_z,
            exit_z=args.exit_z,
            lookback_bars=args.lookback,
        ),
    )
    started = time.perf_counter()
    engine = build_engine(
        result.bars,
        result.instruments,
        strategy,
        False,
        args.starting_balance,
        args.verbose,
        "F02-PAIR",
    )
    setup = time.perf_counter() - started
    started = time.perf_counter()
    engine.run()
    run = time.perf_counter() - started
    settle_day = sorted(result.day_bars)[-1]
    report_settlement(engine, strategy, "F02", settle_day, args.daily_dir)
    orders = engine.cache.orders(strategy_id=strategy.id)
    groups = Counter(order.ts_init for order in orders)
    paired = sum(1 for count in groups.values() if count == 2)
    print(
        f"[PAIR] orders={len(orders)} ts_groups={len(groups)} groups_of_2={paired} "
        f"decisions={strategy._decisions} submitted={strategy._submitted}",
    )
    engine.dispose()
    return {"setup": setup, "run": run}


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    pd.read_feather(STRUCTURE_PATH)  # reference：结构表单次读取成本
    reference = time.perf_counter() - started
    started = time.perf_counter()
    days = series(args.product, args.start, args.end)
    universe = time.perf_counter() - started
    result = load_multi(days)
    if not assert_loaded(result):
        raise SystemExit("[LOAD] FAIL：缺失文件或 bars 数不等于 expected")

    if args.stage == "bench":
        run_bench(days, result, args)
        return

    if args.stage == "pair":
        perf = run_pair(days, result, args)
        perf_line(args.stage, "new", reference, universe, result.elapsed, perf["setup"], perf["run"])
        return

    modes = [True] if args.legacy_sort else [False, True] if args.stage == "load" else [False]
    results: dict[str, dict] = {}
    warmup()
    for legacy in modes:
        mode = "legacy" if legacy else "new"
        results[mode] = run_probe(days, result, args, legacy)
        perf_line(
            args.stage, mode, reference, universe, result.elapsed,
            results[mode]["setup"], results[mode]["run"],
        )
    if "new" in results and "legacy" in results:
        print(
            f"[PERF] compare engine_setup new={results['new']['setup']:.3f}s "
            f"legacy={results['legacy']['setup']:.3f}s; "
            f"run new={results['new']['run']:.3f}s legacy={results['legacy']['run']:.3f}s",
        )


if __name__ == "__main__":
    main()