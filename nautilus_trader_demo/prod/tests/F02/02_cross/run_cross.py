"""F02 场景2：四品种截面动量装配与对比报告（研究级，两年全量）。

与场景1（IM 跨期两腿）同引擎、同撮合模型（bar_execution、穿价 2 tick），
用于对比「成交笔数 → 回测耗时」在不同策略形态下的表现。

运行（工作目录 prod/tests/F02/02_cross）：

    python run_cross.py
    python run_cross.py --lookback 240 --rebalance 60 --quantity 1
"""

from __future__ import annotations

import argparse
import sys
import time
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "01_multi"))
sys.path.insert(0, str(HERE))

from cross_loader import PRODUCTS  # noqa: E402
from cross_loader import cross_days  # noqa: E402
from cross_loader import cum_factors  # noqa: E402
from cross_loader import load_cross  # noqa: E402
from cross_strategy import CrossMomentumConfig  # noqa: E402
from cross_strategy import CrossMomentumStrategy  # noqa: E402
from run_multi import build_engine  # noqa: E402

from nautilus_trader.adapters.ctp import CtpBar  # noqa: E402,F401  注册 CtpBar codec
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.identifiers import AccountId  # noqa: E402
from multi_loader import VENUE  # noqa: E402

ACCOUNT_ID = AccountId(f"{VENUE}-001")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="F02 场景2 截面动量（研究级）")
    parser.add_argument("--start", default="20250102", help="YYYYMMDD（含）")
    parser.add_argument("--end", default="20261201", help="YYYYMMDD（含）")
    parser.add_argument("--lookback", type=int, default=240, help="动量窗口（桶，240=1 日）")
    parser.add_argument("--rebalance", type=int, default=60, help="调仓周期（桶，60=1 小时）")
    parser.add_argument("--quantity", type=int, default=1, help="每品种手数")
    parser.add_argument("--long-n", type=int, default=1, help="做多最强品种数")
    parser.add_argument("--short-n", type=int, default=1, help="做空最弱品种数")
    parser.add_argument("--starting-balance", default="5000000 CNY")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    days = cross_days(PRODUCTS, args.start, args.end)
    universe = time.perf_counter() - started
    started = time.perf_counter()
    cum = cum_factors(PRODUCTS, [day.key for day in days])
    factors = time.perf_counter() - started
    result = load_cross(days)
    bar_types = tuple(
        BarType.from_str(f"{contract}.{VENUE}-1-MINUTE-LAST-EXTERNAL")
        for contract in sorted(result.bars)
    )
    print(
        f"[LOAD] days={len(days)} contracts={len(result.bars)} bars={result.total_bars} "
        f"bar={result.elapsed:.2f}s universe={universe:.2f}s factors={factors:.2f}s",
        flush=True,
    )

    strategy = CrossMomentumStrategy(
        CrossMomentumConfig(
            strategy_id="F02C",
            order_id_tag="C1",
            bar_types=bar_types,
            legs_by_day=tuple((day.key, day.legs) for day in days),
            cum_factors=tuple(
                (product, tuple(sorted(cum[product].items()))) for product in PRODUCTS
            ),
            lookback=args.lookback,
            rebalance=args.rebalance,
            quantity=args.quantity,
            long_n=args.long_n,
            short_n=args.short_n,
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
        "F02-CROSS",
    )
    setup = time.perf_counter() - started
    started = time.perf_counter()
    engine.run()
    run = time.perf_counter() - started
    realized = sum(
        (
            money.as_decimal()
            for money in strategy.portfolio.realized_pnls(
                account_id=ACCOUNT_ID,
            ).values()
        ),
        Decimal(0),
    )
    unrealized = sum(
        (
            money.as_decimal()
            for money in strategy.portfolio.unrealized_pnls(
                account_id=ACCOUNT_ID,
            ).values()
        ),
        Decimal(0),
    )
    print(
        f"[CROSS] decisions={strategy._decisions} submitted={strategy._submitted} "
        f"filled={strategy._filled} rolls={strategy._rolls} "
        f"realized={realized:.0f} unrealized={unrealized:.0f} total={realized + unrealized:.0f}",
        flush=True,
    )
    print(
        f"[PERF] stage=cross lookback={args.lookback} rebalance={args.rebalance} "
        f"setup={setup:.3f}s run={run:.3f}s "
        f"total={universe + factors + result.elapsed + setup + run:.3f}s",
        flush=True,
    )
    positions = engine.cache.positions_open(strategy_id=strategy.id)
    if positions:
        print(f"[CROSS] open_positions={len(positions)}", flush=True)
    engine.dispose()


if __name__ == "__main__":
    main()
