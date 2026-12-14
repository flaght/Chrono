"""D01 基准：目标仓位执行（虚拟户，dx1 分钟数据 → CtpBar → BacktestEngine）。

一个虚拟户 = 一个策略执行身份（StrategyId）+ 一个本地原生账户（AccountId）。
执行代理见 ``strategy.py``，虚拟户资金视图见 ``sleeve.py``。

运行：
    /workspace/worker/env/ctp-nautilus-uv/bin/python run_benchmark.py
    /workspace/worker/env/ctp-nautilus-uv/bin/python run_benchmark.py \
        --symbol IH --begin-date 20260106 --end-date 20260116 --pick 3
"""

from __future__ import annotations

import argparse
import time
from decimal import Decimal

from loader import VENUE, load_bars, plan_load

from nautilus_trader.adapters.ctp import CtpBar  # noqa: F401  注册 CtpBar codec
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.core.datetime import unix_nanos_to_dt
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AccountType
from nautilus_trader.model.enums import OmsType
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Money

from strategy import SleeveExecutor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="D01 虚拟户回测基准（dx1 CtpBar）")
    parser.add_argument("--symbol", default="IH", help="品种根，如 IH")
    parser.add_argument("--begin-date", default="20260106", help="YYYYMMDD")
    parser.add_argument("--end-date", default="20260116", help="YYYYMMDD，默认单合约区间")
    parser.add_argument("--pick", type=int, default=3, help="逐日取该品种第几小合约")
    parser.add_argument("--trade-size", type=int, default=2, help="目标持仓手数（正数）")
    parser.add_argument("--fast", type=int, default=30, help="EMA 快线")
    parser.add_argument("--slow", type=int, default=120, help="EMA 慢线")
    parser.add_argument("--max-order-quantity", type=int, default=2)
    parser.add_argument("--max-position", type=int, default=2)
    parser.add_argument("--max-daily-sends", type=int, default=200)
    parser.add_argument("--close-reserve", type=int, default=20)
    parser.add_argument("--limit-offset-ticks", type=int, default=1)
    parser.add_argument("--order-timeout-bars", type=int, default=2)
    parser.add_argument("--starting-balance", default="1000000 CNY")
    parser.add_argument("--verbose", action="store_true", help="输出 DEBUG 日志（逐 Bar 信号、在途等待）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    plan = plan_load(args.symbol, args.begin_date, args.end_date, pick=args.pick)
    print(
        f"[plan] {plan.root} {plan.begin}..{plan.end} pick #{args.pick}: "
        f"{len(plan.picks)} day(s), {len(plan.rolls)} contract segment(s)",
    )
    for contract, first, last, count in plan.rolls:
        print(f"[plan]   {contract}  {first}..{last}  {count} file(s)")

    bars, instruments = load_bars(plan.picks)
    print(f"[load] {len(bars)} bars, {len(instruments)} contract(s)")

    bar_types = [
        BarType.from_str(f"{instrument.id}-1-MINUTE-LAST-EXTERNAL")
        for instrument in instruments.values()
    ]
    first, last = bars[0], bars[-1]
    print(
        f"[range] {unix_nanos_to_dt(first.ts_event).tz_convert('Asia/Shanghai'):%Y-%m-%d %H:%M}"
        f" .. {unix_nanos_to_dt(last.ts_event).tz_convert('Asia/Shanghai'):%Y-%m-%d %H:%M} CST"
        f" | trading_day {first.trading_day}..{last.trading_day}",
    )

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("D01-001"),
            logging=LoggingConfig(log_level="DEBUG" if args.verbose else "INFO"),
        ),
    )
    engine.add_venue(
        venue=Venue(VENUE),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=CNY,
        starting_balances=[Money.from_str(args.starting_balance)],
        default_leverage=Decimal(1),
        bar_execution=True,
    )
    for instrument in instruments.values():
        engine.add_instrument(instrument)

    account_id = AccountId(f"{VENUE}-001")
    strategy = SleeveExecutor(
        bar_types,
        account_id,
        trade_size=args.trade_size,
        fast_period=args.fast,
        slow_period=args.slow,
        max_order_quantity=args.max_order_quantity,
        max_position=args.max_position,
        max_daily_sends=args.max_daily_sends,
        close_reserve=args.close_reserve,
        limit_offset_ticks=args.limit_offset_ticks,
        order_timeout_bars=args.order_timeout_bars,
    )
    engine.add_strategy(strategy)
    engine.add_data(bars, validate=True)

    started = time.perf_counter()
    engine.run()
    elapsed = time.perf_counter() - started

    stats = strategy.stats
    print(
        f"[run] bars={stats['bars']} warmup={stats['warmup']} signals={stats['signals']} "
        f"submitted={stats['submitted']} filled={stats['filled']} "
        f"canceled={stats['canceled']} (timeout {stats['timeout_cancel']}) "
        f"waited={stats['waited']} local_denied={stats['denied_local']} "
        f"native_denied={stats['denied']} rejected={stats['rejected']}",
    )
    if strategy.denials:
        print(f"[run] local_denied detail: {dict(strategy.denials)}")

    sleeve = strategy.sleeve
    print(
        f"[account] {sleeve.account_id} free={sleeve.native_free()} "
        f"locked={sleeve.account.balance_locked(CNY)} "
        f"reserved={sleeve.reserved()} available={sleeve.available()}",
    )
    print(
        f"[pnl] realized={strategy.portfolio.realized_pnls(account_id=account_id)} "
        f"unrealized={strategy.portfolio.unrealized_pnls(account_id=account_id)}",
    )
    for position in strategy.cache.positions_open(strategy_id=strategy.id):
        print(
            f"[position] {position.instrument_id} {position.side.name} qty={position.quantity} "
            f"avg_px_open={position.avg_px_open}",
        )

    print(f"[fills] {len(engine.trader.generate_order_fills_report())} fill(s)")
    print(f"[perf] {elapsed:.2f}s, {len(bars) / elapsed:,.0f} bars/s")
    engine.dispose()


if __name__ == "__main__":
    main()