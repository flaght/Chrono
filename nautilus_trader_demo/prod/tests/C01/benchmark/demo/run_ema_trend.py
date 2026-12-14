"""C01 benchmark 演示：固定 rb2605 合约的 EMA 趋势策略回测。

运行（与 D13 相同的解释器）：

    cd prod/tests/C01/benchmark
    /workspace/worker/env/nautilus-uv/bin/python -m demo.run_ema_trend

常用参数：

    --symbol rb2605            固定合约，不做主力切换
    --start 2026-01-05         数据起点（交易日）
    --end 2026-04-30           数据终点（交易日）
    --trading-start 2026-01-06T09:00:00+08:00   正式交易起点（之前只预热）
    --fast 12 --slow 26 --trade-size 2
    --chunk-size 2000          非空，按 D16 分批回放
    --verbose                  打开 NT 日志
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # 支持 python demo/run_ema_trend.py 直接运行
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from c01.backtest import BacktestSpec, run_backtest
from c01.data import data_inventory


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="C01 EMA 趋势策略回测（固定合约、无主力切换）")
    parser.add_argument("--symbol", default="rb2605")
    parser.add_argument("--start", default="2026-01-05")
    parser.add_argument("--end", default="2026-04-30")
    parser.add_argument("--trading-start", default="2026-01-06T09:00:00+08:00")
    parser.add_argument("--fast", type=int, default=12)
    parser.add_argument("--slow", type=int, default=26)
    parser.add_argument("--trade-size", type=int, default=2)
    parser.add_argument("--max-order-quantity", default="5")
    parser.add_argument("--max-position-quantity", default="2")
    parser.add_argument("--max-daily-sends", type=int, default=200)
    parser.add_argument("--daily-close-reserve", type=int, default=20)
    parser.add_argument("--order-timeout-bars", type=int, default=2)
    parser.add_argument("--limit-offset-ticks", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=2_000)
    parser.add_argument("--starting-balance", default="1_000_000 CNY")
    parser.add_argument("--catalog", default=None, help="标准数据目录，默认 benchmark/catalog")
    parser.add_argument("--output", default=None, help="报告输出目录，默认 benchmark/output")
    parser.add_argument("--verbose", action="store_true", help="打开 NT 日志")
    return parser.parse_args(argv)


def spec_from_args(args: argparse.Namespace) -> BacktestSpec:
    kwargs = {}
    if args.catalog:
        kwargs["catalog_dir"] = Path(args.catalog)
    if args.output:
        kwargs["output_dir"] = Path(args.output)
    return BacktestSpec(
        symbol=args.symbol,
        start_day=args.start,
        end_day=args.end,
        trading_start=args.trading_start,
        fast_ema_period=args.fast,
        slow_ema_period=args.slow,
        trade_size=args.trade_size,
        max_order_quantity=args.max_order_quantity,
        max_position_quantity=args.max_position_quantity,
        max_daily_sends=args.max_daily_sends,
        daily_close_reserve=args.daily_close_reserve,
        order_timeout_bars=args.order_timeout_bars,
        limit_offset_ticks=args.limit_offset_ticks,
        chunk_size=args.chunk_size,
        starting_balance=args.starting_balance,
        bypass_logging=not args.verbose,
        **kwargs,
    )


def main(argv: list[str] | None = None) -> int:
    spec = spec_from_args(parse_args(argv))

    print("== 原始数据清点（四个目录）==")
    print(json.dumps(data_inventory(spec.data_dir), ensure_ascii=False, indent=2))

    summary = run_backtest(spec)

    catalog = summary["catalog"]
    print("\n== 标准目录（D16）==")
    print(
        f"合约 {catalog['contract']['instrument_id']}  "
        f"乘数 {catalog['contract']['multiplier']}  最小变动 {catalog['contract']['price_increment']}  "
        f"到期 {catalog['contract']['expiration']}  费率 {catalog['contract']['fee_rate']}"
        f"（{catalog['contract']['fee_note']}）",
    )
    data = catalog["data"]
    print(
        f"Bar {data['bar_count']} 根，{data['trading_days']} 个交易日，"
        f"{data['first_day']}—{data['last_day']}，时段 {data['session']}",
    )

    print("\n== 策略与执行 ==")
    strategy = summary["strategy"]
    print(
        f"正式起点 {strategy['trading_start']} 前的预热 Bar：{summary['counts']['warmup_bars']}；"
        f"正式段信号 Bar：{summary['counts']['signals']}",
    )
    stats = summary["execution"]["stats"]
    print(
        f"目标意图 {stats['intents']}，提交 {stats['submitted']}，成交 {stats['filled_orders']}，"
        f"本地风控拒单 {stats['risk_denied']}，在途等待 {stats['wait_inflight']}，"
        f"超时撤单 {stats['canceled_timeout']}，原生拒单/拒绝 {stats['native_rejected']}/"
        f"{stats['native_denied']}",
    )
    print(
        f"期末可用 {summary['execution']['funds']['available']}，"
        f"未释放预留 {summary['reserved_at_end']}；"
        f"当日次数 {summary['execution']['budget']}",
    )

    print("\n== 绩效（NT PortfolioAnalyzer）==")
    performance = summary["performance"]
    for key in ("pnls", "returns", "general"):
        if key in performance:
            print(f"[{key}]")
            for name, value in performance[key].items():
                print(f"  {name}: {value}")
        elif f"{key}_error" in performance:
            print(f"[{key}] 未生成：{performance[f'{key}_error']}")

    print("\n== 报告 ==")
    for name, path in summary["reports"].items():
        print(f"  {name}: {path}")
    print(f"\n耗时 {summary['elapsed_seconds']} 秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())