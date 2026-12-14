"""B1／B2／B3 演示：原生 MarginAccount 装配、本户可用资金与提交前检查（D11／D08）。

在 identity（01_identity）基础上保留 A1/A2/A3 能力（身份、归属视图、启动表述），本目录新增：

- B1：回测引擎创建 MarginAccount（CCFX-001），本户起始资金注入账户余额；
- B2：策略可用 = 原生 free − 提交前临时预留；订单受理后预留交接给原生锁定；
- B3：需求 > 可用时本地拒单（默认「充足」「不足」两个场景对照）。

运行：
    /workspace/worker/env/ctp-nautilus-uv/bin/python run_funds.py
    /workspace/worker/env/ctp-nautilus-uv/bin/python run_funds.py --day 20260107 --verbose
"""

from __future__ import annotations

import argparse
from decimal import Decimal

from loader import VENUE
from loader import load_day
from strategy import SleeveExecutor
from strategy import SleeveExecutorConfig

from nautilus_trader.adapters.ctp import CtpBar  # noqa: F401  注册 CtpBar codec
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AccountType
from nautilus_trader.model.enums import OmsType
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Money


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="B1/B2 虚拟户资金视图演示（dx1 CtpBar）")
    parser.add_argument("--day", default="20260106", help="YYYYMMDD")
    parser.add_argument("--symbol", default="IH", help="品种根")
    parser.add_argument("--pick", type=int, default=3, help="当日第几小合约")
    parser.add_argument(
        "--starting-balance",
        default=None,
        help="只跑指定起始资金的场景（默认跑充足/不足两个场景）",
    )
    parser.add_argument("--quantity", type=int, default=2, help="演示下单手数")
    parser.add_argument("--verbose", action="store_true", help="输出 DEBUG 日志")
    return parser.parse_args()


# 默认两个场景：资金充足 → 正常预留并成交（B1/B2）；资金不足 → B3 检查拒单
SCENARIOS = [
    ("充足", "1000000 CNY"),
    ("不足", "150000 CNY"),
]


def run_scenario(name: str, starting_balance: str, args: argparse.Namespace) -> None:
    print(f"\n[scene] {name}：起始资金 {starting_balance}，下单 {args.quantity} 手")
    bars, instrument = load_day(args.day, args.symbol, args.pick)
    print(f"[load] {args.day} {instrument.id} {len(bars)} bars")

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("D01-003"),
            logging=LoggingConfig(log_level="DEBUG" if args.verbose else "INFO"),
        ),
    )
    # B1：AccountType.MARGIN → 引擎创建 MarginAccount；起始资金 = 本户获配资金
    engine.add_venue(
        venue=Venue(VENUE),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=CNY,
        starting_balances=[Money.from_str(starting_balance)],
        default_leverage=Decimal(1),
        bar_execution=True,
    )
    engine.add_instrument(instrument)

    account_id = AccountId(f"{VENUE}-001")
    strategy = SleeveExecutor(
        SleeveExecutorConfig(
            strategy_id="VH",
            order_id_tag="B1B2",
            bar_type=BarType.from_str(f"{instrument.id}-1-MINUTE-LAST-EXTERNAL"),
            account_id=account_id,
            quantity=args.quantity,
        ),
    )
    engine.add_strategy(strategy)
    engine.add_data(bars, validate=True)
    engine.run()

    account = engine.cache.account(account_id)
    free = strategy.sleeve.native_free()
    reserved = strategy.sleeve.reserved()
    print(
        f"[B1] 虚拟户 {strategy.sleeve.strategy_id} 账户 {account.id} type={account.type.name} "
        f"total={account.balance_total(CNY)} free={free} "
        f"locked={account.balance_locked(CNY)} 维持保证金={account.total_margin_maint(CNY)}",
    )
    print(
        f"[B2] 期末 reserved={reserved} available={strategy.sleeve.available()} "
        f"（free − reserved = {free - reserved}）",
    )
    # A2：归属保留——本户订单、持仓、成交都按 StrategyId 汇总
    orders = engine.cache.orders(strategy_id=strategy.id)
    positions = engine.cache.positions_open(strategy_id=strategy.id)
    fills = engine.trader.generate_order_fills_report()
    print(f"[A2] 本户订单 {len(orders)} 笔、持仓 {len(positions)} 笔、成交 {len(fills)} 笔")
    for order in orders:
        print(
            f"[A2] 本户订单 {order.client_order_id} {order.side.name} {order.status.name} "
            f"成交 {order.filled_qty} @ {order.avg_px} 归属={order.strategy_id}",
        )
    for position in positions:
        print(
            f"[A2] 本户持仓 {position.instrument_id} {position.side.name} "
            f"{position.quantity} @ {position.avg_px_open} 归属={position.strategy_id}",
        )
    engine.dispose()


def main() -> None:
    args = parse_args()
    if args.starting_balance:
        scenarios = [("自定义", args.starting_balance)]
    else:
        scenarios = SCENARIOS
    for name, balance in scenarios:
        run_scenario(name, balance, args)


if __name__ == "__main__":
    main()