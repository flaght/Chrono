"""A1／A2／A3 演示：同一原生账户下两个虚拟户的身份与归属。

- A1：每户 = 稳定 StrategyId + 本地虚拟 AccountId（回测引擎创建）；
- A2：两户在同一个账户上各下一笔方向不同的单，订单、成交、持仓
  按 StrategyId 归属，各自查询只看到自己的部分；
- A3：Live 启动与回测启动分开。回测执行层是 NT 模拟交易所，没有独立的
  真实账户；真实账户（CTP/BN）只在 Live 执行层持有，本目录只演示回测启动。

运行：
    /workspace/worker/env/ctp-nautilus-uv/bin/python run_identity.py
    /workspace/worker/env/ctp-nautilus-uv/bin/python run_identity.py --day 20260107 --verbose
"""

from __future__ import annotations

import argparse
from decimal import Decimal

from identity import SleeveIdentity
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
    parser = argparse.ArgumentParser(description="A1/A2/A3 虚拟户身份与归属演示")
    parser.add_argument("--day", default="20260106", help="YYYYMMDD")
    parser.add_argument("--symbol", default="IH", help="品种根")
    parser.add_argument("--pick", type=int, default=3, help="当日第几小合约")
    parser.add_argument("--verbose", action="store_true", help="输出 DEBUG 日志")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bars, instrument = load_day(args.day, args.symbol, args.pick)
    print(f"[load] {args.day} {instrument.id} {len(bars)} bars")

    # A3：Live 启动与回测启动分开。回测执行层是 NT 模拟交易所，没有真实账户；
    # 策略可见身份只有 StrategyId + 本地虚拟 AccountId。Live 的真实账户
    # （CTP/BN 等）由执行层适配器持有并映射，不在本目录实现。

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("D01-002"),
            logging=LoggingConfig(log_level="DEBUG" if args.verbose else "INFO"),
        ),
    )
    engine.add_venue(
        venue=Venue(VENUE),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=CNY,
        starting_balances=[Money.from_str("1000000 CNY")],
        default_leverage=Decimal(1),
        bar_execution=True,
    )
    engine.add_instrument(instrument)

    # A1：两户分别用稳定的 StrategyId；AccountId 取回测引擎创建的本地虚拟账户。
    # 本示例两户共用同一账户，只演示归属；每户独立资金需每户独立引擎（D11 边界）。
    account_id = AccountId(f"{VENUE}-001")
    bar_type = BarType.from_str(f"{instrument.id}-1-MINUTE-LAST-EXTERNAL")
    sleeves = [
        SleeveExecutor(
            SleeveExecutorConfig(
                strategy_id="VH",
                order_id_tag="A",  # 最终 StrategyId = "VH" + "A"（缺 tag 会被 Trader 改名）
                bar_type=bar_type,
                account_id=account_id,
                order_side="BUY",
                quantity=2,
            ),
        ),
        SleeveExecutor(
            SleeveExecutorConfig(
                strategy_id="VH",
                order_id_tag="B",
                bar_type=bar_type,
                account_id=account_id,
                order_side="SELL",
                quantity=1,
            ),
        ),
    ]
    for sleeve in sleeves:
        engine.add_strategy(sleeve)
    engine.add_data(bars, validate=True)
    engine.run()

    print("[A1] 注册后的执行身份（以 executor.id 为准）：")
    for sleeve in sleeves:
        identity = SleeveIdentity(strategy_id=sleeve.id, account_id=sleeve.account_id)
        account = identity.account(engine.cache)
        print(
            f"[A1]   config={sleeve.config.strategy_id}/{sleeve.config.order_id_tag} "
            f"-> executor.id={sleeve.id} account={identity.account_id} "
            f"free={account.balance_free(CNY)}",
        )

    # A2：宿主视角与户视角对照，各自只看到自己的归属
    print(f"[A2] 账户全部订单 {len(engine.cache.orders())} 笔；按户查询：")
    for sleeve in sleeves:
        orders = engine.cache.orders(strategy_id=sleeve.id)
        positions = engine.cache.positions_open(strategy_id=sleeve.id)
        print(
            f"[A2]   {sleeve.id} orders={[(str(o.client_order_id), o.side.name, o.status.name) for o in orders]}",
        )
        print(
            f"[A2]   {sleeve.id} positions="
            f"{[(p.side.name, str(p.quantity), str(p.avg_px_open)) for p in positions]}",
        )

    fills = engine.trader.generate_order_fills_report()
    print(f"[A2] 成交按原订单归属，共 {len(fills)} 笔：")
    for client_order_id, row in fills.iterrows():
        print(
            f"[A2]   {client_order_id} strategy={row['strategy_id']} "
            f"{row['side']} filled={row['filled_qty']} avg_px={row['avg_px']}",
        )

    # A3：策略视图里只有本地虚拟 AccountId；回测执行层是模拟交易所，没有真实账户可暴露
    print(f"[A3] 策略可见仅 account_id={account_id}（本地虚拟）；执行层为 NT 模拟交易所")
    engine.dispose()


if __name__ == "__main__":
    main()