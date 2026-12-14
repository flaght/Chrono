"""E3/E4/E5 演示：有在途不追加、反手先平后开、平仓腿参数（D01/D04）。

在 09_orders_e1e2（E1/E2）基础上增量实现：

- 前 21 根 Bar 与 09 相同（含 E1/E2 目标驱动段）；
- 第 23~28 根 Bar 新增：目标 −10（持仓 +10）→ 反手先平 10（E4/E5）；目标 −10 → 开空 10（E4 第二轮）；
  目标 −30 → 远价挂卖 20 造在途（E3）；目标 −40 → 在途未清 → 等待（E3）；撤单后目标 −40 → 开空 30；
  第 30 根输出汇总视图。

本轮变更（相对 09_orders_e1e2）在代码中以 "# 10 新增" / "# 10 调整" 注释标出，清单见 readme：
E3/E4/E5 全部在 strategy.py 内（等待/反手分支 + _submit 的平空方向），
本文件仅改 TraderId / order_id_tag / 文档串。

运行：
    /workspace/worker/env/ctp-nautilus-uv/bin/python run_orders.py
    /workspace/worker/env/ctp-nautilus-uv/bin/python run_orders.py --quantity 50 --verbose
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
from nautilus_trader.examples.algorithms.twap import TWAPExecAlgorithm
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AccountType
from nautilus_trader.model.enums import OmsType
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Money


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E3/E4/E5 在途等待、反手先平后开与平仓腿参数演示（dx1 CtpBar）")
    parser.add_argument("--day", default="20260106", help="YYYYMMDD")
    parser.add_argument("--symbol", default="IH", help="品种根")
    parser.add_argument("--pick", type=int, default=2, help="当日第几小合约（默认 2 = 低流动性远月）")
    parser.add_argument("--starting-balance", default="5000000 CNY", help="本户起始资金")
    parser.add_argument("--quantity", type=int, default=30, help="开仓单下单手数")
    parser.add_argument("--verbose", action="store_true", help="输出 DEBUG 日志")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bars, instrument = load_day(args.day, args.symbol, args.pick)
    print(f"[load] {args.day} {instrument.id} {len(bars)} bars")

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("D01-011"),  # 10 调整（09 为 D01-010）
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
        liquidity_consumption=True,  # 低流动性合约下把 30 手拆成两笔成交
    )
    engine.add_instrument(instrument)
    # 08 新增（D2）：注册官方 TWAP 执行算法（主单→实际子单由它派生）
    engine.add_exec_algorithm(TWAPExecAlgorithm())

    account_id = AccountId(f"{VENUE}-001")
    strategy = SleeveExecutor(
        SleeveExecutorConfig(
            strategy_id="VH",
            order_id_tag="E3E4E5",  # 10 调整（09 为 E1E2）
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
    print(f"[A2] 本户订单 {len(orders)} 笔、持仓 {len(positions)} 笔")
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


if __name__ == "__main__":
    main()