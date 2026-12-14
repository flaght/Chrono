"""C2/C3/C4 演示：平仓占用、可平量与今昨仓（D04）。

在 06_positions_c1（C1 净持仓）基础上增量实现：

- 第 1 根 Bar 开仓 30（分 12+18 成交）；
- 第 2 根 Bar 挂远价平仓单 12 手（不会成交）→ C2 平仓占用 12、C3 可平量 18；
- 第 4 根 Bar 提交平仓 25 手 → 可平量不足，本地拒单（不预留、不发送）；
- 第 5 根 Bar 撤远价单 → 占用释放回 0；
- 第 6 根 Bar 平仓 10 手成交 → 持仓 20；
- 第 7 根 Bar 策略输出 C1 净持仓 / C2 占用 / C3 可平量 / C4 今昨仓视图。

本轮变更（相对 06_positions_c1）在代码中以 "# 07 新增" / "# 07 调整" 注释标出，清单见 readme：
装配未变，仅改 TraderId / order_id_tag / 文档串。

运行：
    /workspace/worker/env/ctp-nautilus-uv/bin/python run_positions.py
    /workspace/worker/env/ctp-nautilus-uv/bin/python run_positions.py --quantity 50 --verbose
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
    parser = argparse.ArgumentParser(description="C2/C3/C4 平仓占用与可平量演示（dx1 CtpBar）")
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
            trader_id=TraderId("D01-008"),  # 07 调整（06 为 D01-007）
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

    account_id = AccountId(f"{VENUE}-001")
    strategy = SleeveExecutor(
        SleeveExecutorConfig(
            strategy_id="VH",
            order_id_tag="C2C4",  # 07 调整（06 为 C1）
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