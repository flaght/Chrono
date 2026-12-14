"""18_algo_select：TWAP / limit_reprice 由参数选择（D01/A2）。

装配、数据、风控与 1~52 根 Bar 剧本与 16 完全一致；唯一变量是第 7 根 Bar 的
执行算法：

    --algorithm twap           市价主单 + TWAPExecAlgorithm（时间切片）
    --algorithm limit-reprice  远价限价主单 + LimitRepriceExecAlgorithm（撤单重报）

运行：
    /workspace/worker/env/ctp-nautilus-uv/bin/python run_lifecycle.py --algorithm twap
    /workspace/worker/env/ctp-nautilus-uv/bin/python run_lifecycle.py --algorithm limit-reprice
"""

from __future__ import annotations

import argparse
from decimal import Decimal
from pathlib import Path

from algorithm import LimitRepriceExecAlgorithm
from loader import VENUE
from loader import load_day
from settlement import SettlementPrices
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
from nautilus_trader.model.enums import OrderStatus
from nautilus_trader.model.enums import TimeInForce
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Money
from nautilus_trader.model.objects import Quantity


DAILY_DIR = Path("/workspace/data/temp_bomber1/dx1/data/daily/fut")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="H1 新建空户 / H3 每户独立引擎演示（dx1 CtpBar）")
    parser.add_argument("--day", default="20260106", help="YYYYMMDD")
    parser.add_argument("--symbol", default="IH", help="品种根")
    parser.add_argument("--pick", type=int, default=2, help="当日第几小合约（默认 2 = 低流动性远月）")
    parser.add_argument("--starting-balance", default="5000000 CNY", help="A 户起始资金")
    parser.add_argument("--starting-balance-b", default="3000000 CNY", help="B 户起始资金（两户独立入账）")
    parser.add_argument("--quantity", type=int, default=30, help="开仓单下单手数")
    parser.add_argument(
        "--algorithm",
        choices=["twap", "limit-reprice"],
        default="twap",
        help="执行算法：twap / limit-reprice",
    )
    parser.add_argument("--daily-dir", default=str(DAILY_DIR), help="日频结算价目录（daily/fut 或 daily/opt）")
    parser.add_argument("--verbose", action="store_true", help="输出 DEBUG 日志")
    return parser.parse_args()


def build_engine(trader_id, order_id_tag, starting, quantity, bars, instrument, verbose, algorithm):
    """H1：每户一个原生回测引擎——本户起始资金只在这里注入一次。"""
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
        starting_balances=[starting],
        default_leverage=Decimal(1),
        bar_execution=True,
        liquidity_consumption=True,  # 低流动性合约下把 30 手拆成两笔成交
    )
    engine.add_instrument(instrument)
    # 18 新增（A2）：按参数注册对应执行算法
    if algorithm == "twap":
        engine.add_exec_algorithm(TWAPExecAlgorithm())
    else:
        engine.add_exec_algorithm(LimitRepriceExecAlgorithm())
    strategy = SleeveExecutor(
        SleeveExecutorConfig(
            strategy_id="VH",
            order_id_tag=order_id_tag,
            bar_type=BarType.from_str(f"{instrument.id}-1-MINUTE-LAST-EXTERNAL"),
            account_id=AccountId(f"{VENUE}-001"),
            quantity=quantity,
            # 15 调整（D3）：CTP 参数由 runner 注入，策略不感知 venue
            limit_time_in_force=TimeInForce.DAY,
            market_time_in_force=TimeInForce.GTC,
            exec_algorithm=algorithm.upper(),
        ),
    )
    engine.add_strategy(strategy)
    # 15 新增（E1）：一策略一引擎，防止误加第二个策略导致共享账户
    assert len(engine.trader.strategies()) == 1, "one strategy per engine"
    engine.add_data(bars, validate=True)
    return engine, strategy


def report_empty(engine, label):
    """H1/H3：建户前的空引擎状态（账户由回测客户端在 run 初始化时生成）。"""
    print(
        f"{label} accounts={len(engine.cache.accounts())} "
        f"orders={len(engine.cache.orders())} positions={len(engine.cache.positions())}",
    )


def report_h1(engine, strategy, account_id, tag, instrument, bars):
    """H1：核验本户账户、起始入账、保证金模型与订单路由。"""
    account = engine.cache.account(account_id)
    venue_account = engine.cache.account_for_venue(Venue(VENUE))
    orders = engine.cache.orders(strategy_id=strategy.id)
    routed = [order for order in orders if order.account_id is not None]
    wrong = sum(order.account_id != account_id for order in routed)
    margin = account.calculate_margin_init(
        instrument=instrument,
        quantity=Quantity.from_int(1),
        price=bars[-1].close,
    )
    print(
        f"[H1] {tag} 建户 {account.id} type={account.type.name} base={account.base_currency} "
        f"起始={account.starting_balances()[CNY]}（add_venue 注入一次）",
    )
    print(
        f"[H1] {tag} 模型/路由 account_for_venue={venue_account.id} "
        f"accounts={len(engine.cache.accounts())} 1手初始保证金={margin} "
        f"本户订单 {len(orders)} 笔（已路由 {len(routed)}，错户 {wrong}）",
    )


def report_h3(tag, engine, strategy, account_id):
    """H3：本引擎内的账户/订单/持仓摘要；返回首单，供另一引擎交叉核验。"""
    account = engine.cache.account(account_id)
    orders = engine.cache.orders(strategy_id=strategy.id)
    positions = engine.cache.positions_open(strategy_id=strategy.id)
    print(
        f"[G1] {tag} 期末 realized={strategy.portfolio.realized_pnls(account_id=account_id)} "
        f"unrealized={strategy.portfolio.unrealized_pnls(account_id=account_id)}",
    )
    print(
        f"[H3] {tag} 户 total={account.balance_total(CNY)} "
        f"订单={len(orders)} 持仓={len(positions)}",
    )
    # 15 新增（B3）：原生账户/成交/持仓报表（只读输出）
    print(f"[B3] {tag} 账户报表\n{engine.trader.generate_account_report(Venue(VENUE)).to_string()}")
    print(f"[B3] {tag} 成交报表\n{engine.trader.generate_order_fills_report().to_string()}")
    print(f"[B3] {tag} 持仓报表\n{engine.trader.generate_positions_report().to_string()}")
    return orders[0].client_order_id if orders else None


def report_algo(engine, strategy, tag):
    """A2：算法主/子单终态（主单 INITIALIZED 表示任务已结束、剩余量未发）。"""
    orders = [o for o in engine.cache.orders(strategy_id=strategy.id) if o.exec_algorithm_id]
    print(
        f"[A2] {tag} 算法单 {len(orders)} 笔"
        f"（主 {sum(o.is_primary for o in orders)}，子 {sum(not o.is_primary for o in orders)}），"
        f"撤单 {sum(o.status == OrderStatus.CANCELED for o in orders)}，"
        f"成交 {sum(o.status == OrderStatus.FILLED for o in orders)}",
    )
    for order in orders:
        price = order.price if order.has_price else None
        print(
            f"    {order.client_order_id} primary={order.is_primary} {order.status.name} "
            f"{order.filled_qty}/{order.quantity} price={price}",
        )


def report_settlement(engine, strategy, tag, day, daily_dir):
    """日频结算：期末持仓按 settlePrice 盯市，期货/期权同一接口。"""
    positions = engine.cache.positions_open(strategy_id=strategy.id)
    if not positions:
        print(f"[SETTLE] {tag} 无持仓，跳过结算盯市")
        return
    if not Path(daily_dir).exists():
        print(f"[SETTLE] {tag} 结算目录不存在 {daily_dir}，跳过")
        return
    prices = SettlementPrices(daily_dir)
    account = strategy.portfolio.unrealized_pnls(account_id=strategy.account_id)
    account_unrealized = sum((money.as_decimal() for money in account.values()), Decimal(0))
    total = Decimal(0)
    for position in positions:
        instrument = engine.cache.instrument(position.instrument_id)
        settle, pnl = prices.pnl(day, position, instrument)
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


def main() -> None:
    args = parse_args()
    bars, instrument = load_day(args.day, args.symbol, args.pick)
    print(f"[load] {args.day} {instrument.id} {len(bars)} bars")
    account_id = AccountId(f"{VENUE}-001")

    # 14 新增（H1）：A 户——建户前引擎为空，账户由原生回测客户端在初始化时生成
    engine_a, strategy_a = build_engine(
        "D01-015",
        "H1A",
        Money.from_str(args.starting_balance),
        args.quantity,
        bars,
        instrument,
        args.verbose,
        args.algorithm,
    )
    report_empty(engine_a, "[H1] A 建户前")
    engine_a.run()
    report_h1(engine_a, strategy_a, account_id, "A", instrument, bars)
    first_a = report_h3("A", engine_a, strategy_a, account_id)
    report_algo(engine_a, strategy_a, "A")
    report_settlement(engine_a, strategy_a, "A", args.day, args.daily_dir)
    engine_a.dispose()  # 官方口径：顺序运行，跑完 dispose 再建下一户

    # 14 新增（H3）：B 户——新引擎、不同起始资金，看不到 A 户任何状态
    engine_b, strategy_b = build_engine(
        "D01-016",
        "H1B",
        Money.from_str(args.starting_balance_b),
        args.quantity,
        bars,
        instrument,
        args.verbose,
        args.algorithm,
    )
    report_empty(engine_b, "[H3] B 建户前（A 已 dispose）")
    engine_b.run()
    report_h1(engine_b, strategy_b, account_id, "B", instrument, bars)
    report_h3("B", engine_b, strategy_b, account_id)
    report_settlement(engine_b, strategy_b, "B", args.day, args.daily_dir)
    print(
        f"[H3] 交叉：B 引擎查 A 首单 {first_a} → {engine_b.cache.order(first_a)}；"
        f"两户同文本 AccountId={account_id}，各自建户、资金不共享",
    )
    engine_b.dispose()


if __name__ == "__main__":
    main()