"""dx1 数据源的 CTPBar 示例：先规划文件 → 再加载 → 最后回放。

三段式（先用最低成本确认「要读哪些文件」，再读盘、再回放）：
    [plan]   只遍历文件系统：逐日取该品种第 3 小合约（换月自动滚动），输出合约分段
    [load]   按规划结果读取 feather，构造原生 CtpBar（每个合约独立 instrument）
    [replay] BacktestEngine 回放，验证 on_bar 字段与 bar 撮合

依赖分层：
- NT 原生：BacktestEngine / Strategy / BarType / Price / Quantity 等
- DD1 补丁新增：nautilus_trader.adapters.ctp.CtpBar
- 本 demo 新增：本文件 + loader.py，未引入任何新的第三方库

运行：
    python run_example.py
    python run_example.py --begin-date 20260106 --end-date 20261201 --pick 2
    python run_example.py --symbol IF --begin-date 20261028 --end-date 20261106

"""

import argparse
import time
from decimal import Decimal

# DD1 新增：带成交额/持仓量/vwap 的 Bar 子类，import 时同时注册序列化与 Arrow codec
from nautilus_trader.adapters.ctp import CtpBar

# 以下均为 NT 原生组件
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.core.datetime import unix_nanos_to_dt
from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AccountType
from nautilus_trader.model.enums import OmsType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.model.identifiers import Venue
from nautilus_trader.model.objects import Money
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

# 本 demo 新增的数据规划与加载层
from loader import DEFAULT_PICK
from loader import VENUE
from loader import load_bars
from loader import plan_load


class DemoStrategy(Strategy):
    """最小演示策略：统计 bar 数量/成交额/持仓量，并在第 3 根 bar 下 1 手市价单。"""

    def __init__(self, bar_types: list[BarType]):
        super().__init__()
        self.bar_types = bar_types
        self.callbacks = 0
        self.turnover_sum = Decimal(0)  # 成交额累计，用 Decimal 避免浮点误差
        self.first_oi: Decimal | None = None
        self.last_oi: Decimal | None = None
        self.bar_class = ""
        self.instruments_seen: list[str] = []  # 记录换月顺序
        self.sent = False
        self.fills = 0

    def on_start(self):
        # 换月滚动后会有多支合约，逐一订阅
        for bar_type in self.bar_types:
            self.subscribe_bars(bar_type)

    def on_bar(self, bar):
        # 能进入这里说明 CtpBar 被原生 Bar 通道分发（而不是 CustomData 通道）
        self.callbacks += 1
        self.bar_class = type(bar).__name__
        self.turnover_sum += bar.value
        if self.first_oi is None:
            self.first_oi = bar.open_interest
        self.last_oi = bar.open_interest

        instrument_id = str(bar.bar_type.instrument_id)
        if not self.instruments_seen or self.instruments_seen[-1] != instrument_id:
            self.instruments_seen.append(instrument_id)

        # 打印首根：核对 UTC 时间、扩展字段与来源留档
        if self.callbacks == 1:
            print(
                f"[bar sample] ts={unix_nanos_to_dt(bar.ts_event)} {bar!r} "
                f"trading_day={bar.trading_day} source={bar.source_json}",
            )

        # 第 3 根发一笔市价单：验证 bar_execution 能用 OHLC 合成 tick 成交
        if self.callbacks == 3 and not self.sent:
            self.sent = True
            self.submit_order(
                self.order_factory.market(
                    instrument_id=bar.bar_type.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=Quantity.from_int(1),
                ),
            )

    def on_order_filled(self, event):
        self.fills += 1
        side = "BUY" if event.order_side == OrderSide.BUY else "SELL"
        # 持仓跨越 expiration_ns 时，撮合引擎会做一次到期结算平仓，也会进到这里
        print(
            f"[fill] #{self.fills} {event.instrument_id} {side} "
            f"qty={event.last_qty} px={event.last_px} ts={unix_nanos_to_dt(event.ts_event)}",
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="IH", help="product root, e.g. IH")
    parser.add_argument("--begin-date", default="20261028", help="YYYYMMDD")
    parser.add_argument("--end-date", default=None, help="defaults to --begin-date")
    parser.add_argument(
        "--pick",
        type=int,
        default=DEFAULT_PICK,
        help=f"1-based contract rank per day (default: {DEFAULT_PICK})",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------- 1) 规划文件
    plan_started = time.perf_counter()
    plan = plan_load(args.symbol, args.begin_date, args.end_date, pick=args.pick)
    plan_ms = (time.perf_counter() - plan_started) * 1000

    print(
        f"[plan] {plan.root} {plan.begin}..{plan.end} pick #{args.pick}: "
        f"{len(plan.picks)} day(s), {len(plan.rolls)} contract segment(s), "
        f"{plan_ms:.1f} ms, filesystem only",
    )
    for contract, first, last, count in plan.rolls:
        print(f"[plan]   {contract}  {first}..{last}  {count} file(s)")
    if plan.skipped:
        print(
            f"[plan] skipped {len(plan.skipped)} day(s) with < {args.pick} contracts: "
            f"{', '.join(plan.skipped)}",
        )
    # 文件少时逐行列出，便于核对路径与文件名；长区间只看上面的分段摘要即可
    if len(plan.picks) <= 30:
        for pick in plan.picks:
            print(f"[plan]   {pick.day}/{pick.path.name}")

    # --------------------------------------------------------------- 2) 加载
    load_started = time.perf_counter()
    bars, instruments = load_bars(plan.picks)
    load_seconds = time.perf_counter() - load_started
    if not bars:
        raise SystemExit(f"no bars loaded from {len(plan.picks)} file(s)")

    expirations = ", ".join(
        f"{contract}->{unix_nanos_to_dt(instrument.expiration_ns).strftime('%Y-%m-%d')}"
        for contract, instrument in instruments.items()
    )
    print(f"[load] {len(bars)} bars, {len(instruments)} contract(s), {load_seconds:.2f}s")
    print(f"[load] expirations: {expirations}")

    # 数据覆盖范围：bar 时间戳为 bar 结束时刻，转本地时间更直观
    first, last = bars[0], bars[-1]
    print(
        f"[range] {unix_nanos_to_dt(first.ts_event).tz_convert('Asia/Shanghai'):%Y-%m-%d %H:%M}"
        f" .. {unix_nanos_to_dt(last.ts_event).tz_convert('Asia/Shanghai'):%Y-%m-%d %H:%M} CST | "
        f"trading_day {first.trading_day}..{last.trading_day} | "
        f"{len(plan.picks)} day(s), {len(bars)} bars",
    )

    # --------------------------------------------------------------- 3) 回放
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("DX1-DEMO"),
            logging=LoggingConfig(bypass_logging=True),  # 关掉默认日志，只留本脚本输出
        ),
    )
    engine.add_venue(
        venue=Venue(VENUE),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        base_currency=CNY,
        starting_balances=[Money(1_000_000, CNY)],
        default_leverage=Decimal(10),
        bar_execution=True,  # 关键：允许用 bar 的 O/H/L/C 合成 tick 进行撮合
    )
    for instrument in instruments.values():
        engine.add_instrument(instrument)

    bar_types = [
        BarType.from_str(f"{instrument.id}-1-MINUTE-LAST-EXTERNAL")
        for instrument in instruments.values()
    ]
    strategy = DemoStrategy(bar_types)
    engine.add_strategy(strategy)
    engine.add_data(bars, validate=True)

    replay_started = time.perf_counter()
    engine.run()
    replay_seconds = time.perf_counter() - replay_started

    # ------------------------------------------------------------ 结果汇总
    rate = len(bars) / replay_seconds if replay_seconds > 0 else 0.0
    print(f"[replay] on_bar={strategy.callbacks} type={strategy.bar_class}")
    print(f"[replay] contracts={len(strategy.instruments_seen)}: {', '.join(strategy.instruments_seen)}")
    print(
        f"[replay] turnover_sum={float(strategy.turnover_sum):.4e} "
        f"first_oi={strategy.first_oi} last_oi={strategy.last_oi}",
    )
    fills = engine.trader.generate_order_fills_report()
    print(f"[replay] fills={len(fills)} (strategy order only; expiry liquidation excluded)")
    if len(fills):
        cols = ["instrument_id", "side", "filled_qty", "avg_px", "status"]
        print(fills[cols].to_string(index=False))

    total_seconds = plan_ms / 1000 + load_seconds + replay_seconds
    print(
        f"[perf] plan={plan_ms:.1f}ms load={load_seconds:.2f}s "
        f"replay={replay_seconds:.2f}s total={total_seconds:.2f}s "
        f"bars_per_second={rate:,.0f}",
    )

    engine.dispose()


if __name__ == "__main__":
    main()