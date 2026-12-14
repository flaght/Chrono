"""CTPBar 功能演示：扩展字段随 bar 进入 `on_bar`、Bar cache 与 bar 撮合。

验证链路：
    feather -> CtpBar -> engine.add_data -> on_bar(含成交额/持仓量) -> bar 撮合成交
    可选：ParquetDataCatalog 写入/回读（走 DD1 的 Rust 编解码）

依赖分层（详见 README「依赖来源」）：
- NT 原生：BacktestEngine / Strategy / BarType / Price / Quantity / ParquetDataCatalog 等
- DD1 补丁新增：nautilus_trader.adapters.ctp.CtpBar、parquet.py 的 CtpBar Rust 路由
- 本 demo 新增：本文件 + loader.py，未引入任何新的第三方库

运行：
    python run_example.py
    python run_example.py --begin-date 20260105 --end-date 20260131
    python run_example.py --catalog /tmp/ctpbar-catalog-01

跨日区间会把区间内所有存在文件的交易日一次性载入，用于观察回放性能。

"""

import argparse
import pdb  # 保留调试入口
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
from nautilus_trader.persistence.catalog import ParquetDataCatalog
from nautilus_trader.trading.strategy import Strategy

# 本 demo 新增的数据加载层
from loader import VENUE
from loader import build_instrument
from loader import load_bars_range


class DemoStrategy(Strategy):
    """最小演示策略：统计 bar 数量/成交额/持仓量，并在第 3 根 bar 下 1 手市价单。

    重点不是策略本身，而是验证 `on_bar` 收到的确实是 `CtpBar`，
    且扩展字段（value / open_interest / vwap）在回调中可直接读取。

    """

    def __init__(self, bar_type: BarType):
        super().__init__()
        self.bar_type = bar_type
        self.callbacks = 0
        self.turnover_sum = Decimal(0)  # 成交额累计，用 Decimal 避免浮点误差
        self.first_oi: Decimal | None = None  # 首根持仓量
        self.last_oi: Decimal | None = None  # 末根持仓量
        self.bar_class = ""  # 记录实际收到的类型名，用于确认是 CtpBar
        self.sent = False
        self.fills = 0

    def on_start(self):
        # 只订阅 bar：数据源只有分钟线，没有 tick
        self.subscribe_bars(self.bar_type)

    def on_bar(self, bar):
        # 能进入这里说明 CtpBar 被原生 Bar 通道分发（而不是 CustomData 通道）
        print(bar.to_dict(bar))
        self.callbacks += 1
        self.bar_class = type(bar).__name__
        self.turnover_sum += bar.value
        if self.first_oi is None:
            self.first_oi = bar.open_interest
        self.last_oi = bar.open_interest

        # 打印首根：核对 UTC 时间、扩展字段、trading_day 与来源留档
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
                    instrument_id=self.bar_type.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=Quantity.from_int(1),
                ),
            )

    def on_order_filled(self, event):
        # 成交回报：证明 bar 撮合链路真实走通
        self.fills += 1
        print(f"[fill] {event.instrument_id} qty={event.last_qty} px={event.last_px}")


def main() -> None:
    # ------------------------------------------------------------ 参数与数据加载
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="rb2610")
    parser.add_argument("--begin-date", default="20260105", help="first trading day, YYYYMMDD")
    parser.add_argument("--end-date", default="20260831", help="last trading day, YYYYMMDD")
    parser.add_argument("--expiration", default="2026-03-20", help="contract expiration date (UTC)")
    parser.add_argument("--catalog", default=None, help="optional ParquetDataCatalog roundtrip path")
    args = parser.parse_args()

    instrument = build_instrument(args.symbol, args.expiration)
    # 外部数据必须标注聚合来源 EXTERNAL，否则 engine.add_data 会拒绝
    bar_type = BarType.from_str(f"{instrument.id}-1-MINUTE-LAST-EXTERNAL")

    # 一次性载入区间内所有交易日的分钟 bar（跨日区间用于观察回放性能）
    load_started = time.perf_counter()
    bars, days = load_bars_range(
        args.symbol,
        args.begin_date,
        args.end_date,
        instrument,
        bar_type,
    )
    load_seconds = time.perf_counter() - load_started
    print(
        f"[load] {args.symbol} {args.begin_date}..{args.end_date} -> "
        f"{len(days)} days, {len(bars)} bars, {load_seconds:.2f}s",
    )
    if not bars:
        raise SystemExit(f"no bars for {args.symbol} in {args.begin_date}..{args.end_date}")

    # 到期兜底：expiration 早于最后一根 bar 时撮合引擎判定合约到期、订单不会成交
    if bars[-1].ts_event > instrument.expiration_ns:
        raise SystemExit(
            f"expiration {args.expiration} is before the last bar; pass a later --expiration",
        )

    # ------------------------------------------------------------------ 回测引擎
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("CTPBAR-DEMO"),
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
    engine.add_instrument(instrument)

    # 策略 + 数据：add_data(validate=True) 会校验首元素是 Bar 且聚合来源为 EXTERNAL
    strategy = DemoStrategy(bar_type)
    engine.add_strategy(strategy)
    engine.add_data(bars, validate=True)
    run_started = time.perf_counter()
    engine.run()
    run_seconds = time.perf_counter() - run_started

    # -------------------------------------------------------------------- 结果汇总
    print(f"[on_bar] callbacks={strategy.callbacks} type={strategy.bar_class}")
    print(
        f"[on_bar] turnover_sum={float(strategy.turnover_sum):.4e} "
        f"first_oi={strategy.first_oi} last_oi={strategy.last_oi}",
    )
    fills = engine.trader.generate_order_fills_report()
    print(f"[exec] fills={len(fills)} entries={strategy.fills}")
    if len(fills):
        cols = ["instrument_id", "side", "filled_qty", "avg_px", "status"]
        print(fills[cols].to_string(index=False))

    # 回放吞吐：跨日数据才有意义，单日数值仅供参考
    rate = len(bars) / run_seconds if run_seconds > 0 else 0.0
    print(
        f"[perf] load={load_seconds:.2f}s backtest={run_seconds:.2f}s "
        f"bars_per_second={rate:,.0f}",
    )

    # --------------------------------------------------- 可选：catalog 写入与回读
    # CtpBar 在 DD1 补丁下走 Rust 编解码：
    # 写入由 register_rust_custom_serializer 注册的函数完成；
    # 查询按类名命中 _RUST_CUSTOM_DATA_TYPES 后交给 Rust 解码器还原
    if args.catalog:
        catalog = ParquetDataCatalog(args.catalog)
        catalog.write_data([instrument])
        catalog.write_data(bars)
        restored = catalog.query(data_cls=CtpBar, identifiers=[str(bar_type)])

        # 逐条比对关键字段，确认扩展字段没有在往返中丢失或变形
        mismatches = sum(
            1
            for before, after in zip(bars, restored)
            if before.ts_event != after.ts_event
            or str(before.close) != str(after.close)
            or before.value != after.value
            or before.open_interest != after.open_interest
        )
        print(
            f"[catalog] path={args.catalog} wrote={len(bars)} read={len(restored)} "
            f"mismatches={mismatches}",
        )

    engine.dispose()


if __name__ == "__main__":
    main()