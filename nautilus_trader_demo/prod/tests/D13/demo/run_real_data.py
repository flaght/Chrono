"""D13 演示：用真实 CTP 数据跑「四角色 → 换月 → 连续复权」全链路。

运行（使用已安装 nautilus_trader 的解释器）：

    cd prod/tests/D13
    /workspace/worker/env/nautilus-uv/bin/python -m demo.run_real_data

数据（只读，不复制、不改写）：

    /workspace/data/temp_bomber1/ctp/role/fut_basic.feather
    /workspace/data/temp_bomber1/ctp/daily/fut/<date>.feather
    /workspace/data/temp_bomber1/ctp/kline/fut/<YYYYMMDD>/<symbol>_<YYYYMMDD>.feather
    /workspace/data/temp_bomber1/ctp/role/fut_contract.feather（旧口径对照）

演示口径：

1. ``fut_basic`` 合约定义 → NT ``FuturesContract``（RB 商品、IF 股指）。
2. ``daily`` 日频文件 → 交易日历与昨日统计 JSON，交给 ``FuturesTermActor``。
3. ``TestClock`` 逐交易日推进 Actor，输出四角色快照与主力换月点。
4. 与旧 ``fut_contract.feather`` 对照主力结果差异。
5. 真实 kline 分钟 Bar → ``ParquetDataCatalog`` → ``BacktestNode``，
   用 ``BACKWARD_SPREAD`` 验证换月接缝复权（RB rb2605→rb2610 @ 2026-04-03）。
"""

from __future__ import annotations

import tempfile
from datetime import datetime

from nautilus_trader.backtest.config import (
    BacktestDataConfig,
    BacktestRunConfig,
    BacktestVenueConfig,
)
from nautilus_trader.backtest.node import BacktestNode
from nautilus_trader.cache.cache import Cache
from nautilus_trader.common.component import MessageBus, TestClock
from nautilus_trader.config import (
    BacktestEngineConfig,
    DataCatalogConfig,
    ImportableStrategyConfig,
    LoggingConfig,
    StrategyConfig,
)
from nautilus_trader.model.data import Bar
from nautilus_trader.model.enums import ContinuousFutureAdjustmentType
from nautilus_trader.model.identifiers import InstrumentId, TraderId
from nautilus_trader.persistence.catalog.parquet import ParquetDataCatalog
from nautilus_trader.portfolio.portfolio import Portfolio
from nautilus_trader.trading.strategy import Strategy

from futures_term import ContinuousInputMixin, make_term_actor, make_transition

from .realdata import (
    DATA_DIR,
    build_contracts,
    build_reference,
    build_schedule,
    daily_closes,
    iso_utc,
    legacy_roles,
    load_basic,
    load_minute_bars,
    ns_to_text,
    previous_trade_date,
    trading_days,
    ts_ns,
    write_file_inputs,
)

PRODUCT = "RB"
INDEX_PRODUCT = "IF"
WINDOW_START = "2026-01-05"
WINDOW_END = "2026-05-29"
ROLL_DAY = "2026-04-03"
PRE_SYMBOL = "rb2605"
POST_SYMBOL = "rb2610"
OUTPUT_DATES = ("2026-04-01", "2026-04-02", "2026-04-03", "2026-04-07", "2026-04-08")


def show_header(title):
    print()
    print(f"== {title} ==")


def stage_contracts():
    show_header("1. 真实合约（fut_basic.feather）→ NT FuturesContract")
    basic = load_basic()
    contracts = {}
    for product in (PRODUCT, INDEX_PRODUCT):
        items = build_contracts(basic, product)
        contracts[product] = items
        venue = items[0].id.venue
        kind = "股指，主力固定按昨日成交量" if product == INDEX_PRODUCT else "商品，主力按昨日持仓量"
        print(f"{product}（{venue}，{kind}）：{len(items)} 个合约")
        for contract in items[-2:]:
            print(
                f"  {contract.id}  上市 {ns_to_text(contract.activation_ns)}"
                f"  到期 {ns_to_text(contract.expiration_ns)}"
                f"  精度 {contract.price_precision}  乘数 {contract.multiplier}",
            )
    return contracts


def stage_roles(contracts, kind, metric, window, tmp_root):
    """用真实日频统计生成文件输入，TestClock 推进 Actor 收集每日快照。"""
    days = trading_days()
    schedule = build_schedule(days, window[0], window[-1])
    venue = contracts[0].id.venue
    product = str(contracts[0].underlying)
    references = [
        build_reference(product, row["previous_trade_date"], venue.value) for row in schedule
    ]
    schedule_file, reference_dir = write_file_inputs(tmp_root, schedule, references)

    clock = TestClock()
    msgbus = MessageBus(trader_id=TraderId(f"TERM{product}-001"), clock=clock)
    cache = Cache(database=None)
    portfolio = Portfolio(msgbus=msgbus, clock=clock, cache=cache)
    for contract in contracts:
        cache.add_instrument(contract)

    actor = make_term_actor(
        venue=venue.value,
        product=product,
        kind=kind,
        schedule_file=schedule_file,
        reference_dir=reference_dir,
        commodity_metric=metric,
    )
    actor.register_base(portfolio=portfolio, msgbus=msgbus, cache=cache, clock=clock)
    published = []
    msgbus.subscribe(topic=actor.topic, handler=published.append)

    clock.set_time(ts_ns(schedule[0]["trade_date"], 8, 30) - 1)
    actor.on_start()
    trade_dates = [row["trade_date"] for row in schedule]
    for trade_date in trade_dates:
        for handler in clock.advance_time(ts_ns(trade_date, 8, 30)):
            handler.handle()
    actor.on_stop()

    wanted = set(trade_dates)
    latest = {}
    for snapshot in published:
        if snapshot.get("ready") and snapshot.get("trade_date") in wanted:
            latest[snapshot["trade_date"]] = snapshot
    snapshots = [latest[day] for day in trade_dates if day in latest]
    assert len(snapshots) == len(trade_dates), "存在未就绪的交易日快照"
    return snapshots, len(references)


def show_timeline(product, snapshots):
    roles = ("recent", "main", "second", "far")
    print(f"{product} 角色变化（{snapshots[0]['trade_date']} — {snapshots[-1]['trade_date']}，"
          f"{len(snapshots)} 个交易日快照）：")
    previous = None
    for snapshot in snapshots:
        current = tuple(
            snapshot[role].value if snapshot[role] is not None else "空" for role in roles
        )
        if previous is None or current != previous:
            cells = "  ".join(f"{role}={value}" for role, value in zip(roles, current))
            print(f"  {snapshot['trade_date']}  {cells}")
        previous = current


def compare_legacy(product, snapshots):
    start, end = snapshots[0]["trade_date"], snapshots[-1]["trade_date"]
    legacy = legacy_roles(product, start, end)
    compared = 0
    mismatches = {role: [] for role in ("main", "second", "far", "recent")}
    for snapshot in snapshots:
        row = legacy.get(snapshot["trade_date"])
        if row is None:
            continue
        compared += 1
        for role in mismatches:
            new_value = snapshot[role].value.split(".")[0] if snapshot[role] is not None else None
            if new_value != row[role]:
                mismatches[role].append((snapshot["trade_date"], new_value, row[role]))
    print(f"{product}：旧口径可比 {compared} 天")
    for role, rows in mismatches.items():
        if not rows:
            print(f"  {role}: 完全一致")
            continue
        samples = "；".join(
            f"{day} 新={new} 旧={old}" for day, new, old in rows[:4]
        )
        print(f"  {role}: 不同 {len(rows)} 天（{samples}{'…' if len(rows) > 4 else ''}）")
    old_rolls = []
    previous = None
    for day in sorted(legacy):
        current = legacy[day]["main"]
        if previous is not None and current != previous:
            old_rolls.append((day, previous, current))
        previous = current
    print(f"  旧口径主力换月：{old_rolls}")


class RealDataProbeConfig(StrategyConfig, frozen=True):
    venue: str
    product: str
    transitions: list
    history_start: str
    history_end: str
    adjustment_mode: str = "BACKWARD_SPREAD"


class RealDataProbe(ContinuousInputMixin, Strategy):
    """接收连续复权历史与实时 Bar，供演示打印与断言。"""

    def __init__(self, config: RealDataProbeConfig):
        super().__init__(config=config)
        self.target = None
        self.historical_bars = []
        self.live_bars = []

    def on_start(self):
        self.target = self.prepare_continuous_input(
            list(self.config.transitions),
            _parse(self.config.history_start),
            _parse(self.config.history_end),
            venue=self.config.venue,
            product=self.config.product,
            adjustment_mode=ContinuousFutureAdjustmentType[self.config.adjustment_mode],
        )

    def on_historical_data(self, data):
        if isinstance(data, Bar):
            self.historical_bars.append(data)

    def on_bar(self, bar):
        self.live_bars.append(bar)

    def on_stop(self):
        if self.target is not None:
            self.unsubscribe_bars(self.target)


def stage_continuous(contracts, catalog_root):
    show_header("5. 真实分钟 Bar → BACKWARD_SPREAD 连续复权")
    days = trading_days()
    reference_day = previous_trade_date(days, ROLL_DAY)
    closes = daily_closes(PRODUCT, reference_day)
    pre_price, post_price = closes[PRE_SYMBOL], closes[POST_SYMBOL]
    spread = post_price - pre_price
    print(
        f"换月 {PRE_SYMBOL} → {POST_SYMBOL} @ {ROLL_DAY} 08:30；"
        f"参考价取 {reference_day} 收盘：{pre_price} / {post_price}，前段复权 +{spread}",
    )

    pre_id = InstrumentId.from_str(f"{PRE_SYMBOL}.SHFE")
    post_id = InstrumentId.from_str(f"{POST_SYMBOL}.SHFE")
    transition = make_transition(
        pre_id,
        post_id,
        ts_ns(ROLL_DAY, 8, 30),
        {pre_id: pre_price, post_id: post_price},
    )
    instruments = [c for c in contracts if c.id in {pre_id, post_id}]

    raw = {}
    raw_pre_bars = 0
    bars = []
    for trade_date in (d for d in days if OUTPUT_DATES[0] <= d <= OUTPUT_DATES[-1]):
        trading_day = trade_date.replace("-", "")
        for symbol, instrument_id in ((PRE_SYMBOL, pre_id), (POST_SYMBOL, post_id)):
            loaded = load_minute_bars(trading_day, symbol, "SHFE", 0)
            for bar in loaded:
                raw[(str(instrument_id), bar.ts_event)] = float(bar.close)
            if trade_date == reference_day and symbol == PRE_SYMBOL:
                raw_pre_bars = len(loaded)
            bars.extend(loaded)

    catalog = ParquetDataCatalog(str(catalog_root))
    catalog.write_data(instruments)
    catalog.write_data(bars)

    engine_config = BacktestEngineConfig(
        logging=LoggingConfig(bypass_logging=True),
        strategies=[
            ImportableStrategyConfig(
                strategy_path=RealDataProbe.fully_qualified_name(),
                config_path=RealDataProbeConfig.fully_qualified_name(),
                config={
                    "order_id_tag": "001",
                    "venue": "SHFE",
                    "product": PRODUCT,
                    "transitions": [transition],
                    "history_start": iso_utc(reference_day, 9, 0),
                    "history_end": iso_utc(ROLL_DAY, 8, 0),
                    "adjustment_mode": "BACKWARD_SPREAD",
                },
            ),
        ],
        catalogs=[DataCatalogConfig(path=str(catalog.path))],
    )
    run_config = BacktestRunConfig(
        engine=engine_config,
        data=[
            BacktestDataConfig(
                data_cls=Bar,
                catalog_path=str(catalog.path),
                instrument_id=instrument_id,
                bar_spec="1-MINUTE-LAST",
            )
            for instrument_id in (pre_id, post_id)
        ],
        venues=[
            BacktestVenueConfig(
                name="SHFE",
                oms_type="NETTING",
                account_type="MARGIN",
                base_currency="CNY",
                starting_balances=["1_000_000 CNY"],
                bar_execution=False,
                trade_execution=False,
            ),
        ],
        start=iso_utc(ROLL_DAY, 9, 0),
        end=iso_utc(OUTPUT_DATES[-2], 15, 0),
        raise_exception=True,
        dispose_on_completion=False,
    )

    node = BacktestNode(configs=[run_config])
    node.build()
    engine = node.get_engine(run_config.id)
    node.run()
    strategy = engine.trader.strategies()[0]
    historical = strategy.historical_bars
    live = strategy.live_bars

    print(f"历史段 {len(historical)} 根（{reference_day} 日盘，{PRE_SYMBOL} 原值 → 连续值；"
          f"原始 Bar 共 {len(bars)} 根）：")
    for bar in historical[:2] + historical[-2:]:
        base = raw[(str(pre_id), bar.ts_event)]
        print(
            f"  {ns_to_text(bar.ts_event)}  真实 {base:.1f}  连续 {float(bar.close):.1f}"
            f"  差 {float(bar.close) - base:+.1f}",
        )
    deviations = [
        round(float(bar.close) - raw[(str(pre_id), bar.ts_event)], 6) for bar in historical
    ]
    assert set(deviations) == {float(spread)}, "历史段复权量与前段参考价差不一致"
    assert len(historical) == raw_pre_bars, "历史段数量与原始 Bar 不一致"

    # 订阅段：NT 内部一分钟序列按墙钟分钟连续生成（无成交分钟沿用上一收盘），
    # 只有对齐到真实 rb2610 原始 Bar 的分钟可直接逐根比较。
    matched = [bar for bar in live if (str(post_id), bar.ts_event) in raw]
    live_deviations = [
        round(float(bar.close) - raw[(str(post_id), bar.ts_event)], 6) for bar in matched
    ]
    assert live_deviations and set(live_deviations) == {0.0}, "订阅段不应调整价格"
    standard = str(strategy.target.standard())
    assert all(str(bar.bar_type) == standard for bar in live), "订阅结果不是连续目标 BarType"

    print(
        f"订阅段 {len(live)} 根（{ROLL_DAY} 09:00 — {OUTPUT_DATES[-2]} 15:00，按分钟连续生成）：",
    )
    print(f"  对齐 {POST_SYMBOL} 原始 Bar 的 {len(matched)} 根均不调整；"
          f"其余 {len(live) - len(matched)} 根覆盖数据源无原始 Bar 的分钟（含非交易时段），沿用上一收盘")
    for index, bar in ((0, live[0]), (len(live) - 1, live[-1])):
        print(f"  [{index}] {ns_to_text(bar.ts_event)}  连续 {float(bar.close):.1f}")

    # 同一时刻对照：复权把两合约在换月点的价差抹平。
    seam_ts = ts_ns(ROLL_DAY, 9, 0)
    seam_pre = raw[(str(pre_id), seam_ts)]
    seam_post = raw[(str(post_id), seam_ts)]
    print(
        f"换月点同刻（{ROLL_DAY} 09:00）：{PRE_SYMBOL} 真实 {seam_pre:.1f}"
        f"（复权后 {seam_pre + float(spread):.1f}），{POST_SYMBOL} 真实 {seam_post:.1f}"
        f" → 未复权价差 {seam_post - seam_pre:+.1f}，复权后 {seam_post - seam_pre - float(spread):+.1f}",
    )
    assert abs(seam_post - seam_pre - float(spread)) < 1e-9, "换月点复权未能抹平价差"
    node.dispose()


def _parse(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def main():
    print("D13 真实数据演示（CTP feather）")
    print(f"数据目录：{DATA_DIR}")
    days = trading_days()
    window = [day for day in days if WINDOW_START <= day <= WINDOW_END]
    print(f"演示区间：{window[0]} — {window[-1]}（{len(window)} 个交易日）")

    contracts = stage_contracts()

    with tempfile.TemporaryDirectory() as tmp_root:
        show_header("2. 真实日频统计 → D13 文件输入（交易日历 + 昨日统计）")
        rb_snapshots, rb_references = stage_roles(
            contracts[PRODUCT],
            kind="commodity",
            metric="open_interest",
            window=window,
            tmp_root=f"{tmp_root}/RB",
        )
        if_snapshots, if_references = stage_roles(
            contracts[INDEX_PRODUCT],
            kind="stock_index",
            metric="volume",
            window=window,
            tmp_root=f"{tmp_root}/IF",
        )
        print(f"交易日历 {len(window)} 条（D 日 08:30 生效）；"
              f"昨日统计 RB {rb_references} 份、IF {if_references} 份")

        show_header("3. FuturesTermActor 逐交易日角色快照（真实统计）")
        show_timeline(PRODUCT, rb_snapshots)
        show_timeline(INDEX_PRODUCT, if_snapshots)

        show_header("4. 与旧口径 fut_contract.feather 对照")
        compare_legacy(PRODUCT, rb_snapshots)
        compare_legacy(INDEX_PRODUCT, if_snapshots)

        stage_continuous(contracts[PRODUCT], f"{tmp_root}/catalog")


if __name__ == "__main__":
    main()