"""D13 演示：真实复权因子（pcr）与 NT 乘性复权（BACKWARD_RATIO）对照。

运行（使用已安装 nautilus_trader 的解释器）：

    cd prod/tests/D13
    /workspace/worker/env/nautilus-uv/bin/python -m demo.run_adjustment_factor

数据（只读，不复制、不改写）：

    /workspace/data/temp_bomber1/ctp/role/fut_adjustment_factors.feather
    /workspace/data/temp_bomber1/ctp/daily/fut/<date>.feather
    /workspace/data/temp_bomber1/ctp/kline/fut/<YYYYMMDD>/<symbol>_<YYYYMMDD>.feather

演示口径：

1. 因子语义核验：主力段内 ``pcr_factor``／``pcr_cumfactor`` 恒定，
   ``cum_n = cum_{n-1} × factor_n``，且 ``factor_n`` 等于换月前一日收盘价比
   ``pre_close / post_close``。
2. 因子主力链与 D13 角色快照逐日对照：RB 一致、可直接套用；IF 为逐月链，
   换月日与 D13 主力口径不同，不能按日期直接套用。
3. 同一批真实分钟 Bar：NT ``BACKWARD_RATIO`` 的调整量等于因子比值
   ``cum_pre / cum_post``；并量化它与 ``BACKWARD_SPREAD`` 的差异
   （RB 最小变动价位 1 元，逐根取整后偶尔相差 1 个价位）。
"""

from __future__ import annotations

import tempfile
from decimal import Decimal

import pandas as pd

from nautilus_trader.backtest.config import (
    BacktestDataConfig,
    BacktestRunConfig,
    BacktestVenueConfig,
)
from nautilus_trader.backtest.node import BacktestNode
from nautilus_trader.config import (
    BacktestEngineConfig,
    DataCatalogConfig,
    ImportableStrategyConfig,
    LoggingConfig,
)
from nautilus_trader.model.data import Bar
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.persistence.catalog.parquet import ParquetDataCatalog

from futures_term import make_transition

from .realdata import (
    DATA_DIR,
    build_contracts,
    daily_closes,
    iso_utc,
    load_basic,
    load_minute_bars,
    ns_to_text,
    previous_trade_date,
    trading_days,
    ts_ns,
)
from .run_real_data import (
    INDEX_PRODUCT,
    OUTPUT_DATES,
    POST_SYMBOL,
    PRE_SYMBOL,
    PRODUCT,
    ROLL_DAY,
    WINDOW_END,
    WINDOW_START,
    RealDataProbe,
    RealDataProbeConfig,
    show_header,
    stage_roles,
)

FACTOR_FILE = DATA_DIR / "role" / "fut_adjustment_factors.feather"


def load_factors(code):
    """某一品种的复权因子表（按交易日升序）。"""
    frame = pd.read_feather(FACTOR_FILE)
    return frame[frame["code"] == code].sort_values("trade_date")


def factor_segments(frame):
    """因子文件的主力段：每段一个合约，``factor``／``cum`` 在段内恒定。"""
    segments = []
    for symbol, rows in frame.groupby("symbol", sort=False):
        rows = rows.sort_values("trade_date")
        segments.append(
            {
                "symbol": symbol,
                "first": rows.trade_date.iloc[0].strftime("%Y-%m-%d"),
                "last": rows.trade_date.iloc[-1].strftime("%Y-%m-%d"),
                "factor": float(rows.pcr_factor.iloc[0]),
                "cum": float(rows.pcr_cumfactor.iloc[0]),
            },
        )
    segments.sort(key=lambda segment: segment["first"])
    return segments


def stage_semantics(rb_frame, rb_segments):
    show_header("2. 复权因子语义核验（RB）")
    constant = all(
        rb_frame[rb_frame.symbol.eq(segment["symbol"])][["pcr_factor", "pcr_cumfactor"]]
        .nunique()
        .max()
        == 1
        for segment in rb_segments
    )
    assert constant, "同一主力段内因子应恒定"
    print(f"主力段 {len(rb_segments)} 段，段内 pcr_factor／pcr_cumfactor 均恒定")

    breaks = [
        (previous["symbol"], current["symbol"])
        for previous, current in zip(rb_segments, rb_segments[1:])
        if abs(current["cum"] / previous["cum"] - current["factor"]) > 1e-5
    ]
    assert not breaks, f"累计因子链式乘积不成立：{breaks}"
    print("累计因子满足 cum_n = cum_{n-1} × factor_n（逐段）")

    days = trading_days()
    for previous, current in list(zip(rb_segments, rb_segments[1:]))[-2:]:
        previous_day = previous_trade_date(days, current["first"])
        closes = daily_closes(PRODUCT, previous_day)
        ratio = float(closes[previous["symbol"].lower()] / closes[current["symbol"].lower()])
        print(
            f"换月 {previous['symbol']} → {current['symbol']} @ {current['first']}："
            f"factor={current['factor']:.6f}，{previous_day} 收盘比 pre/post={ratio:.6f}，"
            f"差 {current['factor'] - ratio:+.2e}",
        )
        assert abs(current["factor"] - ratio) < 1e-6, "因子与换月前一日收盘比不一致"

    print("最近 6 段：")
    for segment in rb_segments[-6:]:
        print(
            f"  {segment['first']} — {segment['last']}  {segment['symbol']}"
            f"  factor={segment['factor']:.6f}  cum={segment['cum']:.6f}",
        )


def stage_chain_compare(contracts, window, tmp_root):
    show_header("3. 因子主力链 vs D13 角色快照（逐日）")
    for product, kind, metric in (
        (PRODUCT, "commodity", "open_interest"),
        (INDEX_PRODUCT, "stock_index", "volume"),
    ):
        frame = load_factors(product)
        segments = factor_segments(frame)
        chain = {
            row.trade_date.strftime("%Y-%m-%d"): row.symbol for row in frame.itertuples()
        }
        snapshots, _ = stage_roles(
            contracts[product],
            kind=kind,
            metric=metric,
            window=window,
            tmp_root=f"{tmp_root}/{product}",
        )
        compared = [snapshot for snapshot in snapshots if snapshot["trade_date"] in chain]
        mismatches = [
            (
                snapshot["trade_date"],
                snapshot["main"].value.split(".")[0],
                chain[snapshot["trade_date"]],
            )
            for snapshot in compared
            if snapshot["main"].value.split(".")[0].upper() != chain[snapshot["trade_date"]]
        ]
        factor_rolls = [
            (current["first"], previous["symbol"], current["symbol"])
            for previous, current in zip(segments, segments[1:])
            if window[0] <= current["first"] <= window[-1]
        ]
        print(f"{product}：可比 {len(compared)} 天；因子链换月 {factor_rolls or '无'}")
        if not mismatches:
            print("  与 D13 主力逐日一致，因子比可直接用于本窗口的换月记录")
        else:
            samples = "；".join(
                f"{day} D13={main} 因子={factor}" for day, main, factor in mismatches[:3]
            )
            print(f"  与 D13 主力不同 {len(mismatches)} 天（{samples}…），不能按日期直接套用")


def stage_ratio_backtest(contracts, catalog_root):
    show_header("4. 同一批真实分钟 Bar：BACKWARD_RATIO vs BACKWARD_SPREAD")
    days = trading_days()
    reference_day = previous_trade_date(days, ROLL_DAY)
    closes = daily_closes(PRODUCT, reference_day)
    pre_price, post_price = closes[PRE_SYMBOL], closes[POST_SYMBOL]
    ratio = float(pre_price / post_price)
    spread = float(post_price - pre_price)
    print(
        f"换月 {PRE_SYMBOL} → {POST_SYMBOL} @ {ROLL_DAY} 08:30；参考价取 {reference_day} 收盘："
        f"{pre_price} / {post_price} → 前段乘 post/pre={1.0 / ratio:.9f}，加性 +{spread}",
    )

    segments = factor_segments(load_factors(PRODUCT))
    cum = {segment["symbol"]: segment["cum"] for segment in segments}
    # 因子表口径：旧段乘 cum_pre / cum_post（等价于 post/pre），与 NT BACKWARD_RATIO 一致。
    factor_ratio = cum[PRE_SYMBOL.upper()] / cum[POST_SYMBOL.upper()]
    print(
        f"因子表：cum[{PRE_SYMBOL}]={cum[PRE_SYMBOL.upper()]:.6f}"
        f"／cum[{POST_SYMBOL}]={cum[POST_SYMBOL.upper()]:.6f}"
        f" → 旧段乘 {factor_ratio:.9f}（与 post/pre 差 {factor_ratio - 1.0 / ratio:+.2e}）",
    )
    assert abs(factor_ratio * ratio - 1.0) < 1e-6, "因子比值与换月参考价比值不一致"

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
    bars = []
    for trade_date in (day for day in days if OUTPUT_DATES[0] <= day <= OUTPUT_DATES[-1]):
        trading_day = trade_date.replace("-", "")
        for symbol, instrument_id in ((PRE_SYMBOL, pre_id), (POST_SYMBOL, post_id)):
            loaded = load_minute_bars(trading_day, symbol, "SHFE", 0)
            for bar in loaded:
                raw[(str(instrument_id), bar.ts_event)] = float(bar.close)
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
                    "adjustment_mode": "BACKWARD_RATIO",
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

    expected = [
        round(raw[(str(pre_id), bar.ts_event)] * factor_ratio, 6) for bar in historical
    ]
    actual = [float(bar.close) for bar in historical]
    distances = [abs(a - e) for a, e in zip(actual, expected)]
    spread_series = [raw[(str(pre_id), bar.ts_event)] + spread for bar in historical]
    spread_gaps = [
        (ns_to_text(bar.ts_event), a, s)
        for bar, a, s in zip(historical, actual, spread_series)
        if abs(a - s) > 1e-9
    ]
    tick_gaps = [gap for gap in spread_gaps if abs(gap[1] - gap[2]) >= 1.0]

    print(f"历史段 {len(historical)} 根（{reference_day} 日盘 {PRE_SYMBOL}）：")
    for index in (0, -1):
        bar = historical[index]
        base = raw[(str(pre_id), bar.ts_event)]
        print(
            f"  [{index}] {ns_to_text(bar.ts_event)}  真实 {base:.1f}"
            f"  因子值 {base * factor_ratio:.3f}  NT→{float(bar.close):.1f}"
            f"  加性值 {base + spread:.1f}",
        )
    assert max(distances) <= 0.5 + 1e-9, "BACKWARD_RATIO 结果与因子比值不一致"
    print(
        f"  逐根与 raw×factor 的最大差 {max(distances):.3f}"
        f"（Price::new 按 0 位小数取整，上限 0.5）",
    )
    print(
        f"  与 BACKWARD_SPREAD 逐根不同 {len(spread_gaps)} 根，"
        f"其中相差 ≥1 个价位（1 元）{len(tick_gaps)} 根；"
        f"最大差 {max((abs(a - s) for _, a, s in spread_gaps), default=0.0):.3f}",
    )
    for timestamp, ratio_value, spread_value in tick_gaps[:3]:
        print(
            f"    {timestamp}  乘性 {ratio_value:.1f}  加性 {spread_value:.1f}"
            f"  差 {ratio_value - spread_value:+.1f}",
        )

    matched = [bar for bar in live if (str(post_id), bar.ts_event) in raw]
    live_deviations = {
        round(float(bar.close) - raw[(str(post_id), bar.ts_event)], 6) for bar in matched
    }
    assert matched and live_deviations == {0.0}, "订阅段（最新合约）不应调整价格"

    seam_ts = ts_ns(ROLL_DAY, 9, 0)
    seam_pre = raw[(str(pre_id), seam_ts)]
    seam_post = raw[(str(post_id), seam_ts)]
    seam_ratio = round(seam_pre * factor_ratio)
    print(
        f"换月点同刻（{ROLL_DAY} 09:00）：{PRE_SYMBOL} 真实 {seam_pre:.1f}"
        f" → 乘性 {seam_pre * factor_ratio:.3f}（取整 {seam_ratio}），"
        f"{POST_SYMBOL} 真实 {seam_post:.1f} → 残差 {seam_post - seam_ratio:+.1f}",
    )
    assert abs(seam_post - seam_ratio) <= 0.5 + 1e-9, "换月点乘性复权未能衔接"
    node.dispose()


def main():
    print("D13 复权因子对照演示（CTP feather）")
    print(f"数据目录：{DATA_DIR}")
    days = trading_days()
    window = [day for day in days if WINDOW_START <= day <= WINDOW_END]
    print(f"对照区间：{window[0]} — {window[-1]}（{len(window)} 个交易日）")

    rb_frame = load_factors(PRODUCT)
    rb_segments = factor_segments(rb_frame)
    stage_semantics(rb_frame, rb_segments)

    basic = load_basic()
    contracts = {
        product: build_contracts(basic, product) for product in (PRODUCT, INDEX_PRODUCT)
    }

    with tempfile.TemporaryDirectory() as tmp_root:
        stage_chain_compare(contracts, window, tmp_root)
        stage_ratio_backtest(contracts[PRODUCT], f"{tmp_root}/catalog")


if __name__ == "__main__":
    main()