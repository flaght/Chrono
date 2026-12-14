"""D13 演示：ParquetDataCatalog → BacktestNode → 连续复权历史序列。

运行（使用已安装 nautilus_trader 的解释器）：

    cd prod/tests/D13
    /workspace/worker/env/nautilus-uv/bin/python -m demo.run_continuous_history

演示口径：
- RB2705 原始 09:01—09:05 收盘 3496—3500，RB2710 09:06 起 3550—3556
- 换月记录 pre=3500、post=3550，``BACKWARD_SPREAD`` 给前段 +50
- 历史请求从目录读到的前段变为 3546—3550，新合约段不调整（3550—3554）
- 随后实时订阅接续同一连续目标（3555、3556，09:13 为停止前收尾 Bar）

与 ``demo.run_continuous_bars`` 的区别：本例把原始 Bar 写入临时 Parquet 目录，
由 ``BacktestNode`` 提供历史数据服务，因此 ``request_aggregated_bars`` 有真实
返回；后者只用 ``engine.add_data``，历史为空、以订阅路径为准。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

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

from .fixtures import (
    iso_to_ns,
    load_example_contracts,
    load_example_reference_prices,
    make_minute_bar,
)
from .run_continuous_bars import ContinuousProbe, ContinuousProbeConfig

# 2026-12-08 09:00Z 起的一分钟 Bar（ts_event = 结束时刻）
_RAW_BARS = [
    ("RB2705.SHFE", "2026-12-08T09:01:00Z", 3496),
    ("RB2705.SHFE", "2026-12-08T09:02:00Z", 3497),
    ("RB2705.SHFE", "2026-12-08T09:03:00Z", 3498),
    ("RB2705.SHFE", "2026-12-08T09:04:00Z", 3499),
    ("RB2705.SHFE", "2026-12-08T09:05:00Z", 3500),
    ("RB2710.SHFE", "2026-12-08T09:06:00Z", 3550),
    ("RB2710.SHFE", "2026-12-08T09:07:00Z", 3551),
    ("RB2710.SHFE", "2026-12-08T09:08:00Z", 3552),
    ("RB2710.SHFE", "2026-12-08T09:09:00Z", 3553),
    ("RB2710.SHFE", "2026-12-08T09:10:00Z", 3554),
    ("RB2710.SHFE", "2026-12-08T09:11:00Z", 3555),
    ("RB2710.SHFE", "2026-12-08T09:12:00Z", 3556),
]

# BACKWARD_SPREAD：前段 +50，新合约段不调整。
_EXPECTED_HISTORICAL = [close + 50 for close in (3496, 3497, 3498, 3499, 3500)] + [
    3550,
    3551,
    3552,
    3553,
    3554,
]


def _build_catalog(root):
    """原始 Bar 与合约定义写入临时 Parquet 目录，供历史请求读取。"""
    catalog = ParquetDataCatalog(str(Path(root) / "catalog"))
    catalog.write_data(load_example_contracts())
    catalog.write_data(
        [
            make_minute_bar(instrument_id, iso_to_ns(ts), close)
            for instrument_id, ts, close in _RAW_BARS
        ],
    )
    return catalog


def main():
    reference_prices = {
        row["instrument_id"]: row["price"]
        for row in load_example_reference_prices()
    }
    transition = make_transition(
        InstrumentId.from_str("RB2705.SHFE"),
        InstrumentId.from_str("RB2710.SHFE"),
        iso_to_ns("2026-12-08T09:06:00Z"),
        reference_prices,
    )

    tmp = tempfile.TemporaryDirectory()
    try:
        catalog = _build_catalog(tmp.name)

        engine_config = BacktestEngineConfig(
            logging=LoggingConfig(bypass_logging=True),
            strategies=[
                ImportableStrategyConfig(
                    strategy_path=ContinuousProbe.fully_qualified_name(),
                    config_path=ContinuousProbeConfig.fully_qualified_name(),
                    config={
                        "order_id_tag": "001",
                        "venue": "SHFE",
                        "product": "RB",
                        "transitions": [transition],
                        "history_start": "2026-12-08T09:01:00Z",
                        "history_end": "2026-12-08T09:11:00Z",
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
                    instrument_id=InstrumentId.from_str(f"{symbol}.SHFE"),
                    bar_spec="1-MINUTE-LAST",
                )
                for symbol in ("RB2705", "RB2710")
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
            start="2026-12-08T09:11:00Z",
            end="2026-12-08T09:13:00Z",
            raise_exception=True,
            dispose_on_completion=False,
        )

        node = BacktestNode(configs=[run_config])
        node.build()
        engine = node.get_engine(run_config.id)
        node.run()
        strategy = engine.trader.strategies()[0]

        historical = [float(bar.close) for bar in strategy.historical_bars]
        live = [float(bar.close) for bar in strategy.live_bars]
        print("历史连续 Bar：", historical)
        print("订阅连续 Bar：", live)

        # 历史段：前五根为 RB2705 加 50，后五根为 RB2710 原值；
        # 末尾可能多出一根与回测起点同刻的边界 Bar（请求右端包含性不保证）。
        assert historical[: len(_EXPECTED_HISTORICAL)] == _EXPECTED_HISTORICAL, (
            "BACKWARD_SPREAD 历史复权序列与预期不一致",
        )
        assert all(value == 3555.0 for value in historical[len(_EXPECTED_HISTORICAL) :]), (
            "历史段边界 Bar 超出预期",
        )
        assert live == [3555.0, 3556.0, 3556.0], "订阅段价格与预期不一致"
        node.dispose()
    finally:
        tmp.cleanup()


if __name__ == "__main__":
    main()