"""D13 演示：真实合约分钟 Bar → 原生连续复权 Bar（历史请求＋实时订阅）。

运行（使用已安装 nautilus_trader 的解释器）：

    cd prod/tests/D13
    /workspace/worker/env/nautilus-uv/bin/python -m demo.run_continuous_bars

演示口径：
- RB2705 原始 09:01—09:05 收盘 3496—3500，RB2710 09:06 起 3550—3554
- 换月记录 pre=3500、post=3550，``BACKWARD_SPREAD`` 给前段 +50
- 历史请求依赖数据目录（catalog）；本演示只用 ``add_data``，历史返回空时
  以完成回调后的实时订阅路径为准（文档：仅凭 add_data 不认定历史服务已完成）
- 订阅段（09:11 起仍在 RB2710）不复权，直接反映真实合约价格；
  09:13 为引擎停止前的收尾 Bar，无新成交时沿用上一收盘价
"""

from __future__ import annotations

from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggingConfig, StrategyConfig
from nautilus_trader.model.currencies import Currency
from nautilus_trader.model.data import Bar
from nautilus_trader.model.enums import AccountType, ContinuousFutureAdjustmentType, OmsType
from nautilus_trader.model.identifiers import InstrumentId, Venue
from nautilus_trader.model.objects import Money
from nautilus_trader.trading.strategy import Strategy

from futures_term import ContinuousInputMixin, make_transition, register_contracts

from .fixtures import (
    iso_to_datetime,
    iso_to_ns,
    load_example_contracts,
    load_example_reference_prices,
    make_minute_bar,
)

# 2026-12-08 09:00Z 起的一分钟 Bar（ts_event = 结束时刻）
_HISTORY_CLOSES = [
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
]
_LIVE_CLOSES = [
    ("RB2710.SHFE", "2026-12-08T09:11:00Z", 3555),
    ("RB2710.SHFE", "2026-12-08T09:12:00Z", 3556),
]


class ContinuousProbeConfig(StrategyConfig, frozen=True):
    venue: str
    product: str
    transitions: list
    history_start: str
    history_end: str
    adjustment_mode: str = "backward_spread"


class ContinuousProbe(ContinuousInputMixin, Strategy):
    def __init__(self, config: ContinuousProbeConfig):
        super().__init__(config=config)
        self.target = None
        self.historical_bars = []
        self.live_bars = []

    def on_start(self):
        self.target = self.prepare_continuous_input(
            list(self.config.transitions),
            iso_to_datetime(self.config.history_start),
            iso_to_datetime(self.config.history_end),
            venue=self.config.venue,
            product=self.config.product,
            adjustment_mode=ContinuousFutureAdjustmentType(self.config.adjustment_mode),
        )

    def on_historical_data(self, data):
        if isinstance(data, Bar):
            self.historical_bars.append(data)

    def on_bar(self, bar):
        self.live_bars.append(bar)

    def on_stop(self):
        if self.target is not None:
            self.unsubscribe_bars(self.target)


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

    engine = BacktestEngine(
        config=BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True)),
    )
    engine.add_venue(
        venue=Venue("SHFE"),
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        starting_balances=[Money(1_000_000, Currency.from_str("CNY"))],
        base_currency=Currency.from_str("CNY"),
    )
    register_contracts(engine, load_example_contracts())

    strategy = ContinuousProbe(
        ContinuousProbeConfig(
            order_id_tag="001",
            venue="SHFE",
            product="RB",
            transitions=[transition],
            history_start="2026-12-08T09:01:00Z",
            history_end="2026-12-08T09:11:00Z",
        ),
    )
    engine.add_strategy(strategy)
    engine.add_data(
        [
            make_minute_bar(instrument_id, iso_to_ns(ts), close)
            for instrument_id, ts, close in _HISTORY_CLOSES + _LIVE_CLOSES
        ],
    )
    engine.run(start="2026-12-08T09:11:00Z", end="2026-12-08T09:13:00Z")

    print(
        "历史连续 Bar（无 catalog 时为空）：",
        [float(bar.close) for bar in strategy.historical_bars],
    )
    print(
        "订阅连续 Bar：",
        [(bar.ts_event, float(bar.close)) for bar in strategy.live_bars],
    )
    expected = [float(close) for _, _, close in _HISTORY_CLOSES]
    expected = [close + 50 for close in expected[:5]] + expected[5:]
    if strategy.historical_bars:
        assert [float(bar.close) for bar in strategy.historical_bars] == expected, (
            "连续复权历史序列与预期不一致",
        )
    # 订阅结果是连续目标 BarType（NT 将复合类型标准化后发布）：
    # 09:11、09:12 两根来自 RB2710 原始 Bar，09:13 为引擎停止前的收尾 Bar。
    assert strategy.live_bars, "订阅段没有收到连续 Bar"
    standard = str(strategy.target.standard())
    assert all(str(bar.bar_type) == standard for bar in strategy.live_bars), (
        "订阅结果不是连续目标 BarType",
    )
    assert [float(bar.close) for bar in strategy.live_bars] == [3555, 3556, 3556], (
        "订阅段价格与预期不一致",
    )

    engine.dispose()


if __name__ == "__main__":
    main()