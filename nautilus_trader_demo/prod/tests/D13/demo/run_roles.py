"""D13 演示：文件资料 → FuturesTermActor → MessageBus 快照 → 换月记录。

运行（使用已安装 nautilus_trader 的解释器）：

    cd prod/tests/D13
    /workspace/worker/env/nautilus-uv/bin/python -m demo.run_roles

演示口径：
- 2026-12-07 首次初始化，主力 RB2705
- 2026-12-08 RB2701 持仓量重新最大，但主力不回退，仍为 RB2705
- 2026-12-09 RB2710 持仓量超过 RB2705，主力前移，生成换月记录
"""

from __future__ import annotations

from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.common.actor import Actor
from nautilus_trader.config import ActorConfig, BacktestEngineConfig, LoggingConfig
from nautilus_trader.model.currencies import Currency
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.model.identifiers import ComponentId, Venue
from nautilus_trader.model.objects import Money

from futures_term import build_role_transitions, register_contracts

from .fixtures import (
    load_example_contracts,
    load_example_reference_prices,
    make_clock_bars,
    make_example_actor,
)


class SnapshotLogger(Actor):
    """消费 MessageBus 上的角色快照；停用时退订。"""

    def __init__(self, topic):
        super().__init__(
            config=ActorConfig(component_id=ComponentId("TERM-SNAPSHOT-LOGGER")),
        )
        self.topic = topic
        self.snapshots = []

    def on_start(self):
        self.msgbus.subscribe(topic=self.topic, handler=self._on_snapshot)

    def on_stop(self):
        self.msgbus.unsubscribe(topic=self.topic, handler=self._on_snapshot)

    def _on_snapshot(self, snapshot):
        self.snapshots.append(dict(snapshot))


def main():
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

    contracts = load_example_contracts()
    register_contracts(engine, contracts)

    actor = make_example_actor()
    logger = SnapshotLogger(actor.topic)
    engine.add_actor(logger)  # 先订阅，避免漏掉 Actor 启动时的首次快照
    engine.add_actor(actor)
    engine.add_data(make_clock_bars())

    engine.run(start="2026-12-07T00:56:00Z", end="2026-12-09T01:00:00Z")

    print("角色快照：")
    for snapshot in logger.snapshots:
        print(
            "  {trade_date} ready={ready} recent={recent} main={main} "
            "second={second} far={far}".format(
                trade_date=snapshot.get("trade_date"),
                ready=snapshot.get("ready"),
                recent=_show(snapshot.get("recent")),
                main=_show(snapshot.get("main")),
                second=_show(snapshot.get("second")),
                far=_show(snapshot.get("far")),
            ),
        )

    transitions = build_role_transitions(
        logger.snapshots,
        "main",
        load_example_reference_prices(),
        now_ns=None,
    )
    print("主力换月记录：")
    for transition in transitions:
        print(f"  {transition}")

    engine.dispose()


def _show(instrument_id):
    return instrument_id.value if instrument_id is not None else "空"


if __name__ == "__main__":
    main()