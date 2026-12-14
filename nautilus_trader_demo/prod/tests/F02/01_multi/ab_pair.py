"""F02 门控承载 A/B 对比 runner（场景1 套利；AB-F01 帧等价 + AB-P 单策略）。

A：PairSpreadStrategy（Strategy 内门控，现状链路）
B：GateActor（MessageBus 发布只读帧）+ PairSubscriberStrategy（复用同一 on_bars 逻辑）

同一数据、同一引擎装配、同一策略参数（quantity/entry_z/exit_z/lookback 与
run_multi.py --stage pair 默认一致）。比较帧序列、订单、期末持仓、账户与耗时。
验收口径：prod/docs/reuse/F02/AB_GATE_SELECTION_ACCEPTANCE_2026-12-12.md。

运行（工作目录 prod/tests/F02/01_multi）：

    python ab_pair.py --start 20250102 --end 20261201 --rounds 1
"""

from __future__ import annotations

import argparse
import time
from decimal import Decimal

from gate_actor import GateActor
from gate_actor import GateActorConfig
from multi_loader import VENUE
from multi_loader import load_multi
from multi_strategy import MultiLegConfig
from multi_strategy import PairSpreadStrategy
from run_multi import build_engine
from run_multi import warmup
from universe import series

from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import AccountId

FRAME_TOPIC = "gate.frame.F02P"
STARTING_BALANCE = "5000000 CNY"


class PairSubscriberStrategy(PairSpreadStrategy):
    """候选 B 消费者：数据入口换成 GateActor 帧，策略逻辑与 A 完全相同。"""

    frame_topic = FRAME_TOPIC

    def on_start(self) -> None:
        # 不订阅原始 bar：数据入口唯一为 GateActor 发布的帧
        self.account = self.cache.account(self.account_id)
        self.msgbus.subscribe(self.frame_topic, self._on_frame)

    def _on_frame(self, frame) -> None:
        self.on_bars(frame.ts_event, list(frame.bars), frame.complete)

    def _gate_stop(self) -> None:
        # [GATE] 汇总由 GateActor 输出，消费者不重复统计
        pass


def _config(days, result) -> MultiLegConfig:
    bar_types = tuple(
        BarType.from_str(f"{contract}.{VENUE}-1-MINUTE-LAST-EXTERNAL")
        for contract in sorted(result.bars)
    )
    return MultiLegConfig(
        strategy_id="F02P",
        order_id_tag="P1",
        bar_types=bar_types,
        account_id=AccountId(f"{VENUE}-001"),
        legs_by_day=tuple((day.key, day.contracts) for day in days),
        quantity=2,
        entry_z=1.5,
        exit_z=0.5,
        lookback_bars=240,
    )


def _record(strategy, sink: list) -> None:
    """记录一次 on_bars 调用序列（AB-F01 帧等价口径）。"""
    original = strategy.on_bars

    def wrapped(ts_event, bars, complete) -> None:
        sink.append((ts_event, tuple(str(b.bar_type.instrument_id) for b in bars), complete))
        original(ts_event, bars, complete)

    strategy.on_bars = wrapped


def _collect(engine, strategy) -> dict:
    orders = sorted(
        (
            str(order.instrument_id),
            str(order.side),
            order.quantity.as_decimal(),
            order.price.as_decimal(),
            order.ts_init,
        )
        for order in engine.cache.orders(strategy_id=strategy.id)
    )
    positions = sorted(
        (
            str(position.instrument_id),
            str(position.side),
            position.quantity.as_decimal(),
            str(position.avg_px_open),
        )
        for position in engine.cache.positions_open(strategy_id=strategy.id)
    )
    account = engine.cache.account(strategy.account_id)
    unrealized = sum(
        (money.as_decimal() for money in strategy.portfolio.unrealized_pnls(
            account_id=strategy.account_id,
        ).values()),
        Decimal(0),
    )
    return {
        "orders": orders,
        "positions": positions,
        "balance": account.balance_total(CNY),
        "unrealized": unrealized,
        "decisions": strategy._decisions,
        "submitted": strategy._submitted,
        "forced_closes": strategy._forced_closes,
        "same_ts": strategy._same_ts_batches,
    }


def _run_a(days, result, sink) -> tuple[dict, float]:
    strategy = PairSpreadStrategy(_config(days, result))
    _record(strategy, sink)
    engine = build_engine(
        result.bars, result.instruments, strategy, False, STARTING_BALANCE, False, "F02-ABA",
    )
    started = time.perf_counter()
    engine.run()
    run = time.perf_counter() - started
    data = _collect(engine, strategy)
    engine.dispose()
    return data, run


def _run_b(days, result, sink) -> tuple[dict, float]:
    config = _config(days, result)
    strategy = PairSubscriberStrategy(config)
    _record(strategy, sink)
    actor = GateActor(
        GateActorConfig(
            component_id="F02-GATE",
            group_id="F02P",
            universe_version=f"legs_by_day-{len(config.legs_by_day)}",
            topic=FRAME_TOPIC,
            bar_types=config.bar_types,
            legs_by_day=config.legs_by_day,
        ),
    )
    engine = build_engine(
        result.bars, result.instruments, strategy, False, STARTING_BALANCE, False, "F02-ABB",
    )
    engine.add_actor(actor)
    started = time.perf_counter()
    engine.run()
    run = time.perf_counter() - started
    data = _collect(engine, strategy)
    engine.dispose()
    return data, run


def main() -> None:
    parser = argparse.ArgumentParser(description="F02 门控承载 A/B 对比（场景1 套利）")
    parser.add_argument("--start", default="20250102")
    parser.add_argument("--end", default="20261201")
    parser.add_argument("--product", default="IM")
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()

    days = series(args.product, args.start, args.end)
    result = load_multi(days)
    if result.missing or result.total_bars != result.expected_bars:
        raise SystemExit("[LOAD] FAIL：缺失文件或 bars 数不等于 expected")
    print(f"[LOAD] days={len(days)} bars={result.total_bars}")
    warmup()

    for index in range(1, args.rounds + 1):
        frames_a: list = []
        frames_b: list = []
        data_a, run_a = _run_a(days, result, frames_a)
        data_b, run_b = _run_b(days, result, frames_b)
        equal_frames = frames_a == frames_b
        print(
            f"[AB-FRAME] round={index} frames_a={len(frames_a)} "
            f"frames_b={len(frames_b)} equal={equal_frames}",
        )
        for key in ("decisions", "submitted", "forced_closes", "same_ts"):
            print(
                f"[AB-RESULT] round={index} {key} a={data_a[key]} "
                f"b={data_b[key]} equal={data_a[key] == data_b[key]}",
            )
        print(
            f"[AB-RESULT] round={index} orders a={len(data_a['orders'])} "
            f"b={len(data_b['orders'])} equal={data_a['orders'] == data_b['orders']}",
        )
        print(
            f"[AB-RESULT] round={index} positions equal="
            f"{data_a['positions'] == data_b['positions']} legs={data_a['positions']}",
        )
        print(
            f"[AB-RESULT] round={index} balance a={data_a['balance']} "
            f"b={data_b['balance']} unrealized a={data_a['unrealized']} "
            f"b={data_b['unrealized']}",
        )
        print(
            f"[AB-PERF] round={index} run_a={run_a:.3f}s run_b={run_b:.3f}s "
            f"diff={(run_b - run_a) / run_a * 100:+.2f}%",
        )


if __name__ == "__main__":
    main()