"""门控微基准（MU-07-4）：不经引擎、不订阅，逐根过 ``FrameGate``。

    $PY tools/bench_gate.py --config configs/pair.json

口径沿用 F02-11：前 10,000 根 warmup 不计时；阈值 ≥200,000 bars/s、每桶 ≤10μs。
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import strategies.registry  # noqa: E402,F401  注册 4 类白名单
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from kchs.config import load_config  # noqa: E402
from kchs.frames import FrameGate  # noqa: E402
from kchs.frames import trading_day  # noqa: E402
from kchs.output import VENUE  # noqa: E402
from kchs.registry import resolve  # noqa: E402
from kchs.scenario import prepare  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="门控微基准（零引擎开销）")
    parser.add_argument("--config", required=True, help="JSON 配置（取 universe 与行情路径）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    prepared = prepare(config, resolve(config.strategy.class_name))
    legs = {
        leg.key: tuple(
            InstrumentId.from_str(f"{contract}.{VENUE}") for contract in leg.contracts
        )
        for leg in prepared.day_legs
    }

    def active_legs(bar):
        return legs.get(trading_day(bar), ())

    log = logging.getLogger("F03B")
    gate = FrameGate(config.strategy.group, active_legs, log)
    bars = [bar for items in prepared.bundle.bars.values() for bar in items]
    bars.sort(key=lambda bar: bar.ts_init)
    warm = FrameGate(config.strategy.group, active_legs, log)
    for bar in bars[:10_000]:
        warm.feed(bar)  # warmup：不计时
    started = time.perf_counter()
    for bar in bars:
        gate.feed(bar)
    elapsed = time.perf_counter() - started
    print(
        f"[BENCH] gate bars={len(bars)} buckets={gate.batches} "
        f"incomplete={gate.incomplete} elapsed={elapsed:.4f}s "
        f"throughput={len(bars) / elapsed:,.0f} bars/s "
        f"per_bar={elapsed / len(bars) * 1e6:.2f}us "
        f"per_bucket={elapsed / gate.batches * 1e6:.2f}us",
        flush=True,
    )


if __name__ == "__main__":
    main()
