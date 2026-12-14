"""缺帧注入：临时数据集构造 + 临时配置（MU-01-3 / MU-03-5）。

把短窗内两场景所需腿的 feather 复制到 ``F03/tmp/missing_bars/``，删 1 根
中途 bar，再生成 ``F03/tmp/pair_missing.json`` / ``cross_missing.json``
（``data.allow_missing=true``）；按打印的命令用唯一入口运行。源数据不改动。

    $PY tools/make_missing_day.py --start 20251125 --end 20251126
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from kchs.config import load_config  # noqa: E402
from kchs.config import parse_day  # noqa: E402
from kchs.instruments import load_structure  # noqa: E402
from kchs.instruments import series_multi  # noqa: E402

PRODUCTS = ("IM", "IF", "IH", "IC")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="缺帧注入数据集（临时目录）")
    parser.add_argument("--start", default="20251125")
    parser.add_argument("--end", default="20251126")
    parser.add_argument("--drop-index", type=int, default=100, help="删除的 bar 行号（中途）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_day = parse_day(args.start)
    end_day = parse_day(args.end)
    base = load_config(HERE / "configs" / "pair.json")
    structure = load_structure(base.reference.structure_path)
    pair_legs = series_multi(structure, ("IM",), ("main", "second"), start_day, end_day)
    cross_legs = series_multi(structure, PRODUCTS, ("main",), start_day, end_day)

    root = HERE / "tmp" / "missing_bars"
    for day_legs in (pair_legs, cross_legs):
        for leg in day_legs:
            for contract in leg.contracts:
                name = f"{contract}_{leg.key}.feather"
                source = Path(base.data.bar.path) / leg.key / name
                target = root / leg.key / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)

    day_key = end_day.strftime("%Y%m%d")
    contract = cross_legs[-1].legs[0][1]
    path = root / day_key / f"{contract}_{day_key}.feather"
    frame = pd.read_feather(path)
    dropped = frame.iloc[args.drop_index]
    frame.drop(frame.index[args.drop_index]).reset_index(drop=True).to_feather(path)
    print(f"[DROP] {path} index={args.drop_index} ts={dropped.datetime} close={dropped.close}")

    end_next = (end_day + timedelta(days=1)).isoformat()
    for name in ("pair", "cross"):
        config = json.loads((HERE / "configs" / f"{name}.json").read_text())
        config["start"] = args.start
        config["end"] = end_next
        config["data"]["bar"]["path"] = str(root)
        config["data"]["allow_missing"] = True
        target = HERE / "tmp" / f"{name}_missing.json"
        target.write_text(json.dumps(config, indent=2))
        print(f"[CONFIG] {target}")

    print("$PY run_backtest.py --config tmp/pair_missing.json")
    print("$PY run_backtest.py --config tmp/cross_missing.json")


if __name__ == "__main__":
    main()
