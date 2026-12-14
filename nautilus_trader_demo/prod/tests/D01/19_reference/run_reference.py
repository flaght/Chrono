"""验证期限结构与两种复权因子：文件加载 vs 期限结构+日行情换算。"""
from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path

from daily_bars import DailyBars
from factors import FactorFile, compute_factors
from structure import StructureTable, parse_day

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "reference.json"
TOLERANCE = Decimal("1e-5")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--day", default=None)
    parser.add_argument("--role", default=None, choices=("main", "second", "far", "recent"))
    parser.add_argument("--role-dir", default=None)
    parser.add_argument("--daily-dir", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = json.loads(Path(args.config).read_text())
    day = parse_day(args.day or config["day"])
    product = config["product"].upper()
    role = (args.role or config["role"]).lower()
    role_dir = Path(args.role_dir or config["role_dir"])
    daily_dir = args.daily_dir or config["daily_dir"]

    structures = StructureTable(role_dir / "fut_contract.feather")
    factor_file = FactorFile(role_dir / "fut_adjustment_factors.feather")
    closes = DailyBars(role_dir / "fut_basic.feather", daily_dir)

    struct = structures.on(day, product)
    print(f"[STRUCT] {day} {product} main={struct.main} second={struct.second} "
          f"far={struct.far} recent={struct.recent}")

    file_factor = factor_file.asof(product, day)
    print(f"[FACTOR-FILE] {file_factor.trade_date} symbol={file_factor.symbol} "
          f"pcr={file_factor.pcr} cum={file_factor.cumulative}")

    settle = closes.settlement(day, struct.recent)
    settle_main = closes.settlement(day, struct.main)
    print(f"[SETTLE] {day} {struct.recent}={settle} {struct.main}={settle_main}")

    series = structures.series(product, start=closes.first_day(), end=day)
    calc = compute_factors(series, closes, roll=role)
    last = calc[-1]
    print(f"[FACTOR-CALC] {last.trade_date} role={role} symbol={last.symbol} "
          f"pcr={last.pcr} cum={last.cumulative}")

    file_series = factor_file.series(product)
    rolls = [cur for prev, cur in zip(calc, calc[1:]) if cur.symbol != prev.symbol]
    file_rolls = [cur for prev, cur in zip(file_series, file_series[1:])
                  if cur.symbol != prev.symbol and cur.trade_date >= closes.first_day()]

    matched = 0
    for roll in rolls:
        if any(abs((roll.trade_date - item.trade_date).days) <= 3 for item in file_rolls):
            matched += 1
        else:
            nearby = [str(item.trade_date) for item in file_rolls
                      if abs((roll.trade_date - item.trade_date).days) <= 30]
            print(f"[ROLL-MISMATCH] calc={roll.trade_date} {roll.symbol} file_nearby={nearby}")
    print(f"[VERIFY] calc_rolls={len(rolls)} file_rolls={len(file_rolls)} matched_3d={matched}")

    # 公式自检：按文件自身的换月日与前一交易日收盘重算 pcr
    checked = matched_file = 0
    for prev, cur in zip(file_series, file_series[1:]):
        if cur.symbol == prev.symbol or prev.trade_date < closes.first_day():
            continue
        calc_pcr = closes.close(prev.trade_date, prev.symbol) / closes.close(prev.trade_date, cur.symbol)
        checked += 1
        if abs(calc_pcr - cur.pcr) <= TOLERANCE:
            matched_file += 1
        else:
            print(f"[SELF-MISMATCH] {cur.trade_date} {prev.symbol}->{cur.symbol} "
                  f"calc={calc_pcr:.8f} file={cur.pcr}")
    print(f"[SELF-CHECK] rolls={checked} matched={matched_file}")


if __name__ == "__main__":
    main()