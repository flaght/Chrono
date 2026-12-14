"""D13 对照分析：用当前真实数据量化「期限结构」与「复权因子」三条链的差异。

运行（使用已安装 nautilus_trader 的解释器）：

    cd prod/tests/D13
    /workspace/worker/env/nautilus-uv/bin/python -m demo.compare_vs_legacy

对照对象（同一批 CTP feather 数据）：

- 新链：D13 ``FuturesTermActor`` 四角色（商品持仓量、股指成交量）。
- 旧链：``role/fut_contract.feather`` 的 ``recent/main/second/far``。
- 因子链：``role/fut_adjustment_factors.feather`` 的米筐 ``pcr_factor/pcr_cumfactor``。

分析内容：

1. 12 个品种 2026-01-05—05-29 的四角色逐日一致率、主力换月日差异、
   因子表覆盖情况。
2. RB 2025-06—2026-05 多段换月：因子乘性、NT 乘性（BACKWARD_RATIO）、
   NT 加性（BACKWARD_SPREAD）三种日频连续价的偏差及日收益差异。
3. 各链换月触发条件：换月前一日旧/新合约持仓量、成交量比值，验证
   米筐 rule=0「1.1 倍 + 第二个交易日」假设。
"""

from __future__ import annotations

import sys
import tempfile

import pandas as pd

from .realdata import (
    DATA_DIR,
    build_contracts,
    daily_closes,
    legacy_roles,
    load_basic,
    previous_trade_date,
    trading_days,
)
from .run_real_data import stage_roles

FACTOR_FILE = DATA_DIR / "role" / "fut_adjustment_factors.feather"
WINDOW_START = "2026-01-05"
WINDOW_END = "2026-05-29"
LONG_START = "2025-06-03"
LONG_END = "2026-05-29"
PRODUCTS = (
    ("RB", "commodity", "open_interest"),
    ("HC", "commodity", "open_interest"),
    ("I", "commodity", "open_interest"),
    ("J", "commodity", "open_interest"),
    ("JM", "commodity", "open_interest"),
    ("NI", "commodity", "open_interest"),
    ("NR", "commodity", "open_interest"),
    ("JD", "commodity", "open_interest"),
    ("IF", "stock_index", "volume"),
    ("IH", "stock_index", "volume"),
    ("IC", "stock_index", "volume"),
    ("IM", "stock_index", "volume"),
)
ROLES = ("main", "second", "far", "recent")
PARAMS = {product: (kind, metric) for product, kind, metric in PRODUCTS}


def show(title):
    print()
    print(f"== {title} ==")


def load_factors():
    frame = pd.read_feather(FACTOR_FILE)
    frame["day"] = frame["trade_date"].dt.strftime("%Y-%m-%d")
    return frame


def factor_frames(factors, product):
    frame = factors[factors["code"] == product].sort_values("trade_date")
    chain = {row.day: row.symbol.lower() for row in frame.itertuples()}
    cum = {
        symbol.lower(): float(group.pcr_cumfactor.iloc[0])
        for symbol, group in frame.groupby("symbol")
    }
    return chain, cum


def snapshot_symbols(snapshots):
    return {
        snapshot["trade_date"]: {
            role: (None if snapshot[role] is None else snapshot[role].value.split(".")[0].lower())
            for role in ROLES
        }
        for snapshot in snapshots
    }


def roll_events(chain):
    """``{day: symbol}`` → [(生效日, 旧, 新)]。"""
    events = []
    previous = None
    for day in sorted(chain):
        current = chain[day]
        if previous is not None and current != previous[1]:
            events.append((day, previous[1], current))
        previous = (day, current)
    return events


def compare_roles(contracts, factors, window, tmp_root, products):
    show(f"1. 四角色逐日对照（2026-01-05—05-29，{len(products)} 品种）")
    header = (
        f"{'品种':<4}{'main':>8}{'second':>8}{'far':>8}{'recent':>8}"
        f"{'主换月新/旧':>12}{'因子链≠新main':>15}"
    )
    print(header)
    totals = {role: [0, 0] for role in ROLES}
    for product in products:
        kind, metric = PARAMS[product]
        snapshots, _ = stage_roles(
            contracts[product],
            kind=kind,
            metric=metric,
            window=window,
            tmp_root=f"{tmp_root}/{product}",
        )
        new_chain = snapshot_symbols(snapshots)
        legacy = {
            day: {role: value.lower() for role, value in row.items()}
            for day, row in legacy_roles(product, window[0], window[-1]).items()
        }
        factor_chain, _ = factor_frames(factors, product)
        diff = {role: 0 for role in ROLES}
        chain_mismatch = 0
        for day, symbols in new_chain.items():
            old = legacy.get(day)
            for role in ROLES:
                totals[role][1] += 1
                if old is None or symbols[role] != old[role]:
                    diff[role] += 1
                elif symbols[role] == old[role]:
                    totals[role][0] += 1
            if day in factor_chain and factor_chain[day] != symbols["main"]:
                chain_mismatch += 1
        new_rolls = roll_events({day: row["main"] for day, row in new_chain.items()})
        old_rolls = roll_events({day: row["main"] for day, row in legacy.items()})
        print(
            f"{product:<4}{diff['main']:>8}{diff['second']:>8}{diff['far']:>8}{diff['recent']:>8}"
            f"{len(new_rolls):>6}/{len(old_rolls):<5}{chain_mismatch:>15}",
        )
        if new_rolls != old_rolls:
            print(f"     新换月 {new_rolls}")
            print(f"     旧换月 {old_rolls}")
    print()
    for role in ROLES:
        same, total = totals[role]
        print(f"  {role:<7} 合计一致 {same}/{total}（{same / total:.1%}）")


def long_chain(product_contracts, product, kind, metric, window, tmp_root):
    snapshots, _ = stage_roles(
        product_contracts,
        kind=kind,
        metric=metric,
        window=window,
        tmp_root=f"{tmp_root}/{product}",
    )
    return {snapshot["trade_date"]: snapshot["main"].value.split(".")[0].lower() for snapshot in snapshots}


def build_transitions(chain, product):
    days = trading_days()
    events = roll_events(chain)
    transitions = []
    for day, old, new in events:
        previous_day = previous_trade_date(days, day)
        closes = {key.lower(): value for key, value in daily_closes(product, previous_day).items()}
        pre, post = float(closes[old]), float(closes[new])
        transitions.append((day, old, new, pre, post))
    return transitions


def adjusted_series(chain, transitions, product, cum):
    days = sorted(chain)
    series = {}
    for day in days:
        raw = float({k.lower(): v for k, v in daily_closes(product, day).items()}[chain[day]])
        ratio_mult = 1.0
        spread_off = 0.0
        for roll_day, _, _, pre, post in transitions:
            if day < roll_day:
                ratio_mult *= post / pre
                spread_off += post - pre
        factor_value = None
        if chain[day] in cum:
            factor_value = raw * cum[chain[day]] / cum[chain[days[-1]]]
        series[day] = {
            "raw": raw,
            "ratio": raw * ratio_mult,
            "spread": raw + spread_off,
            "factor": factor_value,
        }
    return series


def analyze_multi_roll(contracts, factors, tmp_root, products):
    days = trading_days()
    window = [day for day in days if LONG_START <= day <= LONG_END]
    for product in products:
        analyze_one_roll_chain(product, contracts[product], factors, window, tmp_root)


def analyze_one_roll_chain(product, product_contracts, factors, window, tmp_root):
    show(f"2. {product} 多段换月：因子乘性 vs NT 乘性 vs NT 加性（日频，2025-06—2026-05）")
    kind, metric = PARAMS[product]
    chain = long_chain(product_contracts, product, kind, metric, window, tmp_root)
    transitions = build_transitions(chain, product)
    factor_chain, cum = factor_frames(factors, product)
    series = adjusted_series(chain, transitions, product, cum)
    print(f"D13 主力链 {chain[window[0]]} → {chain[window[-1]]}，换月 {len(transitions)} 次：")
    for roll_day, old, new, pre, post in transitions:
        print(f"  {roll_day}  {old} → {new}   前收 {pre:.0f} / {post:.0f}"
              f"   加性 {post - pre:+.0f}   乘性 {post / pre:.6f}")

    factor_rolls = [
        (day, old, new)
        for day, old, new in roll_events(factor_chain)
        if LONG_START <= day <= LONG_END
    ]
    print(f"因子链换月：{factor_rolls}")

    first = min(series)
    last = max(series)
    print(f"窗口 {first} — {last}（{len(series)} 天）：")
    for method in ("factor", "ratio", "spread"):
        print(f"  {method:<7} 首日 {series[first][method] if series[first][method] is not None else 'N/A'}")

    comparable = [day for day in series if series[day]["factor"] is not None]
    mismatched = [day for day in comparable if factor_chain.get(day) != chain[day]]
    aligned = [day for day in comparable if day not in mismatched]
    ratio_gap = max(abs(series[d]["ratio"] - series[d]["spread"]) for d in series)
    factor_gap = max(abs(series[d]["factor"] - series[d]["ratio"]) for d in comparable)
    aligned_gap = max((abs(series[d]["factor"] - series[d]["ratio"]) for d in aligned), default=0.0)
    print(f"  因子覆盖 D13 主力 {len(comparable)}/{len(series)} 天，"
          f"链不一致 {len(mismatched)} 天 {mismatched[:3]}")
    print(f"  |乘性-加性| 全窗口最大 {ratio_gap:.2f} 元；"
          f"|因子-乘性| 最大 {factor_gap:.2f} 元（链对齐日最大 {aligned_gap:.2f} 元）")
    worst = max(comparable, key=lambda day: abs(series[day]["factor"] - series[day]["ratio"]))
    print(f"  最大差出现在 {worst}（真实 {series[worst]['raw']:.0f}）")
    factor_window_chain = {day: factor_chain[day] for day in window if day in factor_chain}
    factor_owned = adjusted_series(
        factor_window_chain,
        build_transitions(factor_window_chain, product),
        product,
        cum,
    )
    rounding_gap = max(
        (abs(row["factor"] - row["ratio"]) for row in factor_owned.values() if row["factor"] is not None),
        default=0.0,
    )
    print(f"  因子表自身链重建：|因子-乘性| 最大 {rounding_gap:.4f} 元（纯 6 位小数舍入）")
    if mismatched:
        day = mismatched[0]
        before = [d for d in series if d < day]
        print(f"  链错位：新链 {day} 切 {chain[day]}，因子链 {factor_chain[day]} 才切；"
              f"影响此前 {len(before)} 天，窗口首日差 {abs(series[first]['ratio'] - series[first]['factor']):.2f} 元")
    for day in (first, transitions[0][0], transitions[-1][0]):
        row = series[day]
        print(f"  {day}  真实 {row['raw']:.0f}  因子 {row['factor'] if row['factor'] is None else round(row['factor'], 1)}"
              f"  乘性 {row['ratio']:.1f}  加性 {row['spread']:.1f}")

    def returns(key):
        out = {}
        ordered = sorted(series)
        for before, after in zip(ordered, ordered[1:]):
            a, b = series[before][key], series[after][key]
            if a and b:
                out[after] = (b / a - 1.0) * 10_000
        return out

    ratio_returns, spread_returns = returns("ratio"), returns("spread")
    common = sorted(set(ratio_returns) & set(spread_returns))
    deltas = [abs(ratio_returns[day] - spread_returns[day]) for day in common]
    print(f"  日收益差（乘性 vs 加性，{len(common)} 天）：最大 {max(deltas):.2f} bp，"
          f"均值 {sum(deltas) / len(deltas):.2f} bp，>1bp 天数 {sum(d > 1 for d in deltas)}")


def load_panel(products, days):
    """多品种面板：{product: {day: {symbol: (close, oi, vol)}}}。"""
    panel = {product: {} for product in products}
    for day in days:
        frame = pd.read_feather(DATA_DIR / "daily" / "fut" / f"{day}.feather")
        for product in products:
            sub = frame[frame.contractObject.eq(product)].copy()
            sub.index = sub.code.str.lower()
            panel[product][day] = {
                symbol: (float(row.closePrice), float(row.openInt), float(row.turnoverVol))
                for symbol, row in sub.iterrows()
            }
    return panel


def roll_diagnostics(product, chain, factors, days, panel):
    factor_chain, _ = factor_frames(factors, product)
    legacy = {
        day: {role: value.lower() for role, value in row.items()}
        for day, row in legacy_roles(product, "2025-01-02", "2026-12-01").items()
    }
    legacy_chain = {day: row["main"] for day, row in legacy.items()}
    print(f"\n{product} 换月触发条件（信号日=换月前一交易日，比值=新/旧）：")
    print(f"  {'链':<6}{'换月日':<12}{'旧→新':<18}{'OI比值':>8}{'量比值':>8}{'>1.1距信号日':>16}")
    for label, source in (("新链", chain), ("因子链", factor_chain), ("旧链", legacy_chain)):
        for roll_day, old, new in roll_events(source):
            if roll_day < "2026-01-05" or roll_day > "2026-05-29":
                continue
            signal_day = previous_trade_date(days, roll_day)
            previous = panel[signal_day]
            if old not in previous or new not in previous:
                continue
            oi_ratio = previous[new][1] / previous[old][1]
            volume_ratio = previous[new][2] / previous[old][2]
            history = [day for day in days if "2025-12-01" <= day <= signal_day]
            offset = "-"
            for index, day in enumerate(history):
                rows = panel[day]
                if old in rows and new in rows and rows[new][1] > 1.1 * rows[old][1]:
                    offset = f"{len(history) - 1 - index} 个"
                    break
            print(
                f"  {label:<6}{roll_day:<12}{old + '→' + new:<18}"
                f"{oi_ratio:>8.3f}{volume_ratio:>8.3f}{offset:>16}",
            )


def main():
    known = [product for product, _, _ in PRODUCTS]
    selected = [argument.upper() for argument in sys.argv[1:]]
    unknown = [product for product in selected if product not in known]
    if unknown:
        raise SystemExit(f"未知品种：{unknown}，可选：{', '.join(known)}")
    selected = selected or known
    print(f"D13 对照分析（真实 CTP feather）：{' '.join(selected)}")
    days = trading_days()
    window = [day for day in days if WINDOW_START <= day <= WINDOW_END]
    basic = load_basic()
    contracts = {product: build_contracts(basic, product) for product in selected}
    factors = load_factors()
    with tempfile.TemporaryDirectory() as tmp_root:
        compare_roles(contracts, factors, window, tmp_root, selected)
        adjustment = [product for product in selected if product in ("RB", "HC")]
        analyze_multi_roll(contracts, factors, tmp_root, adjustment)
        diagnostics = [product for product in selected if product in ("RB", "HC", "IF")]
        long_window = [day for day in days if LONG_START <= day <= LONG_END]
        panel_days = [day for day in days if "2025-12-01" <= day <= "2026-05-29"]
        panels = load_panel(diagnostics, panel_days)
        for product in diagnostics:
            kind, metric = PARAMS[product]
            chain = long_chain(contracts[product], product, kind, metric, long_window, tmp_root)
            roll_diagnostics(product, chain, factors, days, panels[product])


if __name__ == "__main__":
    main()