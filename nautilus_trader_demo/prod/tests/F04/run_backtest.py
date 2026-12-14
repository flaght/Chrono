"""F03 唯一入口：run_backtest.py --config <json>；strategy.class 决定策略与输出。

    $PY run_backtest.py --config configs/s3_ema.json
    $PY run_backtest.py --config configs/pair.json
    $PY run_backtest.py --config configs/cross.json

无子命令、无 CLI 参数覆盖：JSON 是唯一参数来源（data.allow_missing /
tearsheet / strategy.view 均在配置内）。策略类经 kchs.registry 查表
（清单在 strategies/registry.py），入口不写 kind 分支。
"""

from __future__ import annotations

import argparse
from time import perf_counter

from nautilus_trader.examples.algorithms.twap import TWAPExecAlgorithm

from kchs.algorithms import LimitRepriceExecAlgorithm
from kchs.config import BacktestConfig
from kchs.config import load_config
from kchs.output import print_data
from kchs.output import print_engine
from kchs.output import print_header
from kchs.output import print_perf
from kchs.output import print_reference
from kchs.output import write_tearsheet
from kchs.registry import resolve
from kchs.scenario import build_engine
from kchs.scenario import finish
from kchs.scenario import prepare
from kchs.scenario import print_load
import strategies.registry  # noqa: F401  注册 4 类白名单


def parse_args() -> argparse.Namespace:
    # 命令行只认 --config；其余参数（区间、数据、tearsheet 等）全部在 JSON 内
    parser = argparse.ArgumentParser(description="F03 多合约统一四步（唯一入口）")
    parser.add_argument("--config", required=True, help="JSON 配置（唯一参数来源）")
    return parser.parse_args()


def main() -> None:
    total_start = perf_counter()

    # 步骤 1：加载配置 —— JSON 是唯一参数来源，打印场景/版本/区间头部
    config = load_config(parse_args().config)
    print_header(config)

    # 步骤 2：解析策略 —— strategy.class 查白名单注册表（strategies/registry.py），
    #          并执行该策略的参数自检（如 fast<slow、需要单合约等）
    strategy_cls = resolve(config.strategy.class_name)
    strategy_cls.check_params(config)

    # 步骤 3：准备数据 —— 读 bars / 结算价 / 复权因子，按日解析期限结构与腿表，
    #          构造 instrument（tick、乘数均来自 fut_basic）；打印 [LOAD] 加载摘要
    prepared = prepare(config, strategy_cls)
    print_load(prepared)

    # 步骤 3.1：完整性校验；
    #          缺帧时 allow_missing=true 仅告警，否则直接终止
    if prepared.bundle.bar_count != prepared.expected_bars:
        if not config.data.allow_missing:
            raise SystemExit("[LOAD] FAIL：bars 数不等于 expected（allow_missing=false）")
        print("[LOAD] WARN：允许缺帧（data.allow_missing=true）")

    # 步骤 4：打印参考数据 —— 期限结构、universe 合约、tick/乘数；
    #          复权开启时提示分段数（backward_ratio）
    print_reference(
        config,
        prepared.structure,
        prepared.contracts,
        prepared.instruments,
        prepared.adjustment_factor,
    )
    if config.strategy.adjust:
        print(f"[ADJ] mode=backward_ratio segments={len(prepared.adjustment_factors)}")

    # 步骤 5：构造策略 —— 配置 + 准备数据 → 策略实例，并注入运行期参考数据：
    #          结算价（期末估值/平仓）、复权段乘数（signal_price 用）。
    #          复权数据在 prepare 一律加载，注入是入口的固定动作——策略侧
    #          不再各自 set_adjustment_factors，杜绝"adjust=true 但忘接线"的假复权。
    strategy = strategy_cls.from_config(config, prepared)
    strategy.set_settlements(prepared.bundle.settlements)
    strategy.set_adjustment_factors(prepared.adjustment_factors)

    # 步骤 6：建回测引擎 —— 加 bars/instruments、挂策略、注册执行算法（_exec_algorithms）、
    #          配置账户与撮合；单独的 engine_setup 计时只算这段
    started = perf_counter()
    engine = build_engine(
        config,
        prepared.bundle,
        prepared.instruments,
        strategy,
        _exec_algorithms(config),
    )
    prepared.timings["engine_setup"] = perf_counter() - started

    # 步骤 7：运行回测 —— 按配置 start/end 推进模拟时钟，所有 bar 走策略 on_bar
    started = perf_counter()
    engine.run(start=config.start_ts, end=config.end_ts)
    prepared.timings["run"] = perf_counter() - started

    # 步骤 8：策略统计 —— view/working 视图（可选）+ 各策略阶段统计
    #          （[EMA]/[PAIR]/[CROSS]/[EXEC]/[GATE]/[ACC] 等）
    started = perf_counter()
    if config.strategy.view:
        strategy.report("view")
        strategy.report("working")
    strategy.report_stats(engine)
    prepared.timings["report"] = perf_counter() - started

    # 步骤 9：tearsheet —— 开关在配置里；生成到 reports/<version>.html
    if config.tearsheet:
        write_tearsheet(engine, config, prepared.timings)
    else:
        print("[TEARSHEET] disabled: config.tearsheet=false")

    # 步骤 10：全量输出（仅 full_output=true 的调试场景）—— bar 表 + 引擎/账户明细
    if strategy.full_output:
        print_data(prepared.bundle, prepared.adjustment_factor)
        print_engine(engine, strategy, config)

    # 步骤 11：收尾 —— 结算持仓对账 [SETTLE]、验收断言；最后打印分段计时 [PERF]
    finish(strategy, engine, config)
    prepared.timings["total"] = perf_counter() - total_start
    print_perf(prepared.timings, strategy.stage)


def _exec_algorithms(config: BacktestConfig) -> tuple:
    """执行算法档位（strategy.exec_algorithm）：none 普通限价 / twap NT 原生 / reprice 跟价。"""
    exec_algorithm = config.strategy.exec_algorithm
    if exec_algorithm == "twap":
        return (TWAPExecAlgorithm(),)
    if exec_algorithm == "reprice":
        return (LimitRepriceExecAlgorithm(),)
    return ()


if __name__ == "__main__":
    main()
