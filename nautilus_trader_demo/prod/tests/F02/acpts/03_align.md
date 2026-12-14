# F02-03 验收标准：对齐语义增强（03_align，Live-ready）

**核心验收标准**：在 02_cross 基线上增加三项**默认关闭**的可选项——`--timer`（官方 `clock.set_timer` 时间驱动截面边界）、`--max-lag-sec`（新鲜度守卫）、`--ioc`（IOC 执行）；默认全关时输出与 F02C 基线完全一致（零回归）；01_multi 不加特性（M5 仅动 gate.py 水位）；M5 借鉴加固（缺帧不决策 / 排序 tiebreak / 重放水位去重 / 同步契约文档）必做；文档同步"同源门控 vs 异构定时器"对齐语义。状态：验收标准先行（2026-12-12）；M5（含 F02A-18 水位）已实现并通过 T1/T6（2026-12-12 回填 D 节），M1~M3 待启动。

## 范围

- **模块**：`02_cross/cross_strategy.py`、`02_cross/run_cross.py`、`01_multi/gate.py`（M5 水位，F02A-18）；`01_multi/README_F02.md`；`acpts/02_cross.md`（E 节引用）；本文件。
- **理论依据**：《多币种加密横截面策略：设计与时间对齐》（2026-12-11 第三方设计笔记）§2.2 定时器边界 / §3.2 新鲜度 / §4 幂等调仓。
- **bomber 对照依据**（M5）：`pro/bomber/framework/trader/bar_sync.py`（`BarSynchronizer`，三条同步规则）与 `pro/demos/04_cross_section/strategy.py`（内联同步器，实际生产用法）；同步语义与本门控等价，仅借鉴缺帧不决策/排序确定性/契约文档 3 项。
- **官方组件依据**：`clock.set_timer`（`docs/concepts/strategies.md:310`、`examples/backtest/example_02_use_clock_timer`）；回测时钟推进（`engine.pyx` `time_event_accumulator_advance_clock`）；`TimeInForce.IOC`（`examples/live/*_exec_tester.py`）。
- **明令禁止**：`cache.quote(inst)`、`cache.position(inst)`（1.231 不存在；正确为 `quote_tick(instrument_id, index=0)` / `positions_open(instrument_id=...)`）。
- **不在本轮**：01_multi 特性改动（timer/新鲜度/IOC 均不加；两腿套利需同桶触发，timer 语义冲突）；跨所时钟补偿（CFFEX 单所无场景）；crypto 实盘接入。

## A. 场景

| 编号 | 命令 | 覆盖 |
| --- | --- | --- |
| T1 | `python run_cross.py`（新参数全缺省） | S0 零回归基线 |
| T2 | `python run_cross.py --timer` | S1 时间驱动截面边界 |
| T3 | T2 与 T1 输出对比 | S2 决策一致性 |
| T4 | `python run_cross.py --max-lag-sec 2.0` | S3 新鲜度守卫（回测恒新鲜） |
| T5 | `python run_cross.py --ioc` | S4 IOC 执行 |
| T6 | `cd ../01_multi && python run_multi.py` | S5 01_multi 零改动确认 |

## B. 验收项

**方案映射**：M5（借鉴加固）与方案无关、必做；方案 A（推荐）= M0+M1+M4+M5；方案 B = M0~M5。未选中的模块不验收。

### M0 零回归

| ID | 验收项 | 检查方式 | 通过标准 | 状态 |
| --- | --- | --- | --- | --- |
| F02A-01 | 默认模式零回归 | T1 `[CROSS]`/`[PERF]` | decisions=1,377；submitted=filled=2,084；rolls=15；realized=408,142；unrealized=−3,060；run≤32s；total≤45s；日志无新增分支输出 | 已通过（T1×3） |
| F02A-02 | 01_multi 零回归 | `git status` + T6 | 除 V2 水位（F02A-18，仅 `gate.py`）外 `01_multi/*.py` 无变更；`[GATE] batches=110,400 complete=110,400`；`[PAIR]` decisions=6,753 submitted=13,506 orders=13,506 same_ts_batches=6,753 与既有基线一致 | 已通过（T6×2） |

### M1 timer 模式

| ID | 验收项 | 检查方式 | 通过标准 | 状态 |
| --- | --- | --- | --- | --- |
| F02A-03 | timer 触发语义 | T2 日志 | 每日有效调仓 3 次（10:30/11:30/14:00）；午休（11:31~13:00）与 15:00 后触发一律 skip（`[CROSS] timer_skip` 计数>0 且不产生订单）；首触发起算于首桶收满 60 分钟 | 待验证 |
| F02A-04 | 决策一致性 | T3 对比 | decisions=1,377 **精确一致**（不允许差异）；submitted/filled 允许不同但必须 submitted=filled、denied=0；差异逐条解释并记入 D 节 | 待验证 |
| F02A-05 | 无跨日漂移 | T2 日志走查 | 15:00 桶仅换月平仓（rolls=15）；次日首个调仓 10:30；15:00~次日 9:31 间无调仓订单 | 待验证 |
| F02A-06 | as-of 防未来函数 | 代码走查 + 日志 | timer 回调只用“ts ≤ timer ts 的最后一根已收 bar”复权价；不读取未投递 bar；引擎 bar 前触发顺序在文档注明 | 待验证 |
| F02A-07 | timer 性能与对账 | T2 `[PERF]`/`[CROSS]` | run≤32s、total≤45s；submitted=filled、denied=0；rolls=15；无 `KeyError`/幽灵腿 | 待验证 |

### M2 新鲜度守卫

| ID | 验收项 | 检查方式 | 通过标准 | 状态 |
| --- | --- | --- | --- | --- |
| F02A-08 | 默认关闭零开销 | T1 | 与 F02A-01 同一次运行；无 stale 分支输出；run 相对基线偏差 ≤2% | 待验证 |
| F02A-09 | 守卫不误伤 | T4 | 回测各腿 ts==桶 ts → `stale_skip=0`；decisions/submitted/filled/realized 与基线完全一致 | 待验证 |
| F02A-10 | 守卫路径存在 | 代码走查 | `|桶 ts − 腿 bar ts| > max_lag_sec` 时跳过本期并累加 `[CROSS] stale_skip`；阈值=0 短路不启用 | 待验证 |

### M3 IOC 执行

| ID | 验收项 | 检查方式 | 通过标准 | 状态 |
| --- | --- | --- | --- | --- |
| F02A-11 | IOC 生效 | T5 + 订单抽查 | 订单 `time_in_force=IOC`；filled=submitted、denied=0；realized 与基线一致（穿价 2 tick 全成） | 待验证 |

### M4 文档/复用

| ID | 验收项 | 检查方式 | 通过标准 | 状态 |
| --- | --- | --- | --- | --- |
| F02A-12 | 文档同步 | 走查 | `01_multi/README_F02.md` 含“对齐语义”章（同源门控 vs 异构定时器、回测 vs Live）；`02_cross.md` E 节引用本文件；本文件 D 节回填 | 待验证 |
| F02A-13 | 原生组件/自包含 | 代码走查 | timer 用 NT `clock.set_timer`（无自造定时器/线程）；IOC 用 `TimeInForce.IOC`；禁用 `cache.quote`/`cache.position(inst)`；`py_compile` 全过；不新增依赖 | 待验证 |
| F02A-14 | 默认参数不变 | `--help` | 原默认值不变（lookback 240/rebalance 60/quantity 1/long_n 1/short_n 1）；新参数默认 `timer=off`/`max_lag=0`/`ioc=off` | 待验证 |

### M5 借鉴加固（bomber 对照）

| ID | 验收项 | 检查方式 | 通过标准 | 状态 |
| --- | --- | --- | --- | --- |
| F02A-15 | 缺帧不决策 | 代码走查 + T1 | 02_cross `on_bars` 开头 `if not complete: return`（warning 日志 `[CROSS] incomplete ts=... got=...`）；回测基线不变（incomplete=0，F02A-01 通过即覆盖）；Live 缺腿桶不进入窗口/调仓 | 已通过（代码已加；T1 无 [CROSS] incomplete） |
| F02A-16 | 排序确定性 | 代码走查 + T1 | 排名显式 tiebreak：`sorted(products, key=lambda p: (-score[p], p))`（同分按品种代码，与到达顺序无关）；T1 输出不变 | 已通过（tiebreak 已加；T1 输出不变） |
| F02A-17 | 同步契约文档 | 走查 | `01_multi/README_F02.md` 含"对齐语义"章：缺帧不决策/重复帧忽略/时间回退由引擎单调保证、同源门控 vs 异构定时器对照、bomber 对照结论（仅借鉴 3 项）；`02_cross.md` E 节引用本模块 | 已通过（文档在位） |
| F02A-18 | 重放水位去重 | 代码走查 + T6 | `gate.py` 增终结水位：`ts_event <= 水位` 的输入计 `duplicates` 丢弃；已齐备/已判缺失桶不重放；`[GATE]` 汇总含 `duplicates=0` | 已通过（两场景 duplicates=0） |

**M5 执行细则**（code.md 合规声明）：

- **改动点 0**：`01_multi/gate.py` 终结水位（F02A-18）——`_gate_init` 增 `_gate_final_ts = 0`、`_gate_duplicates = 0`；`on_bar` 开头水位拦截（`ts_event <= _gate_final_ts` 计数丢弃）；齐备分支与 `_gate_flush_stale` 更新水位；`_gate_stop` 汇总加 `duplicates`。约 6 行，无新类、无锁、无排序。
- **改动点 1**：`02_cross/cross_strategy.py` `on_bars` 开头——`if not complete: self.log.warning(f"[CROSS] incomplete ts={ts_event} got={len(bars)}"); return`（与 `01_multi/multi_strategy.py:309-311` 同型，复用已实现写法）。
- **改动点 2**：`_rebalance` 排序——`sorted(rets, key=lambda p: (rets[p], p))`（同分按品种代码，与到达顺序无关）。
- **合规性**：改动点 0~2 均不新增类/抽象（不过度设计）；改动点 1/2 与既有块同型（复用）；改动点 0 为源码评审 §4.2 的最小修复（水位 1 个字段 + 2 处赋值 + 1 处拦截）；不加时间回退防御（引擎按 ts_init 排序 + 数据 ts_init=ts_event 契约，减少防御代码）；不写单测（运行断言验收）。
- **验收命令**：T1 + T6（§C）；**通过判据**：F02A-01 数字逐一相等（decisions=1,377 / submitted=filled=2,084 / rolls=15 / realized=408,142 / unrealized=−3,060 / run≤32s / total≤45s）+ T6 场景1 decisions=6,753 / orders=13,506 / same_ts_batches=6,753 不变 + 两场景 `[GATE] incomplete=0 duplicates=0` + 日志无 `[CROSS] incomplete`（回测路径不触发）+ `py_compile` 通过。
- **回填**：本文件 D 节 T1/T6 行；`02_cross.md` D 节、`GATE_ALIGNMENT_ANALYSIS` §7 状态列同步。

## C. 运行命令

```bash
cd /workspace/worker/pj/Chrono/nautilus_trader_demo/prod/tests/F02/02_cross
PY=/workspace/worker/env/ctp-nautilus-uv/bin/python

$PY run_cross.py                          # T1 零回归
$PY run_cross.py --timer | grep -E "^\["  # T2 timer 模式
$PY run_cross.py --max-lag-sec 2.0 | grep -E "^\["  # T4 新鲜度
$PY run_cross.py --ioc | grep -E "^\["    # T5 IOC
cd ../01_multi && $PY run_multi.py        # T6 零改动确认
```

## D. 实测回填（2026-12-12 M5）

| 项 | 实测 |
| --- | --- |
| T1 | `[GATE] batches=110,400 complete=110,400 incomplete=0 duplicates=0 days=460`；`decisions=1,377 submitted=2,084 filled=2,084 rolls=15 realized=408,142 unrealized=-3,060 total=405,082 open_positions=2`；run=23.96s/24.07s/24.65s，total=37.70s/37.77s/38.45s（三跑一致） |
| T2 | 待执行 |
| T3（decisions 对比） | 待执行 |
| T4（stale_skip） | 待执行 |
| T5（IOC filled） | 待执行 |
| T6 | `[GATE] batches=110,400 complete=110,400 incomplete=0 duplicates=0 days=460`；`[PAIR] batches=110,400 decisions=6,753 same_ts_batches=6,753 forced_closes=1`；`orders=13,506 ts_groups=6,753 groups_of_2=6,753`；run=222.71s/220.59s，total=229.76s/228.09s（两跑一致） |

## E. 判定规则

- 任一 F02A-01/02/04 失败 → **整体不通过**（零回归与决策一致性为硬门槛）。
- F02A-03/05/06/07 任一失败 → timer 特性不通过，其余特性可独立判定。
- F02A-15/16/18 失败 → **整体不通过**（正确性加固）；F02A-17 失败 → 文档不通过。
- 全部通过后：回填 D 节、更新 `02_cross.md` E 节与 `README_F02.md`。

## F. 口径与未覆盖

- **timer 触发顺序**：回测 engine 在 bar 投递前推进时钟（`engine.pyx` `time_event_accumulator_advance_clock`），故 timer 回调使用上一根已收 bar（as-of 语义，与 Live 一致）；这是与计数模式（on_bars 内用当前已完成 bar）的本质差异，信号价差 1 分钟，决策次数由交易时段校验保证一致。
- **午休补触发**：TestClock 跨午休推进会补触发 timer（如 11:30+60=12:30），必须 skip（非交易时段或距上次有效调仓 <45 分钟）。
- **未覆盖**：跨所时钟/NTP 补偿；crypto 多所接入；Live 实盘验证。
- **bomber 对照结论**：其 `BarSynchronizer` 与本门控同为"同 ts 齐备才决策"；但需 RLock（多线程 Live 准备）、不可变帧、换约帧立即调仓（与 15:00 不调仓风控冲突）、`target_notional` 预算模型（研究级需单数可控）——均不借鉴。其效率低的根源是回放/执行/组合全部自造 Python 层（绕开 NT Cython 引擎），F02 仅自建门控 1 个组件。
