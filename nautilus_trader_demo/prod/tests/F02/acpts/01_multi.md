# F02-01 验收标准：多合约数据与对齐（01_multi，研究级）

**核心验收标准**：同一时刻多合约 Bar 必须按 `ts_event` 齐备后一次性交给策略（`on_bars` 唯一入口，门控在指标更新之前）；两腿在同一桶内提交（同 `ts_init`）；换月日腿集合当日切换，无残仓、无幽灵腿。状态：已实现并按全量时间验收通过（2026-12-11）。

## 范围

- **数据**：kline/fut 全量 ∩ 结构表，2025-01-02 ~ 2026-12-01，**460 个交易日**；每日 2 条活跃腿（main/second，`fut_contract.feather` 逐日角色，无前视）；腿全集 9 个合约 {IM2503, IM2506, IM2509, IM2512, IM2603, IM2606, IM2609, IM2612, IM2703}；每日 240 根 1 分钟 Bar（09:31~15:00），共 220,800 根。
- **换月**：7 次（20250321、20250620、20250918、20251218、20260319、20260618、20260917），共 8 个 pair 段；首段 IM2503-IM2506（20250102 起），末段 IM2612-IM2703（20260917 起）。
- **模块**（`prod/tests/F02/01_multi/`）：`universe.py`（结构表→逐日腿集合）、`multi_loader.py`（自包含加载）、`gate.py`（门控）、`multi_strategy.py`（执行面 + 场景1）、`run_multi.py`（装配 + 分阶段验收）。
- **不在本轮**：场景2 截面动量（依赖连续复权）、正式路径 Catalog/BacktestNode/Rust CtpBar、tick 撮合/Live 接续/缓冲去重。

**术语：门控（Gate）**——生产路径上的数据对齐层，非测试专用。引擎逐条推送 `on_bar`，门控按 `ts_event` 聚桶，当日活跃腿全部到齐才一次性调 `on_bars(ts, bars, complete=True)`；回测数据完整时每桶必然齐备（`incomplete=0` 即数据完整性断言），Live 某腿缺报时下一桶惰性 flush（`complete=False` 告警不阻塞）。回测与 Live 同一段代码。

## A. 场景

| 编号 | 命令（`--stage`） | 覆盖 |
| --- | --- | --- |
| T1 | `load` | M1 多合约加载 + 引擎装配排序等价 |
| T2 | `gate` | M2 门控 + M3 换月腿集合 |
| T3 | `pair --entry-z 1.5` | M4 场景1 IM 跨期价差执行与结算 |
| T4 | `bench` | 门控对齐效率（微基准，零引擎开销） |

## B. 验收项

| ID | 验收项 | 检查方式 | 通过标准 | 状态 |
| --- | --- | --- | --- | --- |
| F02-01 | 加载完整性 | T1 `[LOAD]` | days=460；bars=220,800=Σ(240×每日腿数)；missing=0；每合约 ts 单调、无重复；IM2503=12,000 / IM2506=26,160 / IM2509=29,520 / IM2512=29,520 / IM2603=27,600 / IM2606=28,080 / IM2609=29,760 / IM2612=26,640 / IM2703=11,520 | 已通过 |
| F02-02 | 装配等价 | T1 与 `--legacy-sort` 对比 | warmup 后 `engine_setup new ≤ legacy`（全量 9 合约下差异显现：0.039s/0.171s）；两种方式 bars 计数与 `[GATE]` 输出一致 | 已通过 |
| F02-03 | 门控齐备 | T2 `[GATE]` | batches=110,400=460×240；complete=batches；incomplete=0 | 已通过 |
| F02-04 | 换月切换 | T2 `[GATE] day=` 行 | 8 段腿集合当日切换：20250102 IM2503,IM2506 → 20250321 → 20250620 → 20250918 → 20251218 → 20260319 → 20260618 → 20260917 IM2612,IM2703；换月后旧近月无行情、无决策 | 已通过 |
| F02-05 | 两腿同桶 | T3 `[PAIR]`/`[EXEC]` | decisions=6,753；submitted=orders=fills=2×6,753=13,506；same_ts_batches=decisions；denied=0；terminal=0 | 已通过 |
| F02-06 | 换月风控 | T3 全日志走查 | expiring 日只平不开、无新开仓；7 次 pair 切换日无 state 未归零告警；无跨日幽灵腿；forced_closes=1（20260916 IM2609 换月前强平，属预期；其余 6 次 expiring 前一日已平仓） | 已通过 |
| F02-07 | 价差口径 | T3 `[PAIR] spread` | spread=同刻近月−远月原始 close（禁止复权价差）；8 段 n=12,000~15,360/段，mean=150.82~221.20，min=110.60~197.80，max=214.20~281.40（逐段见日志） | 已通过 |
| F02-08 | 期末结算 | T3 `[SETTLE]` | IM2612 -2（-3,520）、IM2703 +2（+3,920）；盯市合计 +400；结算价权益 7,999,875.21；结算价不参与撮合 | 已通过 |
| F02-09 | 自包含 | 代码走查 | 01_multi 内无跨目录 import；全部文件 `py_compile` 通过；V0 回归在 `prod/tests/D01/20_daily_settlement` 原目录执行 | 已通过 |
| F02-10 | 性能与耗时 | T1/T2/T3 `[PERF]` | T1 `data_total ≤ 9.0s`（基线 7.17s）；warmup 后 `setup new ≤ legacy`（基线 0.039s/0.171s）；T2 `run ≤ 10.0s`（基线 8.91s）；T3 `run ≤ 300s`、`total ≤ 310s`（基线 222.7s/230.2s）。吞吐：数据加载 ≥ 25,000 bars/s（≈31,000）、门控回放 ≥ 22,000 bars/s（≈24,800）；T3 时长由订单数主导（≈16.5ms/单，见 E 节），数据回放部分恒为 ≈9s | 已通过 |
| F02-11 | 门控对齐效率 | `--stage bench` 微基准 | 不经引擎、不订阅，直接逐根过门控（零引擎开销）：220,800 根 → 吞吐 ≥ 200,000 bars/s；每桶 ≤ 10μs；`incomplete=0` 与引擎内 T2 一致。参考占比：门控成本 0.78s，占 T2 run（8.91s）8.8%、占 T3 run（222.7s）0.35%——门控随 Bar 数线性扩展，与订单数/历史窗口无关 | 已通过 |

## C. 运行命令

```bash
cd /workspace/worker/pj/Chrono/nautilus_trader_demo/prod/tests/F02/01_multi
PY=/workspace/worker/env/ctp-nautilus-uv/bin/python
RANGE="--start 20250102 --end 20261201 --product IM"

# T1 加载 + 排序等价（两次）
$PY run_multi.py --stage load $RANGE
$PY run_multi.py --stage load $RANGE --legacy-sort

# T2 门控 + 换月
$PY run_multi.py --stage gate $RANGE

# T3 场景1
$PY run_multi.py --stage pair $RANGE --entry-z 1.5

# T4 门控微基准（零引擎开销）
$PY run_multi.py --stage bench $RANGE

# V0 基线回归（原目录）
cd ../../D01/20_daily_settlement
$PY run_lifecycle.py --algorithm twap --day 20260106 --symbol IH --pick 2
```

## D. 实测回填（2026-12-11）

| 项 | 实测 |
| --- | --- |
| T1 | `days=460 legs=9 bars=220,800 expected=220,800 missing=0 ok=True`；data_total 7.17s（bar 加载 7.09s，≈31,000 bars/s）；setup new=0.039s ≤ legacy=0.171s；run 8.82s |
| T2 | `batches=110,400 complete=110,400 incomplete=0 days=460`；run≈8.91s（≈24,800 bars/s）；换月行 8 条 |
| T3 | `decisions=6,753 submitted=13,506 orders=13,506 fills=13,506 denied=0 terminal=0 same_ts_batches=6,753 forced_closes=1`；run=222.7s total=230.2s |
| T4 | `[BENCH] gate bars=220,800 buckets=110,400 incomplete=0 elapsed=0.783s throughput=281,932 bars/s per_bar=3.55us per_bucket=7.09us` |
| T3 结算 | IM2612 settle=6172.2 qty=-2 avg=6163.4（-3,520）、IM2703 settle=6015.2 qty=2 avg=6005.4（+3,920）；盯市合计=400；结算价权益=7,999,875.21（账户 total 8,000,435.21 + 差额 -560） |
| V0 | `[H3] A 户 total=5,273,569.82`；`盯市合计=-109,053.33 差额=+34,800.00`；结算价权益=5,308,369.82 |

## E. 口径与未覆盖

- **性能为硬性验收项**（F02-10/F02-11）：计时前有 warmup（首个引擎构造含约 50ms 一次性初始化）；门控效率用零引擎开销微基准度量（直接逐根调 `on_bar`），与引擎内 `[GATE]` 计数互相校验；性能上限按全量数据集设定、留约 30% 余量，数据量变化时按吞吐换算。大规模数据由 M6 Catalog+BacktestNode 承接（D16/DD1）。
- **T3 时长由订单数主导**：全量 13,506 单耗时 222.7s（≈16.5ms/单；NT 回测的 per-order 事件/撮合成本随累计订单量增长，社区同类报告 ~26k 单需数分钟）。门控与数据回放部分与订单无关（T2 8.91s、bench 0.78s）。固定成本 ≈9s + 16.5ms×订单数。
- **数据口径**：kline 目录共 469 个日期，其中 9 天结构表无 IM 角色行（20250415、20251231、20260813、20261024、20261031、20261107、20261114、20261121、20261128），不计入验收；结构表 460 天所需文件全部齐备（missing=0）。结构表 IM 自 2022-07-22 起有数据，但 kline 起于 2025-01-02，故全量起点取交集。
- "一腿未成 → 撤单/补腿"在全量数据下未触发（13,506 单全部一次成交），保留为 Live/低流动性数据的条件路径。
- T3 期末权益 7,999,875.21（初始 5,000,000）仅为该参数下的研究级演示，不构成收益结论。
- 未覆盖：场景2 截面动量（依赖连续复权）；正式路径 Catalog/BacktestNode/Rust CtpBar；tick 撮合、Live 接续、缓冲去重。