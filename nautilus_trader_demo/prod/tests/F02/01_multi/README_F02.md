# F02 多合约数据与对齐（研究级）

更新日期：2026-12-11。适用版本：NautilusTrader 1.231.0。

设计与验收方案见 `prod/docs/reuse/F02/DESIGN_ACCEPTANCE_2026-12-11.md`；验收标准见 `prod/tests/F02/acpts/01_multi.md`；功能范围对照见同目录 `MULTI_CONTRACT_DATA_FUNCTION_LIST_2026-12-11.md`。口径来源：`docs/confirmed` D05、D13、D14、D15、D16。

**继承基线**：`prod/tests/D01/20_daily_settlement`（V0 单合约基线）。F02 内曾在开发期保留其 8 个文件副本，现已移除；V0 回归在原始目录执行，本目录新链路完全自包含。

## 1. 文件清单

| 文件 | 职责 |
| --- | --- |
| `universe.py` | `fut_contract.feather` → 逐日腿集合（main/second） |
| `multi_loader.py` | 多合约多日 feather → 按合约分组的 CtpBar（自包含） |
| `gate.py` | `GateMixin`：`on_bar` 按 `ts_event` 聚合，齐备后回调 `on_bars(ts, bars, complete)` |
| `multi_strategy.py` | `MultiLegExecutor`（执行面）+ `PairSpreadStrategy`（场景1 价差） |
| `run_multi.py` | 多合约装配与 `--stage load\|gate\|pair\|bench` 分阶段验收 |

## 2. 运行方式

统一环境：`/workspace/worker/env/ctp-nautilus-uv/bin/python`；工作目录 `prod/tests/F02/01_multi`。

```bash
# V0 继承基线（单合约，在 prod/tests/D01/20_daily_settlement 目录执行）
python run_lifecycle.py --algorithm twap --day 20260106 --symbol IH --pick 2

# 全量区间（kline/fut 全量 ∩ 结构表）
RANGE="--start 20250102 --end 20261201 --product IM"

# V1 多合约加载（M1）：新方式 vs legacy 排序对比
python run_multi.py --stage load $RANGE
python run_multi.py --stage load $RANGE --legacy-sort

# V2/V3 门控与换月（M2/M3）
python run_multi.py --stage gate $RANGE

# V4 场景1 IM 跨期价差（M4）
python run_multi.py --stage pair $RANGE --entry-z 1.5

# V5 门控微基准（零引擎开销）
python run_multi.py --stage bench $RANGE
```

## 3. 验收记录（2026-12-11 实测，全量时间）

| 阶段 | 配置 | 关键输出 | 结论 |
| --- | --- | --- | --- |
| V0 | 2026-01-06 IH2602（原目录执行） | `total=5,273,569.82`；`盯市合计=-109,053.33 差额=+34,800.00 结算价权益=5,308,369.82` | 与 20 基线一致 |
| V1 | 2025-01-02~2026-12-01 IM | `days=460 legs=9 bars=220,800 expected=220,800 missing=0`；9 合约全部单调无重复；`data_total=7.17s`（加载≈31,000 bars/s），`engine_setup new=0.039s ≤ legacy=0.171s`，`run=8.82s`，两者 `[GATE]` 输出一致 | 通过 |
| V2 | 同上 gate | `[GATE] batches=110,400 complete=110,400 incomplete=0 days=460`（=460×240），`run=8.91s`（≈24,800 bars/s） | 通过 |
| V3 | 跨 7 次换月（20250321~20260917，共 8 段） | 首段 `day=20250102 legs=IM2503,IM2506`，末段 `day=20260917 legs=IM2612,IM2703`；跨换月 `incomplete=0` | 通过 |
| V4 | 同上 pair `--entry-z 1.5` | `decisions=6,753 submitted=13,506 orders=13,506 fills=13,506 denied=0 terminal=0 same_ts_batches=6,753 forced_closes=1`（订单数 = 2×决策数，全部两腿同 ts、全部一次成交）；8 段 spread 逐段见日志；期末 IM2612 -2（-3,520）/ IM2703 +2（+3,920），盯市合计 +400，结算价权益 7,999,875.21；`data_total=7.34s run=222.7s total=230.2s` | 通过 |
| V5 | 同上 bench | `[BENCH] gate bars=220,800 buckets=110,400 incomplete=0 elapsed=0.783s throughput=281,932 bars/s per_bucket=7.09us` | 通过 |

记录说明：

- V1 排序对比前有 warmup（首个引擎构造含约 50ms 一次性初始化，不预热会使计时失真）；全量 9 合约下 `sort=False + sort_data()` 优势显现（0.039s vs 0.171s），加载阶段（≈7.1s，≈31,000 bars/s）仍主导；更大规模数据由 M6 的 Catalog + BacktestNode 路径承接（D16/DD1）。
- V4 的 spread 为"近月 close − 远月 close"原始价差（正值 = 近月升水），禁止分别复权连续价（D13 L220）。
- V4 总时长由订单数主导（13,506 单 ≈ 222.7s，≈每单 16.5ms；NT 回测 per-order 成本随累计订单量增长）；门控与数据回放部分恒为 ≈9s（V2/V5）。
- V4 的"一腿未成 → 撤单/补腿"在全量数据下未触发（13,506 单全部一次成交），保留为 Live/低流动性数据的条件路径。
- V4 收益数值（期末结算价权益 7,999,875.21，初始 5,000,000）仅为本参数下的研究级演示结果，不构成收益结论。

## 4. 关键口径

1. **对齐**：`on_bar` 按 `ts_event` 分桶，当日腿集合齐备才触发 `on_bars`（唯一数据入口，门控在指标更新之前，D15）；回测 `incomplete=0` 为通过；Live 同一段代码在下一桶惰性 flush 缺腿桶。
2. **腿集合**：研究级直接取 `fut_contract.feather` 的 main/second 逐日角色（无前视）；换月日当日切换。正式路径由 D13 四角色规则函数替换。
3. **价差**：只用同刻两真实合约原始 close 之差。
4. **执行**：目标仓位驱动（`adjustment = target − 持仓 − 在途`，在途未清零不追加）；两腿在同一 `on_bars` 内提交；同批订单 `ts_init` 相同；资金检查直接用原生账户 `balance_free`（不复用 `Sleeve`/`DailyBudget`）。
5. **换月**：换月前最后一日只平不开；当日 15:00 最后一根 Bar 强平清组合，残仓留待结算并告警（D14 策略决定提前换月）。
6. **结算**：内联实现（读 daily/fut settlePrice），结算价不参与撮合，只做期末重估。
7. **数据时点**：信号在 bar 收盘产生，成交由后续 bar 撮合（15:00 的决策可能在次日开盘成交），研究级接受该延迟。

## 5. 范围与后续

- 本轮完成：M1 加载、M2 门控、M3 换月腿集合、M4 场景1（IM 跨期价差）。
- 未做：M5 场景2 截面动量（依赖连续复权）、M6 正式路径 Catalog/BacktestNode/Rust CtpBar（DD1 部署后）、M7 tick 撮合/Live 接续/缓冲去重。
- 不写单元测试，验收靠运行断言；新链路自包含，不依赖本目录以外的代码（V0 在原目录）。

## 6. 对齐语义（2026-12-12 补）

**三条同步契约**（回测与 Live 共用同一段门控代码）：

1. **缺帧不决策**：门控桶缺腿时 `complete=False`，策略必须跳过该桶（01_multi `[PAIR] incomplete`、02_cross `[CROSS] incomplete`）。回测 `incomplete=0` 是数据完整性断言；Live 缺腿桶被惰性 flush 后不进入信号/调仓。
2. **重复帧忽略**：同一 `ts_event` 的重复 bar 不重复进入窗口（门控桶内按 InstrumentId 覆盖，天然幂等）。
3. **时间回退不防御**：NT 引擎保证回测 `ts_event` 单调（`advance_clock` 按数据推进），门控不额外检查时间回退（减少防御性代码）；Live 由数据客户端保证有序。

**同源 vs 异构**：

| 数据形态 | 对齐语义 | 应用场景 |
| --- | --- | --- |
| 同源（同一交易所/同一数据批次） | 同 `ts_event` 齐备门控 | F02 场景1/2（CFFEX 四品种） |
| 异构（跨所/不同频率） | 定时器截面边界 + as-of 最后已知价 + 新鲜度守卫 | 未来 crypto 多所（见 `acpts/03_align.md` M1/M2） |

**官方现状**：NT v1.231.0 与 v2.0.0rc10 均无多合约 bar 对齐组件（v2 仅新增 `subscribe_bars(Sequence[BarType])` 批量订阅，回调仍逐条 `on_bar`）；门控为必要自建层。

**bomber 框架对照**（`pro/bomber/framework`）：

- 其 `trader/bar_sync.py`（`BarSynchronizer`）与 `pro/demos/04_cross_section` 策略内联同步器是同一语义（同 ts 齐备才输出帧），但框架组件未被任何策略复用（策略内联重写）；
- 其执行/回放/组合全部自造 Python 层、绕开 NT Cython 引擎——效率低的根源；F02 仅自建门控 1 个组件；
- 仅借鉴 3 项：缺帧不决策（02_cross 补 `complete` 检查）、排序 tiebreak（同分按品种代码）、本契约文档；不借鉴 RLock/不可变帧/换约帧立即调仓/`target_notional` 预算（与 15:00 风控、研究级单数控制冲突）。