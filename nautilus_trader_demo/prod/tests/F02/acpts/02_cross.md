# F02-02 验收标准：截面动量（02_cross，研究级）

**核心验收标准**：IM/IH/IF/IC 四品种主连 Bar 必须按 `ts_event` 齐备后一次性交给策略；信号层用 `pcr_cumfactor` 后复权收益（换月连续），撮合用原始价；每 60 桶按过去 240 桶复权收益排序，多最强 1 / 空最弱 1；15:00 收盘桶不调仓，换月前最后桶平掉次日失效腿；两年全量 run ≤ 32s。状态：已实现并跑通基线（2026-12-12），T4 参数扫描待实现。

## 范围

- **数据**：kline/fut ∩ 结构表 `main` 角色，2025-01-02 ~ 2026-12-01，**460 个交易日**；每日 4 条主连腿（IM/IF/IH/IC），腿全集 **36 个合约**；每日 240 根 1 分钟 Bar（09:31~15:00），共 **441,600 根**（=460×240×4）。
- **复权因子**：`role/fut_adjustment_factors.feather` 的 `pcr_cumfactor`（后复权累计，换月日 `cum *= 旧收/新收`），**仅信号层**；因子表缺日（20250522、20250527）按交易日 as-of 前向填充。
- **模块**（`prod/tests/F02/02_cross/`）：`cross_loader.py`（四品种主连 + 因子索引）、`cross_strategy.py`（截面动量）、`run_cross.py`（装配 + CLI + 计时）。
- **复用**：门控 `GateMixin`、合约/文件加载、引擎装配均取自 `01_multi`，不重复实现。
- **不在本轮**：参数扫描（T4，待实现）；结算价盯市报告；正式路径 Catalog/BacktestNode/Rust 引擎；tick 撮合。

**术语：桶**——同一 `ts_event` 四品种主连 Bar 齐备的一组（1 桶 = 1 分钟 × 4 根 Bar）；全量 110,400 桶。

## A. 场景

| 编号 | 命令 | 覆盖 |
| --- | --- | --- |
| T1 | `python run_cross.py`（读 `[LOAD]` 行） | S1 四品种主连加载 + 因子填充 |
| T2 | `python run_cross.py`（读 `[GATE]` 行） | S2 四腿齐备门控（引擎内） |
| T3 | `python run_cross.py --lookback 240 --rebalance 60` | S3 截面动量基线执行 |
| T4 | `python run_cross.py --sweep`（待实现） | S4 参数网格扫描 |

## B. 验收项

| ID | 验收项 | 检查方式 | 通过标准 | 状态 |
| --- | --- | --- | --- | --- |
| F02C-01 | 加载完整性 | T1 `[LOAD]` | days=460；contracts=36；bars=441,600=Σ(240×每日 4 腿)；bar ≤ 20s | 已通过：bars=441,600，bar=13.5s |
| F02C-02 | 因子覆盖 | 走查 + 抽查 | 460 天 × 4 品种全部有因子；缺日 ffill（20250522 沿用 20250521、20250527 沿用 20250526 值） | 已通过 |
| F02C-03 | 门控齐备 | T2 `[GATE]` | batches=110,400=460×240；complete=batches；incomplete=0 | 已通过：complete=110,400 incomplete=0 days=460 |
| F02C-04 | 调仓节奏 | T3 `[CROSS]` | decisions=1,377=460×3−3（每日 10:30/11:30/14:00，15:00 不调仓；首日窗口未满跳过 3 次） | 已通过 |
| F02C-05 | 换月保护 | T3 全日志走查 | rolls=15；全量无 `KeyError` / `Error on handling`；期末持仓均为当日腿集合成员（无幽灵腿） | 已通过：rolls=15，open_positions=2 |
| F02C-06 | 成交对账 | T3 `[CROSS]` | submitted=filled=2,084；denied=0；穿价 2 tick 全部当桶成交 | 已通过 |
| F02C-07 | 性能（硬性） | T3 `[PERF]` | run ≤ 32s（基线 24.2~24.9s，留 30% 余量）；total ≤ 45s（基线 38.2~38.7s） | 已通过：run=24.18/24.87s |
| F02C-08 | 参数扫描（待实现） | T4 `--sweep` | 网格 3×3：lookback∈{120,240,1200} × rebalance∈{30,60,120}；9 组全部完成；每组输出 decisions/submitted/filled/run/realized/unrealized；输出汇总表；总时长 ≤ 10 分钟；同组复跑 run 偏差 ≤ 5% | 待验证 |
| F02C-09 | 自包含/复用 | 代码走查 | 只 import 01_multi 与 NT 官方组件；全部文件 `py_compile` 通过；不重复实现门控/加载/装配 | 已通过 |
| F02C-10 | 复权口径 | 代码走查 + 抽查 | 信号价 = close × pcr_cumfactor（日频整日恒定）；撮合价 = 原始 close ±2 tick；换月日（如 IH 20250115→20250116）复权收益连续、无跳空 | 已通过（走查） |
| F02C-11 | 期末对账 | T3 `[CROSS]` | open_positions=2（最强多 1 + 最弱空 1）；realized=408,142、unrealized=−3,060 与持仓方向一致 | 已通过 |

## C. 运行命令

```bash
cd /workspace/worker/pj/Chrono/nautilus_trader_demo/prod/tests/F02/02_cross
PY=/workspace/worker/env/ctp-nautilus-uv/bin/python

# T1~T3 基线（一次运行同时输出 [LOAD]/[GATE]/[CROSS]/[PERF]）
$PY run_cross.py

# 单组参数
$PY run_cross.py --lookback 120 --rebalance 30

# T4 参数网格（待实现）
$PY run_cross.py --sweep
```

## D. 实测回填（2026-12-12）

| 项 | 实测 |
| --- | --- |
| T1 | `[LOAD] days=460 contracts=36 bars=441,600 bar=13.53s universe=0.07s factors=0.13s` |
| T2 | `[GATE] batches=110,400 complete=110,400 incomplete=0 days=460` |
| T3 | `decisions=1,377 submitted=2,084 filled=2,084 rolls=15 realized=408,142 unrealized=-3,060 total=405,082 open_positions=2`；run=24.18s/24.87s（两次复跑），total=38.16s/38.73s |
| M5 复跑（12-12） | 代码加水位/complete 检查/tiebreak 后三跑数字不变（decisions=1,377 / submitted=filled=2,084 / rolls=15 / realized=408,142 / unrealized=-3,060 / total=405,082）；`[GATE] batches=110,400 complete=110,400 incomplete=0 duplicates=0 days=460`；run=23.96/24.07/24.65s |
| 换月案例 | 2025-01-16 IH/IC 换月（IH2501→IH2503）：修复前 15:00 调仓开出 IH2501 导致次日平仓 `KeyError`；修复后（15:00 不调仓 + 换月平仓）通过，rolls 计数正常 |

## E. 口径与未覆盖

- **性能口径**：run=24.2~24.9s 中回放+门控 ≈17.8s（74%）、交易活动增量 ≈6.4s（26%，≈3.1ms/单端到端摊销；撮合/账户/统计未分解）。与场景1（交易活动增量主导）互补：场景2 是"回放主导"型基准，场景1 是"交易活动主导"型基准；两场景共同覆盖低密度/高密度两端。口径见 `prod/docs/reuse/F02/GATE_ALIGNMENT_ANALYSIS_2026-12-12.md` §5。
- **复权口径**：`pcr_cumfactor` 为后复权累计因子，信号连续性依赖因子表质量；因子缺日做 as-of 前向填充（缺失日沿用最近一条）；撮合、持仓、盈亏均按原始价（与场景1 一致）。
- **15:00 不调仓**：收盘桶提交的调仓单会跨日撮合，且可能开出次日换月失效的合约（IH2501 事故根因），故收盘桶仅做换月平仓；调仓顺延至次日 10:30 桶。
- **未覆盖**：T4 参数扫描；结算价盯市报告（参考场景1 `report_settlement`）；正式路径 Catalog/BacktestNode/Rust 引擎；tick 撮合。
- **对齐语义增强**：`--timer`（时间驱动截面边界）/ `--max-lag-sec`（新鲜度守卫）/ `--ioc`（IOC 执行）的验收标准见 [03_align.md](03_align.md)，代码实现在本文件基线通过后启动。
- **缺帧不决策**：`on_bars` 对 `complete=False` 的缺腿桶跳过（Live 路径；回测 incomplete=0 不受影响），与 01_multi 一致；**缺一品种即整期不排名**（缺腿可能改变全体排名与权重，"只影响该腿权重"不成立）；"每 60 桶"指 **60 个有效同步观测**（缺帧桶不推进计数，非"60 交易分钟"）；排序增加品种代码 tiebreak（同分与到达顺序无关）。验收见 [03_align.md](03_align.md) M5（F02A-15/16）。
