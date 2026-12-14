# R02 策略研究框架 · 使用指南

R02 是面向策略研究员的标准回测框架。框架能力（配置、数据加载、虚拟户协议、风控、下单算法、引擎装配、结果展示）都在 `kchs/` 包里；研究员只面对三件事：**写/选策略、调参数、选算法**。

> 当前版本为 R02-S0（框架骨架迁移完成，全部数值与 R01 逐项一致）。
> `strategies/` 下暂只有示例策略 EMA；S1 将开放"新增策略文件即可接入"，本指南最后一节有说明。

---

## 1. 快速开始

```bash
cd /workspace/worker/pj/Chrono/nautilus_trader_demo/prod/tests/R02

# 单日 EMA 示例（1 分钟 Bar 撮合）
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s3_ema.json

# 两年区间（Bar）
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s5_none_2y.json

# 单日 Bar 信号 + Tick 撮合
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s6_bar_tick_ema.json
```

每次运行结束：

- 控制台打印完整对账信息（订单/成交/持仓/账户/计时）；
- `reports/<version>.html` 生成回测报告（tearsheet，浏览器直接打开）。

报告默认生成；加 `--no-tearsheet` 可关闭。

## 2. 目录结构

```
R02/
├── run_backtest.py        # 入口（参数解析在 kchs.runner）
├── kchs/                  # 框架包（研究员不需要改）
├── strategies/            # 策略区：一个策略一个文件（ema.py 为示例）
├── configs/               # 回测配置（28 个示例可抄）
└── reports/               # tearsheet 输出
```

## 3. 回测配置（JSON）

以 `configs/s3_ema.json` 为模板，各段含义：

```jsonc
{
  "version": "R01-S3-ema",         // 本次实验名：输出标识 + tearsheet 文件名
  "trader_id": "R01-001",
  "log_level": "INFO",             // INFO / DEBUG（DEBUG 输出每根 Bar 细节）
  "start": "2026-11-26 09:30:00",  // Asia/Shanghai 时区，含端点
  "end":   "2026-11-26 15:00:00",

  "universe": {
    "product": "IH",               // 品种（大写）
    "selection": "main"            // main / second / main_second / all / explicit
    // "contracts": ["IH2612"]     // selection=explicit 时必填
  },

  "reference": {                   // 合约与复权参考数据（服务器绝对路径）
    "basic_path": "/workspace/data/temp_bomber1/ctp/role/fut_basic.feather",
    "structure_path": "/workspace/data/temp_bomber1/ctp/role/fut_contract.feather",
    "adjustment_path": "/workspace/data/temp_bomber1/ctp/role/fut_adjustment_factors.feather"
  },

  "data": {                        // bar / tick / daily 至少启用一个
    "bar":   { "path": "/workspace/data/temp_bomber1/dx1/data/kline/fut", "bar_spec": "1-MINUTE-LAST" },
    "tick":  { "path": "/workspace/data/temp_bomber1/ctp/tick/fut" },
    "daily": { "path": "/workspace/data/temp_bomber1/dx1/data/daily/fut", "bar_spec": "1-DAY-LAST" },
    "settlement": { "path": "/workspace/data/temp_bomber1/dx1/data/daily/fut" }
  },

  "account": {
    "account_id": "CCFX-001",
    "starting_balance": "5000000 CNY"
  },

  "strategy": { ... }              // 见下一节
}
```

### 数据源怎么选

| 组合 | 语义 | 适用 |
|---|---|---|
| 仅 `bar` | Bar 撮合：限价单在 Bar 内成交 | 快速批量实验、长区间 |
| `bar` + `tick` | **Bar 只做信号，成交在 Tick 上** | 贴近真实的成交/滑点验证 |
| 仅 `tick` | Tick 撮合（无 Bar 信号，需策略支持） | 微观结构研究 |
| 仅 `daily` | 日线撮合 | 日频实验 |
| `settlement` | 独立结算价，期末按结算价盯市重估 | 核对结算价权益 |

注意：启用 tick 后自动切换 `trade_execution`（tick 撮合），bar 只用于生成信号；仅 bar 时为 `bar_execution`。

## 4. 研究员工作面

### 4.1 策略参数（`strategy` 段）

| 字段 | 默认 | 含义 |
|---|---|---|
| `kind` | `sleeve` | 策略选择：`sleeve`=空策略（只订阅计数）/ `ema`=快慢线示例 |
| `fast_period` / `slow_period` | 12 / 26 | EMA 快线/慢线周期（必须快 < 慢） |
| `trade_size` | `"1"` | 每次信号的目手数（字符串，下单量=信号方向×trade_size） |
| `adjust` | `false` | 信号复权开关：仅策略计算信号时用复权价；撮合/保证金/结算永远原始价（见 4.4） |
| `view` | `false` | 期末打印视图报表（`report("view"/"working")` 明细） |
| `fill_offset_ticks` | 2 | 开仓限价单相对 Bar 收盘价的偏移（tick 数） |
| `close_offset_ticks` | -2 | 平仓限价单偏移（tick 数） |
| `max_order_quantity` | 35 | 单单上限（手），超出拒单 |
| `max_position_quantity` | 65 | 同向持仓上限（含在途开仓），超出拒单 |
| `max_daily_sends` | 19 | 当日发送次数上限（开+平合计） |
| `close_reserve` | 2 | 当日预算中为平仓保留的次数 |
| `settle_time` | `"15:05"` | 日终结算时刻（有结算价时据此触发 `[SETTLE]`） |

风控为框架内建：单单/持仓/日预算/资金四道校验，触发时输出 `[F6] OrderDenied` 并附拒单原因（`SLEEVE_*`）。

### 4.2 下单算法（`algo`）

| algo | 订单形态 | 参数 |
|---|---|---|
| `none`（默认） | 限价单：`bar.close ± fill_offset_ticks` | `fill_offset_ticks` |
| `twap` | 市价主单 → NT 官方 TWAP 算法按切片执行 | `twap_horizon_secs`（总时长 240s）、`twap_interval_secs`（切片间隔 60s） |
| `reprice` | 远价限价主单（成交价不利偏移 `reprice_offset_ticks`=50 tick），子单超时撤单追价 | `reprice_wait_seconds`（等待 60s）、`reprice_max_attempts`（最多 3 次）、`reprice_step_ticks`（每次追 1 tick） |

`algo` 非 `none` 时要求 `kind=ema`。算法运行过程日志前缀 `[A1]`（reprice 子单）。

### 4.3 换合约范围

- `main`（默认）：每日主力；`second`：次主力；`main_second`：主+次同时；
- `all`：区间内全部有效合约；`explicit`：`universe.contracts` 显式指定。

也可用命令行临时覆盖：`--selection second`。

### 4.4 复权信号（跨主力换月）

**规则：复权只发生在策略计算信号时；撮合、保证金、手续费、结算永远用原始价。**

- 场景：跨主力换月的指标（如两年 EMA）。换月日新旧合约有基差跳空，未复权信号会在换月处产生假交叉。
- 口径：BACKWARD_RATIO（向后复权）。段乘数 = `cum_k / cum_last`（区间末合约 cum 为基准 1，历史段 <1，如 IH2501 段 0.922196）；因子来自 `reference.adjustment_path`。
- 配置用法：`"strategy": {"adjust": true}`；启动时输出 `[ADJ] mode=backward_ratio segments=N`。
- 策略代码用法（在 `on_bar` 里用复权价更新指标）：

```python
price = float(self.signal_price(bar))  # 未启用或乘数为 1 时返回原始 close
self.fast_ema.update_raw(price)
```

  启用 `adjust` 时**不要**再 `register_indicator_for_bars`（那是原始价通道）；EMA 示例已内置该分支。

- 已知现象（均为预期）：
  - 段内乘数为常数：单合约配置开复权与不开数值**完全一致**；
  - 临界交叉（fast≈slow 差 <1e-8）处 float 舍入可能使成交偏移 1 根 bar；
  - 乘数取供应商 cum 链，换月点残余 0.05%~1.0% 不连续（数据口径，见 `acpts/S10.md`）。
- 验证配置：`configs/s10_ema_adj.json`（单合约恒等）、`configs/s10_ema_2y_adj.json`（9 段）。

## 5. 命令行

| 参数 | 说明 |
|---|---|
| `--config PATH` | 配置（默认 `configs/s0_bar.json`） |
| `--selection X` | 覆盖 `universe.selection` |
| `--start` / `--end` | 覆盖区间（如 `--start 2026-11-26T09:30 --end 2026-11-26T11:00`） |
| `--verbose` | DEBUG 日志（每根 Bar/每笔事件） |
| `--report` | 强制打开期末视图明细报表 |
| `--no-tearsheet` | 不生成 HTML 报告 |

## 6. 看结果

### 6.1 HTML 报告（tearsheet）

`reports/<version>.html`，原生 8 面板：

1. 运行信息（区间/合约/配置）
2. 统计表（PnL、胜率、盈亏比、Sharpe 等）
3. 权益曲线
4. 回撤曲线
5. 月度收益
6. 收益分布
7. 滚动 Sharpe
8. 年度收益

### 6.2 控制台标签速查

| 标签 | 含义 |
|---|---|
| `[R01]` | 本次配置概要（version/品种/区间/算法/参数） |
| `[REF]` | 合约解析：期限结构角色、合约清单、规格、复权因子 |
| `[ADJ]` | 复权段数摘要（仅 `adjust=true`）：`mode=backward_ratio segments=N` |
| `[DATA]` | 加载计数：bars/quotes/trades/settlements |
| `[S0-METRIC]` | 数据加载耗时 |
| `[VENUE]` / `[ENGINE]` | 撮合模式 / 期末引擎计数 |
| `[EMA]` | 示例策略信号：cross LONG/SHORT（fast/slow/close/target） |
| `[E1]`~`[E4]` | 目标仓位与调整量、在途等待、反手 |
| `[F2]` `[F4]` `[F6]` | 持仓占用、当日发送计数、拒单原因 |
| `[B1]` `[B2]` `[B4]` `[B7]` | 资金快照、预留前后、预留推进、需求估算 |
| `[A1]` | reprice 算法子单（挂单/撤单/重报/结束） |
| `[SETTLE]` | 结算价盯市（有 settlement 时） |
| `[S1]` | 期末持仓/委托/成交计数（`view` 时含明细表） |
| `[ACCOUNT]` | 期末账户（total/free/locked） |
| `[TEARSHEET]` | 报告路径/大小/耗时 |
| `[PERF]` | 分段计时（加载/装配/运行/报告/合计） |

### 6.3 对账口径

- **订单/成交**：`[S1] positions=.. orders=.. fills=..`（与 `view=true` 明细一致）；
- **账户权益**：`[ACCOUNT] total`（逐 Bar 收盘盯市）；有结算价时另看 `[SETTLE] 期末 结算价权益`；
- **性能**：`[PERF] data_total`（加载）、`run`（撮合）、`total`（含报告）。

## 7. 常见任务

```bash
# 1) 改快慢线：复制配置，改 fast_period/slow_period 与 version，然后跑
cp configs/s3_ema.json configs/my_ema_5_20.json   # 手工改 JSON 后：
python run_backtest.py --config configs/my_ema_5_20.json

# 2) 换 TWAP（两年、目标 5 手）
python run_backtest.py --config configs/s5_twap_2y.json

# 3) 换 reprice（tick 撮合）
python run_backtest.py --config configs/s5_reprice_tick.json

# 4) Bar 信号 + Tick 撮合
python run_backtest.py --config configs/s6_bar_tick_ema.json

# 5) 主+次双合约两年
python run_backtest.py --config configs/s01_bar_2y_dual.json

# 6) 临时截取上午时段
python run_backtest.py --config configs/s5_none_2y.json --start 2026-11-26T09:30 --end 2026-11-26T11:30
```

实验命名建议：`version` 用 `<策略>-<参数摘要>-<日期>`（如 `ema-5-20-1126`），tearsheet 文件名即由此生成，便于归档对比。

## 8. 当前边界（S1 即将提供）

- **新增策略**：S1 起，策略文件放到 `strategies/<名字>.py`，配置写 `"class": "<名字>.<类名>"` 即可直接接入，无需改框架；策略只需实现 `on_bar` 决策（目标仓位），算法等待/放弃等同步逻辑由框架处理。
- **配置结构**：S1 起拆为 `params`（策略参数）/ `algo`（算法）/ `risk`（风控限额）三段；现有扁平写法在过渡期内继续可用。
- 现阶段新增策略：以 `strategies/ema.py` 为模板（继承 `kchs.strategy.SleeveStrategy`），接入需维护者注册；或者先通过调参/选算法完成研究。

## 9. 注意事项

- 工作目录在 `R02/` 下运行；数据路径用服务器绝对路径；
- 配置时间按 Asia/Shanghai 解释，内部统一 UTC；
- 输出中的 `[R01]` 前缀与 `version=R01-*` 是沿用 R01 的输出契约（S3 收口时统一为 R02 口径），不影响使用；
- 同一配置重复跑会覆盖同名 tearsheet；对比实验请改 `version`。