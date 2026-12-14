# D01/00_benchmark：目标仓位执行基准（虚拟户最小闭环，dx1 CtpBar 分钟数据）

基于 `prod/tests/DD1/ctpbar_demo_dx1` 的数据加载与回放骨架，按 `prod/docs/confirmed`
实现**一个虚拟户**的执行主流程最小切片：

```text
dx1 分钟 feather → CtpBar → BacktestEngine（CCFX 原生账户）
  → EMA 目标 → 目标差额（D01）→ 平仓优先（D04）→ 单笔切分（D06）
  → 本户风控（D07/D08/D09）→ 被动限价 → 回报释放预留（D08）
```

不做 Tick 撮合、不做主力切换、不做多策略共享账户，也不追求策略收益。

## 1. 运行

```bash
cd prod/tests/D01/00_benchmark

# 默认口径（等同下文"实测结果"）：IH 第 3 小合约，20260106—20260116
/workspace/worker/env/ctp-nautilus-uv/bin/python run_benchmark.py

# 常用参数
... run_benchmark.py --symbol IH --begin-date 20260106 --end-date 20260123 \
    --pick 3 --trade-size 2 --fast 30 --slow 120 \
    --max-order-quantity 2 --max-position 2 \
    --max-daily-sends 200 --close-reserve 20 \
    --limit-offset-ticks 1 --order-timeout-bars 2 \
    --starting-balance "1000000 CNY" --verbose
```

数据目录固定为 `/workspace/data/temp_bomber1/dx1/data/kline/fut`（覆盖 20250102—20261201）。
必须在 `00_benchmark/` 目录下运行：`loader`／`strategy` 按顶层模块导入；
解释器需用 `ctp-nautilus-uv`（含 DD1 补丁的原生 `CtpBar`）。

日志：默认 INFO（虚拟户就绪、提交、订单终结、超时撤单、本地拒单）；`--verbose` 输出
DEBUG（逐 Bar 信号、在途等待及 NT 内部细节）。

## 2. 目录与代码映射

| 文件 | 职责 | 设计对应 |
| --- | --- | --- |
| `loader.py` | 取自 DD1 dx1：逐日取第 `pick` 小合约（换月自动滚动）、feather → `CtpBar`、合约规格 | F02／F03 |
| `sleeve.py` | 虚拟户（Sleeve）资金视图：原生 free、逐单临时预留、可用资金 | D08／D11 |
| `budget.py` | 当日报单次数与平仓预留，按交易日清零 | D09 |
| `strategy.py` | 执行代理：目标差额、先平后开、单笔切分、本户风控、限价与撤单 | D01／D02／D04／D06—D09 |
| `run_benchmark.py` | 命令行入口、`BacktestEngine` 装配、统计打印 | F10／F11 |

## 3. 关键口径

**虚拟户（Sleeve，D11）**：一个实例 = 一个 `StrategyId`（执行身份，订单/成交/持仓按它归属）
+ 一个本地 `AccountId`。`sleeve.py` 的 `Sleeve` 同时持有两者，虚拟户与策略一一对应。回测引擎在 `add_venue` 时创建 `CCFX-001` 原生账户，本策略
直接把它当作本户账户使用；不要求它是真实柜台账户号。

**目标差额（D01）**：每根 Bar 用 `cache.positions_open` 与 `orders_open`＋`orders_inflight`
（按 `client_order_id` 去重）汇总持仓与在途，`调整 = 目标 − 持仓 − 在途`；
在途不为 0 时本轮不追加，等成交或撤单后按当时状态重新决策。

**订单归属（D02）**：只读 Cache，不建第二套订单/持仓账本；成交、持仓、PnL 全部由
原生 `generate_order_filled` 路径产生。

**平仓腿（D04）**：反手时先提交 `reduce_only=True` 的平仓腿（带 `position_id`），
下一轮再规划开仓腿；平仓量不超过现有持仓。

**单笔上限（D06）**：本 demo 采用"规划切分"口径——单笔不超过 `max_order_quantity`
手，超出部分拆成后续轮次的腿，而不是提交后再由风控拒绝缩减。这是刻意简化，
与 D06"拒绝不缩减"的完整语义不同（见第 6 节）。

**持仓上限（D07）**：`已成交同向持仓 + 本次开仓量 ≤ max_position`；平仓与在途
平仓不占开仓额度。

**资金预留（D08）**：本户可用 = 原生 `Account.balance_free` − 尚未被原生锁定接管的
逐单临时预留。开仓按"原生初始保证金＋maker 费"估算，平仓只估算费用。提交时本地
预留；订单被原生受理（`OrderAccepted`）后，`AccountsManager` 已按同一口径锁定保证金，
临时预留随即释放——同一金额不会占用两次；订单终态兜底释放。

**报单次数（D09）**：本地检查通过、订单真正提交后才计 1 次；`close_reserve` 个
次数保留给平仓，开仓不能占用；按 `bar.trading_day` 换日清零。本地拒单不伪造
`OrderDenied`，只计入 `local_denied` 并按 D 编号汇总。

**超时撤单（D05 方向的最小子集）**：未终结挂单超过 `order_timeout_bars` 根 Bar
撤单，等标准撤单回报后再重新决策，不因预期撤单提前改本地状态。

## 4. 实测结果（默认参数，20260106—20260116 单合约 IH2603）

| 项目 | 数值 |
| --- | --- |
| Bar / 预热 / 信号 | 2,160 / 119 / 2,041 |
| 提交 / 成交订单 | 51 / 47（`fills` 47） |
| 超时撤单 / 在途等待 | 4 / 7 |
| 本地拒单 / 原生拒单 | 0 / 0 |
| 期末持仓 | IH2603 空 2 手 @3101.4 |
| 已实现 / 未实现 PnL | −87,352.96 / +10,200.00 CNY |
| 原生账户 | free 726,563.04，locked 186,084.00，临时预留 0 |
| 运行耗时 | 约 0.2 秒（含 INFO 日志） |

条件验证（均符合预期）：

| 场景 | 命令要点 | 结果 |
| --- | --- | --- |
| D08 资金不足 | `--starting-balance "20000 CNY"` | 提交 0，2,041 次全为 `D08` |
| D09 次数耗尽 | `--max-daily-sends 4 --close-reserve 2` | 提交 17，1,522 次为 `D09` |
| 换月跨段 | `--end-date 20260123` | IH2603→IH2606 两段，3,357 Bar，提交 94 / 成交 88，期末两合约各持 2 手，预留归零 |

参数敏感性（9 天，同一机制仅改 EMA）：12/26 → 191 单/−148.5k；24/96 → 73 单/−139.1k；
30/120 → 51 单/−87.4k；60/240 → 20 单/−75.3k。亏损来自 1 分钟 EMA 高频反手，
与执行口径无关；默认取 30/120 是为了让单量适中、便于观察在途等待与超时撤单。

## 5. 数据口径

- 目录：`dx1/data/kline/fut/<YYYYMMDD>/<contract>_<YYYYMMDD>.feather`，每个日期含全市场合约；
  逐日按品种前缀筛选、字典序取第 `pick` 小（默认 3），区间内自动滚动换月。
- `datetime` 已是 Bar 的**结束**标签（09:31—11:30、13:01—15:00 共 240 根/天），
  直接转 UTC 纳秒，不 +1 分钟。
- 交易所 `CCFX`；IH 合约乘数 300、最小变动 0.2；`margin_init = margin_maint = 0.10`；
  `maker_fee = taker_fee = 0.000023`（取自 dx1 数据的股指口径，未按交易所费率表校准）。
- 每合约独立 `FuturesContract`，到期 = 交割月第三个周五；换月后新合约从零持仓开始。

## 6. 已知边界与差异

1. **仅 Bar 路径**：`bar_execution=True`、`trade_execution=False`，撮合按 Bar 的 OHLC
   由 NT 模拟交易所完成，没有盘口深度、排队与滑点模型；限价能否成交取决于后续 Bar
   是否触及。
2. **D06 是切分不是拒绝**：完整语义（超限提交 → 拒绝、不缩减）由 benchmark 目录的
   `tests/test_risk.py` 覆盖；本 demo 只保留"单笔不超过上限"的规划侧口径。
3. **D08 预留是并行估算**：真正的保证金、手续费与 free/locked 由原生 `Account` 计算；
   临时预留只在"本地检查 → 原生受理"之间占位，不构成第二套账务。
4. **换月不迁移持仓**：NETTING 模式下各合约独立持仓，旧合约仓位留在旧合约上直到
   平掉或回测结束；未实现 D13 主力切换的仓位迁移与 D14 到期结算。
5. **单策略、单虚拟户**：未包含多策略共享账户的逐户隔离（D11 全量）、D03 部署、
   D12 状态恢复、D18 Live 适配器。
6. **期末不平仓**：回测在最后一根 Bar 后直接结束，保留最后信号方向的持仓；
   临时预留已全部释放（`reserved = 0`）。