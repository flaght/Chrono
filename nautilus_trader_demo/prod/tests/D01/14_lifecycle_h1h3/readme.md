# D01/14_lifecycle_h1h3：新建空户与每户独立引擎（H1/H3）

按 `docs/confirmed` 的 D11，在 `13_pnl_g1g2`（A1/A2/A3 + B1~B7 + C1~C4 + D1/D2 + E1~E5 + F1~F6 + G1/G2）基础上**增量**实现：

- **H1 新建空户**：本户账户由原生回测客户端在初始化时注册并生成，起始资金只经
  `add_venue(starting_balances)` 注入一次；核验账户类型／币种／起始余额／保证金模型／订单路由；
- **H3 每户独立引擎**：每户单独一个 `BacktestEngine`（A/B 两户，同一 `AccountId` 文本、
  不同 `StrategyId`、不同起始资金），隔离账户、Cache、Portfolio、时钟与撮合状态。

本轮不改交易剧本：1~52 根 Bar 与 13 完全相同，只改装配与核验。

## 本轮变更（相对 13_pnl_g1g2）

代码中以 `# 14 新增` / `# 14 调整` 注释标出，汇总如下：

| 文件 | 类型 | 变更点 |
| --- | --- | --- |
| `run_lifecycle.py` | 新增 | 按目录主题命名；`build_engine()` 按户装配；A/B 两户各一个引擎；H1 建户核验、H3 隔离核验与摘要 |
| `strategy.py` | 调整 | 仅文档串标注 14 继承；策略代码与 13 一致 |
| `sleeve.py`、`budget.py`、`loader.py` | 无改动 | 与 13 完全一致 |

## 运行

```bash
cd prod/tests/D01/14_lifecycle_h1h3
/workspace/worker/env/ctp-nautilus-uv/bin/python run_lifecycle.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_lifecycle.py --verbose
```

默认加载 dx1 20260106 的 IH2602（低流动性远月）；A 户 5,000,000 CNY，B 户 3,000,000 CNY，
两户各用各的起始资金，运行同一份 Bar。

## 演示流程

1. **H1／A 户建户**：`add_venue` 只传本户起始资金；`run()` 初始化时原生回测客户端注册
   计算账户（`AccountFactory`）并生成初始 `AccountState`。建户前引擎 Cache 为空
   （`accounts=0 orders=0 positions=0`）；策略 `on_start` 的 `[B1]` 日志显示
   `total=5000000 free=5000000 locked=0`，即空户初始状态。
2. **A 户运行与核验**：52 根 Bar 剧本与 13 一致；结束后核验 `CCFX-001` 的类型、币种、
   起始余额、`account_for_venue`、1 手初始保证金与订单路由，再打印本户 G1/H3 摘要。
3. **H3／B 户独立引擎**：A `dispose()` 后新建 B 引擎（起始 3,000,000、`StrategyId=VH-H1B`）。
   B 建户前 Cache 同样为空，证明前户状态未泄漏；B 运行结束后交叉查询 A 首单，结果 `None`。
4. **两户互不影响**：A 期末 `total=5,273,569.82`、`realized=273,569.82`、持仓 1 笔；
   B 因起始资金较少、更早触发 B3 资金不足，期末 `total=3,192,024.17`、`realized=192,024.17`、
   已平仓（持仓 0）。A 的数值与 13 相同，说明 B 未改写 A。

默认输出节选：

```text
[load] 20260106 IH2602.CCFX 240 bars
[H1] A 建户前 accounts=0 orders=0 positions=0
[H1] A 建户 CCFX-001 type=MARGIN base=CNY 起始=5000000.00 CNY（add_venue 注入一次）
[H1] A 模型/路由 account_for_venue=CCFX-001 accounts=1 1手初始保证金=94776.00 CNY 本户订单 26 笔（已路由 19，错户 0）
[G1] A 期末 realized={...: Money(273569.82, CNY)} unrealized={...: Money(-143853.33, CNY)}
[H3] A 户 total=5273569.82 CNY 订单=26 持仓=1
[H3] B 建户前（A 已 dispose） accounts=0 orders=0 positions=0
[H1] B 建户 CCFX-001 type=MARGIN base=CNY 起始=3000000.00 CNY（add_venue 注入一次）
[H1] B 模型/路由 account_for_venue=CCFX-001 accounts=1 1手初始保证金=94776.00 CNY 本户订单 25 笔（已路由 17，错户 0）
[G1] B 期末 realized={...: Money(192024.17, CNY)} unrealized={}
[H3] B 户 total=3192024.17 CNY 订单=25 持仓=0
[H3] 交叉：B 引擎查 A 首单 O-20260106-013100-015-H1A-1 → None；两户同文本 AccountId=CCFX-001，各自建户、资金不共享
```

`已路由 19/26` 与 `17/25`：其余订单是策略本地拒绝（C3/F1/F2/B3/F4），状态为 `DENIED`、
从未发送，所以没有 `account_id`；已发送订单的 `account_id` 全部是 `CCFX-001`（错户 0）。

## 关键口径

- **H1 的建户在原生命中链路**：`BacktestExecClient` 构造时
  `AccountFactory.register_calculated_account(venue)` 并 `_set_account_id(f"{venue}-001")`
  （`backtest/execution_client.pyx` L81-84）；`run()` 开始时 `SimulatedExchange.initialize_account()`
  生成初始 `AccountState`（`backtest/engine.pyx` L1604-1605、L3893-3908）。
  策略不手工建户、不二次注资；起始资金只来自 `add_venue`。
- **模型与路由**：账户类型 `MARGIN`、计量币 `CNY`；1 手初始保证金由
  `account.calculate_margin_init(...)` 计算（账户默认 `LeveragedMarginModel`，本演示
  `default_leverage=1`，乘合约 `margin_init`），演示不重写公式。`cache.account_for_venue(CCFX)`
  指向 `CCFX-001`，已发送订单账户一致。
- **H3 的隔离粒度是引擎**：每户一个 `BacktestEngine`，各自拥有 Cache、Portfolio、
  账户、TestClock 和撮合状态；不同引擎可出现相同 `AccountId` 文本（D11 L32），
  不能用同一引擎里的多个 `StrategyId` 代替资金隔离。
- **运行方式**：官方说明同进程并发多个 `BacktestNode`／`TradingNode` 不支持，顺序运行并
  `dispose` 支持（`docs/getting_started/index.md`）；本演示按此顺序跑 A → dispose → B。
  生产多户可各进程各跑一个引擎；本演示不模拟多户共同争用真实资金、盘口流动性和报单预算（D11 L34、L36）。
- **A/B 差异不是串账**：两户起始资金不同（5M vs 3M），B 更早被 B3 拒绝，路径因此分叉；
  A 的结果与 13 完全一致。

## 文件

| 文件 | 职责 | 设计对应 |
| --- | --- | --- |
| `run_lifecycle.py` | 按户装配引擎、H1/H3 核验与摘要 | H1/H3（D11） |
| `strategy.py` | 执行代理与前序全部能力（与 13 相同） | A1/A2 + B~G |
| `budget.py` | 当日报单次数与平仓预留 | F4/F5（D09） |
| `sleeve.py` | 虚拟户资金视图与预留 | B1~B6 |
| `loader.py` | dx1 日数据加载（CtpBar） | — |

## 边界

1. **单 Venue、单币种、单合约**：H1 初始化示例限定一户、单 Venue、单币种、新建空户；
   跨 Venue 共用同一资金池未核验（D11 L34）。
2. **同进程顺序运行**：未演示并发多户或独立进程部署；各户独立回测不自动模拟共同资金、
   流动性与报单预算争用。第二引擎的 NT 全局日志前缀可能仍显示首个 `TraderId`，但订单/账户
   标识仍属本引擎（`client_order_id` 含 `016-H1B`），不影响隔离结果。
3. **H2 未实现**：本演示只覆盖"新建空户"回测路径；重启恢复（加载原生账户/订单/持仓/预留，
   不重复注资与计数）属 Live／D12，见功能清单缺口。
4. **不做**：多户调度与汇总报表、Live 适配、单元测试。