# D01/15_native_alignment：原生组件对齐与 venue 参数解耦

在 `14_lifecycle_h1h3`（H1/H3 建户与隔离）基础上**增量**实现，1~52 根 Bar 剧本不变。本轮只做已确认的 7 项：

- **B1**：原生 `cancel_all_orders` 替代逐单撤单循环；
- **B2**：保留策略口径 `_net_position`，增加账户口径 `portfolio.net_position` 对照；
- **B3**：追加原生账户／成交／持仓三张报表；
- **D1**：币种由账户 `base_currency` 派生，配置可覆盖；
- **D2**：交易日来源解耦，CtpBar 用 `trading_day`，普通 Bar 回退日期；
- **D3**：限价／市价 TIF 由 runner 注入；
- **E1**：一引擎只允许一个策略的装配断言。

冻结项（B4/B5/B6/B7/B8、C 组、D2b）单独见：
[原生组件冻结项 2026-12-10](../../../docs/reuse/D01/NATIVE_COMPONENT_FROZEN_2026-12-10.md)。

## 本轮变更（相对 14_lifecycle_h1h3）

代码中以 `# 15 新增` / `# 15 调整` 注释标出，汇总如下：

| 文件 | 类型 | 变更点 |
| --- | --- | --- |
| `strategy.py` | 调整 | B1 原生批量撤单；B2 净持仓对照；D1 币种解耦；D2 交易日 helper；D3 TIF 配置 |
| `sleeve.py` | 调整 | D1：`currency` 改为账户派生／配置覆盖 |
| `run_lifecycle.py` | 调整 | B3 原生报表；E1 一策略一引擎断言；D3 显式注入 CTP TIF |
| `budget.py`、`loader.py` | 无改动 | 与 14 一致 |

## 运行

```bash
cd prod/tests/D01/15_native_alignment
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
2. **A 户运行与核验**：52 根 Bar 剧本与 14 一致；bar5/bar27 走 B1 的
   `cancel_all_orders`；TWAP 窗口与期末打印 B2 的策略/账户净持仓对照；结束后打印
   B3 的原生账户/成交/持仓报表，并核验 `CCFX-001` 的类型、币种、起始余额、
   `account_for_venue`、1 手初始保证金与订单路由。
3. **H3／B 户独立引擎**：A `dispose()` 后新建 B 引擎（起始 3,000,000、`StrategyId=VH-H1B`）。
   B 建户前 Cache 同样为空，证明前户状态未泄漏；B 运行结束后交叉查询 A 首单，结果 `None`。
   E1 在装配时断言每个引擎只有一个策略。
4. **两户互不影响**：A 期末 `total=5,273,569.82`、`realized=273,569.82`、持仓 1 笔；
   B 因起始资金较少、更早触发 B3 资金不足，期末 `total=3,192,024.17`、`realized=192,024.17`、
   已平仓（持仓 0）。A 的数值与 14 相同；本轮仍以独立引擎运行，交叉查询 A 首单为 `None`，
   未观察到串户。

默认输出节选：

```text
[load] 20260106 IH2602.CCFX 240 bars
[H1] A 建户前 accounts=0 orders=0 positions=0
[H1] A 建户 CCFX-001 type=MARGIN base=CNY 起始=5000000.00 CNY（add_venue 注入一次）
[H1] A 模型/路由 account_for_venue=CCFX-001 accounts=1 1手初始保证金=94776.00 CNY 本户订单 26 笔（已路由 19，错户 0）
[B5] cancel_all_orders IH2602.CCFX
Canceling 1 open IH2602.CCFX order
[C1] 策略口径净持仓=20 账户口径净持仓=20 一致=True
[C1] 策略口径净持仓=-20 账户口径净持仓=-20 一致=True
[G1] A 期末 realized={...: Money(273569.82, CNY)} unrealized={...: Money(-143853.33, CNY)}
[B3] A 账户报表 / 成交报表 / 持仓报表（原生 DataFrame，节选省略）
[H3] A 户 total=5273569.82 CNY 订单=26 持仓=1
[H3] B 建户前（A 已 dispose） accounts=0 orders=0 positions=0
[H1] B 建户 CCFX-001 type=MARGIN base=CNY 起始=3000000.00 CNY（add_venue 注入一次）
[H1] B 模型/路由 account_for_venue=CCFX-001 accounts=1 1手初始保证金=94776.00 CNY 本户订单 25 笔（已路由 17，错户 0）
[B5] cancel_all_orders IH2602.CCFX
Canceling 1 open IH2602.CCFX order
[C1] 策略口径净持仓=0 账户口径净持仓=0 一致=True
[G1] B 期末 realized={...: Money(192024.17, CNY)} unrealized={}
[B3] B 账户报表 / 成交报表 / 持仓报表（原生 DataFrame，节选省略）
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
- **B1 原生撤单**：bar5/bar27 改为 `cancel_all_orders(instrument_id)`；原生会汇总
  open/emulated/inflight 并输出 `Canceling N open ... order`，不再逐单打印
  `撤单请求 <client_order_id>`。
- **B2 净持仓对照**：`_net_position` 仍按 `StrategyId` 口径，用于策略决策；
  `_report_working` 与 `_report_view` 额外打印 `portfolio.net_position(..., account_id)`。
  两者一致说明本引擎内没有第二个策略/账户切走资金；不一致即虚拟户边界被破坏。
- **B3 原生报表**：`generate_account_report(Venue)`、`generate_order_fills_report()`、
  `generate_positions_report()` 只读输出，不参与交易决策；报表含本引擎 Cache 的全部
  订单/持仓，因此仍要求一引擎一策略。
- **D1 币种解耦**：策略不再 import `CNY`；`Sleeve.currency` 优先取配置，否则取
  `account.base_currency`。runner 仍以 `add_venue(base_currency=CNY)` 注入 CTP 参数。
- **D2 交易日解耦**：`_trading_day(bar)` 优先读 `CtpBar.trading_day`（统一成 `YYYYMMDD`），
  普通 `Bar` 回退 `ts_event` 的 UTC 日期。`_today_qty` 仍是 CTP 视图，夜盘完整口径
  需要交易日历（D2b，后续单独处理）。
- **D3 TIF 解耦**：`limit_time_in_force` / `market_time_in_force` 由 `build_engine` 注入；
  14 的 CTP 值为 DAY / GTC，输出不变。Live CTP 市价单建议 IOC，执行层映射待核验。
- **H3 的隔离粒度是引擎**：每户一个 `BacktestEngine`，各自拥有 Cache、Portfolio、
  账户、TestClock 和撮合状态；不同引擎可出现相同 `AccountId` 文本（D11 L32），
  不能用同一引擎里的多个 `StrategyId` 代替资金隔离。E1 在装配时断言
  `len(engine.trader.strategies()) == 1`，防止误加第二个策略共享账户。
- **运行方式**：官方说明同进程并发多个 `BacktestNode`／`TradingNode` 不支持，顺序运行并
  `dispose` 支持（`docs/getting_started/index.md`）；本演示按此顺序跑 A → dispose → B。
  生产多户可各进程各跑一个引擎；本演示不模拟多户共同争用真实资金、盘口流动性和报单预算（D11 L34、L36）。
- **A/B 差异不是串账**：两户起始资金不同（5M vs 3M），B 更早被 B3 拒绝，路径因此分叉；
  A 的数值与 14 相同；交叉查询 A 首单为 `None`，未观察到串户。

## 文件

| 文件 | 职责 | 设计对应 |
| --- | --- | --- |
| `run_lifecycle.py` | 按户装配引擎、H1/H3 核验、B3 报表、E1 断言 | H1/H3（D11） |
| `strategy.py` | 执行代理与前序全部能力 + B1/B2/D1/D2/D3 | A1/A2 + B~G |
| `budget.py` | 当日报单次数与平仓预留 | F4/F5（D09） |
| `sleeve.py` | 虚拟户资金视图与预留；D1 币种派生 | B1~B6 |
| `loader.py` | dx1 日数据加载（CtpBar） | — |

## 边界

1. **单 Venue、单币种、单合约**：H1 初始化示例限定一户、单 Venue、单币种、新建空户；
   跨 Venue 共用同一资金池未核验（D11 L34）。
2. **同进程顺序运行**：未演示并发多户或独立进程部署；各户独立回测不自动模拟共同资金、
   流动性与报单预算争用。第二引擎的 NT 全局日志前缀可能仍显示首个 `TraderId`，但订单/账户
   标识仍属本引擎（`client_order_id` 含 `016-H1B`），不影响隔离结果。
3. **H2 未实现**：本演示只覆盖"新建空户"回测路径；重启恢复（加载原生账户/订单/持仓/预留，
   不重复注资与计数）属 Live／D12，见功能清单缺口。
4. **本轮冻结项**：B4 GTD、B5 BacktestNode、B6 原生执行算法注册、B7 `reset()` 复用、
   B8 RiskEngine、C 组自研能力、D2b 今昨仓交易日归属均**不改动**；15 中保持 14 的行为，
   逐项理由与再评估条件见
   [原生组件冻结项](../../../docs/reuse/D01/NATIVE_COMPONENT_FROZEN_2026-12-10.md)。
5. **不做**：多户调度与汇总报表、Live 适配、单元测试。

策略层逐方法审计（含 16 的 `_deny` 原生入口验证）见
[NATIVE_STRATEGY_LOGIC_AUDIT_2026-12-10.md](../../../docs/reuse/D01/NATIVE_STRATEGY_LOGIC_AUDIT_2026-12-10.md)。