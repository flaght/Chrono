# D01/01_identity：虚拟户身份与归属（A1／A2／A3）

按 `docs/confirmed` 的 D11／D02，用最小回测演示虚拟户的三件事：

- **A1 身份**：一个虚拟户 = 稳定 `StrategyId`（执行身份）+ 本地虚拟 `AccountId`；
- **A2 归属**：订单、成交、持仓按 `StrategyId` 归属，全部读 NT 原生 Cache，
  不建第二套账本；同一账户下两个策略互相看不到对方的订单和持仓；
- **A3 隔离**：Live 启动与回测启动分开——回测执行层是 NT 模拟交易所，没有独立的
  真实账户；Live 的真实账户（CTP/BN 等）只在执行层适配器持有，策略配置与视图里没有。

代码中虚拟户统一命名为 **Sleeve**：`SleeveIdentity`（身份）、`SleeveExecutor`
（执行代理）及其 `SleeveExecutorConfig`。

## 运行

```bash
cd prod/tests/D01/01_identity
/workspace/worker/env/ctp-nautilus-uv/bin/python run_identity.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_identity.py --day 20260107 --verbose
```

默认加载 dx1 数据 20260106 的 IH 第 3 小合约（240 根分钟 Bar）；
两个虚拟户 `VH-A`（买开 2 手）与 `VH-B`（卖开 1 手）在同一个回测账户上各下一笔
穿价限价单，几根 Bar 内成交。

## 文件

| 文件 | 职责 | 设计对应 |
| --- | --- | --- |
| `identity.py` | `SleeveIdentity`（策略可见身份：StrategyId + 本地虚拟 AccountId） | A1／A3 |
| `strategy.py` | `SleeveExecutor`：按自身 StrategyId 提交订单；按 `self.id` 查询并输出本户订单/成交/持仓视图 | A2 |
| `loader.py` | dx1 单日单合约分钟数据 → `CtpBar`（精简自 `D01/00_benchmark/loader.py`） | — |
| `run_identity.py` | 回测装配（两户一账户）与 A1／A2／A3 对照输出 | — |

## 关键口径

- **稳定 StrategyId**：NT 的最终 id 由 `strategy_id`（组件名）+ `order_id_tag`
  （报单 tag）组成，两者都要显式给出；缺 `order_id_tag` 时 Trader 注册会自动改名
  （如 `VH-000`）。注册后一切以 `executor.id` 为准（D11）。
- **本地虚拟 AccountId**：`CCFX-001` 是回测引擎按 Venue 创建的账户编号，不要求是
  真实柜台账户号；资金、保证金、盈亏查询都以它为准（D11）。
- **归属**：`submit_order` 自动带自身 StrategyId；查询统一带
  `strategy_id=self.id`，订单/持仓/成交不保存本地副本（D02）。
- **真实账户隔离**：真实账户（CTP/BN 或回测模拟账户）都是执行层后端身份。
  回测启动 = `BacktestEngine` + 模拟交易所（本示例）；Live 启动 = 独立进程 /
  `TradingNode` + 本地虚拟执行客户端，真实账户映射由执行层适配器完成（A3）。

## 日志体现

每个虚拟户只收到自己的事件（NT 按 StrategyId 路由），策略日志逐条输出订单、成交、持仓
与账户，并显式带出 `归属=` 字段供核对（与 `self.id` 一致）：

```text
[VH-A] 本户成交 IH2603.CCFX BUY 2 @ 3115.4 cid=O-...-A-1 归属=VH-A
[VH-A] 本户订单 O-...-A-1 BUY FILLED 成交 2 @ 3115.4 归属=VH-A
[VH-A] 本户持仓 IH2603.CCFX LONG 2 @ 3115.4 归属=VH-A
[VH-A] 本户账户 CCFX-001 总余额=999935.51 CNY
[VH-B] 本户成交 IH2603.CCFX SELL 1 @ 3115.4 cid=O-...-B-1 归属=VH-B
[VH-B] 本户订单 O-...-B-1 SELL FILLED 成交 1 @ 3115.4 归属=VH-B
[VH-B] 本户持仓 IH2603.CCFX SHORT 1 @ 3115.4 归属=VH-B
[VH-B] 本户账户 CCFX-001 总余额=999935.51 CNY
```

两户日志中各自的订单/成交/持仓都只出现自己的 `归属`；账户余额相同是因为本示例两户
共用同一本地账户（只验证归属，不验证资金隔离）。

## 默认输出

```text
[load] 20260106 IH2603.CCFX 240 bars
[A1]   config=VH/A -> executor.id=VH-A account=CCFX-001 free=906473.51 CNY
[A1]   config=VH/B -> executor.id=VH-B account=CCFX-001 free=906473.51 CNY
[A2] 账户全部订单 2 笔；按户查询：
[A2]   VH-A orders=[('O-20260106-...-A-1', 'BUY', 'FILLED')]
[A2]   VH-A positions=[('LONG', '2', '3115.4')]
[A2]   VH-B orders=[('O-20260106-...-B-1', 'SELL', 'FILLED')]
[A2]   VH-B positions=[('SHORT', '1', '3115.4')]
[A2] 成交按原订单归属，共 2 笔（strategy=VH-A / VH-B）
[A3] 策略可见仅 account_id=CCFX-001（本地虚拟）；执行层为 NT 模拟交易所
```

## 边界

1. 两个虚拟户**共用同一个账户**，本示例只验证归属；每户独立资金需要每户独立
   `BacktestEngine` 或独立进程（D11 边界），不在本目录范围。
2. 只实现回测启动路径（`BacktestEngine` + 模拟交易所）。Live 启动应分开部署：
   独立进程 / `TradingNode` + 本地虚拟执行客户端，真实账户（CTP/BN）命令与回报
   桥接（D02/D18）未实现。
3. 本目录不写单元测试，验证方式就是运行脚本对照输出。