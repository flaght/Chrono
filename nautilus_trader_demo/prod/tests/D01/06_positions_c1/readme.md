# D01/06_positions_c1：净持仓查询（C1）

按 `docs/confirmed` 的 D04（C1）在 `05_funds_b7`（A1/A2/A3 + B1/B2/B3 + B4 + B5/B6 + B7）基础上**增量**实现：

- **保留**：身份与归属（A1/A2）、资金视图与预留（B1/B2/B3/B4）、终态释放与幂等（B5/B6）、需求估算（B7）；
- **新增 C1 净持仓查询**：`cache.positions_open(strategy_id, instrument_id)` 查本户该合约持仓，
  用原生 `position.signed_decimal_qty()`（LONG 正 / SHORT 负）求和，得到**有符号净持仓**；
- 视图：第 7 根 Bar 在 A2 归属视图后打印 `[C1] 净持仓`。

## 本轮变更（相对 05_funds_b7）

代码中以 `# 06 新增` / `# 06 调整` 注释标出，汇总如下：

| 文件 | 类型 | 变更点 |
| --- | --- | --- |
| `strategy.py` | 新增 | `_net_position()`：`positions_open` 按户+合约查询 + `signed_decimal_qty()` 求和；`_report_view` 增 `[C1]` 日志 |
| `strategy.py` | 调整 | 模块文档串改为 C1 说明 |
| `run_positions.py` | 调整 | `TraderId` D01-006 → D01-007；`order_id_tag` B7 → C1；文档串；装配未变 |
| `sleeve.py`、`loader.py` | 无改动 | 与 `05_funds_b7` 完全一致 |

## 运行

```bash
cd prod/tests/D01/06_positions_c1
/workspace/worker/env/ctp-nautilus-uv/bin/python run_positions.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_positions.py --quantity 50 --verbose
```

默认加载 dx1 20260106 的 IH2602（低流动性远月），起始资金 5,000,000 CNY。
前 6 根 Bar 与 05 相同（开仓 30 → 分 12+18 成交、挂单撤单、平仓 10），第 7 根 Bar 输出：

```text
[C1] 净持仓 IH2602.CCFX = 20（多正空负）
```

## 文件

| 文件 | 职责 | 设计对应 |
| --- | --- | --- |
| `strategy.py` | 执行代理：前序 B1~B7 能力 + C1 净持仓查询 | C1 + A2 |
| `sleeve.py` | 资金视图 + 逐单预留（同 `05_funds_b7`） | B2/B4 |
| `loader.py` | dx1 单日单合约分钟数据 → `CtpBar`（同 `02_funds`） | — |
| `run_positions.py` | 装配（同 05），仅身份串改为 C1 | — |

## 关键口径

- **过滤维度**：`strategy_id` + `instrument_id` 双过滤——只统计本户、本合约，
  多户同账户、多合约并行时互不混入（D02 归属口径）。
- **符号不用手算**：直接取原生 `position.signed_decimal_qty()`（LONG 正 / SHORT 负），
  等价于"按 side 符号求和"但更直接；NETTING 下每合约至多一条持仓。
- **HEDGING 语义一致**：多腿持仓时求和仍是净额；本回测为 NETTING，未演示多腿。
- **纯查询**：只读 Cache，不占资金、不改订单；任何时点可调用，本例在第 7 根 Bar 的视图中输出。

## 默认输出（节选）

```text
...
[B4] 全部成交 O-...-C1-3：预留清零，释放差额 = 估算 fee 214.91 − 实际 commission 214.93
[VH-C1] 本户订单 O-...-C1-1 BUY FILLED 成交 30 @ 3112.12... 归属=VH-C1
[VH-C1] 本户订单 O-...-C1-2 BUY CANCELED 成交 0 @ 0.0 归属=VH-C1
[VH-C1] 本户订单 O-...-C1-3 SELL FILLED 成交 10 @ 3114.96 归属=VH-C1
[VH-C1] 本户持仓 IH2602.CCFX LONG 20 @ 3112.12... 归属=VH-C1
[C1] 净持仓 IH2602.CCFX = 20（多正空负）
[VH-C1] 本户账户 CCFX-001 总余额=5007660.86 CNY 可用=3140400.86
```

## 边界

1. 回测 NETTING 单合约只出现 LONG 20，未演示空头与多空并存（HEDGING）；
2. 净持仓是"已成交持仓"，不含在途委托的潜在变化（在途汇总属 D1，可后续组合）；
3. 本目录不写单元测试，验证方式就是运行脚本对照日志输出。