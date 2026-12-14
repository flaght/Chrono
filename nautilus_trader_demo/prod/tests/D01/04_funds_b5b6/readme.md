# D01/04_funds_b5b6：终态释放与幂等（B5/B6）

按 `docs/confirmed` 的 D08（规则 6）在 `03_funds_b4`（A1/A2/A3 + B1/B2/B3 + B4）基础上**增量**实现：

- **保留**：身份与归属视图（A1/A2）、MarginAccount 资金视图（B1/B2）、提交前检查+预留（B3）、
  预留推进（B4：受理交接、逐笔成交推进 fee、全成交释放差额）；
- **新增 B5 释放**：撤单/到期/拒单等确认终态 → 释放该单剩余预留；未发送（B3 本地拒单）不产生预留；
  "结果不明/撤单待确认"保留预留，回测无此状态（Live 范围）；
- **新增 B6 幂等**：成交去重交给 NT 引擎（`Order.is_duplicate_fill`，重复事件到不了策略）；
  成交推进按订单状态（`leaves_qty`）重算而非累加，事件重放结果不变；释放用 `pop`，重复释放返回 0。

## 本轮变更（相对 03_funds_b4）

代码中以 `# 04 新增` / `# 04 调整` 注释标出，汇总如下：

| 文件 | 类型 | 变更点 |
| --- | --- | --- |
| `strategy.py` | 新增 | 导入 `OrderExpired`；配置增 `cancel_quantity/cancel_offset_ticks/cancel_after_bars`；`on_bar` 挂单+撤单分支；撤单时查原生 `cache.orders_open` |
| `strategy.py` | 调整 | `_submit` 数量/偏移参数化；需求改局部变量；费用估算走原生 `calculate_commission`，实际手续费取 `order.commissions()`；终态分支加 `OrderExpired` 并打印实际释放额；B6 去重依赖 NT 引擎 |
| `run_funds.py` | 调整 | `TraderId` D01-004 → D01-005；`order_id_tag` B4 → B5B6；文档串；装配未变 |
| `sleeve.py`、`loader.py` | 无改动 | 与 `03_funds_b4` 完全一致 |

## 运行

```bash
cd prod/tests/D01/04_funds_b5b6
/workspace/worker/env/ctp-nautilus-uv/bin/python run_funds.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_funds.py --quantity 50 --verbose
```

默认加载 dx1 20260106 的 IH 第 2 小合约（IH2602，低流动性远月），起始资金 5,000,000 CNY。
同一虚拟户两笔订单：

1. 第 1 根 Bar：30 手穿价买单 → 分 12 + 18 手成交（B4 推进保留）；
2. 第 2 根 Bar：5 手远价买单（低于市价 30 点，不会成交）→ 受理后本单预留推进为 fee；
3. 第 4 根 Bar：撤单 → `OrderCanceled` → B5 释放剩余预留；
4. 第 5 根 Bar：输出本户订单/持仓/账户归属视图（A2 保留）。

## 文件

| 文件 | 职责 | 设计对应 |
| --- | --- | --- |
| `sleeve.py` | 资金视图 + 逐单预留 `reserve/release/set_reserved`（同 `03_funds_b4`） | B2/B4 |
| `strategy.py` | 执行代理：B4 推进 + B5 终态释放（Canceled/Expired/Denied/Rejected）+ B6 幂等（引擎去重） | B5/B6 |
| `loader.py` | dx1 单日单合约分钟数据 → `CtpBar`（同 `02_funds`） | — |
| `run_funds.py` | 双订单装配：成交单 + 挂单撤单 | B5 |

## 关键口径

- **B5 释放矩阵**：

| 场景 | 事件 | 处理 |
| --- | --- | --- |
| 撤单确认 | `OrderCanceled` | 释放剩余预留（本次演示） |
| 到期确认 | `OrderExpired`（GTD/日终） | 同分支释放（单日数据未触发） |
| 拒单 | `OrderDenied/OrderRejected` | 同分支释放（回测无自然场景） |
| 未发送 | 无事件（B3 本地拒单） | 不产生预留，无需释放（02 已演示） |
| 结果不明/撤单待确认 | `PENDING_CANCEL` 等 | 保留预留，核验后处理（Live 范围） |

- **释放的是"剩余"预留**：撤单单受理后预留已推进为 fee（保证金由原生 locked 接管），
  撤单确认时只释放 fee；原生 locked 由交易所撤单时同步释放，两侧不重复返还。
- **B6 幂等**，全部用原生组件、不建去重表（Live 恢复属 H2 范围）：
  1. 成交去重由 NT 引擎负责（`Order.is_duplicate_fill` / `Order.apply()` 拒绝重复 `trade_id`，
     重复事件根本不会发到策略，见 docs `concepts/execution.md`）；
  2. 预留推进按订单状态重算（`fee × leaves_qty / quantity`），事件重放结果相同；
  3. 释放用 `dict.pop`，重复释放返回 0，不重复返还。

## 默认输出

```text
[load] 20260106 IH2602.CCFX 240 bars
[B1] 虚拟户 VH-B5B6 ... total=5000000.00 free=5000000 locked=0.00 reserved=0 available=5000000
[B2] 预留前 ... 需求=2801804.27 (margin=2801160.00 fee=644.27)
[B2] 预留后 reserved=2801804.27 available=2198195.73
[B4] 受理推进 O-...-B5B6-1：保证金 2801160.00 CNY 转原生 locked，本单预留 = fee 644.27
[B4] 成交推进 12/30 @ 3112.0 commission=257.67：本单预留 → 386.562
[B4] 成交推进 18/30 @ 3112.2 commission=386.54：本单预留 → 0.00
[B4] 全部成交 O-...-B5B6-1：预留清零，释放差额 = 估算 fee 644.27 − 实际 commission 644.21
[B2] 预留前 free=2198465.79 reserved=0 available=2198465.79 需求=462136.27 (margin=462030.00 fee=106.27)
[B4] 受理推进 O-...-B5B6-2：保证金 462030.00 CNY 转原生 locked，本单预留 = fee 106.27
[B5] 撤单请求 O-...-B5B6-2
[B5] 终态释放 O-...-B5B6-2 CANCELED：释放剩余预留 106.27
订单终结 O-...-B5B6-2 CANCELED filled=0 avg_px=0.0 归属=VH-B5B6
[B1] 虚拟户 VH-B5B6 ... total=4999355.79 free=2198465.79 locked=2800890.00
[B2] 期末 reserved=0 available=2198465.79（free − reserved = 2198465.79）
[A2] 本户订单 2 笔、持仓 1 笔
[A2] 本户订单 O-...-B5B6-1 BUY FILLED 成交 30 @ 3112.12...
[A2] 本户订单 O-...-B5B6-2 BUY CANCELED 成交 0 @ 0.0
[A2] 本户持仓 IH2602.CCFX LONG 30 @ 3112.12...
```

说明：撤单后期末 `reserved=0`、`locked=2,800,890`（仅持仓保证金），
证明挂单的本地预留与原生锁定都被完整释放，无资金泄漏。

## 边界

1. 回测撤单是同步确认，不出现"撤单待确认/发送结果不明"，该分支只在 Live 存在（保留预留、核验后处理）；
2. 回测无自然拒单与 GTD/日终到期（单日数据），`OrderExpired/OrderDenied/OrderRejected` 与撤单共用同一释放分支；
3. 回测不产生重复成交/重复释放事件；Live 的重复成交由 NT 引擎 `is_duplicate_fill` 拦截，策略层只验证重算逻辑正确；
4. 本目录不写单元测试，验证方式就是运行脚本对照日志输出。