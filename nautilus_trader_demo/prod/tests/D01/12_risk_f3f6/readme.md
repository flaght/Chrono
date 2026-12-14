# D01/12_risk_f3f6：资金检查、当日发送次数与平仓预留、标准拒绝回报（F3~F6）

按 `docs/confirmed` 的 D08/D09/D06/D07 在 `11_orders_f1f2`（A1/A2/A3 + B1~B7 + C1~C4 + D1/D2 + E1~E5 + F1/F2）基础上**增量**实现：

- **F3 资金检查**（D08）：沿用 B2/B3 的全户可用资金池；本轮把 B3 拒单纳入标准回报；
- **F4 当日报单次数**（D09）：按交易日累计实际发送（普通单发送时暂占、算法主/子单按
  `OrderSubmitted` 逐笔补计）；额度耗尽后拒绝所有新委托，包括平仓；撤单不受限；
- **F5 平仓次数预留**（D09）：在总次数内保留 `close_reserve` 次仅供平仓，开仓不能占用；
- **F6 标准拒绝回报**（D06/D07/D09）：B3/C3/F1/F2/F4/F5 的本地拒绝统一走 NT 标准
  `OrderDenied` 事件，订单进入 Cache 状态机 `INITIALIZED → DENIED`，不再只写日志。

## 本轮变更（相对 11_orders_f1f2）

代码中以 `# 12 新增` / `# 12 调整` 注释标出，汇总如下：

| 文件 | 类型 | 变更点 |
| --- | --- | --- |
| `strategy.py` | 新增 | `_deny()`（标准 `OrderDenied` 出口）、`on_order_denied()`、F4/F5 检查与 `[F4]` 日志、算法 `OrderSubmitted` 逐笔补计、视图 F4/F6 汇总 |
| `strategy.py` | 调整 | F1/C3/F2/B3 拒单分支改调 `_deny()`；配置 `max_position_quantity` 50 → 65、新增 `max_daily_sends=19` / `close_reserve=2`；`TARGETS` 追加 38~50 段；`VIEW_AFTER_BARS` 40 → 52 |
| `budget.py` | 新增 | `DailyBudget`：按交易日累计、`try_reserve(closing)` 检查+暂占、`count()` 算法补计 |
| `run_risk.py` | 调整 | `TraderId` D01-012 → D01-013；`order_id_tag` F1F2 → F3F6；文档串 |
| `sleeve.py`、`loader.py` | 无改动 | 与 `11_orders_f1f2` 完全一致 |

## 运行

```bash
cd prod/tests/D01/12_risk_f3f6
/workspace/worker/env/ctp-nautilus-uv/bin/python run_risk.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_risk.py --verbose
```

默认加载 dx1 20260106 的 IH2602（低流动性远月），起始资金 5,000,000 CNY。

## 演示流程

| Bar | 动作 | 观察点 |
| --- | --- | --- |
| 1~36 | 与 11 相同（F2 上限改为 65；被拒单改为标准 DENIED） | 收盘持仓 −45；当日发送累计 17/19（普通 12 + 算法 5）|
| 4 | 平仓腿 25 > 可平量 18 | C3 拒单 → `OrderDenied`（本户第 1 笔 DENIED）|
| 32 | 调整 +40 > 单笔 35 | F1 拒单 → `OrderDenied` |
| 36 | 开空 25 | F2 占用 45 ≤ 65 → 当日发送 17/19 |
| 38 | 目标 −65（持仓 −45）→ 调整 −20 | F2 边界 45+20=65 ≤ 65 通过 → B3 资金拒单：需求 1,880,832 > 可用 1,016,986 |
| 40 | 目标 −75 → 调整 −30 | F2 拒单：75 > 65 |
| 42 | 目标 −30 → 平空 15 | 当日第 18 次发送（剩余 1 次 ≥ 平仓线）→ 持仓 −30 |
| 44 | 目标 −55 → 开空 25 | F2 通过（30+25=55 ≤ 65）→ F5 拒单：剩余 1 次仅供平仓 |
| 46 | 目标 −20 → 平空 10 | 当日第 19 次发送，额度耗尽 → 持仓 −20 |
| 48 | 目标 −40 → 开空 20 | F4 拒单：次数耗尽（含平仓）|
| 50 | 目标 0 → 平空 20 | C3 可平 20 放行，F4 仍拒单：耗尽后平仓同样拒绝，撤单不受限 |
| 52 | 汇总视图 | C1 = −20、C3 可平 20；当日发送 19/19；DENIED 订单 7 笔 |

默认输出节选：

```text
[F4] 算法实际发送 O-...-F3F6-5 计 1 次 → 当日 8/19
[E1] 目标 IH2602.CCFX = -65（最终净持仓）；[E2] 调整 = 目标 -65 − 持仓 -45 − 在途 0 = -20
[F2] SHORT 占用 持仓=45 + 开仓在途=0 + 本次=20 = 65 / 上限 65
[F6] OrderDenied O-...-F3F6-16：SLEEVE_INSUFFICIENT_FUNDS: required=1880832.49, available=1016986.75
[F6] OrderDenied O-...-F3F6-17：SLEEVE_POSITION_EXCEEDED: projected=75, limit=65
[F4] 当日发送 18/19 （平仓预留 2）
[F6] OrderDenied O-...-F3F6-19：DAILY_SEND_LIMIT: 剩余次数仅供平仓
[F4] 当日发送 19/19 （平仓预留 2）
[F6] OrderDenied O-...-F3F6-21：DAILY_SEND_LIMIT: 当日发送次数已耗尽（含平仓）
[F6] OrderDenied O-...-F3F6-22：DAILY_SEND_LIMIT: 当日发送次数已耗尽（含平仓）
[C1] 净持仓 IH2602.CCFX = -20（多正空负）
[F4] 当日发送 19/19 （平仓预留 2；交易日 2026-01-06）
[F6] 本户 DENIED 订单 7 笔（标准 OrderDenied 进入 Cache）
[A2] 本户订单 26 笔、持仓 1 笔
```

期末：`total=5273569.82`、`locked=1881120.00`、`reserved=0`、`available=3392449.82`；
订单 26 笔 = 19 笔实际发送（普通 14 + 算法 5）+ 7 笔 DENIED；期末持仓 SHORT 20。

## 关键口径

- **F6 标准拒绝**：`_deny()` 与 NT `Strategy._deny_order` 同一口径（NT 内部为 cdef，
  Python 子类未开放）：初始化订单入 Cache → `order.apply(OrderDenied)` 走状态机
  `INITIALIZED → DENIED` → `cache.update_order` → 向 `events.order.{strategy_id}`
  发布事件；`on_order_denied` 收到同一事件。不伪造 `OrderRejected`（那是柜台拒绝）。
- **拒绝原因编码**：`CATEGORY_CONDITION: key=value`。`SLEEVE_*`、`DAILY_SEND_LIMIT`
  是本项目补充编码——NT 的 `OrderDeniedReason` 枚举只覆盖系统级检查，没有按虚拟户的
  业务码；D09 示例同样采用项目前缀，不冒充原生枚举。
- **F4 计数口径**：普通单在 `try_reserve` 时检查并暂占；TWAP 主单/子单由原生算法发送，
  按 `OrderSubmitted` 逐笔补计（10 手 → 5 笔 = 4 子单 + 1 收尾主单，D09 逐笔计数）。
  撤单不退还次数（bar2 挂单 01:35 撤单仍计入）。回测单日数据，换日由 `bar.trading_day` 驱动，
  跨日清零未演示。
- **F5 预留**：`close_reserve=2`；bar42 后剩余 1 次，开仓（bar44）被拒，平仓（bar46）
  仍可发送；额度只能由平仓使用，不能承诺任意次平仓重报。
- **F4 耗尽**：`remaining < 1` 拒绝所有新委托（含平仓，bar50）；撤单不经过 `_submit`，
  不受次数限制（本段无挂单可撤，规则见 D09）。
- **检查顺序**：`建单 → F1 → C2/C3/C4（平仓）→ F2（开仓）→ B2/B3（资金）→ F4/F5（次数）→ 预留 → 发送`。
  bar38 正是 F2 恰为边界 65 通过后，才由 B3 拦下。
- **F3 边界**：bar38 预计占用 = 45+20 = 65 = 上限，属于 F2 的 `≤` 边界；
  资金拒绝沿用 02_funds 的 B3 公式（开仓 = 初始保证金 + 费用）。

## 文件

| 文件 | 职责 | 设计对应 |
| --- | --- | --- |
| `strategy.py` | 执行代理：前序 B/C/D/E + F1/F2 + F3~F6 | F3~F6 + A2 |
| `budget.py` | 当日报单次数与平仓预留（按交易日清零） | F4/F5（D09）|
| `sleeve.py` | 虚拟户资金视图与预留（与 02 起一致） | B1~B6 |
| `loader.py` | dx1 日数据加载（CtpBar） | — |
| `run_risk.py` | 回测装配与期末摘要 | A4/B1/B2 |

## 边界

1. **算法子单发送前拦截**：TWAP 子单由原生算法直接发送，不经过 `_submit`；本演示只按
   `OrderSubmitted` 补计次数，不在发送前拦截——属 Live 执行层统一入口接线（同 F1 边界）。
2. **发送结果不明**：回测同步撮合，无“暂占保留/核验后处理”场景；撤单后新报重新计数
   的剧情未设置（D09 规则以计数口径体现）。
3. **多户与执行端总限额**：本演示单户；执行端总次数、跨进程统计属 A3/Live 范围。
4. **不做**：目标调度线程化、多户隔离（A3）、算法恢复（D12）、单元测试。