# D01/07_positions_c2c4：平仓占用、可平量与今昨仓（C2/C3/C4）

按 `docs/confirmed` 的 D04 在 `06_positions_c1`（A1/A2/A3 + B1~B7 + C1）基础上**增量**实现：

- **保留**：身份与归属（A1/A2）、资金视图与预留（B1~B4）、终态释放与幂等（B5/B6）、需求估算（B7）、净持仓（C1）；
- **新增 C2 平仓占用**：`cache.orders_for_position(position.id)` 查关联该持仓的活动订单
  （`is_open` / `is_inflight`），按 `client_order_id` 去重，`sum(leaves_qty)`，只统计本户 `reduce_only` 平仓单（D04 口径）；
- **新增 C3 可平量**：`可平量 = 该方向持仓 − 平仓占用`；平仓腿**提交前**校验，不足则本地拒单（不预留、不发送）；
- **新增 C4 今昨仓（执行层补充）**：NT Position 无今昨分桶，演示按"开仓日 == 当前交易日"划分今仓/昨仓，
  平仓占用先冻结今仓（本例平今优先；单日回测昨仓恒 0）。

## 本轮变更（相对 06_positions_c1）

代码中以 `# 07 新增` / `# 07 调整` 注释标出，汇总如下：

| 文件 | 类型 | 变更点 |
| --- | --- | --- |
| `strategy.py` | 新增 | `_closing_qty()`（C2：orders_for_position + is_open/is_inflight + reduce_only，去重求 leaves_qty）；`_today_qty()`（C4：开仓日 vs 当前交易日）；`_submit` 平仓分支加 C2/C3/C4 校验日志；第 4 根 Bar 超量平仓演示（`refuse_quantity`/`refuse_after_bars`）；`_report_view` 增 `[C2]`/`[C3]`/`[C4]` |
| `strategy.py` | 调整 | 平仓单改 `submit_order(order, position_id=position.id)` 显式关联原生 Position（在途占用可查的前提，D04）；`cancel_*` 语义改为远价平仓挂单（qty 5→12、offset −30→+30 点、第 4→5 根 Bar）；模块文档串 |
| `run_positions.py` | 调整 | `TraderId` D01-007 → D01-008；`order_id_tag` C1 → C2C4；文档串；装配未变 |
| `sleeve.py`、`loader.py` | 无改动 | 与 `06_positions_c1` 完全一致 |

## 运行

```bash
cd prod/tests/D01/07_positions_c2c4
/workspace/worker/env/ctp-nautilus-uv/bin/python run_positions.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_positions.py --quantity 50 --verbose
```

默认加载 dx1 20260106 的 IH2602（低流动性远月），起始资金 5,000,000 CNY。

## 演示流程

| Bar | 动作 | 观察点 |
| --- | --- | --- |
| 1 | BUY 30 穿价开仓（成交 12+18） | B4 推进，持仓 30 |
| 2 | SELL 12 reduce_only 远价挂单（不会成交） | `[C2] 占用 = 0 → 受理后占用 12`；`[C3] 可平量 = 18` |
| 4 | SELL 25 reduce_only 穿价 | `[C2] = 12；[C3] = 18`；`[C4] 冻结 = 12`；**拒单** 25 > 18 |
| 5 | 撤远价挂单 | B5 释放预留；占用回到 0 |
| 6 | SELL 10 reduce_only 穿价平仓（成交 8+2） | 可平量 30 ≥ 10，通过；持仓 20 |
| 7 | 视图 | `[C1] = 20`；`[C2] = 0`；`[C3] = 20`；`[C4] 今仓 = 20 昨仓 = 0` |

默认输出节选：

```text
[C2] 平仓在途 IH2602.CCFX LONG = 12；[C3] 可平量 = 18
[C4] IH2602.CCFX 今仓=30 昨仓=0 冻结=12 可平今=18 可平昨=0
[C3] 拒单 平多 25 > 可平量 18，不发送（不预留）
[B5] 终态释放 O-...-2 CANCELED：释放剩余预留 260.01
[C2] 平仓在途 IH2602.CCFX LONG = 0；[C3] 可平量 = 30
[C1] 净持仓 IH2602.CCFX = 20（多正空负）
[C2] 平仓在途 IH2602.CCFX LONG = 0；[C3] 可平量 = 20
[C4] 今仓=20 昨仓=0 冻结=0 可平今=20 可平昨=0
```

期末资金与 05/06 一致：`total=5007660.86`、`locked=1867260.00`、`reserved=0`、`available=3140400.86`。

## 关键口径

- **C2**：`orders_for_position` 只含**显式关联**该持仓的订单——平仓单提交时传 `position_id`（原生 `submit_order`
  参数，D04 示例同款），这是未成交平仓单能被查到的前提。过滤 `(is_open or is_inflight)` 天然排除已成交/已撤单：
  成交、撤单后占用自动回落，不需另建状态机。算法主任务/子单区分（D2）在 `08_orders_d1d2`
  以统一谓词 `is_actual_order` 接入，本目录代码同步使用同一谓词。
- **C3**：校验放在提交前、预留前（B3 之前），拒单不预留、不发送，与 B3 资金拒单互不替代：
  C3 管"仓位维度"，B3 管"资金维度"。
- **C4**：今仓 = 开仓日等于当前交易日的持仓量（本例全部今仓），平仓占用按平今优先冻结；
  CTP 的平今/平昨指令、开平标志转换及逐笔今昨分配属执行层（D04 待定部分），回测用 `reduce_only` + `position_id` 表达。

## 文件

| 文件 | 职责 | 设计对应 |
| --- | --- | --- |
| `strategy.py` | 执行代理：前序 B1~B7 + C1 能力 + C2/C3/C4 | C1~C4 + A2 |
| `sleeve.py` | 虚拟户资金视图与预留（与 02 起一致） | B1~B6 |
| `loader.py` | dx1 日数据加载（CtpBar） | — |
| `run_positions.py` | 回测装配与期末摘要 | A4/B1/B2 |

## 边界

1. **单日回测**：昨仓恒 0；跨日昨仓划分与逐笔今昨批次（D04 未定部分）不在本演示。
2. **请求空档**：执行层"接受请求 → 实际委托建立"之间的预留（D04 的"必要补充"）回测不出现（提交即建单）；
   Live 需执行层衔接，不能把 `held − closing` 当全阶段可平量。
3. **平仓受理政策**：可平量不足统一"整笔拒绝"，部分接受/拆分政策按 D04 另行讨论。
4. **不做**：算法子单去重（D2）、CTP 今昨执行层实现（C4 Live 部分）、单元测试。