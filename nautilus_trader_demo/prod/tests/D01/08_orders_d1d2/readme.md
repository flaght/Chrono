# D01/08_orders_d1d2：在途汇总与算法主/子单区分（D1/D2）

按 `docs/confirmed` 的 D01/D05 在 `07_positions_c2c4`（A1/A2/A3 + B1~B7 + C1~C4）基础上**增量**实现：

- **新增 D1 在途净量**：`orders_open` + `orders_inflight` 按 `client_order_id` 去重，
  过滤 `is_actual_order` 后 `sum(leaves_qty × (BUY +1 / SELL −1))`；与目标差额配合即
  `调整 = 目标 − 持仓(C1) − 在途(D1)`（E1/E2）；
- **新增 D2 实际委托与算法任务区分**：统一谓词 `is_actual_order(order)`（D01/D04 参考代码同名回调）；
- **接入官方 TWAP 执行算法**（`nautilus_trader.examples.algorithms.twap`，D05 模板）：
  策略提交市价主单 → 算法派生实际子单 → 主/子单两层并存，验证占用类统计只认实际委托。

## 本轮变更（相对 07_positions_c2c4）

代码中以 `# 08 新增` / `# 08 调整` 注释标出，汇总如下：

| 文件 | 类型 | 变更点 |
| --- | --- | --- |
| `strategy.py` | 新增 | `is_actual_order()` 统一谓词；`_working()`（D1）；`_report_working()`（TWAP 阶段每 Bar 观察 D1/D2）；`_submit_twap()`（市价主单 + `exec_algorithm_id="TWAP"` + 切片参数）；`on_order_event` 对算法订单只观察、不推进本地 B 账；配置 `twap_*`；`VIEW_AFTER_BARS` 7 → 13 |
| `strategy.py` | 调整 | `_closing_qty`（C2）改用统一谓词 `is_actual_order(o)` |
| `run_orders.py` | 调整 | `engine.add_exec_algorithm(TWAPExecAlgorithm())`；`TraderId` D01-008 → D01-009；`order_id_tag` C2C4 → D1D2；文档串 |
| `sleeve.py`、`loader.py` | 无改动 | 与 `07_positions_c2c4` 完全一致 |

**谓词一致性**：`07_positions_c2c4` 的 C2 过滤同步改为同一 `is_actual_order` 实现，
01~08 所有示例共用一套判别口径（普通单 / 算法子单 / 算法主单三分）。

## 运行

```bash
cd prod/tests/D01/08_orders_d1d2
/workspace/worker/env/ctp-nautilus-uv/bin/python run_orders.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_orders.py --quantity 50 --verbose
```

默认加载 dx1 20260106 的 IH2602（低流动性远月），起始资金 5,000,000 CNY。

## 演示流程

| Bar | 动作 | 观察点 |
| --- | --- | --- |
| 1~6 | 与 07 相同（开仓 30 → 挂平 12 → 拒 25 → 撤单 → 平 10） | 持仓 20；C2/C3/C4 均不变 |
| 7 | 提交 TWAP 市价主单 10 手（horizon 240s / interval 60s） | 主单 `primary=True` INITIALIZED 不计；首子单 2 手在途 → `[D1] = 2` |
| 8~11 | 每根 Bar 定时派发下一个子单（2 手） | 子单逐笔成交，持仓 22→24→26→28 |
| 12 | 最后一笔由主单自身派出（2 手） | 主单派出后 `实际委托=True`；成交后 `[D1] = 0` |
| 13 | 汇总视图 | C1 持仓 30、C2 占用 0、C3 可平 30、C4 今仓 30、D1 在途 0 |

默认输出节选：

```text
[D2] 提交算法主单 O-20260106-013700-009-D1D2-5 qty=10（TWAP 派生实际子单）
[D1] 在途净量 IH2602.CCFX = 2（实际委托 leaves_qty 有符号和；持仓 = 20）
[D2] O-...-D1D2-5 primary=True spawned=False spawn=O-...-D1D2-5 INITIALIZED filled=0/8 leaves=8 实际委托=False
[D2] O-...-D1D2-5-E1 primary=False spawned=True spawn=O-...-D1D2-5 SUBMITTED filled=0/2 leaves=2 实际委托=True
...
[D1] 在途净量 IH2602.CCFX = 0（实际委托 leaves_qty 有符号和；持仓 = 30）
[C1] 净持仓 IH2602.CCFX = 30（多正空负）
[D1] 在途净量 IH2602.CCFX = 0
[A2] 本户订单 8 笔、持仓 1 笔
```

期末：`total=5007445.50`、`locked=2803680.00`、`reserved=0`、`available=2203765.5`；订单 8 笔
（3 笔普通单 + 1 主单 + 4 子单），成交合计 30（20 + TWAP 10）。

## 关键口径

- **D1**：`orders_open` + `orders_inflight` 两个集合去重后过滤实际委托，`leaves_qty` 有符号求和。
  注意 1 分钟 Bar 粒度下子单多在 Bar 间隙成交，观察窗口内多数 Bar 打印 0 属正常（bar7 首片在途 = 2）。
- **D2 谓词**：`order.is_spawned or order.status != OrderStatus.INITIALIZED`
  - 算法子单：始终是实际委托（`is_spawned=True`）；
  - 算法主单：派发前只是任务载体（INITIALIZED，`leaves_qty` 是未派发任务量，不计入在途/占用），
    TWAP 最后一笔由主单自身派出后转为实际委托；
  - 普通订单：提交后即实际委托。
- **D2 视图**的 `实际委托=` 表示**订单性质**（相对算法任务），与是否在途无关：
  已撤单同样显示 True，但在途统计因 `is_open/is_inflight` 过滤而不含它。
- **双层订单与成交**：主单数量随子单派发递减（10→8→6→4→2），子单 `exec_spawn_id` 指向主单；
  每笔成交只入账一次（主单最后 2 手是其自身派出成交，不是派生汇总）。
- **算法订单不推进本地 B 账**：子单的资金预留衔接属执行层（D05/D08），回测直接走原生
  locked/free；B 账口径仍只覆盖策略直接提交的限价单。

## 文件

| 文件 | 职责 | 设计对应 |
| --- | --- | --- |
| `strategy.py` | 执行代理：前序 B1~B7 + C1~C4 能力 + D1/D2 + TWAP 演示 | D1/D2 + A2 |
| `sleeve.py` | 虚拟户资金视图与预留（与 02 起一致） | B1~B6 |
| `loader.py` | dx1 日数据加载（CtpBar） | — |
| `run_orders.py` | 回测装配（含 `add_exec_algorithm`）与期末摘要 | A4/B1/B2/D05 |

## 边界

1. **算法模板**：仅接入官方 `TWAPExecAlgorithm`（市价子单）；LimitReprice 及其 Tick 定价
   未演示，接入方式相同（D05）。
2. **预估/预留**：算法子单的本地资金预留与"任务接受→首个子单"空档衔接（D04/D05 必要补充）属
   Live 执行层范围，本演示不展开。
3. **执行行情**：bar 撮合市价单（成交价取 Bar 内价格），未用 Tick 盘口；CTP 实盘按 D16 口径。
4. **不做**：算法恢复/重连（D12）、多户隔离（A3）、单元测试。