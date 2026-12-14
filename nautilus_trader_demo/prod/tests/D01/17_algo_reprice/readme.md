# D01/17_algo_reprice：limit_reprice 执行算法（继承 16）

目的：验证 NautilusTrader **1.231.0** 的自定义 `ExecAlgorithm` 能否在回测中完成
"远价限价 → 超时撤单 → 追价重报 → 次数耗尽结束" 闭环。
策略、风控、1~52 根 Bar 剧本与 16 完全一致，唯一变量是第 7 根 Bar 的算法主单。

结论：通过。3 笔子单全部超时撤销并按 1 tick 追价重报，第 3 笔后结束；
主单保持 INITIALIZED，不提交剩余量。

## 与 16 的差异

| 文件 | 变更 |
| --- | --- |
| `algorithm.py` | 新增 `LimitRepriceExecAlgorithm`（`on_order` + `spawn_limit` + 时钟定时器） |
| `strategy.py` | 第 7 根 Bar 由市价 TWAP 主单改为远价限价主单（`exec_algorithm_id=LIMIT-REPRICE`）；Config 的 `twap_*` 换成 `reprice_*` |
| `run_lifecycle.py` | 注册 `LimitRepriceExecAlgorithm`；新增 `report_algo` 终态输出；其余装配不变 |
| `budget.py`、`sleeve.py`、`loader.py` | 与 16 一致 |

## 运行

```bash
cd prod/tests/D01/17_algo_reprice
/workspace/worker/env/ctp-nautilus-uv/bin/python run_lifecycle.py
```

## 实验记录（20260106 / pick=2）

```text
[A1] 提交 reprice 主单 O-...-H1A-5 qty=10 price=3112.0
[A1] 子单 O-...-H1A-5-E1 第 1 次 price=3112.0
[A1] 超时撤单 O-...-H1A-5-E1
[A1] 重报 O-...-H1A-5 第 2 次 price=3112.2
[A1] 超时撤单 O-...-H1A-5-E2
[A1] 重报 O-...-H1A-5 第 3 次 price=3112.4
[A1] 超时撤单 O-...-H1A-5-E3
[A1] 结束 O-...-H1A-5 reason=attempts attempts=3 filled=0
[A1] A 算法单 4 笔（主 1，子 3），撤单 4，成交 0
```

- 子单 ID 符合官方规则 `{主单}-E{n}`，`exec_spawn_id` = 主单。
- 主单在 01:57（第 27 根 Bar 的 `cancel_all_orders`）被撤销：这是 16 剧本 E3 的
  原生批量撤单行为；算法任务在前已结束，无影响。
- exit=0，无 Traceback。

## 与 16 的数值差异（预期）

| 项 | 16（TWAP） | 17（limit_reprice） |
| --- | --- | --- |
| 第 7 根算法结果 | 2 切片 + 主单收尾，成交 10 手 | 3 次重报，未成交 |
| A 期末 realized | 273,569.82 | 165,294.37 |
| A 期末持仓 | 1 | 0 |

差异来自算法子单未成交：第 7~14 根持仓比 16 少 10 手；第 15 根起 `TARGETS`
目标一致，风控与剧本分支不受影响。把 `reprice_initial_offset_ticks` 调小
（如 2）可让子单更贴近市价，验证成交分支。

## 官方口径与边界

- 官方 `ExecAlgorithm` 子类只需实现 `on_order`；`spawn_limit(primary, qty, price,
  reduce_primary=False)` 派生子单，子单被拒时自动恢复主单量
  （`docs/concepts/execution.md` "Writing execution algorithms"）。
- `exec_algorithm_params` 为字符串映射，算法内解析。
- 风控口径：16 的策略层风控（F1/F2/C2/C3）只校验主单，算法子单不经过
  `SleeveExecutor._submit` 与 RiskEngine。本实验只验证算法机制，不对子单做二次风控。