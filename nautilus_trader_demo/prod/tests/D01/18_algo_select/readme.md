# D01/18_algo_select：TWAP / limit_reprice 参数化选择（继承 16/17）

目的：同一套策略与剧本，用参数指定回测使用哪种执行算法，两种算法共存在一个目录。

结论：`--algorithm twap` 复现 16 的数值，`--algorithm limit-reprice` 复现 17 的数值。

## 参数

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| `--algorithm` | `twap`（默认） | 市价主单 + 官方 `TWAPExecAlgorithm` |
|  | `limit-reprice` | 远价限价主单 + `LimitRepriceExecAlgorithm` |

runner 按参数注册算法，策略按同一值拼 `exec_algorithm_id` 与 `exec_algorithm_params`；
两处取值必须一致（消息总线按 `exec_algorithm_id` 路由主单）。

## 与 16/17 的差异

| 文件 | 变更 |
| --- | --- |
| `strategy.py` | 新增 `exec_algorithm` 参数；`_submit_algo` 按参数分派 `_twap_order` / `_reprice_order` |
| `run_lifecycle.py` | 新增 `--algorithm`；按参数注册 `TWAPExecAlgorithm` 或 `LimitRepriceExecAlgorithm`；`report_algo` 兼容市价单 |
| `algorithm.py` | 与 17 一致（limit_reprice） |
| `loader.py`、`sleeve.py`、`budget.py` | 与 16 一致 |

## 运行

```bash
cd prod/tests/D01/18_algo_select
/workspace/worker/env/ctp-nautilus-uv/bin/python run_lifecycle.py --algorithm twap
/workspace/worker/env/ctp-nautilus-uv/bin/python run_lifecycle.py --algorithm limit-reprice
```

## 实验记录（20260106 / pick=2，A 户）

| 项 | `--algorithm twap` | `--algorithm limit-reprice` |
| --- | --- | --- |
| 算法单 | 5 笔（主 1，子 4），成交 5 | 4 笔（主 1，子 3），撤单 4 |
| A 期末 total | 5,273,569.82 | 5,165,294.37 |
| A 订单 / 持仓 | 26 / 1 | 25 / 0 |
| 基线 | 与 16 完全一致 | 与 17 完全一致 |

两轮均 exit=0、无 Traceback。

## 边界

- TWAP 主单是市价单，没有 `price` 属性；日志与报表统一用 `order.has_price` 判断。
- `limit-reprice` 主单保持 INITIALIZED，第 27 根 Bar 被 E3 的 `cancel_all_orders`
  一并撤销；任务在前已结束，无影响。
- 风控口径不变：策略层风控只校验主单，子单不过 `_submit` 与 RiskEngine。