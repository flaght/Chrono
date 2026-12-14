# CTPBar Demo（dx1 数据源）

从 `/workspace/data/temp_bomber1/dx1/data/kline/fut` 读取分钟数据，流程固定为三步：

```
[plan]   只遍历文件系统：逐日取该品种第 3 小合约，换月自动滚动，输出合约分段
[load]   按规划结果读取 feather，构造原生 CtpBar（每个合约独立 instrument）
[replay] BacktestEngine 回放，验证 on_bar 字段与 bar 撮合
```

先规划再加载的目的：先用最低成本确认「要读哪些文件」，避免加载完才发现选错合约或路径。

## 与 ctpbar_demo 的数据差异

| 项 | `ctpbar_demo`（bomber ctp 目录） | 本目录（dx1） |
|---|---|---|
| `datetime` 语义 | bar **起始**标签（09:30 起），需 +1 分钟 | bar **结束**标签（09:31..11:30 + 13:01..15:00），直接使用 |
| 交易所代码 | `CFFEX` | `CCFX` |
| 日期目录内容 | 少量合约 | 全市场约 750 个文件/日，必须先按品种筛选 |
| 合约选择 | 手动 `--symbol IM2603` | 逐日取同品种第 3 小，换月自动滚动 |

## 文件

| 文件 | 职责 |
|---|---|
| `loader.py` | `plan_load`（逐日选合约 + 滚动分段）、`contract_expiration`、`load_bars` |
| `run_example.py` | 三段式流程 + 演示策略 |

`CtpBar` 直接使用补丁版 NT 的 `nautilus_trader.adapters.ctp.CtpBar`，本 demo 不自定义数据类。

## 运行

```bash
cd prod/tests/DD1/ctpbar_demo_dx1
/workspace/worker/env/ctp-nautilus-uv/bin/python run_example.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_example.py --begin-date 20260106 --end-date 20261201 --pick 2
/workspace/worker/env/ctp-nautilus-uv/bin/python run_example.py --symbol IF --begin-date 20261028 --end-date 20261106
```

## 输出示例（实测，耗时为示例值）

`[range]` 为数据覆盖范围（bar 时间戳即 bar 结束时刻，CST）；`[perf]` 为三段耗时、总耗时与回放吞吐。

单日（默认参数）：

```
[plan] IH 20261028..20261028 pick #3: 1 day(s), 1 contract segment(s), 3.9 ms, filesystem only
[plan]   IH2703  20261028..20261028  1 file(s)
[plan]   20261028/IH2703_20261028.feather
[load] 240 bars, 1 contract(s), 0.02s
[load] expirations: IH2703->2027-03-19
[range] 2026-10-28 09:31 .. 2026-10-28 15:00 CST | trading_day 2026-10-28..2026-10-28 | 1 day(s), 240 bars
[replay] on_bar=240 type=CtpBar
[perf] plan=3.9ms load=0.02s replay=0.01s total=0.04s bars_per_second=19,477
```

全年（`--pick 2 --begin-date 20260106 --end-date 20261201`）：

```
[plan] IH 20260106..20261201 pick #2: 219 day(s), 12 contract segment(s), 32.5 ms, filesystem only
[plan]   IH2602  20260106..20260116  9 file(s)
[plan]   IH2603  20260119..20260224  21 file(s)
[plan]   IH2604  20260225..20260320  18 file(s)
...
[plan]   IH2701  20261123..20261201  7 file(s)
[plan] skipped 6 day(s) with < 2 contracts: 20261024, 20261031, 20261107, 20261114, 20261121, 20261128
[load] 51192 bars, 12 contract(s), 2.11s
[load] expirations: IH2602->2026-02-20, IH2603->2026-03-20, ..., IH2701->2027-01-15
[range] 2026-01-06 09:31 .. 2026-12-01 15:00 CST | trading_day 2026-01-06..2026-12-01 | 219 day(s), 51192 bars
[fill] #1 IH2602.CCFX BUY qty=1 px=3111.2 ts=2026-01-06 01:33:00+00:00
[fill] #2 IH2602.CCFX SELL qty=1 px=3081.0 ts=2026-02-20 00:00:00+00:00
[replay] on_bar=51192 type=CtpBar
[replay] contracts=12: IH2602.CCFX, IH2603.CCFX, ..., IH2701.CCFX
[replay] fills=1 (strategy order only; expiry liquidation excluded)
[perf] plan=32.8ms load=2.11s replay=1.29s total=3.43s bars_per_second=39,667
```

## 选择规则

- **逐日**按合约代码字典序取第 `pick` 小（`--pick 3` 即第三小：`IH2611 < IH2612 < IH2703 < IH2706`）。
- **换月自动滚动**：pick 2 时按 `IH2602 → IH2603 → ... → IH2701` 滚动，区间可以覆盖任意长度；
  每支合约有独立 instrument 与 bar_type，策略在 `on_start` 里逐一订阅。
- 当日合约数不足 `pick` 的日期会跳过并打印（如 20261024 这类目录里没有 IH 文件）。
- 到期日按交割月**第三个周五**推导（`IH2703 -> 2027-03-19`），未处理法定节假日顺延。
- 品种后缀必须是纯数字：`--symbol I` 不会误收 IH/IC/IF/IM。

## 合约到期与成交

持仓跨越 `expiration_ns` 时，撮合引擎会自动做一次到期结算平仓
（`crates/backtest/src/exchange.rs` 的 `process_instrument_expirations`）。
上面日志中 `[fill] #2 ... SELL ... ts=2026-02-20 00:00:00` 就是 IH2602 到期结算，不是策略下单；
`generate_order_fills_report()` 只统计策略自身订单，因此 `fills=1`。

## 边界

- 只支持股指 `IM/IF/IH/IC`；商品期货（如 `AP611`）能完成规划，但 `build_instrument` 会明确报错。
- 未设置手续费、滑点；只验证「扩展字段进 `on_bar`」与「bar 撮合可成交」。
- 零成交分钟会被丢弃（本数据源当日没有零量行，属防御性规则）。
- 换月时价格不复权（各合约保留原始价格），连续序列会有跳空。