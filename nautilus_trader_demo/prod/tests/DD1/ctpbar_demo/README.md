# CTPBar Demo

用真实 CTP 分钟线（`/workspace/data/temp_bomber1/ctp/kline/fut`）做功能演示：
带扩展字段的 `CtpBar`（`Bar` 子类，含 `value` 成交额 / `open_interest` 持仓量 / `vwap`）
能沿原生 Bar 通道进入 `on_bar`、Bar cache 和 bar 撮合，并可通过 `ParquetDataCatalog` 写入与回读。

## 文件

| 文件 | 职责 |
|---|---|
| `loader.py` | feather → `CtpBar`（单日/区间）；生成股指 `FuturesContract` |
| `run_example.py` | 回测演示 + 可选 catalog 往返 |

`CtpBar` 直接使用补丁版 NT 的 `nautilus_trader.adapters.ctp.CtpBar`，本 demo 不自定义数据类。

## 依赖来源（哪些是新增的）

本 demo **没有新增任何库**，只新增两个业务文件。运行时依赖分三层：

| 层 | 组件 | 来源 |
|---|---|---|
| NT 原生 | `BacktestEngine`、`Strategy`、`BarType`、`Price`、`Quantity`、`FuturesContract`、`Money`、`ParquetDataCatalog`、`unix_nanos_to_dt` | `nautilus_trader` 1.231.0 自带 |
| DD1 新增（Python） | `nautilus_trader.adapters.ctp.CtpBar` | 上游 NT 无此模块；import 时注册 `register_serializable_type` / `register_arrow` / `register_rust_custom_serializer` |
| DD1 新增（Rust） | `nautilus_trader.core.nautilus_pyo3.ctp`（`CtpBar.from_dict`、`ctp_bar_from_arrow_record_batch_bytes`、`CTP_PRECISION_BYTES`） | 补丁版 wheel 内的 Rust 扩展 |
| DD1 补丁 | `persistence/catalog/parquet.py` 的 `_RUST_CUSTOM_DATA_TYPES = {"BinanceBar", "CtpBar"}` | 让 `catalog.query(CtpBar)` 走 Rust 解码器 |
| 本 demo 新增 | `loader.py`、`run_example.py` | 只做字段映射与演示流程，无第三方依赖 |

要点：

- 代码里唯一的非原生 import 是 `from nautilus_trader.adapters.ctp import CtpBar`，其余全是 NT 原生 API。
- `CtpBar` 类名会命中 Rust 路由表，不要用自定义同名类替换它（会因缺少 `ctp_schema_version` 元数据导致进程 abort）。

## 运行

```bash
cd prod/tests/DD1/ctpbar_demo
/workspace/worker/env/ctp-nautilus-uv/bin/python run_example.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_example.py --symbol IM2603 --begin-date 20260105 --end-date 20260131
/workspace/worker/env/ctp-nautilus-uv/bin/python run_example.py --catalog /tmp/ctpbar-cat-01
```

`--catalog` 请指向一个新目录；已含 parquet 的目录会跳过写入。
`--begin-date/--end-date` 为 `YYYYMMDD`，区间内缺失的日期（节假日、未导出）自动跳过。

## 输出示例（IM2603 @ 20260105，耗时为示例值，随机器与数据量变化）

```
[load] IM2603 20260105..20260105 -> 1 days, 240 bars, 0.40s
[bar sample] ts=2026-01-05 01:31:00+00:00 CtpBar(..., value=6105077760.0, oi=179380, ...)
[fill] IM2603.CFFEX qty=1 px=7479.0
[on_bar] callbacks=240 type=CtpBar
[on_bar] turnover_sum=1.5658e+11 first_oi=179380 last_oi=189842
[exec] fills=1 entries=1
instrument_id side filled_qty  avg_px status
 IM2603.CFFEX  BUY          1  7479.0 FILLED
[perf] load=0.40s backtest=0.30s bars_per_second=800
[catalog] wrote=240 read=240 mismatches=0
```

## 数据映射

| feather 列 | CtpBar | 说明 |
|---|---|---|
| open / high / low / close | 原生 `Price` | 股指价格精度 1，最小变动 0.2 |
| volume | 原生 `Quantity` | `size_precision=0` |
| value | `value`（Decimal） | 分钟成交额 |
| open_interest | `open_interest`（Decimal） | 时点持仓量 |
| vwap | `vwap`（Decimal 或 None） | 零量分钟为空 |
| date | `trading_day` | 直接采用该列，夜盘口径未单独验证 |
| datetime | `ts_event`/`ts_init` | bar **起始**标签 + 1 分钟 → Asia/Shanghai → UTC ns |
| volume == 0 的行 | 丢弃 | 15:00 / 15:30 占位行，显式规则 |

## 边界

- 仅覆盖 CFFEX 股指 `IM/IF/IH/IC`；商品期货 tick/合约乘数不同，`build_instrument` 会直接报错，避免用错规格。
- 未设置手续费、滑点、佣金；只验证「扩展字段进 `on_bar`」与「bar 撮合可成交」。
- Bar 整体 `add_data` 一次性喂入，不走 `BacktestNode` 分批会话；分批与性能对照见 `prod/dev/DD1`。
- 正式验收（真实字段核对、性能分层）不在本 demo 范围内。