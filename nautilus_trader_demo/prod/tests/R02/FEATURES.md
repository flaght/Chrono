# R02 功能说明（能力面 + CTPBar 优化）

本文讲两件事：R02 框架现在**提供了哪些功能**，以及内置的 **CTPBar 数据模型与加载优化**是怎么做的、为什么这么做。使用操作见 [GUIDE.md](GUIDE.md)，验收口径见 [acpts/R02.md](acpts/R02.md)。

> 版本状态：R02-S0（骨架迁移完成）。功能与 R01 完全等价，数值逐项一致（28 配置归一化 diff=0）。

---

## 1. 分层与职责

```
研究员工作面             框架能力（kchs/）                产物
─────────────           ──────────────────              ──────
strategies/ema.py   →   strategy  虚拟户/视图/执行/风控     控制台对账标签
configs/*.json      →   config    区间/universe/数据/账户    [R01] [REF] [DATA] ...
                    →   loaders   行情加载（含 CTPBar）
                    →   instruments 合约规格/期限结构/FuturesContract
                    →   sleeve    虚拟户资金视图
                    →   budget    当日报单预算
                    →   algorithms 执行算法（TWAP / reprice）
                    →   runner    引擎装配与主流程
                    →   output    tearsheet 与标签输出      reports/<version>.html
run_backtest.py（薄入口）
```

## 2. 功能总览

| # | 能力 | 说明 | 相关输出标签 |
|---|---|---|---|
| 1 | 区间回测 | `start`/`end` 闭区间；Asia/Shanghai 解释、内部 UTC；无 `--limit-bars` | `[R01]` |
| 2 | 多类行情源 | 1 分钟 Bar / Tick / Daily 任选组合，至少一个；结算价独立加载 | `[DATA]` `[LOAD]` |
| 3 | 合约解析 | `fut_basic` 规格 + `fut_contract` 期限结构；5 种 universe：main/second/main_second/all/explicit | `[REF]` |
| 4 | 合约建模 | `FuturesContract`：价格精度/最小变动/乘数/到期日/保证金率/手续费 | `[REF]` |
| 5 | 复权信号 | 策略侧复权：段乘数 `cum_k/cum_last`（BACKWARD_RATIO），仅策略算信号时使用；撮合/保证金/结算永远原始价；`adjust` 开关 | `[REF]` `[DATA]` `[ADJ]` |
| 6 | 虚拟户 Sleeve | 策略执行身份（StrategyId）+ 账户（AccountId）；资金视图不建第二套账 | `[B1]` `[B2]` `[B4]` `[B7]` |
| 7 | 只读视图面 | C1 净持仓 / C2 平仓在途 / C3 可平量 / C4 今昨仓 / C5 与 Portfolio 一致性 / D1 在途净量 | `[C1]`~`[C5]` `[D1]` |
| 8 | 执行面 | `open/close/set_target/cancel_all`；目标仓位=最终净持仓，统一风控链 | `[E1]`~`[E4]` `[S3]` |
| 9 | 内建风控 | 单单上限、同向持仓上限（含在途）、当日发送预算（含平仓预留）、资金校验（保证金+费用 ≤ 可用） | `[F2]` `[F4]` `[F6]` |
| 10 | 下单算法 | none（限价）/ TWAP（官方切片）/ reprice（远价挂单+超时追价） | `[A1]` |
| 11 | 结算面 | 结算价日终盯市 `[SETTLE]`；期末结算价权益（账户 total + 差额） | `[SETTLE]` |
| 12 | 撮合切换 | 仅 Bar → `bar_execution`；含 Tick → `trade_execution`（Bar 只做信号） | `[VENUE]` |
| 13 | 结果展示 | NT 原生 tearsheet 8 面板（权益/回撤/月度/分布/滚动 Sharpe/年度等） | `[TEARSHEET]` |
| 14 | 报表 | 期末 `view`（持仓/委托/成交明细）与 `working`（在途） | `[S1]` `[S2]` `[ORD]` |
| 15 | 计时与对账 | 分段计时（reference/factor/universe/bar/tick/daily/settlement/data_total/engine_setup/run/report/tearsheet/total） | `[S0-METRIC]` `[PERF]` |
| 16 | CLI | `--config/--selection/--start/--end/--verbose/--report/--no-tearsheet` | — |

### 撮合与执行语义（研究员最需要知道的三点）

1. **bar 配置**：限价单对 Bar 撮合（`liquidity_consumption=True`），成交在 Bar 内，速度快；
2. **bar+tick 配置**：启用 tick 后自动切换 `trade_execution`——**Bar 只用来生成信号，成交发生在 Tick 上**，用于贴近真实成交验证；
3. **算法单不占临时预留**：`none` 走本地预留账本（`[B2]` 预留），twap/reprice 的主单资金由子单实际成交时结算（`[B4]` 推进）。

## 3. CTPBar 优化

### 3.1 为什么需要 CtpBar

dx1 的 1 分钟 kline（feather，每交易日一文件）除 OHLCV 外还带 **成交额 value、持仓量 open_interest、vwap、交易日 date** 等列。原生 NT `Bar` 只有 OHLCV+时间戳，通用 `BarDataWrangler` 两条路都走不通：

- **字段丢失**：wrangler 只产原生 Bar，扩展列无处承载，`on_bar` 里拿不到持仓量/成交额；
- **兼容性问题**：pandas 3.1 的 `DataFrame.values` 是只读视图，`BarDataWrangler.process()` 的 memoryview 直接报 `ValueError: buffer source array is read-only`。

### 3.2 CtpBar 设计要点

`nautilus_trader.adapters.ctp.types.CtpBar`（Python 子类 `Bar`，与原生 Rust CtpBar 配对）：

| 要点 | 内容 |
|---|---|
| 扩展字段 | `value`（区间成交额）、`open_interest`（持仓快照）、`vwap`（可空）、`trading_day`、`source_json`（原始文件溯源：date/file） |
| 不可变 | 构造后 sealed，防止回测中途被改写 |
| 显式 codec | 基类 `Bar.to_pyo3/to_dict/Arrow projection` **不保留扩展字段**，CtpBar 自带 `to_dict/from_dict`（schema_version=1）与 `__getstate__/__setstate__` 全字段序列化；import 即注册 codec（`loaders.py` 顶部的 `# noqa: F401` 导入） |
| 精度约束 | 所有 Decimal 字段按 rust_decimal 范围校验（超限拒绝而非舍入），保证与 Rust 侧一致 |
| 相等性 | 继承的 `Bar.__eq__` 不是全记录相等；需要全字段比较时用 `record()` |

两个实测坑（已在设计中规避）：

- **pickle 静默丢字段**：基类 `Bar.__getstate__` 只序列化 14 个原生字段，不重写则 `pickle.loads(pickle.dumps(bar)).value` 报 AttributeError。CtpBar 通过自定义 `__getstate__/__setstate__` 解决（`dump_pickled_data`、多进程、deepcopy 依赖 pickle 的路径都安全）。
- **BacktestNode 流式不兼容**：`BacktestNode` 的 `chunk_size` 走 Rust `DataBackendSession`，要求 data_cls 在 Arrow schema 注册且含 `ts_init`，自定义 Bar 子类会报 `RuntimeError: custom data type 'CtpBar' is not registered with an Arrow schema containing ts_init`。**这也是本项目用 v1 `BacktestEngine` + `add_data`（而非 BacktestNode）的原因之一**；如需流式分批，用 `add_data_iterator + run(streaming=True)`。

### 3.3 加载路径（性能关键）

`kchs/loaders.py::_load_bars` 不经过通用 wrangler，直接构造：

```
read_feather(单日文件)
  → 时间戳向量化：tz_localize(Asia/Shanghai) → tz_convert(UTC) → as_unit("ns") → int64
  → 区间 mask（ts <= end_ns，闭边界）
  → 逐行构造 CtpBar（Price/Quantity 按合约精度）
  → {BarType: [CtpBar]}
```

配套优化：

- **按需读文件**：`main/second/main_second` 按期限结构逐日角色只读对应交易日的文件，不做全量扫描；
- **单次读入 + 向量化筛时**：每文件只 read 一次，时间过滤在 int64 数组上做 mask；
- **数据口径**：`end` 闭边界与 `BacktestEngine.run` 源码一致；Daily 使用原生 `BarDataWrangler._build_bar` 逐行构造（绕开只读视图问题，语义不变）。

### 3.4 实测性能

| 场景 | 数据量 | 加载 data_total | 回放 run | 来源 |
|---|---:|---:|---:|---|
| 单日 Bar（s3_ema） | 240 根 | ≈0.010 s | ≈0.041 s | S8/S9 复测 |
| 单日 Bar+Tick（tick 撮合） | 240 Bar + tick | ≈0.324 s | ≈0.291 s | S8 P4 |
| 两年单合约（110,400 根，9 个主力） | 110,400 根 | 3.575 s | 3.699 s | S8 P1 |
| 两年主+次双合约 | 220,800 根 | 7.112 s | 7.526 s | S00 |

红线（S8 重定，沿用）：两年 Bar 矩阵 `data_total ≤6 s / run ≤8 s / total ≤15 s`；Tick 矩阵 `tick ≤1.5 s / run ≤3 s / total ≤5 s`（`total` 自 S9 起含 tearsheet，约 +0.2~0.6 s）。

### 3.5 策略侧使用

CtpBar 扩展字段随 `on_bar` 回调直接可用：

```python
def on_bar(self, bar: Bar) -> None:
    day = getattr(bar, "trading_day", None)   # 交易日（夜盘归属下一交易日）
    oi = bar.open_interest                    # 持仓量（快照）
    turnover = bar.value                      # 区间成交额
    # vwap / source_json 同理
```

框架内部已用它做**日预算滚动**（`budget.roll(bar.trading_day)`，`strategy.py::_trading_day`），研究员可直接基于 `open_interest`/`value` 设计过滤或信号。

## 4. 当前状态与路线

- **R02-S0 已完成**：28 配置全量回归、输出契约与数值与 R01 逐项一致，tearsheet 延续；
- **R02-S1 进行中**：配置拆 `params/algo/risk` 三段；策略以"文件名.类名"直连接入（`strategies/<名字>.py`，importlib 动态加载），算法同步等待逻辑从策略上收到框架——研究员只写决策（`on_bar` → 目标仓位）；
- **R02-S2**：算法注册表化（none/twap/reprice），切换算法只改 JSON；
- **R02-S3**：6 标准场景复测 + 28 配置最终回归 + 文档收口。