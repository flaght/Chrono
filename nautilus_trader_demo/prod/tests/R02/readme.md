# R01 / S0-S3：标准回测框架入口

> 研究员使用指南：见 [GUIDE.md](GUIDE.md)（面向策略研究；本文为框架开发视角）。
> 功能说明与 CTPBar 优化：见 [FEATURES.md](FEATURES.md)。
> 复权信号（R02-S10，策略侧复权）：见 [acpts/S10.md](acpts/S10.md)。

`R01` 是独立的策略回测框架模块，当前完成 `S0`、`S1`、`S2`、`S3`：

- 按 `start` / `end` 区间回测，没有 `--limit-bars`；
- 1 分钟 Bar、Tick、Daily Bar 三类行情源可任选，至少启用一个；
- 合约范围支持 `main`、`second`、`main_second`、`all`、`explicit`；
- 加载 `fut_basic` 合约规格、`fut_contract` 期限结构、复权因子；
- 结算价独立加载，不混入 Bar / CtpBar；
- 默认空策略只做订阅和计数，不下单、不做 PnL；
- S1 建立虚拟户 `Sleeve`，读取原生账户并输出 `[B1]` 资金快照；
- S2 提供只读视图面 `C1/D1/C2/C3/C4/C5` 与 `report("view"/"working")`，不下单；
- S3 提供 `open/close/set_target/cancel_all` 执行面，含风控、日预算与预留账本；
- 可选用 EMA 验证策略：正常快慢线信号生成目标仓位，走 S3 限价单执行面；
- S0 的核心输出是**数据加载分段耗时**。

## 文件

| 文件 | 职责 |
|---|---|
| `config.py` | 区间、universe、参考数据、可选行情源、账户、策略参数 |
| `instruments.py` | `fut_basic` / `fut_contract` 读取，universe 解析，`FuturesContract` 构建 |
| `loaders.py` | 1 分钟 Bar / Tick / Daily / 结算价 / 复权因子加载 |
| `strategy.py` | `SleeveStrategy`：S1 订阅计数、S2 视图报表、S3 执行与风控 |
| `strategies.py` | `EmaCrossStrategy`（正常信号，S3 验收载体） |
| `sleeve.py` | 虚拟户：策略身份 + 本地 AccountId + 临时预留 |
| `budget.py` | 当日报单次数预算与平仓预留 |
| `run_backtest.py` | 装配引擎，执行回测，输出 `[S0-METRIC]`、`[PERF]`、`[B1]`、`[S1]` 和摘要 |
| `configs/` | bar、tick、daily、bar+tick、explicit、S01 单/双合约、EMA 单日/两年、S2 视图、S3 EMA 验收配置（含在途/风控/预算） |

## 运行

在 `R01` 目录执行：

```bash
# 主力 1 分钟 Bar（09:30-10:00）
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s0_bar.json

# 次主力
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s0_bar.json --selection second

# 当日全部有效合约
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s0_bar.json --selection all

# 只用 Tick
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s0_tick.json

# 只用 Daily（含独立结算价）
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s0_daily.json

# Bar + Tick 同时加载
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s0_bar_tick.json

# 显式合约
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s0_explicit.json

# S01：两年 1 分钟 Bar 单合约加载 + 回放
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s01_bar_2y.json

# S01：两年 1 分钟 Bar 主+次双合约加载 + 回放
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s01_bar_2y_dual.json

# EMA 验证：240 根 1 分钟 Bar，快慢 EMA 交叉生成目标仓位
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s1_ema.json

# EMA 验证：两年 1 分钟 Bar，快慢 EMA 交叉生成目标仓位
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s1_ema_2y.json

# S2 视图：真实空状态，只输出报表不下单
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s2_view.json

# S3 执行：EMA 正常信号验收
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s3_ema.json
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s3_ema_2y.json
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s3_ema_working.json
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s3_ema_f1.json
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s3_ema_f2.json
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s3_ema_b3.json
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s3_ema_budget.json
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s3_ema_exhaust.json
```

`--start` / `--end` 可覆盖配置中的区间；`--selection` 可覆盖 universe 选择；`--report` 期末打开视图报表与 `[S1]` 明细；`--verbose` 将日志级别切到 DEBUG；`--no-tearsheet` 关闭期末 tearsheet（默认生成 `reports/<version>.html`）。
时间无时区时按 `Asia/Shanghai` 解释，引擎内部统一使用 UTC。

## 核心指标

每次运行输出：

```text
[S0-METRIC] data_load_seconds=0.007133 prepare_seconds=0.161277 bars=30 quotes=0 trades=0 settlements=0
[PERF] reference=0.104310 factor=0.043948 universe=0.005886 bar=0.007129 tick=- daily=- settlement=- data_total=0.007133 engine_setup=0.049242 run=0.006112 total=0.228195
```

定义：

| 字段 | 含义 |
|---|---|
| `reference` | 读取 `fut_basic` + `fut_contract` 的耗时 |
| `factor` | 读取复权因子并做 as-of 查询的耗时 |
| `universe` | 解析合约列表、构建 `FuturesContract` 的耗时 |
| `bar` / `tick` / `daily` | 对应行情源的文件读取、时间过滤、对象构建耗时 |
| `settlement` | 独立结算价加载耗时 |
| `data_total` | **行情 + 结算价加载总耗时**，S0 核心指标；不含引擎启动和回测 |
| `prepare` | `reference + factor + universe + data_total` |
| `engine_setup` | `BacktestEngine` 创建、venue、instrument、strategy、data 装配 |
| `run` | `engine.run(start, end)` 执行耗时 |
| `report` | 期末结算与 `report("view"/"working")` 耗时；报表默认关，JSON `view=true` 或 `--report` 打开 |
| `tearsheet` | 期末 tearsheet 生成耗时（NT 原生 `create_tearsheet`，默认开启，`--no-tearsheet` 关闭） |
| `total` | 进程内从开始到期末报表、tearsheet 与 dispose 之后的总耗时 |

`data_total` 的边界是“文件读取 + 时间过滤 + NT 数据对象构建”，不包含 Python 解释器启动、参考数据读取和引擎执行。需要评价全量准备成本时看 `prepare`。

## 回测结果展示（tearsheet）

每次回测默认调用 NT 原生 `create_tearsheet` 生成交互式 HTML：`reports/<version>.html`，含 8 个面板（Run Info、Statistics、Equity、Drawdown、Monthly Returns、Distribution、Rolling Sharpe、Yearly Returns），统计来自引擎内建 `PortfolioAnalyzer`。`--no-tearsheet` 关闭；`[TEARSHEET]` 行输出路径、大小与耗时。依赖 plotly（`uv pip install 'plotly>=6.3.1'`），未安装时降级提示、不中断回测。

## S1 虚拟户与账本

S1 只建立虚拟户和原生账户快照，不进入视图面、执行面、风控或下单。运行 S0 配置即可验证：

```bash
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s0_bar.json
```

```text
[B1] 虚拟户 S0-000 账户 CCFX-001 type=MARGIN total=5000000.00 CNY free=5000000 locked=0.00 CNY reserved=0 available=5000000
[S1] positions=0 orders=0 fills=0
```

`[S1]` 是虚拟户的持仓、订单、成交计数；当前没有订单，所以为 0，有数据时输出原生报表。

`Sleeve` 只保存“已提交、尚未被原生锁定接管”的临时预留；`total/free/locked` 全部来自 NT 原生 `MarginAccount`，不建立第二套账务。预算文件先复制备用，S1 不占用发送次数。

## EMA 验证策略

`configs/s1_ema.json` 显式启用 `strategies.py` 的 `EmaCrossStrategy`，用第一路 1 分钟 Bar 计算 12/26 EMA；快线上穿慢线做多，下穿做空，目标仓位 ±1，通过 `set_target` 走 S3 执行面（限价单、风控、预算、预留）。默认 `s0_*` / S1 空策略口径不变。

```bash
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s1_ema.json
```

本次实测（240 根 Bar）：

```text
[B1] 虚拟户 EMA-000 账户 CCFX-001 type=MARGIN total=5000000.00 CNY free=5000000 locked=0.00 CNY reserved=0 available=5000000
[EMA] cross SHORT fast=2718.12 slow=2718.66 close=2719.4 target=-1
[EMA] stop crosses=11 signal=-1 target=-1 positions=1
[S1] positions=1 orders=17 fills=17
[ENGINE] accounts=1 orders=17 positions=1 positions_open=1 strategy_orders=17
```

两年 1 分钟 Bar 校验（`configs/s1_ema_2y.json`）：

```text
[DATA] bars=110400 bar_types=9
[EMA] stop crosses=80 signal=1 target=1 positions=0
[S0-METRIC] data_load_seconds=3.460816 bars=110400
[PERF] data_total=3.460816 run=3.843441 total=7.578968
[ACCOUNT] total=4,994,156.54 CNY locked=0.00 CNY free=4,994,156.54 CNY
[S1] positions=0 orders=156 fills=155
[ENGINE] accounts=1 orders=156 positions=1 positions_open=0 strategy_orders=156
```

两年校验共 9 个按日主力合约、110,400 根 Bar；155 张 EMA 限价单成交，另有 1 张合约到期时 NT 自动生成的 `EXPIRATION-LEG-*` 市价平仓单留在缓存（状态 `INITIALIZED`），不计入成交。期末无未平仓持仓。

`[S1]` 计数摘要始终输出；虚拟户的持仓/订单/成交明细只在 `view=true` 或 `--report` 时生成。默认 `s0_*` 配置仍输出 `positions=0 orders=0 fills=0`。

## S2 视图面

S2 只读：`net_position/working_qty/closing_qty/closable_qty/today_yesterday/report`。`configs/s2_view.json` 设置 `view=true`，运行结束依次输出 `report("view")` 与 `report("working")`，不产生订单。

```bash
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s2_view.json
```

```text
[C1] IH2612.CCFX 净持仓=0（多正空负）
[C5] IH2612.CCFX Portfolio 净持仓=0 一致=True
[D1] IH2612.CCFX 在途净量=0
[G1] IH2612.CCFX 已实现盈亏=0.00 CNY 未实现盈亏=0.00 CNY
[ACC] CCFX-001 total=5000000.00 CNY free=5000000 locked=0.00 CNY reserved=0 available=5000000
[S2] positions=0 orders=0 fills=0
[ENGINE] accounts=1 orders=0 positions=0 positions_open=0 strategy_orders=0
```

视图口径：`C1` 有符号持仓（多正空负）；`D1` 活动实际订单 `leaves_qty` 有符号和；`C2` 关联持仓的 `reduce_only` 在途量；`C3=持仓-C2`；`C4` 今/昨仓；`C5` 与原生 `portfolio.net_position` 对比。非零分支由 EMA 正常信号的真实成交/在途订单验证，不构造持仓或成交。

## S3 执行面

S3 才产生订单。验收使用 `EmaCrossStrategy` 正常信号（EMA 交叉 → 目标仓位 → `set_target`），全部订单来自真实 Bar 撮合。

| 配置 | 场景 | 实测基线 |
|---|---|---|
| `s3_ema.json` | 单日正常信号：开仓、反手先平后开、全部平仓 | 11 交叉 / 17 单 / 17 成交；期末空 1 手，`reserved=0` |
| `s3_ema_2y.json` | 两年正常信号 | 80 交叉 / 156 单（含 1 张到期自动平仓单）/ 155 成交；期末无未平仓 |
| `s3_ema_working.json` | 远价平仓在途（正常信号 + 参数） | 2 单 / 1 成交；`D1=1 C2=1 C3=0`，`reserved=18.56` |
| `s3_ema_f1/f2/b3.json` | 单笔/持仓/资金风控 | 各 11 单全拒、0 成交、`reserved=0` |
| `s3_ema_budget/exhaust.json` | 发送预算 + 平仓预留 | 各 12 单 / 2 成交 / 10 拒；期末无持仓 |

`s3_ema` 关键输出：

```text
[E2] 调整 = 1 - -1 - 0 = 2
[E4] 反手：目标 1 与持仓 -1 异号，先平 1，下一轮再开
[ORD] ...-1 SELL FILLED price=2719.0 qty=1 reduce=False
[ORD] ...-2 BUY FILLED price=2720.2 qty=1 reduce=True
[C1] 净持仓=-1；[C5] Portfolio 净持仓=-1 一致=True
[C4] 今仓=1 昨仓=0 冻结=0 可平今=1 可平昨=0
[ACC] total=4998180.67 locked=81510.00 reserved=0
[S1] positions=1 orders=17 fills=17
```

在途（`s3_ema_working`）：

```text
[C2] 平仓在途 SHORT = 0；[C3] 可平量 = 1
[E3] 在途 1 未清零，本轮等待（不追加）
[ORD] ...-2 BUY ACCEPTED price=2689.8 qty=1 leaves=1 reduce=True
[C2] 平仓在途 SHORT = 1；[C3] 可平量 = 0
[D2] ... ACCEPTED leaves=1 实际委托=True
[ACC] free=4918399.24 locked=81582.00 reserved=18.56
```

风控/预算实测：

```text
# s3_ema_f1 / f2 / b3
SLEEVE_ORDER_QUANTITY_EXCEEDED: quantity=1, limit=0
SLEEVE_POSITION_EXCEEDED: projected=1, limit=0
SLEEVE_INSUFFICIENT_FUNDS: required=81528.75, available=10000

# s3_ema_budget / exhaust
DAILY_SEND_LIMIT: 剩余次数仅供平仓
DAILY_SEND_LIMIT: 当日发送次数已耗尽（含平仓）
```

风控顺序为 `F1 单笔上限 → C3 可平量 → F2 持仓上限 → B3 资金 → F4 + 日预算`；拒单走标准 `OrderDenied`，不提交、不预留、不消耗预算。受理后保证金转原生 `locked`，本地只保留费用；成交后预留清零，终态释放剩余。

正常收尾的 `s3_ema` / `s3_ema_2y` / 预算配置均为 `reserved=0`，`[C5]` 均为 `一致=True`；`s3_ema_working` 因平仓单真实在途，保留 `reserved=18.56`。

未覆盖项：`cancel_all` 运行时撤单与 `B5` 释放、部分平仓、`C3` 可平量拒单、跨日预算滚动与跨日 `C4` 为 `GAP`；重复成交幂等为 `GAP`（引擎不派发重复事件）；Tick 成交与 TWAP/算法单为 `N/A`（本阶段只验证 Bar + 限价单）。

## 本次样例基线

单机单次运行，仅用于观察量级，不是固定性能承诺：

| 场景 | 合约数 | 数据量 | `data_total` | `prepare` |
|---|---:|---:|---:|---:|
| bar / main | 1 | 30 bars | 0.0073s | 0.1558s |
| bar / all | 4 | 120 bars | 0.0261s | 0.1802s |
| tick / main | 1 | 1,069 quotes + 625 trades | 0.0442s | 0.2025s |
| tick / all | 4 | 3,359 quotes + 963 trades | 0.1354s | 0.2868s |
| daily / main | 1 | 8 daily + 8 settlements | 0.0461s | 0.2031s |
| daily / all | 4 | 25 daily + 25 settlements | 0.0591s | 0.2133s |
| bar+tick / main | 1 | 30 bars + 1,694 ticks | 0.0511s | 0.2023s |
| explicit / bar | 2 | 60 bars | 0.0133s | 0.1599s |

耗时受文件系统缓存影响；首次冷读通常高于重复运行。

## S01 两年验收

`acpts01.md` 的 S01 验收是 1 分钟 Bar 加载和回放各使用两年。数据现有覆盖为
`2025-01-02` 至 `2026-12-01`，用 `configs/s01_bar_2y.json` 固定验收口径。

```bash
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s01_bar_2y.json
```

本次实测：

```text
[REF] contracts=IH2501,IH2503,IH2506,IH2509,IH2512,IH2603,IH2606,IH2609,IH2612
[S0-METRIC] data_load_seconds=3.460511 prepare_seconds=3.617676 bars=110400 quotes=0 trades=0 settlements=0
[PERF] reference=0.100916 factor=0.043300 universe=0.012949 bar=3.460506 tick=- daily=- settlement=- data_total=3.460511 engine_setup=0.104638 run=3.790733 total=7.525142
[ENGINE] accounts=1 orders=0 positions=0 strategy_orders=0
```

- 9 个按日主力合约，共 110,400 根 1 分钟 Bar；
- 加载 3.46s，回放 3.79s，总耗时 7.53s；
- `main/second/main_second` 只加载合约实际担任对应角色的交易日，不会把并集中每个合约整段区间的文件都加载；
- 验收 `exit=0`、`orders=0`、`positions=0`。

双合约用 `main_second`，每个交易日同时加载当日主力和次主力，回放经过 `strategy.replay_bar()` 函数：

```bash
/workspace/worker/env/ctp-nautilus-uv/bin/python run_backtest.py --config configs/s01_bar_2y_dual.json
```

```text
[REF] contracts=IH2501,IH2503,IH2506,IH2509,IH2512,IH2603,IH2606,IH2609,IH2612,IH2703
[S0-METRIC] data_load_seconds=7.111789 prepare_seconds=7.272885 bars=220800 quotes=0 trades=0 settlements=0
[PERF] reference=0.104230 factor=0.043344 universe=0.013521 bar=7.111783 tick=- daily=- settlement=- data_total=7.111789 engine_setup=0.223811 run=7.525708 total=15.033972
[ENGINE] accounts=1 orders=0 positions=0 strategy_orders=0
```

| 场景 | 合约数 | 1 分钟 Bar | `data_total` | `run` | `total` |
|---|---:|---:|---:|---:|---:|
| 单合约 main | 9 | 110,400 | 3.461s | 3.791s | 7.525s |
| 主 + 次 main_second | 10 | 220,800 | 7.112s | 7.526s | 15.034s |

## S0/S1 验收

- `bar / main`：`IH2612` 30 根；
- `bar / second`：`IH2703` 30 根；
- `bar / all`：`IH2612,IH2701,IH2703,IH2706` 共 120 根；
- `tick / main`：`IH2612` quotes 1,069、trades 625；
- `daily / main`：`IH2612` 8 根 daily、8 条 settlement；
- `bar+tick`：同一引擎内同时收到 Bar、QuoteTick、TradeTick；
- `explicit`：`IH2612,IH2703` 共 60 根；
- 所有场景 `orders=0`、`positions=0`，账户起始资金正确；
- 每次运行必须输出 `[S0-METRIC] data_load_seconds`、`[PERF]` 和 `[B1]`；
- S1 `[B1]` 与 D01/16 同口径：`total=5000000.00 CNY`、`free=5000000`、`locked=0.00 CNY`、`reserved=0`、`available=5000000`。

## 数据口径

- 1 分钟 Bar：`dx1/data/kline/fut/<YYYYMMDD>/<contract>_<YYYYMMDD>.feather`，使用 `CtpBar` 保留 `value`、`open_interest`、`vwap`；
- Tick：`ctp/tick/fut/<YYYY>/<YYYYMMDD>/<contract>_<YYYYMMDD>.csv`；`QuoteTick` 过滤空买一/卖一，`TradeTick` 用累计 `Volume` 差分且只取 `diff > 0`；
- Daily：`dx1/data/daily/fut/<YYYY-MM-DD>.feather`，事件时间固定为 `15:00 Asia/Shanghai`；日线列名是 `highestPrice` / `lowestPrice`；
- 结算价：`SettlementPrice(trade_date, contract, settle, pre_settle)`，独立于 Bar；S0 只加载和打印；
- 复权因子：按品种读取一次，`asof` 使用区间开始日（本地自然日），不按每个合约分别乘；
- `all`：S0 以 `start` 当日 `fut_basic` 的 `listDate <= day <= lastTradeDate` 为准；`main/second/main_second` 使用 `fut_contract` 的逐日角色映射，只加载对应交易日的文件；`main_second` 每个交易日同时取当日 main 和 second；
- `end` 为闭边界；loader 使用 `ts <= end_ns`，与 NT `BacktestEngine.run` 源码一致。

## 明确不做

- S0 不含订单执行；S1 只建虚拟户；S2 不含订单；S3 含订单、风控、日预算、预留。
- 暂不含：算法单/TWAP、结算 PnL、开盘前/收盘后 timer、跨日预算滚动、跨日昨仓视图。
- 验收不写单元测试，不构造行情/成交/持仓/账户；无法真实触发的分支记 `GAP`/`N/A`。
Daily 走原生 `on_bar`；NT 1.231.0 没有 `on_before` / `on_after`。

## 已知兼容处理

pandas 3.1 的 `DataFrame.values` 是只读视图，`BarDataWrangler.process()` 的 memoryview 会报
`ValueError: buffer source array is read-only`。`loaders._load_daily` 逐行调用原生
`BarDataWrangler._build_bar`，用可写数组构造 Bar，保持同一套 Bar 构造语义。