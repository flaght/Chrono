# F03 统一设计（定稿 v3：单入口 + JSON 驱动 + 一次性统一）

状态：定稿。替代 v2（分 S1/S2 版本）；分期实施、命令映射适配均取消，一次性完成统一并重定 v2 基线。
范围：仅 F03。

## 0. 总原则

- **唯一入口**：`run_backtest.py --config <json>`，无子命令；`strategy.class` 唯一决定策略（全类名白名单）；
- **唯一参数来源**：JSON 配置（CLI 只有 `--config`）；
- **唯一策略模板**：`UnifiedStrategy`，所有业务策略继承；
- **唯一执行面**：`set_target`（全量目标、逐腿下单、预算链、算法）；
- **唯一 universe 规格**：`products × roles`；
- **唯一装配**：`kchs/scenario.build_engine`，`liquidity_consumption` 全场景同一口径；
- **一次性统一**：不分 S1/S2、不做旧命令适配、旧配置不兼容；一次性迁移到新 schema，旧 v1 成交数字归档，统一后重定 v2 基线（EMA 的 MU-05-1 不变）。

## 1. 目标形态

```
run_backtest.py --config <json>
  │
  ├─ kchs.config.load_config + _validate（新 schema）
  ├─ class → 策略类查表（kchs.registry 机制；清单 strategies/registry.py；输出由类属性驱动）
  ├─ kchs.scenario.prepare     reference → resolve_legs → instruments → load_data → Prepared
  ├─ kchs.scenario.build_engine  venue/instruments/exec/strategy/data/排序（唯一一份）
  ├─ engine.run（config.start_ts..end_ts）
  ├─ settle/dispose
  └─ 统一加载输出 [LOAD] + 场景输出（8 类数据，标签统一）
```

| strategy.class | 策略类 | 输出风格 | 说明 |
| --- | --- | --- | --- |
| `kchs.strategy.SleeveStrategy` | SleeveStrategy | 标准回测 | 框架基线（无信号，不下单），`s2_view.json` 使用 |
| `strategies.ema.EmaCrossStrategy` | EmaCrossStrategy | 标准回测 | 业务策略（EMA 交叉） |
| `strategies.pair.pair_strategy.PairSpreadStrategy` | PairSpreadStrategy | 场景输出 | 业务策略（跨期价差） |
| `strategies.cross.cross_strategy.CrossMomentumStrategy` | CrossMomentumStrategy | 场景输出 | 业务策略（截面动量） |

三层关系：`SleeveStrategy` 是执行面基类（账户/Sleeve/结算/`set_target`），`UnifiedStrategy` 继承它作为唯一业务模板；`class=SleeveStrategy` 直接实例化基类得到空策略基线，不属于业务策略。

## 2. 入口

### 2.1 CLI

```
python run_backtest.py --config configs/s3_ema.json
python run_backtest.py --config configs/pair.json
python run_backtest.py --config configs/cross.json
```

- 只有 `--config`，没有子命令、没有其他参数；场景由 `strategy.class` 唯一决定；
- 起止时间、log_level、products/roles、starting_balance、entry_z/exit_z/lookback/quantity/decide_every/long_n/short_n、allow_missing、view、tearsheet 全部由 JSON 表达；
- 不新增统一启动头，`[R01]`/`[LOAD]` 为首行（锚点不变）；
- 退出码：配置错误/数据 FAIL/`start > end`/`explicit 无 contracts` → 非 0；正常 → 0。

### 2.2 旧入口与旧命令

- 旧入口 `run_pair.py` / `run_cross.py` / `--stage gate|bench` / 各场景 CLI 参数**全部删除**；`run_backtest.py` 重写为唯一入口，不做命令适配或映射；
- 旧配置**不兼容**：一次性迁移到新 schema（`product→products`、`selection→roles`），迁移后旧 JSON 不再可用；
- 旧 v1 成交数字（pair 13,506、cross 2,084 等）归档为历史参考，不再作为回归基线。

## 3. 配置 schema

### 3.1 universe：`products × roles`

```json
"universe": {
  "products": ["IM"],
  "roles": ["main", "second"],
  "contracts": []
}
```

| 字段 | 含义 |
| --- | --- |
| `products` | 品种标的列表（`["IH"]`、`["IM","IF","IH","IC"]`） |
| `roles` | 角色列表：`["main"]`、`["second"]`、`["main","second"]`、`["main","far"]` 等任意组合；特殊值 `["all"]` 表示全部有效合约 |
| `contracts` | 仅 `explicit` 使用：显式合约集合（`dates=None` 整段加载） |

- 不再使用 `selection` 字符串枚举（`main_second` 之类的合并命名取消），统一为角色列表；
- 单合约 = `products` 1 个 × `roles` 1 个；截面 = `products` N 个 × `roles` 1 个；套利 = 1 个品种 × 2 个角色。

### 3.2 strategy 字段

| 字段 | 适用策略 | 说明 |
| --- | --- | --- |
| `class` | 全部 | 全类名白名单：`kchs.strategy.SleeveStrategy` / `strategies.ema.EmaCrossStrategy` / `strategies.pair.pair_strategy.PairSpreadStrategy` / `strategies.cross.cross_strategy.CrossMomentumStrategy` |
| `entry_z=1.5`、`exit_z=0.5`、`lookback=240`、`quantity=1`、`decide_every=1`、`anchor="global"`、`group="mu"` | pair / cross | 场景参数 |
| `long_n=1`、`short_n=1` | cross | 多空腿数 |
| `exec_algorithm=none/twap/reprice` | 全部 | 三种策略都支持算法 |
| 其余（offsets/limits/sends/reserve/twap/reprice/view/settle_time） | 全部 | 沿用现有 `StrategyParams` |

`data.allow_missing=false` 替代 `--allow-missing`；顶层 `tearsheet=true` 替代 `--no-tearsheet`。
`[R01] product=` 字段名保留，值为 `','.join(products)`（单品种输出逐字不变）。

### 3.3 配置参考

**pair**（`configs/pair.json`）：

```json
{
  "version": "F03-pair",
  "trader_id": "F03-PAIR",
  "log_level": "INFO",
  "start": "20250102",
  "end": "20261202",
  "tearsheet": false,
  "universe": {"products": ["IM"], "roles": ["main", "second"]},
  "reference": {
    "basic_path": "/workspace/data/temp_bomber1/ctp/role/fut_basic.feather",
    "structure_path": "/workspace/data/temp_bomber1/ctp/role/fut_contract.feather",
    "adjustment_path": "/workspace/data/temp_bomber1/ctp/role/fut_adjustment_factors.feather"
  },
  "data": {
    "bar": {"path": "/workspace/data/temp_bomber1/dx1/data/kline/fut", "bar_spec": "1-MINUTE-LAST"},
    "settlement": {"path": "/workspace/data/temp_bomber1/dx1/data/daily/fut"},
    "allow_missing": false
  },
  "account": {"account_id": "CCFX-001", "starting_balance": "5000000 CNY"},
  "strategy": {
    "class": "strategies.pair.pair_strategy.PairSpreadStrategy",
    "group": "pair",
    "entry_z": 1.5,
    "exit_z": 0.5,
    "lookback": 240,
    "quantity": 2,
    "decide_every": 1,
    "anchor": "global",
    "exec_algorithm": "none",
    "fill_trade_offset": 2,
    "max_order_quantity": 20,
    "max_position_quantity": 40,
    "max_daily_sends": 120,
    "close_reserve": 2,
    "settle_time": "15:05"
  }
}
```

**cross**（`configs/cross.json`）：

```json
{
  "version": "F03-cross",
  "trader_id": "F03-CROSS",
  "log_level": "INFO",
  "start": "20250102",
  "end": "20261202",
  "tearsheet": false,
  "universe": {"products": ["IM", "IF", "IH", "IC"], "roles": ["main"]},
  "reference": { "...同 pair..." },
  "data": {
    "bar": {"path": "/workspace/data/temp_bomber1/dx1/data/kline/fut", "bar_spec": "1-MINUTE-LAST"},
    "settlement": {"path": "/workspace/data/temp_bomber1/dx1/data/daily/fut"},
    "allow_missing": false
  },
  "account": {"account_id": "CCFX-001", "starting_balance": "5000000 CNY"},
  "strategy": {
    "class": "strategies.cross.cross_strategy.CrossMomentumStrategy",
    "group": "cross",
    "lookback": 240,
    "quantity": 1,
    "decide_every": 60,
    "long_n": 1,
    "short_n": 1,
    "anchor": "global",
    "exec_algorithm": "none",
    "fill_trade_offset": 2,
    "max_order_quantity": 20,
    "max_position_quantity": 40,
    "max_daily_sends": 20,
    "close_reserve": 4,
    "settle_time": "15:05"
  }
}
```

**ema**（`configs/s3_ema.json`）：`"class": "strategies.ema.EmaCrossStrategy"`、`products ["IH"]`、`roles ["main"]`、`fast_period=12`、`slow_period=26`、`trade_size="1"`、`view=true`、`max_daily_sends=100`、`close_reserve=0`、`tearsheet=true`。

衍生配置：`pair_e5.json` / `pair_e10.json`（decide_every）、`cross_e10.json`、`pair_tick.json` / `cross_tick.json`（data.tick）、`s0_all.json`（roles ["all"]）、`tmp/*_missing.json`（allow_missing=true）。

预算参数依据（统一执行面实测）：pair 29.4 单/日、峰值 100 单/日 → 120/2；cross every=60 峰值 12 单/日 → 20/4，every=10 峰值 38 单/日（p99=32）→ 48/4；以 `denied=0` 为准。

### 3.4 配置迁移（一次性，不保留兼容解析）

| 旧字段 | 新字段 | 迁移规则 |
| --- | --- | --- |
| `universe.product: "IH"` | `universe.products` | `["IH"]` |
| `universe.selection: "main"` | `universe.roles` | `["main"]` |
| `selection: "second"` | `roles` | `["second"]` |
| `selection: "main_second"` | `roles` | `["main", "second"]` |
| `selection: "all"` | `roles` | `["all"]` |
| `selection: "explicit"` | `contracts` | 显式合约列表；`roles` 留空 |
| `strategy.kind` | `strategy.class` | 全类名（4 条白名单）；无 strategy 键默认 `kchs.strategy.SleeveStrategy` |
| CLI `--decide-every/--lookback/...` | `strategy.*` | 写入配置字段 |
| CLI `--allow-missing` | `data.allow_missing` | `true/false` |
| CLI `--no-tearsheet` | 顶层 `tearsheet` | `false` |
| `--report` | `strategy.view` | 已有字段 |

全部 `configs/*.json`（40）+ `tmp/*.json`（2）由一次性脚本完成改写，脚本不保留；`load_config` 只认新 schema，不再读取 `product/selection`。

### 3.5 校验（三级分工）

- `_validate`（通用）：`strategy.class` 由 `kchs.registry.resolve` 查表校验（清单在 `strategies/registry.py`，未注册即报错含候选）；`roles` 非空且角色合法；`products` 非空去重；`exec_algorithm` 对所有策略生效（TWAP horizon ≥ interval 等沿用）；
- `cls.check_params(config)`（策略级，启动期、prepare 前）：`lookback > 0`、`quantity > 0`、`decide_every > 0`、`long_n/short_n > 0`、EMA `fast < slow`、cross `adjustment_path` 必填等；
- `cls.check_legs(day_legs, config)`（场景级，`prepare` 内）：pair 每交易日恰好 2 腿；cross 品种数 ≥ 2；EMA/backtest 单合约 1 腿。

## 4. 策略模板（UnifiedStrategy）

### 4.1 继承树（无例外）

```
nautilus Strategy
└── SleeveStrategy            kchs/strategy.py   执行面基类（账户/Sleeve/结算/set_target/_submit）
    └── UnifiedStrategy       kchs/strategy.py   唯一业务模板（原 MultiContractStrategy 改名）
        ├── EmaCrossStrategy          frame_driven=False（直连 on_bar）
        ├── PairSpreadStrategy        四步帧链路
        └── CrossMomentumStrategy     四步帧链路
```

`UnifiedStrategy` 的 `frame_driven: bool = True`：

- `on_start`：`super()` 后仅当 `frame_driven` 建 `FrameGate` 并输出 `[MU] group/every/anchor`；
- `on_bar`：`super()` 后仅当 `frame_driven` 执行 `gate.feed → _on_frame`；每个策略类一律显式实现 `on_bar` 并首句 `super().on_bar(bar)`（结构统一、bar 通道可见）；
- `on_stop`：仅当 `frame_driven` 做 gate flush、`[GATE]` 汇总；`[EXEC]` 汇总所有策略都输出。

EMA 只加 `frame_driven=False`，`on_start/on_bar/on_stop` 的 `super()` 链路与现有日志逐字一致（MU-05-1 不变）。

### 4.2 模板契约

1. 业务策略一律继承 `UnifiedStrategy`；
2. 所有策略显式实现 `on_bar(bar)`，首句 `super().on_bar(bar)`（bar 统一入口在策略层可见；缓存/门控/帧回调在 kchs）；帧驱动策略再实现 4 钩子：`active_legs / update / is_force / signal`，直连策略在 `super()` 后写信号逻辑；
3. 禁止子类下单（不出现 `submit_order`/`order_factory`）；
4. 配置为 `frozen dataclass`；
5. `signal` 返回全量目标 `{instrument_id: 净持仓}`（含 0）；
6. 类属性（入口零分支的唯一开关）：`stage`（`[PERF]` 标签）、`full_output`（是否输出 `[DATA]/[ACCOUNT]/[S1]/[ENGINE]/[S0]` 全量）、`needs_bar`（`stats_tag`/`data_mode` 两个未接线钩子已删，统计前缀归 `report_stats` 内部）；
7. 类方法：`check_params(config)`（启动期、prepare 前）、`check_legs(day_legs, config)`（prepare 内）、`from_config(config, prepared)`（统一构造）；实例方法 `report_stats(engine)`（`[PAIR]/[CROSS]/[EMA]` 统计）；
8. 新增策略 = `strategies/registry.py` 清单加一个类 + 配置写全类名，入口/装配/校验零修改（白名单唯一扩展点）；机制（`register/resolve`）在 `kchs/registry.py`，kchs 不 import 业务策略。

### 4.3 唯一执行面

```python
# UnifiedStrategy._on_frame
targets = self.signal(frame)
for instrument_id, target in targets.items():
    self.set_target(target, instrument_id=instrument_id)   # 逐腿，与单合约同一套逻辑
```

| 环节 | 行为（三策略一致） |
| --- | --- |
| 目标/差额 | `[E1]/[E2]` 每腿；在途未清零 `[E3]` 等待 |
| 反手 | `[E4]` 同轮两腿：先平腿（reduce_only、绑 position）再开腿（|target|、非 reduce）；`target=0` 走单腿平仓路径 |
| 平仓 | `[C2]/[C3]` 在途/可平 |
| 占用 | `[F2]` 持仓+在途+本次 |
| 预算/资金 | `[B7]/[B2]/[F4]/[F6]` 估算/预留/当日发送/拒单；逐腿共享同一 `DailyBudget` 与 `Sleeve` |
| 算法 | `exec_algorithm=twap/reprice` 逐腿注册；主单不占临时预留，子单成交结算 |
| 成交/终态 | `[B4]/[B5]` 推进/释放 |
| 汇总 | `[EXEC]` decisions/submitted/fills/terminal/denied/orders |

配套：删除 `_execute/_legacy_submit`（约 100 行）；计数下沉（`submitted` 在 `_submit`、`denied` 在 `_deny_order`、`fills/terminal` 在 `on_order_event`）；`[PAIR] same_ts_event_batches` 改为"同帧提交 ≥2 腿的批次"；`GateProbeStrategy` 删除。

## 5. universe（resolve_legs 的作用）

`resolve_legs` 把"配置里的 universe 规格"解析为"运行期可用的逐日腿集合"，是加载前唯一的 universe 解析入口：

```
resolve_legs(config, structure, start_day, end_day)
  -> (day_legs: list[ProductLegs],  dates: dict[str, list[date]] | None)
```

| 返回值 | 作用 |
| --- | --- |
| `day_legs` | 每个交易日的 `ProductLegs`（当日应到齐的腿、角色映射）；模板 `active_legs` 与 FrameGate 依此判断齐备；换月日腿集合随之变化 |
| `dates` | 每个合约需要加载的日期范围；`None` 表示整段加载（all/explicit） |

三种形态同一套规则：

| 规格 | 解析 | dates |
| --- | --- | --- |
| `products × roles`（main/second/main_second/far/recent 组合） | `series_multi` 逐日角色 | 按 (合约, 交易日) 派生 |
| `roles=["all"]` | start 日全部有效合约，每日固定集合 | `None`（整段） |
| `contracts` 非空（explicit） | 显式集合 | `None`（整段） |

**截面动量定义**（`strategy.class="strategies.cross.cross_strategy.CrossMomentumStrategy"`）：`products=["IM","IF","IH","IC"]`、`roles=["main"]`，即每个品种每日的主力合约（逐日换月）构成截面标的；每 `decide_every` 桶按 `lookback` 计算各品种复权收益并排序，做多前 `long_n`、做空后 `short_n`（目标 ±`quantity`）；15:00 换月桶强制处理 stale 腿。复权只在信号层（价格乘数），撮合/账务用原始价格。

## 6. 引擎装配（build_engine）

```
build_engine(config, bundle, instruments, strategy, *,
             exec_algorithms: tuple = (),
             run_window: tuple[int, int] | None = None) -> BacktestEngine
```

| 项 | 固定值（全场景一致） |
| --- | --- |
| `bar_execution` | `bool(bundle.bars) and not (bundle.quotes or bundle.trades)` |
| `trade_execution` | `bool(bundle.quotes or bundle.trades)` |
| `liquidity_consumption` | **= `bar_execution`**（无参数、无场景差异） |
| `oms_type/account_type` | `NETTING` / `MARGIN`，`default_leverage=1` |
| `add_data(validate)` | 显式 `True` |
| `add_data(sort)` | `False`；全部加完后 `engine.sort_data()` 一次 |
| exec algorithm | 按 `exec_algorithms` 顺序注册（TWAP / LIMIT-REPRICE） |
| run | `engine.run(start=config.start_ts, end=config.end_ts)` |
| 输出 | `[VENUE] bar_execution/trade_execution/liquidity_consumption`（全场景统一） |

`liquidity_consumption` 是 NT 的 **venue 级**参数（`add_venue`），不支持按合约单独设置；多合约时同一规则对每个合约的撮合生效，与单合约完全一致。`bar_execution` 模式下即 True（与 R02 单品种一致），tick 模式下为 False。

排序实测（`tmp/bench_sort.py`，5 次中位数）：pair 173.6→**40.6ms**（4.3×）；cross 1,249.5→**96.1ms**（13×）。依据 NT `engine.pyx:783-892`（`sort=True` 每次重排累积流）与 `1253-1260`（`sort_data` 一次全序）。

## 7. 加载编排与统一 [LOAD]

```
prepare(config) -> Prepared {config, day_legs, dates, instruments, bundle, timings, expected_bars}
finish(strategy, engine, config)   # settlements 非空时 settle_report；engine.dispose()
```

- 顺序：`_validate` 复跑（含 `start <= end`）→ reference → `resolve_legs` → instruments → `load_data` → `expected_bars = 240 × Σ腿数`；
- **统一加载输出**（一个函数、一个标签，字段按场景参数裁剪）：

```
[LOAD] days=460 contracts=9 bars=220800 expected=220800 ok=True bar=..s universe=..s factors=- data_total=..s
```

| 字段 | 规则 |
| --- | --- |
| `days/contracts/bars/expected/ok` | 全部场景 |
| `bar/universe/data_total` | 全部场景 |
| `factors` | 有复权因子时输出耗时（cross），无则 `-` |
| `settlement` | 有结算价时输出计数 |

- `[S0-METRIC]` 取消，其字段并入 `[LOAD]`；`[VENUE]` 由 `build_engine` 统一输出；
- `prepare` 不打印，`[LOAD]` 在 prepare 返回后由统一输出函数打印；`allow_missing` 只影响 `ok` 判定。

## 8. 输出契约（8 类）

| # | 类别 | 内容 | 统一方式 |
| --- | --- | --- | --- |
| 1 | 配置/参考 | `[R01]/[REF]/[ADJ]` | 标准回测输出；场景不输出 |
| 2 | 加载 | `[LOAD]` + `[VENUE]` | **全场景统一**（§7、§6） |
| 3 | 门控 | `[MU]` 头、`[GATE]` 汇总+逐日 legs | 帧驱动策略统一；EMA 无门控 |
| 4 | 执行过程 | 决策 + `[B1]/[S0]` + `[E1-E4]` + `[C2-C3]` + `[F2]` + `[B2]/[B7]/[F4]/[F6]` + `[B4]/[B5]` | **执行面统一后全策略一致**（无分期） |
| 5 | 执行汇总 | `[EXEC]` | 全策略 |
| 6 | 统计 | `[PAIR]` spread/roll/decision、`[CROSS]` 汇总、`[EMA]` cross | 策略类 `report_stats(engine)` |
| 7 | 期末 | `[SETTLE]`、`[DATA]/[ACCOUNT]/[S1]/[ENGINE]/[S0]` | 标准回测全量；场景仅 `[SETTLE]` |
| 8 | 性能 | `[PERF]`（`stage` 类属性）、`[TEARSHEET]`、`[BENCH]`（工具） | 策略类 `full_output/stage` |

- 三场景文本格式不强行合并，但加载与执行过程采用同一套标签与字段；
- `[BENCH]` 属于 `tools/bench_gate.py`，输出格式不变。

## 9. 实施与验收（一次性）

### 9.1 实施

入口 `run_backtest.py`（`--config` + `strategy.class` 注册表查表 + 类属性驱动，无 kind 分支）→ `kchs/registry.py`（机制）+ `strategies/registry.py`（4 类清单）→ 删除 `run_pair.py`/`run_cross.py` 与 `kchs/runner.py`（`run_backtest.py` 重写为唯一入口）→ `kchs/scenario.py`（prepare/build_engine/finish/[LOAD]）→ `UnifiedStrategy` 改名 + `frame_driven` + 唯一执行面（删 `_execute/_legacy_submit`）→ `resolve_legs`（products×roles）→ config schema（products/roles、场景字段）→ configs 迁移与新配置 → `tools/bench_gate.py`。

### 9.2 验收

| # | 项 | 标准 |
| --- | --- | --- |
| 1 | 确定性 | pair / cross / ema 各跑两次，输出数字逐项一致 |
| 2 | 加载结构 | `[LOAD] days=460 contracts=9 bars=220800 expected=220800 ok=True`（pair）；`contracts=36 bars=441600`（cross）；`days=1 contracts=1 bars=240 expected=240 ok=True`（ema） |
| 3 | 门控 | `[GATE] batches=complete=110,400 incomplete=0 duplicates=0`（pair/cross） |
| 4 | **pair 全量** | ① `run_backtest.py --config configs/pair.json` 跑通；② 输出完整：`[LOAD]/[MU]/[GATE]/[PAIR]/[EXEC]/[SETTLE]/[PERF]`；③ `[EXEC] denied=0`、decisions/submitted/fills/terminal 与 orders 自洽；④ `[PAIR]` 统计齐全：spread n/mean/min/max、rolls、same_ts_event_batches、forced_closes；⑤ `[SETTLE]` 逐腿 settle/qty/avg/盯市/合计/权益；⑥ 执行过程日志（`[E1-E4]/[C2-C3]/[F2]/[B2]/[B7]/[F4]/[F6]/[B4]/[B5]`）与 EMA 同口径 |
| 5 | **cross 全量** | ① `run_backtest.py --config configs/cross.json` 跑通；② 输出完整：`[LOAD]`（含 factors）/`[MU]/[GATE]/[CROSS]/[EXEC]/[SETTLE]/[PERF]`；③ `[EXEC] denied=0`、计数自洽；④ `[CROSS]` 字段齐全：decisions/submitted/filled/rolls/realized/unrealized/total/open_positions；⑤ 换月桶行为与期末 `[SETTLE]` 逐腿核对；⑥ 执行过程日志（`[E1-E4]/[C2-C3]/[F2]/[B2]/[B7]/[F4]/[F6]/[B4]/[B5]`）与 EMA 同口径 |
| 6 | **EMA 全量** | ① `run_backtest.py --config configs/s3_ema.json` 跑通；② `[R01]/[REF]/[ADJ]/[DATA]/[ACCOUNT]/[S1]/[ENGINE]/[S0]` 输出完整；③ `[EXEC]` 出现且 `submitted=orders=17`、`fills` 与 `[S1] fills` 一致、`denied=0`；④ 执行过程日志（`[E1-E4]/[B2]/[B7]/[F4]/[B4]/[B5]`）与场景策略同口径；⑤ tearsheet 生成 `reports/R01-S3-ema.html`；⑥ MU-05-1 数字不变：`orders=17 positions=1 total=4,998,180.67 free=4,916,670.67 locked=81,510.00` |
| 7 | v2 冻结 | pair（every=1）、cross（every=60）首次运行的 `[EXEC]/[PAIR]/[CROSS]/[SETTLE]/[PERF]` 写入 `01_mu.md` 作为 v2 锁点 |
| 8 | 旧值归档 | v1 成交/权益数字标注"历史参考（差额语义 + liquidity=False）"，不再回归 |
| 9 | 性能 | 三策略 × {bar, bar+tick} 的加载/运行时间不超过 §9.3 阈值 |

归因说明：一次性统一下旧成交数字必然变化；重构正确性由 #2~#6 的结构、三策略全量输出保证，v2 数字以首次运行冻结。

### 9.3 性能基线（v2 实测，2026-12-13）

采集时间 2026-12-13，单次运行（非多次取中位），当前容器环境；原始日志 `tmp/run_*.log`。

| 策略 | 数据场景 | 数据量 | 加载 s | 运行 s | wall s |
| --- | --- | --- | --- | --- | --- |
| ema | bar | 1 天 240 bars | 0.010 | 0.041 | 0.52 |
| ema | bar+tick | +22,750 quotes / 13,702 trades | 0.321 | 0.309 | 1.19 |
| pair | bar | 460 天 220,800 bars | 8.736 | 242.381 | 251.5 |
| pair | bar+tick | +198,827 quotes / 181,052 trades | 3.120 | 2.870 | 6.48 |
| cross | bar | 460 天 441,600 bars | 15.895 | 25.318 | 41.8 |
| cross | bar+tick | +406,131 quotes / 343,535 trades | 6.138 | 5.475 | 12.48 |

口径：

- 加载 = `[PERF] data_total`（含 reference/universe/bar/tick；EMA 的 reference≈0.10s/factor≈0.04s 单列未计入）；运行 = `[PERF] run`；wall = `[PERF] total`；
- bar 覆盖 2025-01-02–2026-12-02（460 天）；tick 数据仅覆盖 2026-11-26–12-01（4 天，合约随当日腿：pair `IM2612+IM2703`、cross `IC/IF/IH/IM2612`），bar+tick 不是 460 天全量 tick；
- EMA 为单日（2026-11-26 09:30–15:00）；pair/cross 的 bar 场景为 460 天全量。

观察：

- pair bar 的 `run=242.4s` 占 wall 96%，是唯一重项（110,400 帧决策 + 门控 + bar 撮合）；二次运行 244.5s，波动 <1%；
- bar+tick 场景因撮合切换为 tick（仅 4 天数据）且 tick 量小，pair 242.4→2.9s、cross 25.3→5.5s；
- 加载随合约数增长：cross（36 合约 441.6k bars）15.9s、pair（9 合约 220.8k bars）8.7s；EMA 亚秒级；
- 门控微基准（`tools/bench_gate.py`）：233,732 bars/s、4.28μs/bar、8.56μs/桶，达 MU-07-4 阈值。

阈值（初步建议，v2 冻结后按基线 ×1.1 确认）：

| 项 | 阈值 |
| --- | --- |
| 加载（bar） | < 20s |
| 加载（bar+tick） | < 25s |
| 运行 pair（bar） | < 260s |
| 运行 cross（bar） | < 30s |
| 运行（bar+tick） | < 20s |
| 运行 EMA | < 1s |

调优方向（仅 pair bar）：帧内决策开销（110,400 次 signature/gate 检查）、`[B1]` 日志、预算链调用；不改变语义，只做热点剖析（cProfile）后定点优化。

### 9.4 `01_mu.md` 同步清单

| 位置 | 变更 |
| --- | --- |
| §5 命令 | 全部改为 `run_backtest.py --config <json>`；bench 改 `tools/bench_gate.py` |
| 结构描述 | 三入口 → 唯一入口 `run_backtest.py` |
| MU-01-2 | `[GATE] 110,400` 保持；执行命令改 `configs/pair.json` |
| MU-02-1 | `MultiContractStrategy` → `UnifiedStrategy` |
| MU-02-3 | 入口层偏离 R02（唯一入口）；差异面重写 |
| MU-02-4 | `denied=0` 依赖预算参数 120/2、20/4（every=10 为 48/4） |
| MU-03-1 | 三档改为 `pair.json/pair_e5.json/pair_e10.json` |
| MU-04-1/04-2 | 数字随 v2 重定 |
| MU-05-1 | 命令改 `run_backtest.py --config configs/s3_ema.json`；数字不变 |
| MU-07-3 | `--stage bench` → `tools/bench_gate.py` |
| 输出说明 | `[S0-METRIC]` 取消，并入 `[LOAD]`；`[VENUE]` 全场景输出 |

## 10. 红线

1. 入口唯一 `run_backtest.py --config`，无子命令；旧入口删除、不做命令适配；**旧配置不兼容，一次性迁移到新 schema**。
2. 业务策略全部继承 `UnifiedStrategy`；执行面唯一 `set_target`（逐腿、全量目标、预算链、算法、跨零两轮）。
3. `liquidity_consumption = bar_execution` 固定，无参数、无场景差异（NT venue 级）。
4. `sort=False` 后必须调用 `sort_data()`。
5. `all/explicit` 的 `dates=None` 整段加载语义保持。
6. `[LOAD]` 统一输出；`[R01]`/`[LOAD]` 为首行，不新增启动头。
7. v1 成交数字归档，统一后以 v2 基线回归；EMA 的 MU-05-1 不变。

## 11. 文件级改动清单

| 文件 | 改动 |
| --- | --- |
| `run_backtest.py` | 重写（唯一入口：`--config`；`strategy.class` → `resolve` 查表 → `check_params/from_config/report_stats/full_output/stage` 类驱动；原旧入口改写） |
| `kchs/registry.py` | 新增（注册表机制：`register/resolve`，不感知业务策略） |
| `strategies/registry.py` | 新增（清单：向 kchs.registry 注册 4 类 FQCN；未注册报错含候选） |
| `run_pair.py` / `run_cross.py` | 删除 |
| `kchs/scenario.py` | 新增（prepare/build_engine/finish/统一 `[LOAD]`） |
| `kchs/runner.py` | 删除 |
| `kchs/strategy.py` | `UnifiedStrategy/UnifiedConfig` 改名；`frame_driven`；删 `_execute/_legacy_submit`；计数下沉 |
| `kchs/instruments.py` | `resolve_legs`（products×roles）；`resolve_universe` 删除 |
| `kchs/config.py` | `products/roles`、场景字段、`allow_missing`、`tearsheet`、`_validate`（只认新 schema） |
| `kchs/output.py` | 删除 `print_load_metric`（并入 `[LOAD]`）；`[R01]` 用 products 拼接 |
| `strategies/ema.py` | 继承 `UnifiedStrategy`，`frame_driven=False` |
| `strategies/pair/*`、`strategies/cross/*` | 改名导入；删除 GateProbe |
| `configs/*.json` + `tmp/*.json` | `products/roles` 迁移；场景字段；新增 `pair_e5/pair_e10/cross_e10/s0_all` |
| `tools/bench_gate.py` | 新增（门控微基准） |
| `tools/make_missing_day.py` | 命令字符串改 `run_backtest.py` |
| `acpts/01_mu.md` | §9.4 全部同步 |

## 12. 变更记录

- 2026-12-13：入口文件改名：`run_f03.py` → `run_backtest.py`（沿用 R02 入口命名；原旧入口重写，`run_pair/run_cross/runner` 保持删除）。
- 2026-12-13：registry 分层：机制入 `kchs/registry.py`（`register/resolve`），4 类清单留 `strategies/registry.py`，依赖方向 strategies → kchs。
- 2026-12-13：入口改造：`strategy.kind` → `strategy.class` 全类名白名单（`kchs.registry` + `strategies/registry.py`），入口/校验/输出全部类驱动（`check_params/check_legs/from_config/report_stats/full_output/stage`）；`frames.py` 补原生对照证据（MU-06-2 方案 A）。
- 2026-12-14：执行面 v3.1：`set_target` 反手改**同轮两腿**（平腿 reduce_only + 开腿 `abs(target)`，`target=0` 归单腿平仓），废除"下一轮再开"跨轮语义；§4.3 表更新；EMA/pair/cross/bollinger 四套重锚（数字见 `acpts/01_mu.md` v3 行；pair 零变化证明非反手路径无副作用）；`kchs` 内 pdb 断点改 `F04_PDB` 环境变量门控。
- 2026-12-14：复权数据默认加载（v3.2）：`prepare` 不再按 `data_mode`/`strategy.adjust` 分支，段乘数与品种累计因子在有 `adjustment_path` 时一律加载；`set_adjustment_factors` 收敛为 run_backtest 入口单点注入；`data_mode` 类属性退役。六套配置回归锚点全等（EMA 21/159、cross 2,084、csm 16/38、pair 13,506、s0_explicit/s0_all 由崩溃转通过——loader 锚点改为“表中最新有因子合约”）。
- 2026-12-13：定稿 v3。单入口 + JSON 驱动；`selection` → `roles` 列表；`resolve_legs` 统一 universe；`liquidity_consumption` 固定 `bar_execution`；加载统一 `[LOAD]`；取消 S1/S2 分期与命令映射适配；旧配置不兼容（一次性迁移）；验收加入 EMA 全量项；新增 §9.3 性能基线（3 策略 × bar/bar+tick，加载+运行+wall，阈值待调优）；一次性统一并重定 v2 基线。
