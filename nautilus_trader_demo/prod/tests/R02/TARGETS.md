# R02 目标：框架包 + 策略工作区（目标预定，未开发）

> 状态：2026-12-11 目标细化，待确认后另立验收标准（acpts/S0x.md），验收通过再开发。
> R02 已完整继承 R01：`diff -r R01 R02` 一致（仅去除 `__pycache__`）；冒烟 `s0_bar`（0/0/0）、`s3_ema`（17/17，4,998,180.67）与 R01 基线一致。
> R01 自此冻结为对照基线，后续演进只发生在 R02。

## 1. 定位

R02 把 R01 重构为"框架包 + 策略工作区"：

- **框架层**：非策略能力（数据、合约、引擎、执行面、风控、算法、报表、计时、日志）收进一个框架包，策略研究员只读；
- **策略层**：策略研究员只面对三件事——**写策略决策代码、调整参数、选择下单算法**；
- **功能等价硬门槛**：R01 的 28 个配置在 R02 重跑，订单/成交/持仓/权益/输出行逐项一致。

## 2. 分层边界（R01 模块归属）

| R01 模块 | R02 归属 | 说明 |
|---|---|---|
| `config.py` | 框架 | 平台配置不变；`strategy` 段拆为 params / algo / risk（见 §5.2，旧扁平写法兼容） |
| `instruments.py` | 框架 | 原样迁入 `kchs/` |
| `loaders.py` | 框架 | 原样迁入 `kchs/` |
| `sleeve.py` | 框架 | 原样迁入 `kchs/` |
| `budget.py` | 框架 | 原样迁入 `kchs/` |
| `strategy.py`（`SleeveStrategy`） | 框架 | 策略运行时基类；算法序列同步逻辑下沉（见 §5.1） |
| `algorithms.py` + TWAP | 框架 | 迁入 `kchs/algorithms.py`，改为算法注册表（见 §5.3） |
| `run_backtest.py`（装配/输出） | 框架 | 拆为 `kchs/runner.py`（装配+执行+结算）+ `kchs/output.py`（输出行）；入口变薄壳 |
| `strategies.py`（`EmaCrossStrategy`） | 策略 | 迁到 `strategies/ema.py`，作为基线策略，也是新策略的参照样板 |
| `configs/*.json` | 策略面 | 研究员编辑：调参、选算法 |
| `acpts/`、`readme.md` | 验收 | 继承 R01 记录作为回归基线；R02 新验收另立文档 |

## 3. 策略研究员的工作面

研究员只碰两个位置：`strategies/`（写代码）和 `configs/`（改 JSON）。

| 工作 | 载体 | 示例 |
|---|---|---|
| 写策略 | `strategies/<name>.py`，继承框架运行时基类，实现行情回调内的信号判定与目标仓位 | EMA 交叉：快慢线上/下穿 → `set_target(±N)` |
| 调参数 | `configs/<name>.json` 的 `strategy.params` 与 `strategy.risk` | `fast_period` 12→20、`trade_size` 1→5、`max_position_quantity`、`max_daily_sends`、`close_reserve` |
| 选算法 | `configs/<name>.json` 的 `strategy.algo` | `none` / `twap`（horizon 240 s、interval 60 s）/ `reprice`（wait 60 s、attempts 3、step 1 tick、offset 50 tick） |
| 选数据场景 | `configs/<name>.json` 的 `data` 段（bar / tick / daily / settlement 任选，至少一个） | 只 Bar（`data.bar`）；Bar 信号 + Tick 撮合（`data.bar` + `data.tick`）；仅 Tick；含结算价 |

数据源选择规则：schema 归框架，研究员只选择启用哪些源。启用 tick 后撮合自动切 `trade_execution=True`（Bar 仅作信号）；未启用 tick 时走 `bar_execution=True`；EMA 场景策略只订阅 Bar，tick 仅供撮合。

研究员不需要接触（框架负责）：

- **数据面**：`fut_basic`/`fut_contract`/复权因子、Bar/Tick/Daily/结算价加载、时间过滤与合约按日角色；
- **引擎面**：venue（bar/trade 执行开关）、MARGIN 账户、数据装配、dispose；
- **执行面**：`open/close/set_target/cancel_all`、限价偏移、风控顺序（F1→C3→F2→B3→F4→日预算）、预留账本；
- **算法面**：none/TWAP/reprice 生命周期（切片、超时撤单、追价、算法序列等待/放弃）；
- **观测面**：C1/C2/C3/C4/C5/D1/D2/G1 视图、`[B1]/[S1]/[ACCOUNT]/[ENGINE]/[S0]/[S0-METRIC]/[PERF]`、`--verbose`/`--report`；
- **结算面**：`settle_report`。

## 4. 目录结构草案

```text
R02/
├── kchs/                   # 框架包（策略无关，研究员只读）
│   ├── __init__.py         # 对外 API：Runtime、StrategyParams、BacktestConfig、run
│   ├── config.py           # 平台配置 + 策略段装配（兼容现行扁平 schema）
│   ├── instruments.py
│   ├── loaders.py
│   ├── sleeve.py
│   ├── budget.py
│   ├── strategy.py         # 运行时基类（SleeveStrategy：视图/执行/风控/结算/算法协作）
│   ├── algorithms.py       # 内置算法（reprice）+ 算法注册表
│   ├── runner.py           # 引擎装配 + 回测 + 结算（从 run_backtest.py 拆出）
│   └── output.py           # [REF]/[DATA]/[S0-METRIC]/[PERF]/[B1]/[S1]/[ENGINE] 输出
├── strategies/             # 策略工作区（研究员编写，新增策略=加文件）
│   └── ema.py              # EMA 基线（现 strategies.py 迁移）
├── configs/                # 28 个继承配置；研究员新增/修改
├── run_backtest.py         # 薄入口：参数解析 → kchs.runner.main()
├── acpts/                  # R01 验收记录（回归基线）+ R02 新验收
├── readme.md               # 迁移完成后更新为 R02 口径
└── TARGETS.md              # 本文档
```

包形态：目录内可导入的普通 Python 包，不发布、不装 pip 包（研究员在 R02 内开发，无外部复用需求）。

## 5. 关键机制（目标态）

### 5.1 策略接口

研究员只实现"决策"：

```python
# strategies/ema.py（示意）
class EmaCrossStrategy(kchs.Runtime):        # 框架运行时基类
    class Params(kchs.StrategyParams):       # 策略自有参数（研究员定义 schema）
        fast_period: int = 12
        slow_period: int = 26
        trade_size: Decimal = Decimal(1)

    def on_bar(self, bar):
        # 更新指标 → 判定信号 → 给出目标仓位
        self.set_target(self.target)
```

现状：`EmaCrossStrategy._sync_target`/`_algo_active` 承担"算法序列未结束则等待、序列结束仍未成交则放弃"的逻辑——这属于框架职责，R02 下沉到基类（`set_target` 内部状态机或标准 target 同步助手），研究员不再手写。策略若需不同语义可覆盖钩子。

### 5.2 配置 schema

目标态拆分（现行扁平写法保留兼容，28 个旧配置不改也能跑）：

```json
{
  "strategy": {
    "class": "ema.EmaCrossStrategy",
    "params": {"fast_period": 12, "slow_period": 26, "trade_size": "1"},
    "algo": {"name": "twap", "horizon_secs": 240, "interval_secs": 60},
    "risk": {"max_order_quantity": 35, "max_position_quantity": 65,
             "max_daily_sends": 19, "close_reserve": 2}
  }
}
```

- `class`：`文件名.类名`（相对 `strategies/`），如 `ema.EmaCrossStrategy`；`params`：策略自有参数（策略类内 `Params` 定义 schema）；`algo`：算法名与参数（框架定义校验）；`risk`：风控参数（框架定义语义，研究员可调值）。

### 5.3 算法选择

现状：`run_backtest._build_engine` 硬编码 `if algo == "twap" / "reprice"`，`config._validate` 白名单。
目标态：算法注册表 `{name: factory}`，内置 `none / twap / reprice`；参数校验由算法自身提供；研究员在 JSON 切换，不写代码。新增算法属于框架扩展面，不属于研究员工作面。

### 5.4 策略定位

现状：`run_backtest._make_strategy` 硬编码 `if kind == "ema"`。
目标态：配置直接写"文件名.类名"（如 `ema.EmaCrossStrategy`），框架用 importlib 从 `strategies/` 动态加载；研究员新增策略只加文件，不改任何共享代码。旧 `kind` 简写在迁移期保留回退映射（sleeve/ema 两项），28 个配置批量替换后删除。

## 6. 硬约束（继承性）

1. **数值一致**：28 个配置重跑，orders/fills/positions/account total 与 R01 逐项一致（基线见 R01 acpts/S03/S05/S06/S08）；
2. **输出契约**：现有标签行不消失、字段不改名（`[REF]/[DATA]/[S0-METRIC]/[PERF]/[B1]/[S1]/[VENUE]/[ENGINE]/[S0]/[ACCOUNT]/[TEARSHEET]`）；
3. **CLI 兼容**：`--config/--selection/--start/--end/--verbose/--report/--no-tearsheet` 语义不变；
4. **配置兼容**：R02-S0 阶段 28 个 JSON 原样可跑；R02-S1 起迁移为新 schema（class + params/algo/risk），迁移以数值逐项一致为门槛；
5. **规范沿用**：code.md 五条（降过度设计、简洁结构、少防御代码、不写单元测试、复用已实现与官方组件）；验收以真实回测为准。

## 7. 阶段建议（未开发）

详细验收标准见 `acpts/R02.md`（R02-S0-01 ~ R02-S3-04）。

| 阶段 | 内容 | 验收 |
|---|---|---|
| R02-S0 | 包骨架迁移：建 `kchs/` 包 + `strategies/` + 薄入口，纯搬迁零语义变化 | 28 配置全量回归，数值与输出行逐项一致 |
| R02-S1 | 策略开发面：`文件名.类名` 直指策略、params/algo/risk 拆分（kind 简写过渡后删除）、算法同步逻辑下沉、一个最小示例策略 | P1-P6 在新结构下数值一致；示例策略可跑通 |
| R02-S2 | 算法选择面：算法注册表与参数校验下放 | P2/P3/P5/P6 数值一致；算法切换仅改 JSON |
| R02-S3 | R02 验收文档 + readme 更新 | 6 标准场景复测通过 |

## 8. 已确认（2026-12-11）

1. 包名：`kchs`（2026-12-11 定名）；
2. 配置结构：拆 `params/algo/risk` 三段，R02-S0 兼容旧扁平，S1 迁移；
3. 策略接入：配置直接写"文件名.类名"（如 `ema.EmaCrossStrategy`），importlib 动态加载，不用注册表；
4. 阶段顺序：S0 纯搬迁 → S1 接口 → S2 算法 → S3 验收。