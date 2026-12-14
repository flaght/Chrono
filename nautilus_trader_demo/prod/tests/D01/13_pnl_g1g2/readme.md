# D01/13_pnl_g1g2：本户盈亏与保证金视图（G1/G2）

按 `docs/confirmed` 的 D11/D12，在 `12_risk_f3f6`（A1/A2/A3 + B1~B7 + C1~C4 + D1/D2 + E1~E5 + F1~F6）基础上**增量**实现：

- **G1 盈亏视图**：已实现／未实现盈亏查原生 `Portfolio`，按本户 `AccountId` 过滤，不自行记账；
- **G2 保证金/费用维护**：初始／维持保证金、锁定余额查原生 `Portfolio`／`Account`；
  计算本身由 `AccountsManager` 随订单／成交／持仓事件自动完成，策略侧只读。

G1/G2 没有新的业务规则，只是把此前已由原生链路维护好的事实接到视图上，因此相对 12 只改视图与文档串。

## 本轮变更（相对 12_risk_f3f6）

代码中以 `# 13 新增` / `# 13 调整` 注释标出，汇总如下：

| 文件 | 类型 | 变更点 |
| --- | --- | --- |
| `strategy.py` | 新增 | `_report_view` 追加 G1/G2 查询：`realized_pnls` / `unrealized_pnls`、`margins_init` / `margins_maint`、`balances_locked`（均按本户 `account_id`） |
| `strategy.py` | 调整 | 文档串；其余与 `12_risk_f3f6` 完全一致 |
| `run_pnl.py` | 调整 | 按目录主题命名；`TraderId` D01-014、`order_id_tag` G1G2；期末追加 `[G1]` 摘要 |
| `sleeve.py`、`budget.py`、`loader.py` | 无改动 | 与 `12_risk_f3f6` 完全一致 |

## 运行

```bash
cd prod/tests/D01/13_pnl_g1g2
/workspace/worker/env/ctp-nautilus-uv/bin/python run_pnl.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_pnl.py --verbose
```

默认加载 dx1 20260106 的 IH2602（低流动性远月），起始资金 5,000,000 CNY。

## 演示流程

1~52 根 Bar 与 12 完全相同（F3~F6 段原样保留），唯一增量是第 52 根视图里的 G1/G2 查询：

| 查询 | bar52 值 | 原生来源 |
| --- | --- | --- |
| `realized_pnls` | CNY 273,569.82 | Portfolio ← 已平仓 Position 汇总 |
| `unrealized_pnls` | CNY −50,253.33 | Portfolio ← 最新 Bar 收盘价 |
| `margins_init` | 0.00 | 无被动挂单 |
| `margins_maint` | 1,881,120.00 | AccountsManager 随持仓事件计算 |
| `balances_locked` | 1,881,120.00 | Account（= 维持保证金） |

默认输出节选：

```text
[G1] 已实现盈亏 {Currency(code='CNY', ...): Money(273569.82, CNY)}
[G1] 未实现盈亏 {Currency(code='CNY', ...): Money(-50253.33, CNY)}
[G2] 初始保证金 {InstrumentId('IH2602.CCFX'): Money(0.00, CNY)} 维持保证金 {InstrumentId('IH2602.CCFX'): Money(1881120.00, CNY)}
[G2] 锁定余额 {Currency(code='CNY', ...): Money(1881120.00, CNY)}
[B1] 虚拟户 VH-G1G2 账户 CCFX-001 type=MARGIN total=5273569.82 CNY free=3392449.82 locked=1881120.00 CNY 维持保证金=1881120.00 CNY
[G1] 期末 realized={...: Money(273569.82, CNY)} unrealized={...: Money(-143853.33, CNY)}
```

期末口径：

- `realized` 273,569.82 = 账户 `total` 5,273,569.82 − 起始资金 5,000,000；
  NT 1.231 的 `Position.realized_pnl` 已含 commission 调整，与账户余额变化一致，不重复扣费。
- 视图里的 `unrealized` −50,253.33 用 bar52 收盘价；回测结束打印的 −143,853.33 用当日最后一根
  Bar 收盘价——差异来自价格变化，不是重复入账。

## 关键口径

- **G1 只查不算**：`realized_pnls` / `unrealized_pnls` 都按本户 `account_id` 过滤；入账由
  F12 的原生订单／成交／持仓事件完成，策略不手工应用（避免同一成交入账两次）。
- **未实现盈亏的价格来源**：`PortfolioConfig.bar_updates` 默认 `True`，Portfolio 订阅
  `data.bars.*EXTERNAL` 并缓存最新 Bar 收盘价；`unrealized_pnl(instrument_id)` 未显式给价时
  按 quote → trade → bar close 取价，取不到返回 `None` 并记入 `missing_price_instruments`。
- **G2 的“维护”发生在 AccountsManager**：挂单初始保证金（`reduce_only` 不锁）、持仓维持保证金、
  成交费用与已实现盈亏入账都由它调用账户模型完成；Portfolio 只做聚合查询。
  `margins_init` 为 0 表示当前没有被动挂单，不是账户缺保证金。
- **与资金视图衔接**：`locked` 是原生占用；本户可用 = 原生 `free` − 尚未被原生接管的临时预留
  （D08）。期末 `reserved=0`，故 `available = free = 3,392,449.82`。
- **官方示例对照**：`examples/backtest/example_05_using_portfolio/strategy.py` 使用
  `portfolio.realized_pnl` / `unrealized_pnl` / `margins_init` / `margins_maint` /
  `balances_locked`；本演示用按账户的复数版本（D11 参考代码同款），语义一致。

## 文件

| 文件 | 职责 | 设计对应 |
| --- | --- | --- |
| `strategy.py` | 执行代理：前序全部能力 + G1/G2 视图 | G1/G2 + A2 |
| `budget.py` | 当日报单次数与平仓预留（与 12 一致） | F4/F5（D09） |
| `sleeve.py` | 虚拟户资金视图与预留（与 12 一致） | B1~B6 |
| `loader.py` | dx1 日数据加载（CtpBar） | — |
| `run_pnl.py` | 回测装配与期末摘要（含 G1） | A4/B1/B2 |

## 边界

1. **单户单合约**：视图按本户 `account_id` 聚合；多户、多合约与跨币种换算未演示
   （Portfolio 支持按 venue／account／币种查询，口径见 D11）。
2. **未实现盈亏依赖价格**：本演示由外部 Bar 收盘价提供；Live 若只订阅部分合约，
   未订阅合约会进入 `missing_price_instruments`，不是记账错误。
3. **`Portfolio.initialized` 不代表业务恢复完成**：只说明计算视图就绪；预留、次数等业务扩展
   的恢复属 H2／D12。
4. **不做**：`PortfolioAnalyzer` 绩效统计展开、报告导出、多户隔离（A3）、单元测试。