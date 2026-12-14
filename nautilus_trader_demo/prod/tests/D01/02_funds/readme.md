# D01/02_funds：虚拟户资金视图（B1／B2）

按 `docs/confirmed` 的 D11／D08，在 `D01/01_identity` 基础上**增量**实现：

- **保留（identity 已有能力）**：A1 身份（Sleeve 持有 `strategy_id` + `account_id`）、
  A2 归属（订单/成交/持仓/账户均按 StrategyId 查询并打 `归属=`）、A3 启动表述；
- **B1 原生账户装配**：回测引擎按 `AccountType.MARGIN` 创建 `MarginAccount`（`CCFX-001`），
  本户起始资金在 `add_venue(starting_balances=...)` 时注入账户余额；
- **B2 可用资金查询**：`可用 = 原生 balance_free − 未被原生接管的逐单临时预留`；
  订单受理（`OrderAccepted`）后原生已锁定保证金，临时预留随即释放，同一金额不占两次；
- **B3 提交前检查**：需求（保证金 + 费用）> 可用 → 本地拒单，不发送、不预留；默认跑
  「充足」与「不足」两个场景对照。

## 运行

```bash
cd prod/tests/D01/02_funds
/workspace/worker/env/ctp-nautilus-uv/bin/python run_funds.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_funds.py --starting-balance "20000 CNY" --verbose
```

默认加载 dx1 数据 20260106 的 IH 第 3 小合约（240 根分钟 Bar），依次运行两个场景：

- **充足**：起始资金 1,000,000 CNY，穿价买入 2 手，正常预留、受理并成交；
- **不足**：起始资金 150,000 CNY < 单笔需求 186,991，B3 拒单不发送。

`--starting-balance` 可只跑指定起始资金的单个场景。

## 文件

| 文件 | 职责 | 设计对应 |
| --- | --- | --- |
| `sleeve.py` | 资金视图：`native_free/reserved/available/reserve/release` | B2（D08） |
| `strategy.py` | 执行代理：装配检查、提交前估算与预留、受理后交接；B3 检查拒单；保留 A2 归属日志与视图 | B1／B2／B3 + A2 |
| `loader.py` | dx1 单日单合约分钟数据 → `CtpBar`（同 `01_identity`） | — |
| `run_funds.py` | 充足／不足两个场景的装配与 B1／B2／B3 对照输出 | B1／B3 |

## 关键口径

- **Sleeve 关联**：`Sleeve` 同时持有本户 `strategy_id` 与 `account_id`——虚拟户与策略
  一一对应，资金视图、预留与订单/成交/持仓归属都挂在同一 StrategyId 上（D11／D02）。
- **B1 起始资金**：来自本户获配资金，写入 `AccountBalance(total/free)`，不是真实账户余额复制；
  `MarginAccount` 只负责余额、保证金（`margin_init/maint`）、手续费与 PnL 的原生计算与记录。
- **B2 预留需求**：开仓 = `calculate_margin_init()` + `calculate_commission()`（均走 NT 原生模型，费用按 taker 保守估算）；平仓 = fee。
  预留只存在于"本地检查通过 → 原生受理"之间，不构成第二套账务。
- **B3 检查与预留连续**：先查全户可用（全合约共享一个资金池），不足则拒单且不预留；
  通过则在同一函数内立即预留再发送，避免连续发单时重复使用同一份可用资金。
- **交接**：受理时 `AccountsManager` 已锁定保证金（`free` 减少、`locked` 增加），
  本地临时预留释放；订单终态兜底释放。
- **不做强平**：NT 的 `MarginAccount` 没有 margin call／强平逻辑，原生 `RiskEngine` 对
  margin account 直接提前返回；保证金不足在本回测里表现为 B3 本地检查拒绝新单，
  不会平掉已有持仓。强平是 Live 柜台／风控系统的职责。

## 默认输出

```text
[scene] 充足：起始资金 1000000 CNY，下单 2 手
[load] 20260106 IH2603.CCFX 240 bars
[B1] 虚拟户 VH-B1B2 账户 CCFX-001 type=MARGIN total=1000000.00 CNY free=1000000 locked=0.00 CNY reserved=0 available=1000000
[B2] 预留前 free=1000000 reserved=0 available=1000000 需求=186991 (margin=186948.00 CNY fee=43)
[B2] 预留后 free=1000000 reserved=186991 available=813009
[B2] 受理后 free=813052 locked=186948.00 CNY reserved=0 available=813052
[VH-B1B2] 本户成交 IH2603.CCFX BUY 2 @ 3115.4 cid=O-...-B1B2-1 归属=VH-B1B2
订单终结 O-...-B1B2-1 FILLED filled=2 avg_px=3115.4 归属=VH-B1B2
[VH-B1B2] 本户订单 O-...-B1B2-1 BUY FILLED 成交 2 @ 3115.4 归属=VH-B1B2
[VH-B1B2] 本户持仓 IH2603.CCFX LONG 2 @ 3115.4 归属=VH-B1B2
[VH-B1B2] 本户账户 CCFX-001 总余额=999957.01 CNY 可用=813033.01
[B1] 虚拟户 VH-B1B2 账户 CCFX-001 type=MARGIN total=999957.01 CNY free=813033.01 locked=186924.00 CNY 维持保证金=186924.00 CNY
[B2] 期末 reserved=0 available=813033.01（free − reserved = 813033.01）
[A2] 本户订单 1 笔、持仓 1 笔、成交 1 笔
[A2] 本户订单 O-...-B1B2-1 BUY FILLED 成交 2 @ 3115.4 归属=VH-B1B2
[A2] 本户持仓 IH2603.CCFX LONG 2 @ 3115.4 归属=VH-B1B2

[scene] 不足：起始资金 150000 CNY，下单 2 手
[load] 20260106 IH2603.CCFX 240 bars
[B1] 虚拟户 VH-B1B2 账户 CCFX-001 type=MARGIN total=150000.00 CNY free=150000 locked=0.00 CNY reserved=0 available=150000
[B2] 预留前 free=150000 reserved=0 available=150000 需求=186991 (margin=186948.00 CNY fee=43)
[B3] 拒单 O-...-B1B2-1 需求=186991 > 可用=150000，不发送（reserved 未增加）
[VH-B1B2] 本户账户 CCFX-001 总余额=150000.00 CNY 可用=150000
[B1] 虚拟户 VH-B1B2 账户 CCFX-001 type=MARGIN total=150000.00 CNY free=150000 locked=0.00 CNY 维持保证金=0.00 CNY
[B2] 期末 reserved=0 available=150000（free − reserved = 150000）
[A2] 本户订单 0 笔、持仓 0 笔、成交 0 笔
```

说明：受理后 `free` 正好减少初始保证金（1,000,000 − 186,948），fee 在成交时从余额扣除；
期末 `locked` / 维持保证金按成交价重算为 186,924.00。不足场景无成交，账户保持 150,000 不变。

## 边界

1. 单笔订单场景（充足／不足各一次），不覆盖部分成交的预留推进（B4）、多单并发超发场景；
2. 保证金与费用取 dx1 的股指口径（`margin_init=0.10`、`taker_fee=0.000023`，估算按 taker），
   未按交易所费率表校准；CTP 开平费用需用适配器回报的 `OrderFilled.commission` 核验；
3. 本目录不写单元测试，验证方式就是运行脚本对照日志输出。