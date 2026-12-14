# D01/05_funds_b7：需求估算（B7）

按 `docs/confirmed` 的 D08（规则 2、L106）在 `04_funds_b5b6`（A1/A2/A3 + B1/B2/B3 + B4 + B5/B6）基础上**增量**实现：

- **保留**：归属视图（A1/A2）、资金视图（B1/B2）、检查+预留（B3）、预留推进（B4）、终态释放与幂等（B5/B6）；
- **新增 B7 需求估算**：提交前把订单的资金需求算成一个统一口径的数，供 B3 检查、B2 预留：
  - **开仓 = 初始保证金 + 费用**（均走 NT 原生：`calculate_margin_init` + `calculate_commission`）；
  - **平仓（`reduce_only`）= 仅费用**（不新增保证金；NT 原生对 reduce_only 挂单同样不锁，见下）；
  - **币种统一**：需求金额必须先统一到本户计量币，不能直接相加不同币种的 Money（D08）。

## 本轮变更（相对 04_funds_b5b6）

代码中以 `# 05 新增` / `# 05 调整` 注释标出，汇总如下：

| 文件 | 类型 | 变更点 |
| --- | --- | --- |
| `strategy.py` | 新增 | `_estimate()` 估算入口（开仓/平仓两口径 + 币种统一校验）；`close_*` 配置 3 项；第 6 根 Bar 平仓分支；`[B7]` 估算日志 |
| `strategy.py` | 调整 | `_submit` 增加 `reduce_only` 参数、按开平选 BUY/SELL、订单带 `reduce_only`；`VIEW_AFTER_BARS` 5 → 7 |
| `run_funds.py` | 调整 | `TraderId` D01-005 → D01-006；`order_id_tag` B5B6 → B7；文档串；装配未变 |
| `sleeve.py`、`loader.py` | 无改动 | 与 `04_funds_b5b6` 完全一致 |

## 运行

```bash
cd prod/tests/D01/05_funds_b7
/workspace/worker/env/ctp-nautilus-uv/bin/python run_funds.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_funds.py --quantity 50 --verbose
```

默认加载 dx1 20260106 的 IH2602（低流动性远月），起始资金 5,000,000 CNY。同一虚拟户三笔订单：

1. 第 1 根 Bar：BUY 30 穿价开仓 → 分 12 + 18 手成交（B4 保留）；
2. 第 2 根 Bar：BUY 5 远价挂单 → 第 4 根 Bar 撤单（B5 保留）；
3. 第 6 根 Bar：SELL 10 `reduce_only` 穿价平仓 → B7 平仓估算 = 仅费用；
4. 第 7 根 Bar：输出归属视图（A2 保留）。

## 关键口径

- **两个轴**：① 订单形态（开仓/平仓）决定公式；② 币种统一决定"能不能相加/比较"。
  品种差异不写分支，靠合约参数（`margin_init`、`taker_fee`）和 NT 账户模型（`calculate_margin_init`、`calculate_commission`）承担。
- **平仓 = 仅费用，与原生一致**：`reduce_only=True` 的挂单在 NT 账户里不锁保证金
  （`crates/portfolio/src/manager.rs::update_margin_init` 对 `order.is_reduce_only()` 直接跳过；
  `nautilus_trader/accounting/manager.pyx` L315 同样处理）。
  所以受理推进日志显示"保证金 0 转原生 locked"，本地预留 = fee，两侧口径一致。
- **币种统一**：估算返回 `Money` 并校验 `margin.currency == fee.currency == 本户币种`，
  不一致直接报错（对应 D08 示例 `estimate_with_verified_margin_model`）。
  单 Venue 单币种（IH 为 CNY）天然满足；多币种换算口径属待核验，不预设。
- **金额精度**：`Money` 按币种精度取整（CNY 两位），需求显示为 `2,801,804.27`；
  估算与实际的微小差以成交回报 `OrderFilled.commission` 为准（本例开仓差 0.06、平仓差 −0.02）。

## 默认输出

```text
[load] 20260106 IH2602.CCFX 240 bars
[B1] 虚拟户 VH-B7 ... total=5000000.00 free=5000000 locked=0.00 reserved=0 available=5000000
[B7] 估算 开仓=保证金+费用 需求=2801804.27 (margin=2801160 fee=644.27) 统一币种=CNY
[B2] 预留后 reserved=2801804.27 available=2198195.73
[B4] 受理推进 O-...-B7-1：保证金 2801160 转原生 locked，本单预留 = fee 644.27
[B4] 成交推进 12/30 @ 3112.0：本单预留 → 386.562；18/30 @ 3112.2：本单预留 → 0.00
[B4] 全部成交 O-...-B7-1：释放差额 = 估算 fee 644.27 − 实际 commission 644.21
...（第 2 笔挂单：B7 开仓估算 → 受理 → B5 撤单释放 106.27）
[B7] 估算 平仓=仅费用 需求=214.91 (margin=0 fee=214.91) 统一币种=CNY
[B2] 预留后 reserved=214.91 available=2198250.88
[B4] 受理推进 O-...-B7-3：保证金 0 转原生 locked，本单预留 = fee 214.91
[B4] 成交推进 8/10 @ 3115.0：本单预留 → 42.982；2/10 @ 3114.8：本单预留 → 0.00
[B4] 全部成交 O-...-B7-3：释放差额 = 估算 fee 214.91 − 实际 commission 214.93
[B1] 虚拟户 VH-B7 ... total=5007660.86 free=3140400.86 locked=1867260.00 维持保证金=1867260.00
[B2] 期末 reserved=0 available=3140400.86（free − reserved = 3140400.86）
[A2] 本户订单 3 笔、持仓 1 笔
[A2] 本户订单 O-...-B7-1 BUY FILLED 成交 30 @ 3112.12...
[A2] 本户订单 O-...-B7-2 BUY CANCELED 成交 0 @ 0.0
[A2] 本户订单 O-...-B7-3 SELL FILLED 成交 10 @ 3114.96
[A2] 本户持仓 IH2602.CCFX LONG 20 @ 3112.12...
```

说明：平仓 10 手后持仓 30 → 20，期末 `locked=1,867,260`（20 手维持保证金），
卖出价 3,114.96 高于开仓均价 3,112.12，平仓盈亏 +852（已含在 total 中）。

## 边界

1. 平仓只演示部分平仓（10/30）且用 `reduce_only` 表达；真实 CTP 的开平/平今平昨标志映射在执行层（C4 范围）；
2. 期权权利金、跨品种保证金模型未演示（公式口径已按 D08 留出，换合约参数即可）；
3. 多币种换算（汇率来源、折算时点）D08 列为待核验，本 demo 用单币种天然满足；
4. 估算费用走原生 `calculate_commission`（穿价按 taker 保守口径，本例 maker 与 taker 同值），实际以 `OrderFilled.commission` 为准；
5. 本目录不写单元测试，验证方式就是运行脚本对照日志输出。