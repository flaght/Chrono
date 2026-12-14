# D01/03_funds_b4：预留推进（B4）

按 `docs/confirmed` 的 D08（L15、L137）在 `02_funds`（A1/A2/A3 + B1/B2/B3）基础上**增量**实现：

- **保留**：身份与归属视图（A1/A2）、MarginAccount 资金视图（B1/B2）、提交前检查+预留（B3）；
- **新增 B4 预留推进**：
  - 提交前：预留需求 = 初始保证金 + fee（B3）；
  - 受理（`OrderAccepted`）：原生已锁定保证金 → 本单预留推进为尚未发生的 fee；
  - 成交（`OrderFilled`）：已成交部分的 commission 由原生扣除，预留按未成交数量推进；
  - 全部成交：预留清零，释放差额（估算 fee − 实际 commission）；
  - 终态（Canceled/Denied/Rejected）：释放剩余预留（B5 分支，本次未触发）。

## 运行

```bash
cd prod/tests/D01/03_funds_b4
/workspace/worker/env/ctp-nautilus-uv/bin/python run_funds.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_funds.py --quantity 50 --verbose
```

默认加载 dx1 20260106 的 IH 第 2 小合约（IH2602，低流动性远月），起始资金 5,000,000 CNY。
`liquidity_consumption=True` 时订单按 bar 流动性成交，30 手被拆成 **12 手 + 18 手两笔**，
用于触发 B4 的部分成交推进。

## 文件

| 文件 | 职责 | 设计对应 |
| --- | --- | --- |
| `sleeve.py` | 资金视图 + `set_reserved()` 预留推进 | B4（D08） |
| `strategy.py` | 执行代理：受理推进、成交推进、全成交释放差额、终态释放 | B4 + A2 |
| `loader.py` | dx1 单日单合约分钟数据 → `CtpBar`（同 `02_funds`） | — |
| `run_funds.py` | 低流动性合约 + 流动性消耗装配，触发部分成交 | B4 |

## 关键口径

- **预留只含"尚未计入原生占用"的部分**（D08 L137）：受理后保证金已被原生 `locked`
  覆盖，本单预留只剩尚未发生的费用；成交时费用按笔由原生扣除，预留同步减小。
- **余量继续预留**：每次成交后预留 = fee 估算 × 未成交数量 / 订单数量，未成交部分继续占住费用。
- **释放差额**：全部成交时预留清零，差额 = 估算 fee − 实际 commission（本例 0.06 CNY），
  与 D08"预留 2 万、实际占用 1.8 万、释放 0.2 万"同一口径。
- **部分成交的制造**：NT bar 撮合把 bar volume 分配到各价位；`liquidity_consumption=True`
  时订单按可用流动性分批成交。IH2602 远月合约分钟成交量小，30 手被拆成两笔。
- **不做强平**：同 `02_funds`，保证金不足表现为 B3 本地拒单。

## 默认输出

```text
[load] 20260106 IH2602.CCFX 240 bars
[B1] 虚拟户 VH-B4 账户 CCFX-001 type=MARGIN total=5000000.00 CNY free=5000000 locked=0.00 CNY reserved=0 available=5000000
[B2] 预留前 free=5000000 reserved=0 available=5000000 需求=2801804.27 (margin=2801160.00 CNY fee=644.27)
[B2] 预留后 free=5000000 reserved=2801804.27 available=2198195.73
[B4] 受理推进 O-...-B4-1：保证金 2801160.00 CNY 转原生 locked，本单预留 = fee 644.27
[VH-B4] 本户成交 IH2602.CCFX BUY 12 @ 3112.0 cid=O-...-B4-1 归属=VH-B4
[B4] 成交推进 12/30 @ 3112.0 commission=257.67 CNY：本单预留 → 386.562
[VH-B4] 本户成交 IH2602.CCFX BUY 18 @ 3112.2 cid=O-...-B4-1 归属=VH-B4
[B4] 成交推进 18/30 @ 3112.2 commission=386.54 CNY：本单预留 → 0.00
[B4] 全部成交 O-...-B4-1：预留清零，释放差额 = 估算 fee 644.27 − 实际 commission 644.21
订单终结 O-...-B4-1 FILLED filled=30 avg_px=3112.12... 归属=VH-B4
[VH-B4] 本户订单 O-...-B4-1 BUY FILLED 成交 30 @ 3112.12... 归属=VH-B4
[VH-B4] 本户持仓 IH2602.CCFX LONG 30 @ 3112.12... 归属=VH-B4
[B1] 虚拟户 VH-B4 账户 CCFX-001 type=MARGIN total=4999355.79 CNY free=2198465.79 locked=2800890.00 CNY 维持保证金=2800890.00 CNY
[B2] 期末 reserved=0 available=2198465.79（free − reserved = 2198465.79）
[A2] 本户订单 1 笔、持仓 1 笔
[A2] 本户订单 O-...-B4-1 BUY FILLED 成交 30 @ 3112.12... 归属=VH-B4
[A2] 本户持仓 IH2602.CCFX LONG 30 @ 3112.12... 归属=VH-B4
```

说明：受理后 `free` 减少初始保证金 2,801,160；两笔成交的 commission 合计 644.21 从余额扣除
（total 5,000,000 → 4,999,355.79）；期末 locked 按均价重算为维持保证金 2,800,890。

## 边界

1. 部分成交依赖数据流动性（IH2602 远月），换合约/日期可能一次全成交而不触发推进；
2. 只演示"部分成交 → 全部成交"路径；"部分成交 → 撤单余量"的终态释放分支已写入代码
   （`OrderCanceled/OrderDenied/OrderRejected`），本次未触发；
3. 保证金与费用取 dx1 股指口径（`margin_init=0.10`、`taker_fee=0.000023`，估算按 taker），未按交易所费率表校准；
4. 本目录不写单元测试，验证方式就是运行脚本对照日志输出。