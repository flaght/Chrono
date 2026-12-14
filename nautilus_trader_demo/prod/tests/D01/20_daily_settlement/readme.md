# D01/20_daily_settlement：日频结算（继承 18）

目的：在 18 的 A 场景回测上加入日频结算价，期末持仓按 `settlePrice` 盯市；
期货与期权共用同一接口，只切换结算价目录。

## 新增

- `settlement.py`：读 `daily/fut` 或 `daily/opt` 的 `settlePrice` / `preSettlePrice`；
  `pnl(day, position, instrument)` 用 NT 原生 `Position.unrealized_pnl(Price(settle))` 重估。
- `run_lifecycle.py`：期末打印 `[SETTLE]`（结算价、持仓、盯市盈亏、账户未实现、
  差额、结算价权益）。

## 运行

```bash
cd prod/tests/D01/20_daily_settlement
/workspace/worker/env/ctp-nautilus-uv/bin/python run_lifecycle.py --algorithm twap
/workspace/worker/env/ctp-nautilus-uv/bin/python run_lifecycle.py --algorithm limit-reprice
# 期权：--daily-dir /workspace/data/temp_bomber1/<source>/data/daily/opt
```

## 实验记录（20260106 / pick=2 / TWAP）

| 项 | 值 |
| --- | --- |
| A 期末 total | 5,273,569.82（与 18 一致） |
| A 订单 / 持仓 | 26 / 1（IH2602 空 20，avg 3135.2244） |
| 结算价 | 3153.4（close 3159.2） |
| 结算盯市 | −109,053.33 |
| 账户未实现（close） | −143,853.33 |
| 差额 | +34,800.00 = (settle − close) × qty × 300 |
| 结算价权益 | 5,308,369.82 |

B 户无持仓，打印跳过；18 的订单、风控、账户数值不变。

## 边界

- 结算价不是 `Bar` 字段，不参与撮合，只做日终/期末重估。
- 期权使用 `--daily-dir .../daily/opt`，字段同为 `settlePrice`；无数据时打印跳过。
- 结算只读，不修改 18 的算法、风控与账户行为。

## 后续（可选）

- 策略日终结算事件：用 `InstrumentClose(END_OF_SESSION)`，不用 `CONTRACT_EXPIRED`。
- 全局 mark price 口径：`MarkPriceUpdate` + `PortfolioConfig(use_mark_prices=True)`，会改变 `unrealized_pnls`，暂不启用。