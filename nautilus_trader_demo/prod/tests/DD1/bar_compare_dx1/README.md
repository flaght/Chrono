# CtpBar vs 原生 Bar 耗时对比（dx1 数据源）

同一批 feather 文件、同一时间范围，分别用两种 Bar 跑「加载 → 回放」，只输出耗时对比。

| 链路 | 数据类型 | 额外字段 |
|---|---|---|
| `ctpbar` | `nautilus_trader.adapters.ctp.CtpBar` | value / open_interest / vwap（均为 Decimal）+ trading_day / source_json |
| `native` | `nautilus_trader.model.data.Bar` | 仅 OHLCV |

## 公平性设计

- 文件规划复用 `../ctpbar_demo_dx1/loader.py` 的 `plan_load`，两条链路使用完全相同的文件列表
- 读盘与时间规范化共用 `_rows()`，唯一差异是 bar 的构造函数
- 回放的策略只做 `on_bar` 计数、不下单，排除撮合与成交事件干扰
- `--repeat N` 交替运行两条链路，各自取最快一次（默认 2）；首次运行有 page cache 冷启动

## 运行

```bash
cd prod/tests/DD1/bar_compare_dx1
/workspace/worker/env/ctp-nautilus-uv/bin/python compare.py
/workspace/worker/env/ctp-nautilus-uv/bin/python compare.py --begin-date 20261028 --end-date 20261031 --pick 3
```

## 实测（IH 全年，pick 3，5 支滚动合约，52,504 根）

```
[plan] IH 20260106..20261201 pick #3: 219 day(s), 5 contract segment(s), 32.9 ms
[data] 52504 bars, 2026-01-06 09:31 .. 2026-12-01 15:00 CST
[ctpbar] load=  2.06s replay=  1.20s total=  3.26s bars=52504
[native] load=  1.15s replay=  1.22s total=  2.37s bars=52504
[diff]  load +78.9%  replay -1.5%  total +37.5%  (ctpbar vs native)
```

## 结论

- **加载**：CtpBar 慢约 0.9s（+79%）。成本集中在构造阶段——每根 bar 多做 3 次 `Decimal` 转换
  （value / open_interest / vwap）。
- **回放**：两者持平（-1.5% ~ -2.4% 属噪声）。分发都走原生 Bar 通道，
  `_handle_bar` 的开销与 Bar 子类无关。
- **换算**：5.25 万根多 0.9s ≈ 17µs/根；按百万根估算约 17s。

## 注意

- 单日 240 根时耗时只有 0.01~0.02s，百分比噪声极大，建议用全年区间对比
- 数值随机器与磁盘缓存波动，趋势（加载明显更慢、回放无差）在 `--repeat 3` 下稳定复现