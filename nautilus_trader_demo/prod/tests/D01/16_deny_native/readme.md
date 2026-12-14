# D01/16_deny_native：`_deny` 统一出口验证

目的：验证 NautilusTrader **1.231.0** 能否用原生 `Strategy._deny_order` 替换
`15_native_alignment` 中 Python 复刻的 `_deny`（F6）。

结论：原生入口是 `cdef`，纯 Python 直调不可行（第一轮失败）；16 改为在策略内用同名
`_deny_order` 补齐标准 5 步，回测通过，行为与 15 一致（第二轮）。

## 与 15 的差异

| 文件 | 变更 |
| --- | --- |
| `strategy.py` | `_deny` 只转发 `_deny_order`；新增 Python 同名 `_deny_order`（同口径 5 步）；恢复 `UUID4` 导入 |
| `run_lifecycle.py` | 仅更新 docstring，装配与剧本不变 |
| `probe_native_deny.py` | 原生入口能力检查，不启动回测 |
| `budget.py`、`sleeve.py`、`loader.py` | 与 15 一致 |

## 运行

```bash
cd prod/tests/D01/16_deny_native
/workspace/worker/env/ctp-nautilus-uv/bin/python probe_native_deny.py
/workspace/worker/env/ctp-nautilus-uv/bin/python run_lifecycle.py
```

## 实验记录

### 第一轮：直调原生（失败）

探针（`probe_native_deny.py`）：

```text
Strategy._deny_order 可见=False
Strategy.deny_order 可见=False
Strategy 含 deny 的属性=[]
ExecutionAlgorithm 导入失败：cannot import name 'ExecutionAlgorithm' from 'nautilus_trader.trading'
```

回测在 bar4（C3：平仓 25 > 可平量 18）首次拒单处 exit=1：

```text
[C2] 平仓在途 IH2602.CCFX LONG = 12；[C3] 可平量 = 18
AttributeError: 'SleeveExecutor' object has no attribute '_deny_order'. Did you mean: 'query_order'?
```

### 修复

1. 原生 `_deny_order` 是 `cdef void`，不进入 Python 属性表，纯 Python 无法调用。
2. 在 `SleeveExecutor` 内定义 Python 版 `_deny_order`，按原生同口径生成标准 `OrderDenied`；
   `_deny` 只做转发，调用点命名与原生一致。
3. 后续上游若公开 `Strategy.deny_order`，或把 `_deny_order` 改为 `cpdef`，只需替换该方法体。

### 第二轮：修复后（通过）

```text
[C2] 平仓在途 IH2602.CCFX LONG = 12；[C3] 可平量 = 18
[WARN] <--[EVT] OrderDenied(instrument_id=IH2602.CCFX, client_order_id=O-20260106-013400-015-H1A-3, reason='SLEEVE_CLOSE_QUANTITY_EXCEEDED: quantity=25, closable=18')
[WARN] [F6] OrderDenied O-20260106-013400-015-H1A-3：SLEEVE_CLOSE_QUANTITY_EXCEEDED: quantity=25, closable=18
```

exit=0，无 Traceback；期末与 15 完全一致：

- A：`total=5,273,569.82` / 26 单 / 1 持仓
- B：`total=3,192,024.17` / 25 单 / 0 持仓
- H3 交叉：B 引擎查 A 首单为 `None`，两户资金不共享

## 原因（原生直调为什么不可行）

1. **原生入口是 `cdef`**：1.231.0 中 `_deny_order` 声明为 `cdef void`
   （`site-packages/nautilus_trader/trading/strategy.pxd` L194、`strategy.pyx` L2031）。
   Cython 的 `cdef` 方法不进入 Python 属性表，`hasattr(Strategy, "_deny_order")` 为 `False`。
2. **没有公开替代**：`dir(Strategy)` 中没有任何 `deny` 方法；也没有 `Strategy.deny_order`。
3. **文档里的 `deny_order(...)` 不是策略 API**：`docs/concepts/execution.md` L353-357 讲的是
   `ExecutionAlgorithm.deny_order`；1.231.0 连 `ExecutionAlgorithm` 类都没有（探针导入失败）。
   这是文档领先正式版的又一处（同 B6）。
4. **原生只在自己的守卫里调用**：`submit_order` 的不重复 ID 与 market exit 守卫在 C 层调用
   `_deny_order`（`strategy.pyx` L862、L868），reason 由原生固定生成，策略无法传入自定义原因。

## 方案对比

| 方案 | 做法 | 代价／问题 | 结论 |
| --- | --- | --- | --- |
| A 同名补齐 | 策略内 Python `_deny_order`，`_deny` 转发 | 需跟随原生 `_deny_order` 变化维护 | 16 已落地，推荐保持 |
| B 下沉 RiskEngine | 把 F1/F2/F4/C3/B3 变成全局 pre-trade 规则 | 1.231.0 的 RiskEngine 无持仓上限、日预算、可平量、MARGIN 资金校验；原因码会变 | 不可行（B8 冻结） |
| C 触发原生重复 ID 路径 | 先入 Cache 再 `submit_order`，让原生以 duplicate 拒单 | reason 固定为 `duplicate ...`，丢失自定义原因；属于 hack | 不推荐 |
| D Cython 薄封装 | 用 wheel 自带 `.pxd` 编译一个 Cython 子类／mixin 调用 `cdef` | 引入编译依赖与平台产物，demo 不再纯 Python | 不建议 |
| E 等上游公开 API | 升级到提供 `Strategy.deny_order` 的版本 | 版本未知，需重新审计 | 观察 |

## 结论

- 1.231.0 **没有**纯 Python 可调用的原生拒单入口（探针与首轮回测已验证）。
- 16 在 Python 层用同名 `_deny_order` 补齐，回测通过；拒单事件、订单数与期末资金与 15 一致。
- 若以“调用点统一、便于将来切换原生 API”为目标，可保留 16 的写法；若以“最少代码”为目标，
  15 的单个 `_deny` 更直接。两者语义相同，当前阶段不改 15。

## 相关文档

- 策略层逐方法审计：[NATIVE_STRATEGY_LOGIC_AUDIT_2026-12-10.md](../../../docs/reuse/D01/NATIVE_STRATEGY_LOGIC_AUDIT_2026-12-10.md)
- 15 正式实现：[15_native_alignment/readme.md](../15_native_alignment/readme.md)
- 冻结项（B8 RiskEngine）：[NATIVE_COMPONENT_FROZEN_2026-12-10.md](../../../docs/reuse/D01/NATIVE_COMPONENT_FROZEN_2026-12-10.md)
- 原生声明：[strategy.pxd L191-195](../../../../code/nautilus_trader/nautilus_trader/trading/strategy.pxd#L191-L195)、
  [strategy.pyx L2031-2050](../../../../code/nautilus_trader/nautilus_trader/trading/strategy.pyx#L2031-L2050)
- 文档（ExecutionAlgorithm 的 deny_order）：[execution.md L353-357](../../../../code/nautilus_trader/docs/concepts/execution.md#L353-L357)