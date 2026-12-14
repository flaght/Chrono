"""策略注册表（机制）：全类名 → 类 的白名单注册与解析。

清单在 ``strategies/registry.py``（业务侧显式注册 4 个类）：
kchs 不 import 任何业务策略，依赖方向保持 strategies → kchs。
"""

from __future__ import annotations

STRATEGIES: dict[str, type] = {}


def register(cls: type) -> type:
    """注册策略类（键为全类名）。"""
    STRATEGIES[f"{cls.__module__}.{cls.__name__}"] = cls
    return cls


def resolve(name: str) -> type:
    """按 ``strategy.class`` 取策略类；未注册即报错（启动期，不创建引擎）。"""
    if name not in STRATEGIES:
        candidates = ", ".join(sorted(STRATEGIES))
        raise ValueError(f"未知 strategy.class={name}；可选: {candidates}")
    return STRATEGIES[name]
