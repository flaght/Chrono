"""角色变化转 NT 原生换月记录。

只在角色的真实合约变化时构造记录；参考价必须来自切换时已经可用、口径一致的
文件资料。角色暂缺时保持对应输入未就绪，不伪造合约或参考价；第一段没有换月
记录时由调用方使用普通单合约行情入口，不为满足原生连续订阅生成虚假换月。
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

from nautilus_trader.model.identifiers import InstrumentId

from .files import visible_reference_prices


def make_transition(old_id, new_id, effective_ns, reference_prices):
    """构造一条原生连续期货换月记录；无需换月时返回 ``None``。"""
    if old_id is None or new_id is None or old_id == new_id:
        return None
    return {
        "transition_time_ns": int(effective_ns),
        "pre_instrument_id": old_id.value,
        "post_instrument_id": new_id.value,
        "pre_price": str(_positive_price(reference_prices.get(old_id), old_id)),
        "post_price": str(_positive_price(reference_prices.get(new_id), new_id)),
    }


def build_role_transitions(snapshots, role, reference_price_rows, now_ns=None):
    """按角色快照维护一条换月链。

    Parameters
    ----------
    snapshots : iterable[dict]
        角色快照，含 ``effective_ns``、``ready`` 及角色键；按时间升序使用。
    role : str
        ``recent``／``main``／``second``／``far``。
    reference_price_rows : list[dict]
        ``load_reference_prices`` 的返回值，用于按切换时点取可见参考价。
    now_ns : int, optional
        准备连续行情的时点；给出时忽略晚于该时点的快照，避免提前使用未来换月。

    Returns
    -------
    list[dict]
        可直接作为 ``continuous_future_transitions`` 参数的非空或空列表。
    """
    ordered = sorted(snapshots, key=lambda snapshot: snapshot["effective_ns"])
    transitions = []
    current_id = None
    previous_effective_ns = None

    for snapshot in ordered:
        effective_ns = snapshot["effective_ns"]
        if now_ns is not None and effective_ns > now_ns:
            break
        if previous_effective_ns is not None and effective_ns <= previous_effective_ns:
            raise ValueError("角色快照的 effective_ns 必须严格递增")
        previous_effective_ns = effective_ns

        if not snapshot.get("ready") or snapshot.get(role) is None:
            # 角色暂缺：保持输入未就绪，下一次有效快照重新开链。
            current_id = None
            continue

        new_id = _as_instrument_id(snapshot[role])
        if current_id is None:
            current_id = new_id
            continue
        if new_id == current_id:
            continue

        prices = visible_reference_prices(
            reference_price_rows,
            effective_ns,
            {current_id, new_id},
        )
        transitions.append(make_transition(current_id, new_id, effective_ns, prices))
        current_id = new_id

    return transitions


def _as_instrument_id(value):
    if isinstance(value, InstrumentId):
        return value
    return InstrumentId.from_str(str(value))


def _positive_price(value, instrument_id):
    if value is None:
        raise ValueError(f"{instrument_id} 缺少切换时点已可用的参考价")
    try:
        price = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{instrument_id} 的参考价无法解析：{value!r}") from exc
    if not price.is_finite() or price <= 0:
        raise ValueError(f"{instrument_id} 的参考价必须为正数：{value!r}")
    return price