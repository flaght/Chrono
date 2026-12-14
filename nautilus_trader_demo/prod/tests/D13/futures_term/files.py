"""D13 文件适配：合约定义、交易日历、昨日统计与复权参考价。

文件格式沿文档接线示例，不引入新的数据平台。合约定义直接交给
``FuturesContract.from_dict``；其余资料在本层完成结构、单位、重复与冲突校验，
并保留 ``available_ns`` 供调用方按决策时点过滤，不能把未来资料提前使用。
"""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import FuturesContract

_DAY_FIELDS = (
    "trade_date",
    "previous_trade_date",
    "previous_close_ns",
    "effective_ns",
)
_REFERENCE_FIELDS = ("source_trade_date", "available_ns", "rows")


def load_json(path):
    """读取 UTF-8 JSON 文件。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_contracts(path):
    """读取完整 NT 合约定义，返回 ``FuturesContract`` 列表。"""
    rows = load_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError("合约文件必须是非空记录列表")
    contracts = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"合约记录必须是对象，实际为 {type(row).__name__}")
        contracts.append(FuturesContract.from_dict(row))
    return contracts


def load_schedule(path):
    """读取交易日历，按 ``effective_ns`` 升序返回。"""
    rows = load_json(path)
    if not isinstance(rows, list) or not rows:
        raise ValueError("交易日历必须是非空记录列表")

    days = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"交易日记录必须是对象，实际为 {type(row).__name__}")
        missing = [field for field in _DAY_FIELDS if field not in row]
        if missing:
            raise ValueError(f"交易日记录缺少字段：{missing}")
        for field in ("trade_date", "previous_trade_date"):
            value = row[field]
            if not isinstance(value, str) or not value:
                raise ValueError(f"交易日记录的 {field} 必须是非空文本")
        for field in ("previous_close_ns", "effective_ns"):
            value = row[field]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"交易日记录的 {field} 必须是非负整数纳秒")
        days.append(dict(row))

    days.sort(key=lambda day: day["effective_ns"])
    for previous, current in zip(days, days[1:]):
        if current["effective_ns"] <= previous["effective_ns"]:
            raise ValueError("交易日 effective_ns 必须严格递增")
        if current["previous_trade_date"] != previous["trade_date"]:
            raise ValueError(
                f"交易日历不连续：{current['trade_date']} 的上一交易日"
                f"应为 {previous['trade_date']}，实际为 {current['previous_trade_date']}",
            )
    return days


def load_reference(path):
    """读取一份昨日统计，只校验结构；交易日与可用性由 ``calculate_roles`` 判断。"""
    reference = load_json(path)
    if not isinstance(reference, dict):
        raise ValueError("昨日统计必须是对象")
    missing = [field for field in _REFERENCE_FIELDS if field not in reference]
    if missing:
        raise ValueError(f"昨日统计缺少字段：{missing}")
    if not isinstance(reference["source_trade_date"], str) or not reference["source_trade_date"]:
        raise ValueError("昨日统计的 source_trade_date 必须是非空文本")
    available_ns = reference["available_ns"]
    if isinstance(available_ns, bool) or not isinstance(available_ns, int) or available_ns < 0:
        raise ValueError("昨日统计的 available_ns 必须是非负整数纳秒")
    if not isinstance(reference["rows"], list):
        raise ValueError("昨日统计的 rows 必须是记录列表")
    return reference


def load_reference_prices(path):
    """读取换月参考价，返回按 ``available_ns`` 升序的行列表。

    每行含 ``instrument_id``、``price``、``available_ns``；价格保存为 ``Decimal``。
    """
    rows = load_json(path)
    if not isinstance(rows, list):
        raise ValueError("复权参考价必须是记录列表")

    prices = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"复权参考价记录必须是对象，实际为 {type(row).__name__}")
        for field in ("instrument_id", "price", "available_ns"):
            if field not in row:
                raise ValueError(f"复权参考价记录缺少字段：{field}")
        instrument_id = InstrumentId.from_str(str(row["instrument_id"]))
        available_ns = row["available_ns"]
        if isinstance(available_ns, bool) or not isinstance(available_ns, int) or available_ns < 0:
            raise ValueError("复权参考价的 available_ns 必须是非负整数纳秒")
        key = (instrument_id, available_ns)
        if key in seen:
            raise ValueError(f"{instrument_id} 在 {available_ns} 的参考价重复")
        seen.add(key)
        prices.append(
            {
                "instrument_id": instrument_id,
                "price": _positive_price(row["price"], instrument_id),
                "available_ns": available_ns,
            },
        )

    prices.sort(key=lambda row: row["available_ns"])
    return prices


def visible_reference_prices(rows, ts_ns, instrument_ids=None):
    """返回 ``ts_ns`` 时点已可见的各合约最新参考价。

    参数
    ----
    rows : list[dict]
        ``load_reference_prices`` 的返回值。
    ts_ns : int
        决策时点；只取 ``available_ns <= ts_ns`` 的记录。
    instrument_ids : iterable[InstrumentId], optional
        只保留给定合约。

    Returns
    -------
    dict[InstrumentId, Decimal]
    """
    wanted = set(instrument_ids) if instrument_ids is not None else None
    latest = {}
    for row in rows:
        if row["available_ns"] > ts_ns:
            continue
        instrument_id = row["instrument_id"]
        if wanted is not None and instrument_id not in wanted:
            continue
        current = latest.get(instrument_id)
        if current is None or row["available_ns"] >= current["available_ns"]:
            latest[instrument_id] = row
    return {instrument_id: row["price"] for instrument_id, row in latest.items()}


def _positive_price(value, instrument_id):
    try:
        price = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{instrument_id} 的参考价无法解析：{value!r}") from exc
    if not price.is_finite() or price <= 0:
        raise ValueError(f"{instrument_id} 的参考价必须为正数：{value!r}")
    return price