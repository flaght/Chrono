"""四角色选择：文档「文件资料与角色计算函数」一节的项目实现。

本函数接收当前时点、昨日统计和最后一次生效主力锚点，不读系统时间、
不使用当日盘中量、不做连续天数确认或固定提前换月。同指标值时，当前主力
到期早于允许前移候选，因此排序会保持当前主力。函数不修改锚点；由 Actor
在成功产生新主力时更新，空结果和输入异常不重置。
"""

from __future__ import annotations

from nautilus_trader.model.identifiers import InstrumentId


def calculate_roles(
    contracts,
    day,
    reference,
    now_ns,
    metric,
    last_main_id=None,
    last_main_expiration_ns=0,
):
    """计算当前有效集合上的 recent／main／second／far。

    Parameters
    ----------
    contracts : iterable[FuturesContract]
        同交易所、同品种的真实合约（通常来自 ``Cache.instruments``）。
    day : dict
        交易日记录，含 ``trade_date``、``previous_trade_date``、
        ``previous_close_ns``、``effective_ns``。
    reference : dict
        昨日统计，含 ``source_trade_date``、``available_ns``、``rows``；
        每行含 ``instrument_id``、``volume``、``open_interest``。
    now_ns : int
        本次计算时点的 UNIX 纳秒时间戳。
    metric : str
        ``open_interest`` 或 ``volume``。
    last_main_id : InstrumentId, optional
        最后一次生效主力锚点；新序列为 ``None``。
    last_main_expiration_ns : int
        最后一次生效主力的到期时间；新序列为 ``0``。

    Returns
    -------
    dict[str, InstrumentId | None]
    """
    if reference["source_trade_date"] != day["previous_trade_date"]:
        raise ValueError("统计资料不是上一交易日")
    if int(reference["available_ns"]) > now_ns:
        raise ValueError("上一交易日统计尚未可用")

    listed = sorted(
        (
            c
            for c in contracts
            if c.expiration_ns > 0 and c.activation_ns <= now_ns < c.expiration_ns
        ),
        key=lambda c: (c.expiration_ns, c.id.value),
    )
    pool = [c for c in listed if c.activation_ns <= day["previous_close_ns"]]
    wanted = {c.id for c in pool}
    values = {}
    for row in reference["rows"]:
        instrument_id = InstrumentId.from_str(row["instrument_id"])
        if instrument_id not in wanted:
            continue
        if instrument_id in values:
            raise ValueError("同日同合约统计重复")
        value = int(row[metric])  # 示例约定已校验的归一化整数手数。
        if value < 0:
            raise ValueError("成交量或持仓量不能为负数")
        values[instrument_id] = value
    if wanted - values.keys():
        raise ValueError("上一交易日统计覆盖不完整")

    main_pool = pool
    if last_main_id is not None:
        if last_main_expiration_ns <= 0:
            raise ValueError("历史主力锚点缺少有效到期时间")
        previous = next((c for c in listed if c.id == last_main_id), None)
        if previous is not None and previous.expiration_ns != last_main_expiration_ns:
            raise ValueError("历史主力到期信息冲突")
        if now_ns < last_main_expiration_ns and previous is None:
            raise ValueError("仍有效的历史主力资料缺失")
        main_pool = [
            c
            for c in pool
            if c.id == last_main_id or c.expiration_ns > last_main_expiration_ns
        ]

    def rank(c):
        return (-values[c.id], c.expiration_ns, c.id.value)

    main = min((c for c in main_pool if values[c.id] > 0), key=rank, default=None)
    # 先定本次主力，再选它之后的最活跃者；不是全品种第二名。
    later = [
        c
        for c in pool
        if main is not None and c.expiration_ns > main.expiration_ns and values[c.id] > 0
    ]
    second = min(later, key=rank, default=None)
    return {
        "recent": listed[0].id if listed else None,
        "main": main.id if main else None,
        "second": second.id if second else None,
        "far": listed[-1].id if listed else None,
    }