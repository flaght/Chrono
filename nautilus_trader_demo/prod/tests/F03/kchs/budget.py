"""当日报单次数预算（D09）：按交易日累计，开仓不能占用平仓预留的额度。"""

from __future__ import annotations


class DailyBudget:
    def __init__(self, limit: int, close_reserve: int):
        self.limit = limit
        self.close_reserve = close_reserve
        self.trading_day = ""
        self.used = 0

    def roll(self, trading_day: str) -> None:
        if trading_day != self.trading_day:
            self.trading_day = trading_day
            self.used = 0

    def try_reserve(self, closing: bool) -> str | None:
        """检查并暂占 1 次：通过返回 None，否则返回拒绝原因（D09）。"""
        remaining = self.limit - self.used
        if remaining < 1:
            return "DAILY_SEND_LIMIT: 当日发送次数已耗尽（含平仓）"
        if not closing and remaining - 1 < self.close_reserve:
            return "DAILY_SEND_LIMIT: 剩余次数仅供平仓"
        self.used += 1
        return None

    def count(self) -> None:
        """算法等非本地入口的实际发送，逐笔补计（D09：子单逐笔计数）。"""
        self.used += 1