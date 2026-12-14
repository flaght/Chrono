"""当日报单次数预算（D09）：开仓不能用平仓预留的额度。"""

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
        """通过则记 1 次并返回 None，否则返回拒绝原因。"""
        remaining = self.limit - self.used
        if remaining < 1:
            return "D09 当日发送次数耗尽"
        if not closing and remaining - 1 < self.close_reserve:
            return "D09 剩余次数仅供平仓"
        self.used += 1
        return None