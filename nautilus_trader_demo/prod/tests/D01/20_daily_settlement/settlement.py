"""日频结算价：daily/fut 或 daily/opt 的 settlePrice / preSettlePrice（期货/期权通用）。"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pandas as pd

from nautilus_trader.model.objects import Price


class SettlementPrices:
    def __init__(self, daily_dir):
        self.root = Path(daily_dir)
        self._frames: dict[str, pd.DataFrame] = {}

    def _frame(self, day) -> pd.DataFrame:
        text = str(day).replace("-", "")
        key = f"{text[:4]}-{text[4:6]}-{text[6:]}"
        if key not in self._frames:
            frame = pd.read_feather(self.root / f"{key}.feather")
            frame["code"] = frame.code.astype(str).str.upper()
            self._frames[key] = frame.set_index("code")
        return self._frames[key]

    def price(self, day, contract) -> Decimal:
        return Decimal(str(self._frame(day).loc[contract.upper()]["settlePrice"]))

    def pre_price(self, day, contract) -> Decimal:
        return Decimal(str(self._frame(day).loc[contract.upper()]["preSettlePrice"]))

    def pnl(self, day, position, instrument) -> tuple[Decimal, Decimal]:
        """按结算价重估持仓：直接用 NT 原生 Position.unrealized_pnl(price)。"""
        settle = self.price(day, position.instrument_id.symbol.value)
        price = Price(settle, instrument.price_precision)
        return settle, position.unrealized_pnl(price).as_decimal()