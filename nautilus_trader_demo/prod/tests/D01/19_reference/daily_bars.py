"""日行情加载：daily/fut 横截面 → NT Bar（BarDataWrangler），供复权因子换算。"""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pandas as pd

from nautilus_trader.model.currencies import CNY
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import AssetClass
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import FuturesContract
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.persistence.wranglers import BarDataWrangler

from structure import parse_day

VENUE = "CCFX"


class DailyBars:
    """按需把某日某合约的日线行转成 NT Bar；close 由 Price 提供。"""

    def __init__(self, basic_path: str | Path, daily_dir: str | Path):
        self.root = Path(daily_dir)
        basic = pd.read_feather(basic_path)
        basic["symbol"] = basic.symbol.astype(str).str.upper()
        self._basic = basic.set_index("symbol")
        self._frames: dict[str, pd.DataFrame] = {}
        self._wranglers: dict[str, BarDataWrangler] = {}

    def first_day(self):
        names = sorted(path.stem for path in self.root.glob("*.feather"))
        return parse_day(names[0])

    def _wrangler(self, contract: str) -> BarDataWrangler:
        if contract not in self._wranglers:
            row = self._basic.loc[contract]
            root = "".join(ch for ch in contract if ch.isalpha())
            increment = Decimal(str(row.minChgPriceNum))
            precision = max(0, -increment.as_tuple().exponent)
            instrument = FuturesContract(
                instrument_id=InstrumentId(Symbol(contract), Venue(VENUE)),
                raw_symbol=Symbol(contract),
                asset_class=AssetClass.INDEX,
                currency=CNY,
                price_precision=precision,
                price_increment=Price(increment, precision),
                multiplier=Quantity.from_int(int(row.contMultNum)),
                lot_size=Quantity.from_int(1),
                underlying=root,
                activation_ns=0,
                expiration_ns=pd.Timestamp(row.lastTradeDate, tz="UTC").value,
                margin_init=Decimal("0.1"),
                margin_maint=Decimal("0.1"),
                maker_fee=Decimal("0"),
                taker_fee=Decimal("0"),
                ts_event=0,
                ts_init=0,
            )
            bar_type = BarType.from_str(f"{instrument.id}-1-DAY-LAST-EXTERNAL")
            self._wranglers[contract] = BarDataWrangler(bar_type, instrument)
        return self._wranglers[contract]

    def _frame(self, day) -> pd.DataFrame:
        key = day.isoformat()
        if key not in self._frames:
            frame = pd.read_feather(self.root / f"{key}.feather")
            frame["code"] = frame.code.astype(str).str.upper()
            self._frames[key] = frame.set_index("code")
        return self._frames[key]

    def close(self, day, contract) -> Decimal:
        day = parse_day(day)
        contract = contract.upper()
        row = self._frame(day).loc[contract]
        stamp = pd.Timestamp(day, tz="Asia/Shanghai").tz_convert("UTC")
        data = pd.DataFrame(
            {
                "open": [row["openPrice"]],
                "high": [row["highestPrice"]],
                "low": [row["lowestPrice"]],
                "close": [row["closePrice"]],
                "volume": [row["turnoverVol"]],
            },
            index=pd.DatetimeIndex([stamp]),
        )
        bar = self._wrangler(contract).process(data)[0]
        return bar.close.as_decimal()

    def settlement(self, day, contract) -> Decimal:
        """日频结算价（期货/期权同口径）：Bar 无该字段，独立返回 Decimal。"""
        day = parse_day(day)
        row = self._frame(day).loc[contract.upper()]
        return Decimal(str(row["settlePrice"]))