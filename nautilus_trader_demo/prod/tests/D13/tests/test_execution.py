"""真实合约 Tick：报价订阅与限价单准备。

缓存使用 NT 原生 ``Cache``，报价使用原生 ``QuoteTick``，订单由原生
``OrderFactory`` 生成；策略侧只组合 ``ExecutionQuoteMixin`` 的两个方法。
"""

from __future__ import annotations

import unittest

from nautilus_trader.cache.cache import Cache
from nautilus_trader.common.component import TestClock
from nautilus_trader.common.factories import OrderFactory
from nautilus_trader.model.data import QuoteTick
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId, StrategyId, TraderId
from nautilus_trader.model.objects import Price, Quantity

from futures_term.execution import ExecutionQuoteMixin


class ProbeStrategy(ExecutionQuoteMixin):
    """只提供执行相关依赖的最小策略替身。"""

    def __init__(self):
        self.clock = TestClock()
        self.clock.set_time(1_000_000_000)
        self.cache = Cache(database=None)
        self.order_factory = OrderFactory(
            trader_id=TraderId("TESTER-001"),
            strategy_id=StrategyId("PROBE-001"),
            clock=self.clock,
        )
        self.subscribed = []

    def subscribe_quote_ticks(self, instrument_id):
        self.subscribed.append(instrument_id)


def quote_tick(instrument_id, bid="3499", ask="3500"):
    return QuoteTick(
        instrument_id=instrument_id,
        bid_price=Price.from_str(bid),
        ask_price=Price.from_str(ask),
        bid_size=Quantity.from_int(5),
        ask_size=Quantity.from_int(5),
        ts_event=1_000_000_000,
        ts_init=1_000_000_000,
    )


class ExecutionQuoteTests(unittest.TestCase):
    def test_subscribes_real_contract_quotes(self):
        strategy = ProbeStrategy()
        instrument_id = InstrumentId.from_str("RB2710.SHFE")
        strategy.subscribe_execution_quotes(instrument_id)
        self.assertEqual(strategy.subscribed, [instrument_id])

    def test_builds_buy_limit_from_quote_ask(self):
        strategy = ProbeStrategy()
        instrument_id = InstrumentId.from_str("RB2710.SHFE")
        strategy.cache.add_quote_tick(quote_tick(instrument_id))

        order = strategy.build_real_buy_limit(instrument_id, Quantity.from_int(1))
        self.assertEqual(order.instrument_id, instrument_id)
        self.assertEqual(order.side, OrderSide.BUY)
        self.assertEqual(order.quantity, Quantity.from_int(1))
        self.assertEqual(order.price, Price.from_str("3500"))

    def test_missing_quote_raises(self):
        strategy = ProbeStrategy()
        with self.assertRaisesRegex(ValueError, "报价尚未就绪"):
            strategy.build_real_buy_limit(
                InstrumentId.from_str("RB2710.SHFE"),
                Quantity.from_int(1),
            )


if __name__ == "__main__":
    unittest.main()