"""真实合约 Tick：执行报价订阅与限价单准备。

连续复权 Bar 只用于策略计算，实际报单与撮合使用真实合约 Tick 和真实合约订单。
角色到真实合约的解析、今昨平仓及是否迁移旧仓仍由执行规划负责，本模块不自动
下换月单，也不直接修改 Position。
"""

from __future__ import annotations

from nautilus_trader.model.enums import OrderSide


class ExecutionQuoteMixin:
    """供已注册的 Strategy 组合真实合约报价与订单准备。"""

    def subscribe_execution_quotes(self, real_instrument_id):
        """订阅真实合约报价，供执行链路读取盘口。"""
        self.subscribe_quote_ticks(real_instrument_id)

    def build_real_buy_limit(self, real_instrument_id, quantity):
        """以真实合约 Tick 的卖一价构造买入限价单，仅演示价格来源。"""
        quote = self.cache.quote_tick(real_instrument_id)
        if quote is None:
            raise ValueError("真实合约报价尚未就绪")
        return self.order_factory.limit(
            instrument_id=real_instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            price=quote.ask_price,
        )