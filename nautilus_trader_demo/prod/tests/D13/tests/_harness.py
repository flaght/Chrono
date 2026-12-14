"""单测装配：NT 原生 TestClock／MessageBus／Cache／Portfolio。

生产代码直接依赖 ``nautilus_trader``；单测用 NT 自带的 ``TestClock`` 与原生
``Cache``、``MessageBus``、``Portfolio`` 注册 Actor，不安装任何替身模块。
``TestClock.advance_time`` 只返回到期的 ``TimeEventHandler``，由
``ComponentHarness.advance`` 逐个执行，模拟引擎推进时钟并触发定时回调。
"""

from __future__ import annotations

from nautilus_trader.cache.cache import Cache
from nautilus_trader.common.component import MessageBus, TestClock
from nautilus_trader.model.identifiers import TraderId
from nautilus_trader.portfolio.portfolio import Portfolio


class ComponentHarness:
    """一套共享时钟、消息总线与缓存的 NT 组件环境。"""

    def __init__(self, trader_id="TESTER-001"):
        self.clock = TestClock()
        self.msgbus = MessageBus(trader_id=TraderId(trader_id), clock=self.clock)
        self.cache = Cache(database=None)
        self.portfolio = Portfolio(
            msgbus=self.msgbus,
            clock=self.clock,
            cache=self.cache,
        )

    def register(self, component):
        """按 NT 单元测试方式注册组件；注册后才能访问 clock／cache／msgbus。"""
        component.register_base(
            portfolio=self.portfolio,
            msgbus=self.msgbus,
            cache=self.cache,
            clock=self.clock,
        )
        return component

    def set_time(self, ts_ns):
        self.clock.set_time(ts_ns)

    def advance(self, to_time_ns):
        """推进时钟并执行到期的 time alert；返回到期事件的名称。"""
        fired = []
        for handler in self.clock.advance_time(to_time_ns):
            fired.append(handler.event.name)
            handler.handle()
        return fired

    def subscribe(self, topic, handler):
        self.msgbus.subscribe(topic=topic, handler=handler)