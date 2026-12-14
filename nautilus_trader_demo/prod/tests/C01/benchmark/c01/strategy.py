"""F04／D15：一分钟 Bar 上的 EMA 趋势策略。

- 预热：``trading_start`` 之前的 Bar 只更新指标，不计算目标、不发单；
- 正式段：快线不低于慢线时目标为 ``+trade_size``，否则为 ``-trade_size``；
- 策略本身不做仓位算术，只把目标交给 ``ExecutionProxy``（D01）；
- 订单/持仓状态全部来自 NT Cache 与标准事件，不另建账本（F08）。
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.identifiers import AccountId
from nautilus_trader.model.objects import Currency
from nautilus_trader.trading.strategy import Strategy

from .config import CN_TZ, EmaTrendConfig
from .data import ns_text, trade_day_of
from .execution import ExecutionProxy
from .ledger import DailySendBudget, FundsLedger
from .target import read_target_basis


class EmaTrendStrategy(Strategy):
    """EMA 趋势策略；固定真实合约、不做主力切换。"""

    def __init__(self, config: EmaTrendConfig) -> None:
        super().__init__(config)
        self.instrument = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.proxy: ExecutionProxy | None = None
        self.trading_start_ns = self._to_ns(config.trading_start)
        self.target = Decimal(0)
        self.signals: list[dict] = []
        self.warmup_bars = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Cache 中没有合约 {self.config.instrument_id}")
            self.stop()
            return

        self.register_indicator_for_bars(self.config.bar_type, self.fast_ema)
        self.register_indicator_for_bars(self.config.bar_type, self.slow_ema)
        self.subscribe_bars(self.config.bar_type)

        account_id = AccountId(self.config.account_id)
        if self.cache.account(account_id) is None:
            self.log.error(f"Cache 中没有虚拟户账户 {account_id}")
            self.stop()
            return
        ledger = FundsLedger(
            cache=self.cache,
            account_id=account_id,
            currency=Currency.from_str(self.config.base_currency),
        )
        budget = DailySendBudget(
            max_sends=self.config.max_daily_sends,
            close_reserve=self.config.daily_close_reserve,
        )
        self.proxy = ExecutionProxy(self, self.config, ledger, budget)
        self.log.info(
            f"EMA 趋势启动：{self.config.instrument_id} {self.config.bar_type} "
            f"fast={self.config.fast_ema_period} slow={self.config.slow_ema_period} "
            f"size={self.config.trade_size} 账户={account_id} "
            f"正式交易起点={ns_text(self.trading_start_ns)}",
        )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.proxy is None:
            return
        self.proxy.on_bar(bar)

        if not self.indicators_initialized():
            return
        if bar.ts_event < self.trading_start_ns:
            self.warmup_bars += 1
            return

        fast = Decimal(str(self.fast_ema.value))
        slow = Decimal(str(self.slow_ema.value))
        self.target = Decimal(self.config.trade_size) if fast >= slow else Decimal(
            -self.config.trade_size,
        )
        self.proxy.apply_target(self.target, bar)

        basis = read_target_basis(self.cache, self.instrument.id, AccountId(self.config.account_id))
        self.signals.append(
            {
                "ts_event": bar.ts_event,
                "time": ns_text(bar.ts_event),
                "trade_date": trade_day_of(bar.ts_event),
                "close": str(bar.close),
                "fast_ema": str(fast),
                "slow_ema": str(slow),
                "target": str(self.target),
                "position": str(basis.position),
                "working": str(basis.working),
            },
        )

    def on_order_event(self, event) -> None:
        if self.proxy is not None:
            self.proxy.on_order_event(event)

    def on_order_denied(self, event) -> None:
        if self.proxy is not None:
            self.proxy.on_order_denied(event)

    def on_stop(self) -> None:
        if self.proxy is None:
            return
        self.proxy.shutdown()
        snapshot = self.proxy.snapshot()
        self.log.info(
            f"EMA 趋势结束：{snapshot['stats']} "
            f"预留={snapshot['funds']['reserved_total']}",
        )

    @staticmethod
    def _to_ns(text: str) -> int:
        moment = datetime.fromisoformat(text)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=CN_TZ)
        return int(moment.timestamp() * 1_000_000_000)