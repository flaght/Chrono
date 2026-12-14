from __future__ import annotations

from decimal import Decimal
import pdb

from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar

from kchs.strategy import UnifiedConfig
from kchs.strategy import UnifiedStrategy
from kchs.strategy import common_config

DEFAULT_PERIOD = 20  # 布林带窗口默认值（Bar 根数）
DEFAULT_NUM_STD = 2.0  # 标准差倍数 k 默认值


class BollingerConfig(UnifiedConfig, frozen=True):
    period: int = DEFAULT_PERIOD
    num_std: float = DEFAULT_NUM_STD
    trade_size: Decimal = Decimal(1)  # 下单手数


class BollingerStrategy(UnifiedStrategy):
    frame_driven = False  # 是否帧驱动
    stage = "bollinger"
    needs_bar = True  # 启动期校验配置 bar

    # 读取参数
    @classmethod
    def from_config(cls, config, prepared):
        # bar_types 不截断（区别于 ema 的 [:1]）：订阅全部合约，换月日新主力 bar 才能到达；
        # 复权段乘数由 run_backtest 入口统一注入；私有参数走 params 透传（kchs 不感知）
        params = config.strategy.params
        return cls(
            BollingerConfig(
                strategy_id="Bollinger",
                period=int(params.get("period", DEFAULT_PERIOD)),
                num_std=float(params.get("num_std", DEFAULT_NUM_STD)),
                trade_size=Decimal(config.strategy.trade_size),
                **common_config(config, prepared),
            ),
        )

    @classmethod
    def check_params(cls, config) -> None:
        super().check_params(config)
        # 私有参数同样从 params 读取（与 from_config 同口径）
        params = config.strategy.params
        if int(params.get("period", DEFAULT_PERIOD)) <= 0:
            raise ValueError("strategy.period 必须大于0")
        if float(params.get("num_std", DEFAULT_NUM_STD)) <= 0:
            raise ValueError("strategy.num_std 必须大于0")

    @classmethod
    def check_legs(cls, day_legs, config) -> None:
        if any(len(legs.contracts) != 1 for legs in day_legs):
            raise ValueError("bollinger 需要单合约（products×roles 每日 1 腿）")

    def __init__(self, config: BollingerConfig):
        super().__init__(config)
        self.bb = BollingerBands(config.period, config.num_std)
        self.bar_type = config.bar_types[0]
        self.instrument_id = self.bar_type.instrument_id
        self.signal = 0  # 当前信号方向
        self.signal_id = 0
        self.target = Decimal(0)
        self.submitted_signal = 0
        self.pending = False

    def on_start(self) -> None:
        if self.cache.instrument(self.instrument_id) is None:
            self.log.error(f"[EMA] 找不到合约 {self.instrument_id}")
            self.stop()
            return

        # if not self.config.adjust:  # 如果不复权则自动刷新 如
        #     self.register_indicator_for_bars(self.bar_type, self.bb)

        super().on_start()
        self.log.info(
            f"[Bollinger] start {self.instrument_id} period={self.config.period} "
            f"num_std={self.config.num_std} qty={self.config.trade_size}",
        )

    def on_bar(self, bar: Bar) -> None:
        super().on_bar(bar)

        if bar.bar_type != self.bar_type:
            return

        # 待补充 其他价格复权
        price = float(self.signal_price(bar))  # 换算close 复权
        self.bb.update_raw(price, price, price)
        if not (self.bb.initialized):
            return

        signal = self.signal
        if self.signal == 0:
            if price <= self.bb.lower:   signal = 1
            elif price >= self.bb.upper: signal = -1
        elif self.signal == 1: # 持多:回中轨 → 离场
            if price >= self.bb.middle:  signal = 0
        elif self.signal == -1: # 持空:回中轨 → 离场
            if price <= self.bb.middle:  signal = 0

        if  self.signal != signal:
            self.pending = True
            self.signal = signal
            self.target = Decimal(signal) * self.config.trade_size
            self.signal_id += 1
            self.log.info(f"close={bar.close} target={self.target}")
            self.subbmit_target()
        elif self.pending:
            self.subbmit_target()

        
    def on_stop(self) -> None:
        # 收尾：交叉次数、最终信号/目标、未平仓位数（验收脚本据此断言）
        super().on_stop()
        self.log.info(
            f"positions={self.cache.positions_open_count(strategy_id=self.id)}",
        )


    def report_stats(self, engine) -> None:
        self.log.info(
            f"[BB] signals={self.signal_id} state={self.signal} target={self.target} "
            f"open_positions={self.cache.positions_open_count(strategy_id=self.id)}",
        )

    def subbmit_target(self) -> None:
        if self._exec_algorithm_active():
            self.log.info("算法序列未结束，本轮等待（不追加）")
            return
        # 仓位已等于目标 → 本信号完成
        position = self.position_qty(self.instrument_id)
        if position == self.target:
            self.pending = False
            return
        
        if (
            position != 0
            and self.config.exec_algorithm != "none"
            and self.submitted_signal == self.signal_id
        ):
            self.log.info("本信号算法序列已结束仍未成交，本轮放弃（等待下一信号）")
            self.pending = False
            return
        
        self.set_target(self.target)
        self.submitted_signal = self.signal_id
        if position == 0:
            self.pending = False

        

    def _exec_algorithm_active(self) -> bool:
        # FILLED / CANCELED / EXPIRED / DENIED 等终态订单
        orders = self.cache.orders(
            strategy_id=self.id,
            instrument_id=self.instrument_id,
        )
        ## is_inflight:SUBMITTED ∪ PENDING_CANCEL ∪ PENDING_UPDATE:有请求在途，venue 尚未确认
        ## SUBMITTED:已发往 venue，回执未回 
        ## PENDING_CANCEL/ PENDING_UPDATE——: 撤/改请求已发出，回执未回
        if self.config.exec_algorithm == "reprice":
            return any(o.is_spawned and (o.is_open or o.is_inflight) for o in orders)
        else:
            return any(o.exec_algorithm_id is not None and not o.is_closed for o in orders)