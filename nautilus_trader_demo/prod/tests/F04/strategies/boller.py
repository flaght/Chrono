"""布林带策略：下穿下轨做多 / 上穿上轨做空 / 回中轨离场；换月合约段跟随。

- 指标口径：NT ``BollingerBands(period, k)``，三值同喂复权 close（典型价=close，
  中轨 SMA、带宽 k×总体标准差）；adjust=false 时 ``signal_price`` 返回原始 close；
- 信号形状：边沿触发（仅状态迁移提交），未达成走 ``pending`` 逐 bar 重试通道，
  执行统一走唯一 ``set_target`` 执行面（E1-E4/B/F 风控链由基类输出）；
- 换月：``prepared.day_legs`` 建 交易日→当日主力 映射；主力切换首根 bar 撤旧腿
  在途、平旧腿仓位、切换 bar_type；adjust=true 时窗口连续不 reset，否则 reset
  冷启动 period 根（raw 价换约必跳空）。
"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from kchs.frames import trading_day
from kchs.strategy import UnifiedConfig
from kchs.strategy import UnifiedStrategy
from kchs.strategy import common_config


class BollingerConfig(UnifiedConfig, frozen=True):
    period: int = 20
    num_std: float = 2.0
    trade_size: Decimal = Decimal(1)  # 下单手数
    adjust: bool = False  # 信号层是否后复权（跨换月窗口连续）


class BollingerStrategy(UnifiedStrategy):
    frame_driven = False  # 单腿逐 bar 直连（EMA 同型），不走帧门控
    stage = "bb"
    needs_bar = True  # 启动期校验配置 bar

    # ── 装配 ──

    @classmethod
    def from_config(cls, config, prepared):
        # 不截断 bar_types：订阅全部合约，换月日新主力 bar 才能到达
        common = common_config(config, prepared)
        strategy = cls(
            BollingerConfig(
                strategy_id="BB",
                adjust=config.strategy.adjust,
                period=config.strategy.period,
                num_std=config.strategy.num_std,
                trade_size=Decimal(config.strategy.trade_size),
                **common,
            ),
        )
        # 复权段乘数由 run_backtest 入口统一注入；day_map 是本策略私有的换月索引
        strategy.set_day_map(prepared.day_legs, common["bar_types"])
        return strategy

    @classmethod
    def check_params(cls, config) -> None:
        super().check_params(config)
        if config.strategy.period <= 0:
            raise ValueError("strategy.period 必须大于0")
        if config.strategy.num_std <= 0:
            raise ValueError("strategy.num_std 必须大于0")

    @classmethod
    def check_legs(cls, day_legs, config) -> None:
        if any(len(legs.contracts) != 1 for legs in day_legs):
            raise ValueError("bollinger 需要单合约（products×roles 每日 1 腿）")

    def set_day_map(self, day_legs, bar_types) -> None:
        """逐日主力映射：{"%Y%m%d": 当日主力的 BarType}（无该合约数据的日跳过）。"""
        bt_by_symbol = {bt.instrument_id.symbol.value: bt for bt in bar_types}
        self._day_map: dict[str, BarType] = {}
        for legs in day_legs:
            bt = bt_by_symbol.get(legs.contracts[0])
            if bt is not None:
                self._day_map[legs.key] = bt

    def __init__(self, config: BollingerConfig):
        super().__init__(config)
        self.bb = BollingerBands(config.period, config.num_std)
        self._day_map: dict[str, BarType] = {}
        self.bar_type: BarType | None = None  # 当前主力腿（首根当日主力 bar 时确立）
        self.instrument_id: InstrumentId | None = None
        self.signal = 0  # 状态：1 多 / -1 空 / 0 平
        self.signal_id = 0  # 信号版本号（状态迁移才 +1）
        self.submitted_signal = 0  # 最近一次已提交委托的信号版本
        self.target = Decimal(0)
        self.pending = False  # 目标未达成，待逐 bar 重试
        self.rolls = 0

    # ── 生命周期 ──

    def on_start(self) -> None:
        super().on_start()
        self.log.info(
            f"[BB] start day_map={len(self._day_map)} period={self.config.period} "
            f"num_std={self.config.num_std} qty={self.config.trade_size} "
            f"adjust={self.config.adjust}",
        )

    def on_bar(self, bar: Bar) -> None:
        super().on_bar(bar)

        want = self._day_map.get(trading_day(bar))
        if want is None or bar.bar_type != want:
            return  # 非当日主力腿（含换月日的旧腿）→ 忽略

        if self.bar_type is None:
            self.bar_type = want  # 首个主力 bar：确立当前腿，不算 roll
            self.instrument_id = want.instrument_id
        elif want != self.bar_type:
            self._roll(want)

        price = float(self.signal_price(bar))  # adjust 时为复权 close，否则原始 close
        self.bb.update_raw(price, price, price)  # 三值同喂 → 典型价=close，教科书口径
        if not self.bb.initialized:
            return  # 窗口未满 period 根（含 reset 后冷启动）

        # ── 状态机：带穿越入场，回中轨离场；默认维持原状态 ──
        signal = self.signal
        if self.signal == 0:
            if price <= self.bb.lower:  # 下穿下轨 → 做多（均值回归）
                signal = 1
            elif price >= self.bb.upper:  # 上穿上轨 → 做空
                signal = -1
        elif self.signal == 1:
            if price >= self.bb.middle:  # 多单回中轨 → 离场
                signal = 0
        else:
            if price <= self.bb.middle:  # 空单回中轨 → 离场
                signal = 0

        if signal != self.signal:  # 边沿触发：仅状态迁移算新信号
            self.signal = signal
            self.target = Decimal(signal) * self.config.trade_size
            self.signal_id += 1
            self.pending = True
            self.log.info(
                f"[BB] signal={signal} close={bar.close} mid={self.bb.middle:.2f} "
                f"upper={self.bb.upper:.2f} lower={self.bb.lower:.2f} target={self.target}",
            )
            self.submit_target()
        elif self.pending:  # 未达成 → 逐 bar 重试（在途时执行面差额=0/E3 自动空转）
            self.submit_target()

    def _roll(self, new_bar_type: BarType) -> None:
        """换月：撤旧腿在途 → 平旧腿 → 切换当前腿 → 状态归零（与仓位对齐）。"""
        old_id = self.instrument_id
        self.cancel_all(old_id)
        self.set_target(Decimal(0), instrument_id=old_id)
        self.bar_type = new_bar_type
        self.instrument_id = new_bar_type.instrument_id
        self.signal = 0
        self.target = Decimal(0)
        self.pending = False
        self.rolls += 1
        if not self.config.adjust:
            self.bb.reset()  # 不复权：raw 价换约跳空会污染窗口，冷启动 period 根
        self.log.info(
            f"[BB] roll #{self.rolls} {old_id} -> {self.instrument_id} "
            f"bb={'连续(adjust)' if self.config.adjust else 'reset'}",
        )

    def on_stop(self) -> None:
        super().on_stop()
        self.log.info(
            f"[BB] stop signals={self.signal_id} rolls={self.rolls} state={self.signal} "
            f"target={self.target} positions={self.cache.positions_open_count(strategy_id=self.id)}",
        )

    def report_stats(self, engine) -> None:
        self.log.info(
            f"[BB] signals={self.signal_id} rolls={self.rolls} state={self.signal} "
            f"target={self.target} "
            f"open_positions={self.cache.positions_open_count(strategy_id=self.id)}",
        )

    # ── 提交链（EMA 同构，唯一执行面）──

    def submit_target(self) -> None:
        if self._exec_algorithm_active():
            self.log.info("[BB] 算法序列未结束，本轮等待（不追加）")
            return
        position = self.position_qty(self.instrument_id)
        if position == self.target:  # 已达成 → 本信号完成
            self.pending = False
            return
        if (
            self.config.exec_algorithm != "none"
            and position != 0
            and self.submitted_signal == self.signal_id
        ):
            # 本信号的主单序列已结束仍未成交（如 reprice 远价），不再重开
            self.log.info("[BB] 本信号算法序列已结束仍未成交，本轮放弃（等待下一信号）")
            self.pending = False
            return
        # 与 EMA 的一处有意差异：不保留“position==0 时清 pending”，
        # 入场委托同样享受逐 bar 重试，保证“信号=仓位”契约（频率由预算链兜底）。
        self.set_target(self.target, instrument_id=self.instrument_id)
        self.submitted_signal = self.signal_id

    def _exec_algorithm_active(self) -> bool:
        """算法序列是否仍在推进：reprice 看活子单；twap 等看主单未 closed。"""
        orders = self.cache.orders(
            strategy_id=self.id,
            instrument_id=self.instrument_id,
        )
        if self.config.exec_algorithm == "reprice":
            return any(o.is_spawned and (o.is_open or o.is_inflight) for o in orders)
        return any(o.exec_algorithm_id is not None and not o.is_closed for o in orders)
