"""R01 策略：EMA 交叉（正常信号）。"""

from __future__ import annotations

from decimal import Decimal

from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar

from kchs.strategy import UnifiedConfig
from kchs.strategy import UnifiedStrategy
from kchs.strategy import common_config

DEFAULT_FAST = 12  # 快线默认周期（Bar 根数）
DEFAULT_SLOW = 26  # 慢线默认周期（Bar 根数）


class EmaCrossConfig(UnifiedConfig, frozen=True):
    """EMA 策略参数（对应 JSON 的 strategy 段）。"""

    fast_period: int = DEFAULT_FAST  # 快线周期（Bar 根数）
    slow_period: int = DEFAULT_SLOW  # 慢线周期（Bar 根数），必须大于 fast
    trade_size: Decimal = Decimal(1)  # 每次下单手数；tick/乘数在 instrument 里
    adjust: bool = False  # True=信号价乘复权因子；撮合与账务仍用原始价


class EmaCrossStrategy(UnifiedStrategy):
    """快线上穿慢线做多，下穿做空；目标仓位统一走 S3 执行面。"""

    frame_driven = False  # 直连模式：on_bar 内直接出信号，不走 FrameGate 多腿齐帧
    stage = "ema"  # [PERF]/报告里的阶段名
    needs_bar = True  # 订阅 Bar（只取第一条 bar_type，见 from_config）

    @classmethod
    def from_config(cls, config, prepared):
        # 1) 公共配置：strategy_id/venue/bar_types/full_output 等由 kchs 统一装配
        common = common_config(config, prepared)
        # 2) EMA 只用第一条 bar_type（单品种单合约）
        common["bar_types"] = common["bar_types"][:1]
        # 3) 策略私有参数（fast/slow）从 params 读，通用字段直接取
        params = config.strategy.params
        # 复权段乘数由 run_backtest 入口统一注入（set_adjustment_factors），策略侧无接线义务
        return cls(
            EmaCrossConfig(
                strategy_id="EMA",
                adjust=config.strategy.adjust,
                fast_period=int(params.get("fast_period", DEFAULT_FAST)),
                slow_period=int(params.get("slow_period", DEFAULT_SLOW)),
                trade_size=Decimal(config.strategy.trade_size),
                **common,  # 公共配置（bar_types/venue/full_output 等）
            ),
        )

    @classmethod
    def check_params(cls, config) -> None:
        # 先跑基类通用校验（区间/数据/账户等），再校 EMA 自身约束
        super().check_params(config)
        params = config.strategy.params
        fast = int(params.get("fast_period", DEFAULT_FAST))
        slow = int(params.get("slow_period", DEFAULT_SLOW))
        if fast >= slow:
            raise ValueError("strategy.fast_period 必须小于 slow_period")

    @classmethod
    def check_legs(cls, day_legs, config) -> None:
        # EMA 是单合约策略：每天每品种只允许 1 条腿
        if any(len(leg.contracts) != 1 for leg in day_legs):
            raise ValueError("ema 需要单合约（products×roles 每日 1 腿）")

    def __init__(self, config: EmaCrossConfig):
        super().__init__(config)
        # 两个 NT 指标：fast/slow EMA
        self.fast_ema = ExponentialMovingAverage(config.fast_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_period)
        self.bar_type = config.bar_types[0]  # 订阅的 bar 类型（含合约）
        self.instrument_id = self.bar_type.instrument_id  # 交易合约
        self.signal = 0  # 当前信号方向：1 多 / -1 空
        self.signal_id = 0  # 信号序号：每次翻转 +1
        self.target = Decimal(0)  # 当前目标手数（方向 × trade_size）
        self.submitted_signal = 0  # 已提交执行的信号序号
        self.pending = False  # 目标已产生但尚未同步到执行面
        self.crosses = 0  # 累计交叉翻转次数（收尾日志用）

    def on_start(self) -> None:
        # 1) 合约必须已在缓存（prepare 阶段由 fut_basic 构造 instrument）
        if self.cache.instrument(self.instrument_id) is None:
            self.log.error(f"[EMA] 找不到合约 {self.instrument_id}")
            self.stop()
            return

        # 2) 不复权：把指标注册给 bar_type，NT 每根 bar 自动喂给两个 EMA；
        #    复权：价格要先乘因子，不能自动喂，改为 on_bar 里手动 update_raw
        if not self.config.adjust:
            self.register_indicator_for_bars(self.bar_type, self.fast_ema)
            self.register_indicator_for_bars(self.bar_type, self.slow_ema)
        # 3) 父类启动（订阅 bar 等）+ 启动摘要日志
        super().on_start()
        self.log.info(
            f"[EMA] start {self.instrument_id} fast={self.config.fast_period} "
            f"slow={self.config.slow_period} qty={self.config.trade_size}",
        )

    def on_bar(self, bar: Bar) -> None:
        # 1) 统一入口：先走父类刷新缓存（last_bars/bar_counts）
        super().on_bar(bar)
        # 2) 只处理订阅的 bar_type（多订阅时兜底过滤）
        if bar.bar_type != self.bar_type:
            return
        # 3) 推进指标：复权 → 用 signal_price 乘因子后手动喂收盘价；
        #    不复权 → 指标由注册机制自动更新；系统未初始化前不出信号
        if self.config.adjust:
            price = float(self.signal_price(bar))
            self.fast_ema.update_raw(price)
            self.slow_ema.update_raw(price)
            if not (self.fast_ema.initialized and self.slow_ema.initialized):
                return
        elif not self.indicators_initialized():
            return

        # 4) 交叉判定：快线 >= 慢线 → 多，否则空
        long = self.fast_ema.value >= self.slow_ema.value
        signal = 1 if long else -1
        if signal != self.signal:
            # 4.1 翻转：更新方向/信号序号/交叉计数，目标 = 方向 × 手数
            self.signal = signal
            self.signal_id += 1
            self.crosses += 1
            self.target = Decimal(signal) * self.config.trade_size
            self.pending = True
            self.log.info(
                f"[EMA] cross {'LONG' if long else 'SHORT'} "
                f"fast={self.fast_ema.value:.2f} slow={self.slow_ema.value:.2f} "
                f"close={bar.close} target={self.target}",
            )
            # 4.2 立即把新目标同步给执行面
            self._sync_target()
        elif self.pending:
            # 4.3 未翻转但上一笔还没同步完（如算法单未结束）→ 重试同步
            self._sync_target()

    def _sync_target(self) -> None:
        # E3 拦截 1：算法序列还在推进（TWAP 跨 bar / reprice 子单还挂着）→ 本轮不追加
        if self.config.exec_algorithm != "none" and self._exec_algorithm_active():
            self.log.info("[E3] 算法序列未结束，本轮等待（不追加）")
            return
        # 仓位已等于目标 → 本信号完成
        position = self.position_qty(self.instrument_id)
        if position == self.target:
            self.pending = False
            return
        # E3 拦截 2：non-none 算法下主单序列已结束仍未成交（如 reprice 远价）→ 放弃等下一信号
        if (
            self.config.exec_algorithm != "none"
            and position != 0
            and self.submitted_signal == self.signal_id
        ):
            self.log.info("[E3] 本信号算法序列已结束仍未成交，本轮放弃（等待下一信号）")
            self.pending = False
            return
        # 其余交给 set_target：差额单、风控/预算/预留、E1-E5 都在统一执行面处理
        self.set_target(self.target)
        self.submitted_signal = self.signal_id
        if position == 0:
            self.pending = False

    def _exec_algorithm_active(self) -> bool:
        """算法序列是否仍在推进：TWAP 主单跨 Bar 至末片成交；reprice 主单常驻，看子单是否仍挂。"""
        orders = self.cache.orders(
            strategy_id=self.id,
            instrument_id=self.instrument_id,
        )
        # reprice：看 spawn 出来的子单是否还 open/in-flight
        if self.config.exec_algorithm == "reprice":
            return any(o.is_spawned and (o.is_open or o.is_inflight) for o in orders)
        # twap 等：主单带 exec_algorithm_id，未收盘即仍在推进
        return any(o.exec_algorithm_id is not None and not o.is_closed for o in orders)

    def on_stop(self) -> None:
        # 收尾：交叉次数、最终信号/目标、未平仓位数（验收脚本据此断言）
        super().on_stop()
        self.log.info(
            f"[EMA] stop crosses={self.crosses} signal={self.signal} target={self.target} "
            f"positions={self.cache.positions_open_count(strategy_id=self.id)}",
        )