"""截面动量策略（带教学注释版）：多品种排名 → 多空分散持仓。

思路（经典 cross-sectional momentum）：
    每 ``decide_every`` 个齐备帧,对 universe 内每个品种计算过去 ``lookback``
    根 bar 的复权收益率,排序后做多最强的 ``long_n`` 个、做空最弱的 ``short_n``
    个,每个品种持仓 ``quantity`` 手。

与直连策略(bollinger/ema)的区别:本策略是多合约、跨品种,因此走
``UnifiedStrategy`` 的四步帧链路(frame_driven=True),机制全部在 kchs:

    ① 行情/指标  update(frame)   —— 每个 complete 帧推进窗口(不受触发周期控制)
    ② 统一入口   kchs 的 _on_frame: validate → 触发 → signal → 逐腿执行
    ③ 依赖齐备   FrameGate 按 ts_event 分桶,等当日腿到齐才发帧
    ④ 完整目标   signal(frame) 返回 {InstrumentId: 目标净持仓}(含 0),
                 每腿一次 set_target,反手/预算/风控由执行面统一处理

三个关键口径:
    复权:信号层价格 = bar.close × 当日累计因子(跨换月连续);撮合与账务用原始
         价格(kchs 装配),所以换月只影响排名、不影响成交。
    换月:每个品种的"主力合约"逐日可能切换(structure 表)。持仓跟着腿换:
         换月日前最后一个桶(15:00)强制决策,只平"明天没有行情的腿"——
         既避免幽灵持仓,又不会在换月日 09:31 用跳空的 raw 价产生错误信号。
    排名:收益率相同按品种名字典序打散并列,保证确定性回测(两次运行逐字一致)。
"""

from __future__ import annotations

from collections import deque
from decimal import Decimal

from nautilus_trader.model.identifiers import InstrumentId

from kchs.frames import Frame
from kchs.frames import trading_day
from kchs.output import VENUE
from kchs.strategy import UnifiedConfig
from kchs.strategy import UnifiedStrategy
from kchs.strategy import common_config

LAST_BUCKET_MINUTE_UTC = 420  # 15:00 CST = 07:00 UTC,当日最后一个分钟桶

DEFAULT_LOOKBACK = 240  # 动量窗口:240 个 1-MINUTE 桶 ≈ 一个交易日
DEFAULT_QUANTITY = 1  # 每条腿手数
DEFAULT_LONG_N = 1  # 多头腿数
DEFAULT_SHORT_N = 1  # 空头腿数


class CrossSectionalMomentumConfig(UnifiedConfig, frozen=True):
    """策略配置:通用执行面字段继承 UnifiedConfig,这里只加场景私有参数。

    参考数据(逐日腿/累计因子)不占配置字段——由 from_config 捕获时刻经
    build_legs 建为实例结构(bollinger.set_day_map 同型)。
    """

    lookback: int = DEFAULT_LOOKBACK
    quantity: int = DEFAULT_QUANTITY
    long_n: int = DEFAULT_LONG_N
    short_n: int = DEFAULT_SHORT_N


class CrossSectionalMomentumStrategy(UnifiedStrategy):
    """四步帧链路的截面动量实现;机制(门控/触发/执行)全在基类,这里只写政策。"""

    frame_driven = True  # 走 FrameGate → _on_frame → update/signal 链路
    stage = "csm"  # [PERF] 标签
    full_output = False  # 场景输出风格(同 pair/cross),不打印标准回测全量
    needs_bar = True  # check_params 基类校验要求 data.bar
    # 复权数据(段乘数+品种日度累计因子)由 prepare 一律加载、入口注入,类属性开关已退役

    # ── 装配:JSON → 配置对象(启动期,一次) ──

    @classmethod
    def from_config(cls, config, prepared):
        """把 BacktestConfig × Prepared 翻译成策略私有配置。

        机制参数(group/decide_every/anchor)走通用字段;信号参数(lookback 等)
        从 params 透传读取(kchs 不认识它们)。
        """
        params = config.strategy.params
        strategy = cls(
            CrossSectionalMomentumConfig(
                strategy_id="CSM",
                order_id_tag="CS1",
                lookback=int(params.get("lookback", DEFAULT_LOOKBACK)),
                quantity=int(params.get("quantity", DEFAULT_QUANTITY)),
                long_n=int(params.get("long_n", DEFAULT_LONG_N)),
                short_n=int(params.get("short_n", DEFAULT_SHORT_N)),
                group=config.strategy.group,
                decide_every=config.strategy.decide_every,
                anchor=config.strategy.anchor,
                **common_config(config, prepared),
            ),
        )
        # 捕获时刻唯一一次向 Prepared 取数,建为实例结构(bollinger.set_day_map 同型)
        strategy.build_legs(prepared.day_legs, prepared.cum_factors)
        return strategy

    @classmethod
    def check_params(cls, config) -> None:
        """启动期参数校验(prepare 之前,报错即退出,不创建引擎)。"""
        super().check_params(config)
        if config.reference.adjustment_path is None:
            raise ValueError("cross_sectional 需要 reference.adjustment_path(复权因子)")
        params = config.strategy.params
        if int(params.get("lookback", DEFAULT_LOOKBACK)) <= 0:
            raise ValueError("strategy.lookback 必须 > 0")
        if int(params.get("quantity", DEFAULT_QUANTITY)) <= 0:
            raise ValueError("strategy.quantity 必须 > 0")
        if int(params.get("long_n", DEFAULT_LONG_N)) <= 0 or int(
            params.get("short_n", DEFAULT_SHORT_N)
        ) <= 0:
            raise ValueError("strategy.long_n/short_n 必须 > 0")
        if len(config.universe.products) < 2:
            raise ValueError("截面动量需要 products 至少 2 个品种")

    @classmethod
    def check_legs(cls, day_legs, config) -> None:
        """场景校验(prepare 内):至少 2 个品种才能构成"截面"。"""
        if not day_legs:
            raise ValueError("cross_sectional 需要 products×roles 解析出的逐日腿集合")

    def __init__(self, config: CrossSectionalMomentumConfig):
        super().__init__(config)
        # ④ 持仓意图:品种 → (持仓腿, 方向)。信号翻转/换月时据此产出"平旧"目标
        self._held: dict[str, tuple[InstrumentId, int]] = {}
        self._rolls = 0  # 换月平旧腿次数(report_stats 用)

    def build_legs(self, day_legs, cum_factors) -> None:
        """装配参考数据(from_config 捕获时刻调用一次,此后只读)。

        day_legs:list[ProductLegs] —— resolve_legs 的逐日腿集合;
        cum_factors:{品种: {交易日: 累计因子}} —— load_cum_factors 的结果。
        """
        # 交易日序列 + 索引:换月前瞻("明日腿集合")要用
        self._days = [legs.key for legs in day_legs]
        self._day_index = {key: i for i, key in enumerate(self._days)}
        # 逐日腿表:%Y%m%d → {品种: InstrumentId}。品种是排名单位,合约是当日载体
        self._legs = {
            legs.key: {
                product: InstrumentId.from_str(f"{contract}.{VENUE}")
                for product, contract in legs.legs
            }
            for legs in day_legs
        }
        self._products = tuple(cum_factors)
        # 品种 → {交易日: 累计因子}:把原始 close 折算成连续价格
        self._cum = cum_factors
        # ① 指标状态:每品种一条滚动收益窗口(复权 close),窗口长 lookback+1
        #   (首尾两点求收益)。append 在 update(),与决策触发频率解耦
        self._windows = {
            product: deque(maxlen=self.config.lookback + 1) for product in self._products
        }

    # ── ③ 依赖齐备:告诉门控"今天该到齐哪些腿" ──

    def active_legs(self, bar) -> tuple[InstrumentId, ...]:
        """当日主力腿集合。FrameGate 按桶等齐这些 bar 才发布 complete 帧。"""
        return tuple(self._legs.get(trading_day(bar), {}).values())

    # ── ① 指标推进:每个齐备帧执行一次,不受 decide_every 控制 ──

    def update(self, frame: Frame) -> None:
        """把帧内每根 bar 的复权 close 推进对应品种的窗口。

        价格 × 当日累计因子:同品种换月前后两段合约折算到同一连续序列上,
        收益率不被主力切换的基差跳空污染(复权只在信号层,撮合仍用原始价)。
        """
        day = trading_day(frame.bars[0])
        product_of = {iid: p for p, iid in self._legs[day].items()}
        for bar in frame.bars:
            product = product_of[bar.bar_type.instrument_id]
            self._windows[product].append(float(bar.close) * self._cum[product][day])

    # ── ② 触发控制:默认每 decide_every 帧决策一次;换月日额外强制 ──

    def is_force(self, frame: Frame) -> bool:
        """当日最后一个桶(15:00)强制决策:保证换月平旧腿不受 decide_every 相位影响。"""
        return self._is_last_bucket(frame.ts_event)

    # ── ④ 决策:返回全量目标 {InstrumentId: 目标净持仓}(含 0) ──

    def signal(self, frame: Frame):
        """分派:换月桶先处理旧腿离场,常规桶做排名调仓。"""
        day = trading_day(frame.bars[0])
        if self._is_last_bucket(frame.ts_event):
            return self._roll_targets(day)
        return self._rebalance_targets(day)

    def _rebalance_targets(self, day: str) -> dict | None:
        """排名 → 全量目标;返回 None 表示窗口未满,本轮不决策。

        目标语义(E1):dict 里每个 instrument_id 是"期望的最终净持仓",0 表示
        平掉。基类 _on_frame 逐腿 set_target,差额、在途、反手由执行面处理。
        """
        # 热身期:任何一个品种窗口未满则整体不动(截面排名要求同期可比)
        if any(len(window) < self.config.lookback + 1 for window in self._windows.values()):
            return None

        # 动量分数 = lookback 期复权收益率
        rets = {
            product: window[-1] / window[0] - 1.0
            for product, window in self._windows.items()
        }
        # 升序排名:最弱在前;并列按品种名打散,保证确定性
        ranked = sorted(rets, key=lambda product: (rets[product], product))
        targets = {product: 1 for product in ranked[-self.config.long_n :]}  # 最强做多
        targets.update({product: -1 for product in ranked[: self.config.short_n]})  # 最弱做空

        self.decisions += 1
        day_legs = self._legs[day]
        out: dict[InstrumentId, Decimal] = {}

        # 先清"不再持有/方向变了/换约了"的旧腿 → 目标 0(平)
        for product, (instrument_id, side) in list(self._held.items()):
            if targets.get(product) != side:
                out[instrument_id] = Decimal(0)
                del self._held[product]

        # 再挂新腿(品种 → 当日主力合约作为载体)
        for product, side in targets.items():
            if product not in self._held:
                instrument_id = day_legs[product]
                out[instrument_id] = Decimal(side * self.config.quantity)
                self._held[product] = (instrument_id, side)

        return out

    def _roll_targets(self, day: str) -> dict:
        """换月桶:平掉"明日不再是主力"的持仓腿,只平不开(新腿等下一个常规桶)。

        次日腿集合来自逐日腿表(结构表口径),不依赖行情——今天 15:00 就能确定
        IH2612 明天没有行情了,提前离场,避免把仓位带进无行情的合约变成
        "幽灵持仓"(没有 bar,永远无法平仓)。
        """
        index = self._day_index[day]
        if index + 1 >= len(self._days):  # 区间末日无"明日",跳过
            return {}
        next_legs = set(self._legs[self._days[index + 1]].values())
        out: dict[InstrumentId, Decimal] = {}
        for product, (instrument_id, _) in list(self._held.items()):
            if instrument_id not in next_legs:
                out[instrument_id] = Decimal(0)
                del self._held[product]
                self._rolls += 1
        return out

    @staticmethod
    def _is_last_bucket(ts_event: int) -> bool:
        """ts_event(UTC ns)是否落在当日最后一条分钟桶(15:00 CST)。"""
        return (ts_event // 60_000_000_000) % 1440 == LAST_BUCKET_MINUTE_UTC

    # ── 场景统计(统一入口在 report 阶段调用)──

    def report_stats(self, engine) -> None:
        """期末汇总:决策/委托/成交/换月次数 + 已实现/未实现盈亏。"""
        realized = sum(
            (
                money.as_decimal()
                for money in self.portfolio.realized_pnls(
                    account_id=self.config.account_id,
                ).values()
            ),
            Decimal(0),
        )
        unrealized = sum(
            (
                money.as_decimal()
                for money in self.portfolio.unrealized_pnls(
                    account_id=self.config.account_id,
                ).values()
            ),
            Decimal(0),
        )
        print(
            f"[CSM] decisions={self.decisions} submitted={self.submitted} "
            f"fills={self.fills} rolls={self._rolls} "
            f"realized={realized:.0f} unrealized={unrealized:.0f} "
            f"total={realized + unrealized:.0f}",
            flush=True,
        )
        positions = engine.cache.positions_open(strategy_id=self.id)
        if positions:
            print(f"[CSM] open_positions={len(positions)}", flush=True)
