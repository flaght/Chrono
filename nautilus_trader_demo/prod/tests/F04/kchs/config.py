"""F03 配置：回测区间、universe、参考数据、行情源与账户。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from dataclasses import field
from datetime import date
from pathlib import Path

import pandas as pd

ROLES = ("main", "second", "far", "recent")


@dataclass(frozen=True)
class UniverseConfig:
    """合约范围：products × roles；contracts 非空表示显式集合（explicit）。"""

    products: tuple[str, ...]
    roles: tuple[str, ...] = ("main",)
    contracts: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReferenceConfig:
    """合约与复权因子参考数据。"""

    basic_path: str
    structure_path: str
    adjustment_path: str | None = None


@dataclass(frozen=True)
class BarSourceConfig:
    path: str
    bar_spec: str = "1-MINUTE-LAST"


@dataclass(frozen=True)
class TickSourceConfig:
    path: str


@dataclass(frozen=True)
class DailySourceConfig:
    path: str
    bar_spec: str = "1-DAY-LAST"


@dataclass(frozen=True)
class DataConfig:
    """bar / tick / daily 至少启用一个；settlement 可独立启用。"""

    bar: BarSourceConfig | None = None
    tick: TickSourceConfig | None = None
    daily: DailySourceConfig | None = None
    settlement_path: str | None = None
    allow_missing: bool = False

    @property
    def enabled(self) -> list[str]:
        return [
            name
            for name, value in (
                ("bar", self.bar),
                ("tick", self.tick),
                ("daily", self.daily),
            )
            if value is not None
        ]


@dataclass(frozen=True)
class AccountConfig:
    account_id: str = "CCFX-001"
    starting_balance: str = "5000000 CNY"


@dataclass(frozen=True)
class StrategyParams:
    """策略参数：只保留 kchs 直接消费的通用/执行面字段与帧驱动机制字段。

    策略私有参数（如 EMA 的 fast_period、pair 的 entry_z）直接写在 JSON
    strategy 段：未被本类字段识别的键会原样收进 ``params``，由各策略自行
    读取/校验（新增策略不改本文件）。
    """

    class_name: str = "kchs.strategy.SleeveStrategy"
    exec_algorithm: str = "none"
    adjust: bool = False
    trade_size: str = "1"
    view: bool = False
    # 帧驱动机制字段（UnifiedConfig 消费，非业务信号参数）
    decide_every: int = 1
    group: str = "mu"
    anchor: str = "global"
    fill_trade_offset: int = 2
    close_trade_offset: int = -2
    max_order_quantity: int = 35
    max_position_quantity: int = 65
    max_daily_sends: int = 19
    close_reserve: int = 2
    twap_horizon_secs: float = 240.0
    twap_interval_secs: float = 60.0
    reprice_wait_seconds: float = 60.0
    reprice_max_attempts: int = 3
    reprice_step: int = 1
    reprice_trade_offset: int = 50
    settle_time: str = "15:05"
    params: dict = field(default_factory=dict)  # 策略私有参数：JSON 未识别键原样透传


@dataclass(frozen=True)
class BacktestConfig:
    version: str
    trader_id: str
    log_level: str
    start: str
    end: str
    universe: UniverseConfig
    reference: ReferenceConfig
    data: DataConfig
    account: AccountConfig
    strategy: StrategyParams = StrategyParams()
    tearsheet: bool = True

    @property
    def start_ts(self) -> pd.Timestamp:
        return parse_ts(self.start)

    @property
    def end_ts(self) -> pd.Timestamp:
        return parse_ts(self.end)

    @property
    def start_ns(self) -> int:
        return self.start_ts.value

    @property
    def end_ns(self) -> int:
        return self.end_ts.value

    @property
    def start_date(self) -> date:
        # 区间按 Asia/Shanghai 自然日枚举，避免 00:00 本地时间落到 UTC 前一日。
        return self.start_ts.tz_convert("Asia/Shanghai").date()

    @property
    def end_date(self) -> date:
        return self.end_ts.tz_convert("Asia/Shanghai").date()


def parse_ts(value: str | pd.Timestamp) -> pd.Timestamp:
    """无时区值按 Asia/Shanghai；统一转 UTC。"""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("Asia/Shanghai")
    return stamp.tz_convert("UTC")


def parse_day(value: str | date | pd.Timestamp) -> date:
    text = str(value)
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:]))
    return pd.Timestamp(value).date()


def _extra_params(strategy: dict) -> dict:
    """JSON strategy 段中未被 StrategyParams 字段识别的键，原样透传给策略。"""
    known = set(StrategyParams.__dataclass_fields__) - {"class_name", "params"} | {"class"}
    return {key: value for key, value in strategy.items() if key not in known}


def load_config(path: str | Path) -> BacktestConfig:
    raw = json.loads(Path(path).read_text())
    data = raw["data"]
    strategy = raw.get("strategy", {})
    universe = raw["universe"]
    config = BacktestConfig(
        version=raw["version"],
        trader_id=raw["trader_id"],
        log_level=raw.get("log_level", "INFO"),
        start=raw["start"],
        end=raw["end"],
        universe=UniverseConfig(
            products=tuple(str(item).upper() for item in universe["products"]),
            roles=tuple(str(item) for item in universe.get("roles", ("main",))),
            contracts=tuple(
                str(item).upper() for item in universe.get("contracts", [])
            ),
        ),
        reference=ReferenceConfig(
            basic_path=raw["reference"]["basic_path"],
            structure_path=raw["reference"]["structure_path"],
            adjustment_path=raw["reference"].get("adjustment_path"),
        ),
        data=DataConfig(
            bar=_source(data.get("bar"), BarSourceConfig),
            tick=_source(data.get("tick"), TickSourceConfig),
            daily=_source(data.get("daily"), DailySourceConfig),
            settlement_path=(data.get("settlement") or {}).get("path"),
            allow_missing=bool(data.get("allow_missing", False)),
        ),
        account=AccountConfig(
            account_id=raw.get("account", {}).get("account_id", "CCFX-001"),
            starting_balance=raw.get("account", {}).get(
                "starting_balance",
                "5000000 CNY",
            ),
        ),
        strategy=StrategyParams(
            class_name=str(strategy.get("class", "kchs.strategy.SleeveStrategy")),
            exec_algorithm=str(strategy.get("exec_algorithm", "none")),
            adjust=bool(strategy.get("adjust", False)),
            trade_size=str(strategy.get("trade_size", "1")),
            view=bool(strategy.get("view", False)),
            decide_every=int(strategy.get("decide_every", 1)),
            group=str(strategy.get("group", "mu")),
            anchor=str(strategy.get("anchor", "global")),
            fill_trade_offset=int(strategy.get("fill_trade_offset", 2)),
            close_trade_offset=int(strategy.get("close_trade_offset", -2)),
            max_order_quantity=int(strategy.get("max_order_quantity", 35)),
            max_position_quantity=int(strategy.get("max_position_quantity", 65)),
            max_daily_sends=int(strategy.get("max_daily_sends", 19)),
            close_reserve=int(strategy.get("close_reserve", 2)),
            twap_horizon_secs=float(strategy.get("twap_horizon_secs", 240.0)),
            twap_interval_secs=float(strategy.get("twap_interval_secs", 60.0)),
            reprice_wait_seconds=float(strategy.get("reprice_wait_seconds", 60.0)),
            reprice_max_attempts=int(strategy.get("reprice_max_attempts", 3)),
            reprice_step=int(strategy.get("reprice_step", 1)),
            reprice_trade_offset=int(strategy.get("reprice_trade_offset", 50)),
            settle_time=str(strategy.get("settle_time", "15:05")),
            params=_extra_params(strategy),
        ),
        tearsheet=bool(raw.get("tearsheet", True)),
    )
    _validate(config)
    return config


def _source(raw: dict | None, kind: type):
    return kind(**raw) if raw else None


def _validate(config: BacktestConfig) -> None:
    universe = config.universe
    if not universe.products:
        raise ValueError("universe.products 不能为空")
    if universe.contracts:
        pass  # explicit：固定集合，整段加载
    elif not universe.roles:
        raise ValueError("universe.roles 不能为空（或提供 contracts）")
    elif "all" in universe.roles and len(universe.roles) != 1:
        raise ValueError("universe.roles=['all'] 只能单独使用")
    elif any(role not in ROLES for role in universe.roles if role != "all"):
        raise ValueError(f"未知 universe.roles: {universe.roles}")
    if not config.data.enabled:
        raise ValueError("data.bar / data.tick / data.daily 至少启用一个")
    if config.start_ts > config.end_ts:
        raise ValueError(f"start > end: {config.start} > {config.end}")
    strategy = config.strategy
    if strategy.exec_algorithm not in {"none", "twap", "reprice"}:
        raise ValueError(f"未知 strategy.exec_algorithm: {strategy.exec_algorithm}")
    if strategy.exec_algorithm == "twap" and (
        strategy.twap_horizon_secs < strategy.twap_interval_secs
    ):
        raise ValueError("strategy.twap_horizon_secs 必须 >= twap_interval_secs")
    if strategy.anchor not in {"global", "session"}:
        raise ValueError(f"未知 strategy.anchor: {strategy.anchor}")
    if strategy.adjust and config.reference.adjustment_path is None:
        raise ValueError("strategy.adjust=true 需要 reference.adjustment_path")
    for label, path in (
        ("basic_path", config.reference.basic_path),
        ("structure_path", config.reference.structure_path),
        ("adjustment_path", config.reference.adjustment_path),
        ("data.bar", config.data.bar.path if config.data.bar else None),
        ("data.tick", config.data.tick.path if config.data.tick else None),
        ("data.daily", config.data.daily.path if config.data.daily else None),
        ("data.settlement", config.data.settlement_path),
    ):
        if path is not None and not Path(path).exists():
            raise FileNotFoundError(f"{label} 不存在: {path}")
