"""R01 配置：回测区间、universe、参考数据、可选行情源与账户。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class UniverseConfig:
    """合约范围：main / second / main_second / all / explicit。"""

    product: str
    selection: str = "main"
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
    """策略选择；默认保持 S1 空策略，ema 仅显式启用。"""

    kind: str = "sleeve"
    algo: str = "none"
    adjust: bool = False
    fast_period: int = 12
    slow_period: int = 26
    trade_size: str = "1"
    view: bool = False
    fill_offset_ticks: int = 2
    close_offset_ticks: int = -2
    max_order_quantity: int = 35
    max_position_quantity: int = 65
    max_daily_sends: int = 19
    close_reserve: int = 2
    twap_horizon_secs: float = 240.0
    twap_interval_secs: float = 60.0
    reprice_wait_seconds: float = 60.0
    reprice_max_attempts: int = 3
    reprice_step_ticks: int = 1
    reprice_offset_ticks: int = 50
    settle_time: str = "15:05"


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


def load_config(path: str | Path) -> BacktestConfig:
    raw = json.loads(Path(path).read_text())
    data = raw["data"]
    strategy = raw.get("strategy", {})
    config = BacktestConfig(
        version=raw["version"],
        trader_id=raw["trader_id"],
        log_level=raw.get("log_level", "INFO"),
        start=raw["start"],
        end=raw["end"],
        universe=UniverseConfig(
            product=raw["universe"]["product"].upper(),
            selection=raw["universe"].get("selection", "main"),
            contracts=tuple(
                str(item).upper() for item in raw["universe"].get("contracts", [])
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
        ),
        account=AccountConfig(
            account_id=raw.get("account", {}).get("account_id", "CCFX-001"),
            starting_balance=raw.get("account", {}).get(
                "starting_balance",
                "5000000 CNY",
            ),
        ),
        strategy=StrategyParams(
            kind=strategy.get("kind", "sleeve"),
            algo=strategy.get("algo", "none"),
            adjust=bool(strategy.get("adjust", False)),
            fast_period=int(strategy.get("fast_period", 12)),
            slow_period=int(strategy.get("slow_period", 26)),
            trade_size=str(strategy.get("trade_size", "1")),
            view=bool(strategy.get("view", False)),
            fill_offset_ticks=int(strategy.get("fill_offset_ticks", 2)),
            close_offset_ticks=int(strategy.get("close_offset_ticks", -2)),
            max_order_quantity=int(strategy.get("max_order_quantity", 35)),
            max_position_quantity=int(strategy.get("max_position_quantity", 65)),
            max_daily_sends=int(strategy.get("max_daily_sends", 19)),
            close_reserve=int(strategy.get("close_reserve", 2)),
            twap_horizon_secs=float(strategy.get("twap_horizon_secs", 240.0)),
            twap_interval_secs=float(strategy.get("twap_interval_secs", 60.0)),
            reprice_wait_seconds=float(strategy.get("reprice_wait_seconds", 60.0)),
            reprice_max_attempts=int(strategy.get("reprice_max_attempts", 3)),
            reprice_step_ticks=int(strategy.get("reprice_step_ticks", 1)),
            reprice_offset_ticks=int(strategy.get("reprice_offset_ticks", 50)),
            settle_time=str(strategy.get("settle_time", "15:05")),
        ),
    )
    _validate(config)
    return config


def _source(raw: dict | None, kind: type):
    return kind(**raw) if raw else None


def _validate(config: BacktestConfig) -> None:
    if config.universe.selection not in {
        "main",
        "second",
        "main_second",
        "all",
        "explicit",
    }:
        raise ValueError(f"未知 universe.selection: {config.universe.selection}")
    if config.universe.selection == "explicit" and not config.universe.contracts:
        raise ValueError("universe.selection=explicit 时必须提供 contracts")
    if not config.data.enabled:
        raise ValueError("data.bar / data.tick / data.daily 至少启用一个")
    if config.start_ts > config.end_ts:
        raise ValueError(f"start > end: {config.start} > {config.end}")
    if config.strategy.kind not in {"sleeve", "ema"}:
        raise ValueError(f"未知 strategy.kind: {config.strategy.kind}")
    if config.strategy.algo not in {"none", "twap", "reprice"}:
        raise ValueError(f"未知 strategy.algo: {config.strategy.algo}")
    if config.strategy.algo != "none" and config.strategy.kind != "ema":
        raise ValueError("strategy.algo 仅支持 kind=ema")
    if config.strategy.algo == "twap" and (
        config.strategy.twap_horizon_secs < config.strategy.twap_interval_secs
    ):
        raise ValueError("strategy.twap_horizon_secs 必须 >= twap_interval_secs")
    if (
        config.strategy.kind == "ema"
        and config.strategy.fast_period >= config.strategy.slow_period
    ):
        raise ValueError("strategy.fast_period 必须小于 slow_period")
    if config.strategy.kind == "ema" and config.data.bar is None:
        raise ValueError(f"strategy.kind={config.strategy.kind} 需要 data.bar")
    if config.strategy.adjust and config.reference.adjustment_path is None:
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