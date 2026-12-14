"""F10：C01 回测装配（D16 标准目录 + BacktestNode 分批回放 + 虚拟户）。

装配顺序与 ``prod/doc`` 的 F01—F12 对应：

1. 原始数据 → 固定真实合约与一分钟 Bar（F02／F03）；
2. 写入 ``ParquetDataCatalog`` 并读回校验（D16）；
3. ``BacktestVenueConfig`` 建一个 SHFE 模拟交易所与 ``SHFE-001`` 账户（D11）；
4. ``ImportableStrategyConfig`` 注入 ``EmaTrendConfig``，由策略在预热后按
   ``trading_start`` 开始发单（D15）；
5. ``chunk_size`` 非空，按批回放；预热段与正式段在同一策略实例内连续（D16）；
6. 运行结束输出订单、成交、持仓、账户、审计、信号与汇总 JSON（F11／F12）。

仅 Bar 路径：``bar_execution=True``、``trade_execution=False``。本仓库没有
可用的 Tick 数据，因此不满足 D05／D16 的 Bar+Tick 主路径，也不补造 Tick；
成交口径为"当根收盘价 ± 保护价差的可成交限价"，见 readme 的差异说明。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from nautilus_trader.backtest.config import (
    BacktestDataConfig,
    BacktestRunConfig,
    BacktestVenueConfig,
)
from nautilus_trader.backtest.node import BacktestNode
from nautilus_trader.config import (
    BacktestEngineConfig,
    DataCatalogConfig,
    ImportableStrategyConfig,
    LoggingConfig,
)
from nautilus_trader.model.data import Bar
from nautilus_trader.model.currencies import CNY
from nautilus_trader.persistence.catalog.parquet import ParquetDataCatalog

from .config import CN_TZ, EmaTrendConfig
from .data import (
    BAR_SPEC,
    DATA_DIR,
    bar_type_for,
    build_contract,
    catalog_summary,
    contract_row,
    data_inventory,
    fee_rate,
    load_basic,
    load_minute_bars,
    ns_text,
    ts_ns,
    write_catalog,
    write_meta,
)
from .strategy import EmaTrendStrategy

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG_DIR = BENCHMARK_ROOT / "catalog"
DEFAULT_OUTPUT_DIR = BENCHMARK_ROOT / "output"


@dataclass(frozen=True)
class BacktestSpec:
    """一次回测的全部可调参数；默认值即 readme 中记录的结果口径。"""

    symbol: str = "rb2605"
    start_day: str = "2026-01-05"
    end_day: str = "2026-04-30"
    trading_start: str = "2026-01-06T09:00:00+08:00"
    fast_ema_period: int = 12
    slow_ema_period: int = 26
    trade_size: int = 2
    starting_balance: str = "1_000_000 CNY"
    account_id: str = "SHFE-001"
    max_order_quantity: str = "5"
    max_position_quantity: str = "2"
    max_daily_sends: int = 200
    daily_close_reserve: int = 20
    order_timeout_bars: int = 2
    limit_offset_ticks: int = 1
    chunk_size: int = 2_000
    bypass_logging: bool = True
    catalog_dir: Path = DEFAULT_CATALOG_DIR
    output_dir: Path = DEFAULT_OUTPUT_DIR
    data_dir: Path = field(default=DATA_DIR)

    def validate(self) -> None:
        if self.start_day > self.end_day:
            raise ValueError("起始交易日不能晚于结束交易日")
        moment = datetime.fromisoformat(self.trading_start)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=CN_TZ)
        if not ts_ns(self.start_day) <= int(moment.timestamp() * 1_000_000_000) <= ts_ns(
            self.end_day,
            23,
            59,
        ):
            raise ValueError("trading_start 必须落在数据区间内")
        if self.fast_ema_period <= 0 or self.fast_ema_period >= self.slow_ema_period:
            raise ValueError("EMA 周期必须满足 0 < fast < slow")
        if self.trade_size <= 0:
            raise ValueError("目标手数必须为正数")
        if Decimal(self.trade_size) > Decimal(self.max_position_quantity):
            raise ValueError("目标手数不能超过本户持仓上限（D07）")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size 必须为正数，D16 要求分批回放")
        if self.limit_offset_ticks < 0:
            raise ValueError("限价保护价差不能为负数")


def prepare_catalog(spec: BacktestSpec) -> tuple[ParquetDataCatalog, object, dict]:
    """原始 feather → 合约/Bar → 标准目录，并返回目录元信息。"""
    spec.validate()
    basic = load_basic(spec.data_dir / "role" / "fut_basic.feather")
    row = contract_row(basic, spec.symbol)
    instrument = build_contract(row)
    bars, used_days = load_minute_bars(
        instrument,
        start_day=spec.start_day,
        end_day=spec.end_day,
        kline_dir=spec.data_dir / "kline" / "fut",
    )
    if not bars:
        raise RuntimeError(
            f"{spec.symbol} 在 {spec.start_day}—{spec.end_day} 没有可用的分钟 Bar",
        )
    catalog = write_catalog(spec.catalog_dir, instrument, bars)
    rate, fee_note = fee_rate(row)
    meta = {
        "spec": {key: str(value) for key, value in asdict(spec).items()},
        "contract": {
            "instrument_id": instrument.id.value,
            "raw_symbol": instrument.raw_symbol,
            "underlying": instrument.underlying,
            "venue": instrument.id.venue.value,
            "price_precision": instrument.price_precision,
            "price_increment": str(instrument.price_increment),
            "multiplier": str(instrument.multiplier),
            "activation": ns_text(instrument.activation_ns),
            "expiration": ns_text(instrument.expiration_ns),
            "margin_init": str(instrument.margin_init),
            "margin_maint": str(instrument.margin_maint),
            "fee_rate": rate,
            "fee_note": fee_note,
        },
        "data": {
            **catalog_summary(catalog, instrument),
            "trading_days": len(used_days),
            "first_day": datetime.strptime(used_days[0], "%Y%m%d").strftime("%Y-%m-%d"),
            "last_day": datetime.strptime(used_days[-1], "%Y%m%d").strftime("%Y-%m-%d"),
            "bar_spec": BAR_SPEC,
            "session": "09:00—15:00（日盘，北京时间）",
            "source_kline_dir": str(spec.data_dir / "kline" / "fut"),
        },
        "inventory": data_inventory(spec.data_dir),
    }
    write_meta(spec.catalog_dir, meta)
    return catalog, instrument, meta


def build_run_config(spec: BacktestSpec, instrument, catalog: ParquetDataCatalog) -> BacktestRunConfig:
    """装配 BacktestNode 配置：虚拟户、策略注入、Bar 数据与分批。"""
    bar_type = bar_type_for(instrument)
    strategy_config = EmaTrendConfig(
        instrument_id=instrument.id,
        bar_type=bar_type,
        trading_start=spec.trading_start,
        fast_ema_period=spec.fast_ema_period,
        slow_ema_period=spec.slow_ema_period,
        trade_size=spec.trade_size,
        account_id=spec.account_id,
        base_currency="CNY",
        max_order_quantity=spec.max_order_quantity,
        max_position_quantity=spec.max_position_quantity,
        max_daily_sends=spec.max_daily_sends,
        daily_close_reserve=spec.daily_close_reserve,
        order_timeout_bars=spec.order_timeout_bars,
        limit_offset_ticks=spec.limit_offset_ticks,
    )
    engine_config = BacktestEngineConfig(
        logging=LoggingConfig(bypass_logging=spec.bypass_logging),
        strategies=[
            ImportableStrategyConfig(
                strategy_path=EmaTrendStrategy.fully_qualified_name(),
                config_path=EmaTrendConfig.fully_qualified_name(),
                config={
                    "order_id_tag": "001",
                    "instrument_id": str(instrument.id),
                    "bar_type": str(bar_type),
                    **{
                        key: getattr(strategy_config, key)
                        for key in (
                            "trading_start",
                            "fast_ema_period",
                            "slow_ema_period",
                            "trade_size",
                            "account_id",
                            "base_currency",
                            "max_order_quantity",
                            "max_position_quantity",
                            "max_daily_sends",
                            "daily_close_reserve",
                            "order_timeout_bars",
                            "limit_offset_ticks",
                        )
                    },
                },
            ),
        ],
        catalogs=[DataCatalogConfig(path=str(catalog.path))],
    )
    return BacktestRunConfig(
        engine=engine_config,
        data=[
            BacktestDataConfig(
                data_cls=Bar,
                catalog_path=str(catalog.path),
                instrument_id=instrument.id,
                bar_spec=BAR_SPEC,
                start_time=f"{spec.start_day}T09:00:00+08:00",
                end_time=f"{spec.end_day}T15:01:00+08:00",
            ),
        ],
        venues=[
            BacktestVenueConfig(
                name=instrument.id.venue.value,
                oms_type="NETTING",
                account_type="MARGIN",
                base_currency="CNY",
                starting_balances=[spec.starting_balance],
                default_leverage=1.0,
                bar_execution=True,
                trade_execution=False,
                liquidity_consumption=False,
                use_reduce_only=True,
            ),
        ],
        start=f"{spec.start_day}T09:00:00+08:00",
        end=f"{spec.end_day}T15:01:00+08:00",
        chunk_size=spec.chunk_size,
        raise_exception=True,
        dispose_on_completion=False,
    )


def run_backtest(spec: BacktestSpec | None = None) -> dict:
    """执行一次完整回测，写出报告并返回汇总字典。"""
    spec = spec or BacktestSpec()
    started = time.perf_counter()
    catalog, instrument, meta = prepare_catalog(spec)
    run_config = build_run_config(spec, instrument, catalog)

    node = BacktestNode(configs=[run_config])
    try:
        node.build()
        engine = node.get_engine(run_config.id)
        node.run()
        strategy: EmaTrendStrategy = engine.trader.strategies()[0]
        elapsed = time.perf_counter() - started

        trader = engine.trader
        orders = trader.generate_orders_report()
        fills = trader.generate_order_fills_report()
        positions = trader.generate_positions_report()
        account = trader.generate_account_report(venue=instrument.id.venue)
        analyzer = engine.portfolio.analyzer
        performance = {}
        try:
            performance["pnls"] = analyzer.get_performance_stats_pnls(currency=CNY)
        except Exception as exc:  # 无平仓盈亏时不生成 PnL 统计
            performance["pnls_error"] = str(exc)
        try:
            performance["returns"] = analyzer.get_performance_stats_returns()
        except Exception as exc:
            performance["returns_error"] = str(exc)
        try:
            performance["general"] = analyzer.get_performance_stats_general()
        except Exception as exc:
            performance["general_error"] = str(exc)

        output_dir = Path(spec.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        reports = {
            "orders": output_dir / "orders.csv",
            "fills": output_dir / "fills.csv",
            "positions": output_dir / "positions.csv",
            "account": output_dir / "account.csv",
            "audit": output_dir / "audit.csv",
            "signals": output_dir / "signals.csv",
            "summary": output_dir / "summary.json",
            "catalog_meta": output_dir / "catalog_meta.json",
        }
        orders.to_csv(reports["orders"], index=False)
        fills.to_csv(reports["fills"], index=False)
        positions.to_csv(reports["positions"], index=False)
        account.to_csv(reports["account"], index=False)
        if strategy.proxy is not None:
            strategy.proxy.audit_frame().to_csv(reports["audit"], index=False)
        import pandas as pd

        pd.DataFrame(strategy.signals).to_csv(reports["signals"], index=False)
        reports["catalog_meta"].write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        proxy_snapshot = strategy.proxy.snapshot() if strategy.proxy else {}
        summary = {
            "spec": {key: str(value) for key, value in asdict(spec).items()},
            "catalog": meta,
            "counts": {
                "orders": int(len(orders)),
                "fills": int(len(fills)),
                "positions": int(len(positions)),
                "signals": len(strategy.signals),
                "warmup_bars": strategy.warmup_bars,
                "bars": proxy_snapshot.get("stats", {}).get("bars", 0),
                "open_orders_at_end": int(
                    (~orders["status"].isin(["FILLED", "CANCELED", "EXPIRED", "REJECTED", "DENIED"])).sum()
                )
                if len(orders)
                else 0,
            },
            "strategy": {
                "trading_start": spec.trading_start,
                "fast_ema_period": spec.fast_ema_period,
                "slow_ema_period": spec.slow_ema_period,
                "trade_size": spec.trade_size,
                "risk_limits": {
                    "max_order_quantity": spec.max_order_quantity,
                    "max_position_quantity": spec.max_position_quantity,
                    "max_daily_sends": spec.max_daily_sends,
                    "daily_close_reserve": spec.daily_close_reserve,
                },
            },
            "execution": proxy_snapshot,
            "performance": performance,
            "reports": {name: str(path) for name, path in reports.items()},
            "elapsed_seconds": round(elapsed, 3),
            "reserved_at_end": proxy_snapshot.get("funds", {}).get("reserved_total"),
        }
        reports["summary"].write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return summary
    finally:
        try:
            node.dispose()
        except Exception:
            pass