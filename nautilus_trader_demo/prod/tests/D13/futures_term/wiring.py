"""Live／回测装配：同一 Actor 类，各自创建实例与状态。

回测先注册合约再注册 Actor，由引擎输入推进历史时钟；Live 在合约已进入节点
数据／Cache 后注册另一实例。两处片段位于各自已创建的引擎／节点中，不共用时钟。
"""

from __future__ import annotations

from .actor import FuturesTermActor


def make_term_actor(
    venue,
    product,
    kind,
    schedule_file,
    reference_dir,
    commodity_metric="open_interest",
):
    """构造一个期限结构 Actor 实例。"""
    return FuturesTermActor(
        venue=venue,
        product=product,
        kind=kind,
        schedule_file=schedule_file,
        reference_dir=reference_dir,
        commodity_metric=commodity_metric,
    )


def register_contracts(engine, contracts):
    """把 ``load_contracts`` 返回的合约注册进回测引擎（原生 ``add_instrument``）。"""
    for contract in contracts:
        engine.add_instrument(contract)


def wire_quote_tick_backtest(
    engine,
    venue_settings,
    raw_contract_minute_bars,
    real_contract_quote_ticks,
):
    """分钟 Bar 作输入、真实合约 QuoteTick 驱动盘口与模拟撮合。"""
    engine.add_venue(
        **venue_settings,
        bar_execution=False,
        trade_execution=False,
    )
    engine.add_data(raw_contract_minute_bars)
    engine.add_data(real_contract_quote_ticks)