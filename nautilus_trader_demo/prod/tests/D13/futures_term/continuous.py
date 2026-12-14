"""连续复权分钟 Bar：NT 原生历史请求与订阅的接线。

原生实现承担连续拼接和通用复权：``Actor.request_aggregated_bars``（历史）与
``Actor.subscribe_bars``（实时）都通过 ``params`` 接收同一份可见换月资料。
项目只负责换月记录的来源与可见性，不另建拼接或复权算法。
"""

from __future__ import annotations

from nautilus_trader.model.data import BarType

CONTINUOUS_SPEC = "1-MINUTE-LAST-INTERNAL@1-MINUTE-EXTERNAL"


def continuous_bar_type(venue, product):
    """返回计算用连续标识的 BarType，例如 ``RB.SHFE-...``。"""
    return BarType.from_str(f"{product}.{venue}-{CONTINUOUS_SPEC}")


def continuous_params(transitions, adjustment_mode):
    """构造原生连续行情参数；不指定默认复权方式，由调用方显式选择。"""
    if not transitions:
        raise ValueError("连续行情要求非空换月记录；第一段请使用普通单合约行情入口")
    return {
        "continuous_future_transitions": list(transitions),
        "continuous_future_adjustment_mode": adjustment_mode,
    }


class ContinuousInputMixin:
    """供已注册的 Strategy／Actor 组合原生连续行情入口。"""

    def prepare_continuous_input(
        self,
        visible_transitions,
        history_start,
        history_end,
        venue,
        product,
        adjustment_mode,
    ):
        """先请求历史连续 Bar，完成回调里订阅同一目标的实时连续 Bar。"""
        target = continuous_bar_type(venue, product)
        params = continuous_params(visible_transitions, adjustment_mode)

        def after_history(_request_id):
            self.subscribe_bars(target, params=params)

        self.request_aggregated_bars(
            [target],
            start=history_start,
            end=history_end,
            callback=after_history,
            params=params,
        )
        return target