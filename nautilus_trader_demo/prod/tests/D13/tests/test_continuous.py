"""连续复权输入：NT BarType、原生参数与历史请求／订阅接线。"""

from __future__ import annotations

import unittest

from nautilus_trader.model.enums import ContinuousFutureAdjustmentType

from futures_term.continuous import (
    ContinuousInputMixin,
    continuous_bar_type,
    continuous_params,
)


class FakeComponent(ContinuousInputMixin):
    def __init__(self):
        self.requests = []
        self.subscriptions = []
        self.callback = None

    def request_aggregated_bars(self, bar_types, start, end, callback=None, params=None):
        self.requests.append(
            {
                "bar_types": bar_types,
                "start": start,
                "end": end,
                "params": params,
            },
        )
        self.callback = callback

    def subscribe_bars(self, bar_type, params=None):
        self.subscriptions.append((bar_type, params))


class ContinuousBarTypeTests(unittest.TestCase):
    def test_bar_type_uses_continuous_identifier(self):
        target = continuous_bar_type("SHFE", "RB")
        self.assertEqual(str(target), "RB.SHFE-1-MINUTE-LAST-INTERNAL@1-MINUTE-EXTERNAL")

    def test_params_require_transitions(self):
        with self.assertRaisesRegex(ValueError, "非空换月记录"):
            continuous_params([], ContinuousFutureAdjustmentType.BACKWARD_SPREAD)

    def test_params_keep_transitions_and_mode(self):
        transitions = [{"transition_time_ns": 1}]
        params = continuous_params(
            transitions,
            ContinuousFutureAdjustmentType.BACKWARD_SPREAD,
        )
        self.assertEqual(params["continuous_future_transitions"], transitions)
        self.assertEqual(
            params["continuous_future_adjustment_mode"],
            ContinuousFutureAdjustmentType.BACKWARD_SPREAD,
        )


class PrepareContinuousInputTests(unittest.TestCase):
    def test_requests_history_then_subscribes_with_same_params(self):
        component = FakeComponent()
        transitions = [{"transition_time_ns": 1}]
        target = component.prepare_continuous_input(
            transitions,
            "2026-12-08T09:01:00Z",
            "2026-12-08T09:11:00Z",
            venue="SHFE",
            product="RB",
            adjustment_mode=ContinuousFutureAdjustmentType.BACKWARD_SPREAD,
        )
        self.assertEqual(str(target), "RB.SHFE-1-MINUTE-LAST-INTERNAL@1-MINUTE-EXTERNAL")
        self.assertEqual(len(component.requests), 1)
        request = component.requests[0]
        self.assertEqual(request["bar_types"], [target])
        self.assertEqual(request["start"], "2026-12-08T09:01:00Z")
        self.assertEqual(request["end"], "2026-12-08T09:11:00Z")

        self.assertEqual(component.subscriptions, [])
        component.callback("request-id")
        self.assertEqual(len(component.subscriptions), 1)
        subscribed_type, subscribed_params = component.subscriptions[0]
        self.assertEqual(subscribed_type, target)
        self.assertEqual(subscribed_params, request["params"])
        self.assertEqual(
            subscribed_params["continuous_future_adjustment_mode"],
            ContinuousFutureAdjustmentType.BACKWARD_SPREAD,
        )


if __name__ == "__main__":
    unittest.main()