"""S5 执行算法：limit-reprice（D01 17 平移）。

主单远价挂单，子单超时撤销后按 `reprice_step` 追价重报，
主单保持 INITIALIZED，直到成交或次数耗尽。TWAP 直接使用官方示例。
"""

from datetime import timedelta
from decimal import Decimal

from nautilus_trader.config import ExecAlgorithmConfig
from nautilus_trader.execution.algorithm import ExecAlgorithm
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderCanceled
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import ExecAlgorithmId

"""
  ┌─────────────────────────────────────────┬──────────────────────────────────────┬──────┬──────────┐
  │                  状态                   │                 含义                 │ open │ inflight │
  ├─────────────────────────────────────────┼──────────────────────────────────────┼──────┼──────────┤
  │ INITIALIZED                             │ 已创建未提交（reprice 的主单停在这） │  –   │    –     │
  ├─────────────────────────────────────────┼──────────────────────────────────────┼──────┼──────────┤
  │ SUBMITTED                               │ 已发往 venue，回执未回               │  –   │    ✅    │
  ├─────────────────────────────────────────┼──────────────────────────────────────┼──────┼──────────┤
  │ ACCEPTED                                │ venue 已受理，挂在簿上               │  ✅  │    –     │
  ├─────────────────────────────────────────┼──────────────────────────────────────┼──────┼──────────┤
  │ TRIGGERED                               │ 触发单已触发待转正式单               │  ✅  │    –     │
  ├─────────────────────────────────────────┼──────────────────────────────────────┼──────┼──────────┤
  │ PARTIALLY_FILLED                        │ 部分成交，余量仍挂                   │  ✅  │    –     │
  ├─────────────────────────────────────────┼──────────────────────────────────────┼──────┼──────────┤
  │ PENDING_CANCEL / PENDING_UPDATE         │ 撤/改请求已发出，回执未回            │  ✅  │    ✅    │
  ├─────────────────────────────────────────┼──────────────────────────────────────┼──────┼──────────┤
  │ DENIED/REJECTED/CANCELED/EXPIRED/FILLED │ 终态（is_closed_c，432 行）          │  –   │    –     │
  └─────────────────────────────────────────┴──────────────────────────────────────┴──────┴──────────┘

"""

class LimitRepriceExecAlgorithm(ExecAlgorithm):
    def __init__(self) -> None:
        super().__init__(
            ExecAlgorithmConfig(exec_algorithm_id=ExecAlgorithmId("LIMIT-REPRICE")),
        )
        self._jobs = {}

    def on_order(self, order) -> None:
        params = order.exec_algorithm_params or {}
        self._jobs[order.client_order_id] = {
            "wait": float(params.get("reprice_wait_seconds", "60")),
            "max_attempts": int(params.get("reprice_max_attempts", "3")),
            "step": int(params.get("reprice_step", "1")),
            "attempts": 0,
            "filled": Decimal(0),
            "price": order.price,
            "child": None,
        }
        self._spawn(order)

    def _spawn(self, primary) -> None:
        job = self._jobs[primary.client_order_id]
        instrument = self.cache.instrument(primary.instrument_id)
        quantity = instrument.make_qty(primary.quantity.as_decimal() - job["filled"])
        child = self.spawn_limit(
            primary,
            quantity,
            job["price"],
            reduce_only=primary.is_reduce_only,
            reduce_primary=False,
        )
        job["child"] = child.client_order_id
        job["attempts"] += 1
        self.submit_order(child)
        name = primary.client_order_id.value
        if name in self.clock.timer_names:
            self.clock.cancel_timer(name)
        self.clock.set_timer(
            name=name,
            interval=timedelta(seconds=job["wait"]),
            callback=self.on_time_event,
        )
        self.log.info(
            f"[A1] 子单 {child.client_order_id} 第 {job['attempts']} 次 price={child.price}",
        )

    def on_time_event(self, event) -> None:
        primary = self.cache.order(ClientOrderId(event.name))
        if primary is None:
            return
        job = self._jobs.get(primary.client_order_id)
        if job is None:
            return  # 子单成交与定时器同时触发时，序列可能已结束
        child = self.cache.order(job["child"])
        if child is not None and child.is_open:
            self.log.info(f"[A1] 超时撤单 {child.client_order_id}")
            self.cancel_order(child)

    def on_order_event(self, event) -> None:
        for primary_id, job in list(self._jobs.items()):
            if job["child"] != event.client_order_id:
                continue
            if isinstance(event, OrderFilled):
                job["filled"] += event.last_qty.as_decimal()
                if job["filled"] >= self.cache.order(primary_id).quantity.as_decimal():
                    self._finish(primary_id, "filled")
            elif isinstance(event, OrderCanceled):
                if job["attempts"] >= job["max_attempts"]:
                    self._finish(primary_id, "attempts")
                else:
                    primary = self.cache.order(primary_id)
                    instrument = self.cache.instrument(primary.instrument_id)
                    step = instrument.price_increment.as_decimal() * job["step"]
                    price = job["price"].as_decimal() + (
                        step if primary.side == OrderSide.BUY else -step
                    )
                    job["price"] = instrument.make_price(price)
                    self.log.info(
                        f"[A1] 重报 {primary_id} 第 {job['attempts'] + 1} 次 price={job['price']}",
                    )
                    self._spawn(primary)

    def _finish(self, primary_id, reason) -> None:
        job = self._jobs.pop(primary_id)
        if primary_id.value in self.clock.timer_names:
            self.clock.cancel_timer(primary_id.value)
        self.log.info(
            f"[A1] 结束 {primary_id} reason={reason} "
            f"attempts={job['attempts']} filled={job['filled']}",
        )