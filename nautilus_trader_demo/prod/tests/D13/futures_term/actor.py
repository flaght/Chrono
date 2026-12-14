"""有状态期限结构 Actor：NT 原生 Actor／Clock／Cache／MessageBus 组合。

文件读取和选约为项目补充；生命周期、时钟、缓存查询与消息发布复用
``nautilus_trader`` 原生组件。结果字典通过进程内 MessageBus 传递，
不增加外部服务或跨进程对象共享。
"""

from __future__ import annotations

import json
from pathlib import Path

from nautilus_trader.common.actor import Actor
from nautilus_trader.config import ActorConfig
from nautilus_trader.model.identifiers import ComponentId, InstrumentId, Venue
from nautilus_trader.model.instruments import FuturesContract

from .roles import calculate_roles


class FuturesTermActor(Actor):
    """按交易日与到期边界刷新 recent／main／second／far。"""

    def __init__(
        self,
        venue,
        product,
        kind,
        schedule_file,
        reference_dir,
        commodity_metric="open_interest",
    ):
        super().__init__(
            config=ActorConfig(component_id=ComponentId(f"TERM-{venue}-{product}")),
        )
        if kind not in {"commodity", "stock_index"}:
            raise ValueError("不支持的品种类型")
        if commodity_metric not in {"open_interest", "volume"}:
            raise ValueError("商品排名依据只能为昨日持仓量或成交量")
        self.metric = "volume" if kind == "stock_index" else commodity_metric
        self.venue, self.product = Venue(venue), product
        self.schedule_file = Path(schedule_file)
        self.reference_dir = Path(reference_dir)
        self.topic = f"futures.term.{venue}.{product}"
        self.current = None
        self.last_main_id = None
        self.last_main_expiration_ns = 0

    def on_start(self):
        self.days = sorted(
            json.loads(self.schedule_file.read_text(encoding="utf-8")),
            key=lambda d: d["effective_ns"],
        )
        # 合约与日历在启动前准备；新合约资料进入 Cache 后需补注册其边界。
        contracts = self.contracts()
        self.boundaries = sorted(
            {d["effective_ns"] for d in self.days}
            | {c.activation_ns for c in contracts}
            | {c.expiration_ns for c in contracts if c.expiration_ns > 0},
        )
        now_ns = self.clock.timestamp_ns()
        self.refresh()
        for index, boundary_ns in enumerate(self.boundaries):
            if boundary_ns > now_ns:
                self.clock.set_time_alert_ns(
                    name=f"term:{self.product}:{index}",
                    alert_time_ns=boundary_ns,
                    callback=self.refresh,
                )

    def contracts(self):
        return [
            c
            for c in self.cache.instruments(venue=self.venue, underlying=self.product)
            if isinstance(c, FuturesContract)
        ]

    def refresh(self, event=None):
        now_ns = self.clock.timestamp_ns()
        self.current = {"ready": False, "ts_init": now_ns}
        try:
            day = next(
                d for d in reversed(self.days) if d["effective_ns"] <= now_ns
            )
            path = self.reference_dir / f"{day['previous_trade_date']}.json"
            reference = json.loads(path.read_text(encoding="utf-8"))
            roles = calculate_roles(
                self.contracts(),
                day,
                reference,
                now_ns,
                self.metric,
                self.last_main_id,
                self.last_main_expiration_ns,
            )
            if roles["main"] is not None:
                main = self.cache.instrument(roles["main"])
                self.last_main_id = main.id
                self.last_main_expiration_ns = main.expiration_ns
            self.current = {
                "ready": True,
                "trade_date": day["trade_date"],
                "effective_ns": now_ns,
                "valid_until_ns": next(
                    (t for t in self.boundaries if t > now_ns),
                    None,
                ),
                **roles,
            }
        except (OSError, ValueError, KeyError, StopIteration) as exc:
            self.log.warning(f"角色输入未就绪：{exc}")
        self.msgbus.publish(
            topic=self.topic,
            msg=self.current.copy(),
            external_pub=False,
        )

    def on_save(self):
        # 原生钩子：只导出必要业务锚点，实际保存流程沿 D12。
        anchor = {
            "venue": self.venue.value,
            "product": self.product,
            "metric": self.metric,
            "main_id": self.last_main_id.value if self.last_main_id else None,
            "expiration_ns": self.last_main_expiration_ns,
        }
        return {"term_anchor": json.dumps(anchor).encode("utf-8")}

    def on_load(self, state):
        anchor = json.loads(state["term_anchor"].decode("utf-8"))
        if (anchor["venue"], anchor["product"], anchor["metric"]) != (
            self.venue.value,
            self.product,
            self.metric,
        ):
            raise ValueError("主力锚点与当前品种或排名配置不匹配")
        main_id = (
            InstrumentId.from_str(anchor["main_id"]) if anchor["main_id"] else None
        )
        expiry_ns = int(anchor["expiration_ns"])
        if (main_id is None and expiry_ns != 0) or (
            main_id is not None and expiry_ns <= 0
        ):
            raise ValueError("主力锚点不完整")
        self.last_main_id, self.last_main_expiration_ns = main_id, expiry_ns

    def on_stop(self):
        self.clock.cancel_timers()