import threading
import time

import numpy as np
import pytest

from retina.engine import realtime, traffic
from retina.engine.engine import Simulation
from retina.mind.hybrid_brain import HybridBrain
from retina.mind.hybrid_runtime import HybridRuntime


class PacedEvents:
    def __init__(self):
        self.events = []
        self.clock_minute = None
        self.wall = None
        self.rate = 120.0
        self.paused = False
        self.after_first = threading.Event()
        self.pause_after_two = False
        self.pause_verified = False

    def __call__(self, kind, minute, data):
        self.events.append((kind, minute, data))
        if kind == "mind_wait" and self.pause_after_two and sum(k == "mind_wait" for k, _, _ in self.events) == 2:
            self.paused = True

            def resume():
                self.pause_verified = not any(k == "shelf" for k, _, _ in self.events)
                self.paused = False

            threading.Timer(0.1, resume).start()
        if kind == "shelf" and data["decisions"] and data["decisions"][0]["product"] >= 0:
            self.after_first.set()

    def pace(self, day, target):
        return self.pace_until(day, target)

    def pace_until(self, day, target, wake=None):
        if self.clock_minute is None:
            self.clock_minute = float(target)
            self.wall = time.monotonic()
            return self.clock_minute
        while self.clock_minute < target:
            now = time.monotonic()
            if not self.paused:
                self.clock_minute = min(float(target), self.clock_minute + (now - self.wall) * self.rate)
            self.wall = now
            if wake is not None and wake.is_set():
                break
            time.sleep(0.001)
        return self.clock_minute


def test_day_manifest_rechecks_live_stock_and_asks_llm_only_for_stale_plan(monkeypatch):
    sim = Simulation(days=1, verbose=False)
    monkeypatch.setattr(traffic, "enabled", lambda: False)
    monkeypatch.setattr(realtime, "sample_from", lambda *args: [10])
    original_stream = realtime.stream

    class Arrival:
        def __init__(self, shopper):
            self.shopper = shopper

        def random(self):
            return 0.5 + self.shopper * 0.001

    monkeypatch.setattr(realtime, "stream", lambda *args: Arrival(args[-1]) if args[0] == realtime.STREAM_WALK
                        else original_stream(*args))
    sim.shoppers.next_visit_day[:] = 2
    sim.shoppers.next_visit_day[:2] = 0
    product = int(np.flatnonzero(sim.inv.sellable)[0])
    sim.inv.stock[product] = 1
    events = PacedEvents()
    model_requests = []

    class Local:
        def decide(self, context, options):
            model_requests.append((context["requester"], options[0]["stock"], context.get("student_advice")))
            if options[0]["stock"] == 0:
                return {"action": "skip", "product": -1, "qty": 0, "reason": "sold out", "model": "local"}
            return {"action": "buy", "product": product, "qty": 1, "reason": "need", "model": "local"}

    brain = HybridBrain(None, Local())
    brain.contexts = {str(s): {"provider": "groq", "model": "cloud", "mission": "shop"} for s in (0, 1)}
    runtime = HybridRuntime(brain, "run", max_workers=2, max_pending=2)
    recorded = []

    class Mind:
        mode = "student"
        lister = None
        hybrid_runtime = runtime

        def prepare_hybrid(self, day, visitors, dice, ctx, on_progress=None):
            assert day == 0 and set(visitors) == {0, 1}
            assert set(dice) == {0, 1}
            assert [kind for kind, _, _ in events.events] == ["day", "manifest_start"]

        def hybrid_manifest(self, shopper):
            return {"shopper_id": shopper, "item_order": [0], "checkout_after": 0,
                    "actions": [{"item": 0, "action": "buy", "product": product, "qty": 1,
                                 "reason": "needs this item"}],
                    "reason": "household need", "model": "local", "context_provider": "groq",
                    "context_model": "cloud"}

        def hybrid_manifest_goals(self, shopper):
            return []

        def hybrid_manifest_decision(self, shopper, item, trip, options, remaining_budget):
            plan = self.hybrid_manifest(shopper)["actions"][0]
            offer = next((option for option in options if option["product"] == plan["product"]), None)
            if offer is None or not offer["in_stock"] or offer["stock"] < plan["qty"]:
                return None
            return {**plan, "manifest": True, "mind": "llm", "model": "local",
                    "context_provider": "groq", "context_model": "cloud"}

        def hybrid_student_advice(self, *args):
            return {"confidence": 0.91, "high_confidence": True,
                    "top_products": [{"product": product, "score": 0.91}]}

        def start_trip(self, day, shopper, trip, ctx):
            trip["plan"] = [(product, "new", False, False, np.full(11, 0.5), 1)]
            trip["planned"] = 1

        def at_shelf(self, *args):
            return {}

        def options(self, shopper, item, day, wanted, table, prices, promo, regular):
            return "aisle", [{"product": product, "name": "item", "price": float(prices[product]),
                              "in_stock": bool(sim.inv.stock[product] > 0)}]

        def remembers(self, shopper, day):
            return []

        def record_hybrid_decision(self, day, shopper, item, trip, ctx, decision, options, actual):
            recorded.append((shopper, decision, options, actual))

        def after_trip(self, *args):
            pass

    sim.mind = Mind()
    sim.on_event = events
    try:
        sales, trips = sim.run_day()
        assert len(trips) == 2
        assert len(sales) == 1 and int(sales.iloc[0]["quantity"]) == 1
        assert int(sim.inv.stock[product]) == 0
        kinds = [kind for kind, _, _ in events.events]
        assert len(model_requests) == 1 and model_requests[0][1] == 0
        assert model_requests[0][2]["high_confidence"] is True
        assert model_requests[0][2]["top_products"][0]["product"] == product
        assert kinds.count("mind_wait") == 1
        assert kinds.count("pay") == 2
        assert [minute for _, minute, _ in events.events] == sorted(minute for _, minute, _ in events.events)
        shelves = [(minute, data) for kind, minute, data in events.events if kind == "shelf"]
        assert len(shelves) == 2
        assert {entry[1]["decisions"][0]["action"] for entry in shelves} == {"pick", "skip"}
        assert all(entry[1]["decisions"][0]["model"] == "local" for entry in shelves)
        assert len(recorded) == 2
        assert {row[3]["action"] for row in recorded} == {"pick", "skip"}
        assert all(row[1]["context_provider"] == "groq" for row in recorded)
        assert kinds.index("pay") > kinds.index("shelf")
    finally:
        runtime.close(wait=False)


def test_hybrid_requires_interruptible_clock_and_closes_on_failure(monkeypatch):
    class Runtime:
        closed = False

        def close(self, wait=True):
            assert wait is False
            self.closed = True

    class Mind:
        hybrid_runtime = Runtime()

    with pytest.raises(ValueError, match="interruptible paced"):
        realtime.simulate_day_realtime(0, None, None, None, None, None, None, None, None, Mind(), lambda *a: None)
    assert Mind.hybrid_runtime.closed
    Mind.hybrid_runtime.closed = False

    def fail(*args):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(realtime, "_simulate_day_realtime", fail)
    stream = type("Stream", (), {"pace_until": lambda *args: None})()
    with pytest.raises(RuntimeError, match="model unavailable"):
        realtime.simulate_day_realtime(0, None, None, None, None, None, None, None, None, Mind(), stream)
    assert Mind.hybrid_runtime.closed


def test_hybrid_provenance_persists_in_memory_and_decisions_csv(tmp_path):
    from types import SimpleNamespace
    import pandas as pd
    from retina.memory.store import MemoryStore
    from retina.mind.mind import Mind
    from retina.mind.run import day_done

    mind = Mind.__new__(Mind)
    mind.sim = SimpleNamespace(store=SimpleNamespace(aisle_of={7: "milk"}))
    mind.memory = MemoryStore(tmp_path / "memory.sqlite")
    mind.today = {"rows": []}
    trip = {"plan": [(7, "need")]}
    ctx = {"hour": {1: 10}, "minute": {1: 600.5}}
    options = [{"product": 7, "price": 3.0, "in_stock": True, "stock": 1}]
    try:
        for action in ("buy", "skip"):
            decision = {"product": 7 if action == "buy" else -1, "qty": 1 if action == "buy" else 0,
                        "model": "local", "context_provider": "groq", "context_model": "cloud"}
            actual = {"product": decision["product"], "qty": decision["qty"], "why": action, "mind": "llm"}
            mind.record_hybrid_decision(0, 1, 0, trip, ctx, decision, options, actual)
        day_done(mind, 0, tmp_path)
        saved = pd.read_csv(tmp_path / "decisions.csv")
        assert saved["why_type"].tolist() == ["buy", "skip"]
        assert saved["model"].tolist() == ["local", "local"]
        assert saved["context_provider"].tolist() == ["groq", "groq"]
        assert saved["qty"].tolist() == [1, 0]
        rows = mind.memory.db.execute("SELECT product, why_type, provider, model FROM decisions ORDER BY rowid").fetchall()
        assert rows == [(7, "buy", "ollama", "local"), (-1, "skip", "ollama", "local")]
    finally:
        mind.memory.close()


def test_hybrid_wait_past_midnight_aborts_before_shelf_or_checkout(monkeypatch):
    sim = Simulation(days=1, verbose=False)
    monkeypatch.setattr(traffic, "enabled", lambda: False)
    monkeypatch.setattr(realtime, "sample_from", lambda *args: [23])
    original_stream = realtime.stream

    class LateArrival:
        def random(self):
            return 0.999

    monkeypatch.setattr(realtime, "stream", lambda *args: LateArrival() if args[0] == realtime.STREAM_WALK
                        else original_stream(*args))
    sim.shoppers.next_visit_day[:] = 2
    sim.shoppers.next_visit_day[0] = 0
    product = int(np.flatnonzero(sim.inv.sellable)[0])
    sim.inv.stock[product] = 1
    sim.store.floor.settings["walk_speed_m_per_s"] = 0.001
    events = PacedEvents()
    events.clock_minute, events.wall = 1439.9, time.monotonic()
    brain = HybridBrain(None, type("Local", (), {"decide": lambda self, context, options: {
        "action": "buy", "product": product, "qty": 1, "reason": "need", "model": "local"}})())
    brain.contexts = {"0": {"provider": "groq", "model": "cloud", "mission": "shop"}}
    runtime = HybridRuntime(brain, "run", max_pending=1)

    class Mind:
        mode, lister, hybrid_runtime = "student", None, runtime

        def prepare_hybrid(self, day, visitors, dice, ctx, on_progress=None):
            assert list(visitors) == [0]

        def hybrid_manifest(self, shopper):
            return {"shopper_id": shopper, "item_order": [0], "checkout_after": 0,
                    "actions": [{"item": 0, "action": "buy", "product": product, "qty": 1,
                                 "reason": "household need"}],
                    "reason": "household need", "model": "local", "context_provider": "groq",
                    "context_model": "cloud"}

        def hybrid_manifest_goals(self, shopper):
            return []

        def hybrid_manifest_decision(self, shopper, item, trip, options, remaining_budget):
            return {**self.hybrid_manifest(shopper)["actions"][0], "manifest": True,
                    "mind": "llm", "model": "local", "context_provider": "groq",
                    "context_model": "cloud"}

        def hybrid_student_advice(self, *args):
            return None

        def start_trip(self, day, shopper, trip, ctx):
            trip["plan"] = [(product, "new", False, False, np.full(11, 0.5), 1)]
            trip["planned"] = 1

        def at_shelf(self, *args):
            return {}

        def options(self, shopper, item, day, wanted, table, prices, promo, regular):
            return "aisle", [{"product": product, "price": float(prices[product]),
                              "in_stock": bool(sim.inv.stock[product] > 0)}]

        def remembers(self, shopper, day):
            return []

    sim.mind, sim.on_event = Mind(), events
    with pytest.raises(RuntimeError, match="before midnight"):
        sim.run_day()
    assert any(kind == "manifest_ready" for kind, _, _ in events.events)
    assert not any(kind in {"shelf", "pay"} for kind, _, _ in events.events)
    assert all(minute < 1440 for _, minute, _ in events.events)
    assert int(sim.inv.stock[product]) == 1
