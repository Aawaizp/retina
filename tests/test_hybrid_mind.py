import copy
from types import SimpleNamespace

import numpy as np
import pytest

from retina.memory.store import MemoryStore
from retina.mind.mind import Mind


class Planner:
    provider = "groq"
    model = "teacher"

    def __init__(self):
        self.calls = []

    def plan(self, people):
        self.calls.append(people)
        return {str(p["id"]): {"provider": self.provider, "model": self.model, "mission": "milk"}
                for p in people}


class Local:
    model = "local-model"


def make_mind(tmp_path):
    mind = Mind.__new__(Mind)
    mind.mode = "student"
    mind.sim = SimpleNamespace(day=0, store=object(), shoppers=SimpleNamespace(sensitivity_group=[0, 0]))
    mind.memory = MemoryStore(tmp_path / "memory.sqlite")
    mind.memory.set("settings", {"mode": "student", "seed": 12})
    mind.memory.db.commit()
    mind.card = lambda s, day: {"facts": {"household_size": s + 1}, "persona": {"shopping_style": "careful"}}
    mind.remembers = lambda s, day: ["previous trip"]
    return mind


def test_prepares_exact_visitors_without_advancing_their_trip_rng(tmp_path, monkeypatch):
    from retina.engine import shopping

    class Requirements:
        def __init__(self, draw):
            self.draw = draw
            self.essential_products = []

        def public(self, store):
            return {"target_items": self.draw, "budget": 9}

    monkeypatch.setattr(shopping, "make_trip_context", lambda s, day, shoppers, rng, prices:
                        {"requirements": Requirements(int(rng.integers(1, 100)))})
    mind = make_mind(tmp_path)
    mind.sim.store = SimpleNamespace(floor=object())
    mind.roles = {}
    mind.lister = None
    mind._plan_hybrid_candidates = lambda s, day, ctx, trip: trip.update(
        plan=[], planned=0, list_by="local Ollama NPC brain", intent_candidates={}, browse_candidates=[])
    planner = Planner()
    try:
        mind.configure_hybrid("groq", "local-model", planner=planner, local=Local())
        mind.begin_hybrid_day(0)
        assert callable(mind._hybrid_manifest_goals)
        generators = {0: np.random.default_rng(42), 1: np.random.default_rng(43)}
        expected = int(copy.deepcopy(generators[0]).integers(1, 100))
        ctx = {"prices_g": [[1, 2]], "regular": [1, 2], "promo_g": [[False, False]],
               "tables": [object()]}
        contexts = mind.prepare_hybrid(0, [0, 1], generators, ctx)
        assert set(contexts) == {"0", "1"}
        assert planner.calls[0][0]["requirements"]["target_items"] == expected
        assert planner.calls[0][0]["memory"] == ["previous trip"]
        assert int(generators[0].integers(1, 100)) == expected
        assert mind.hybrid_runtime.brain.contexts == contexts
        assert mind.memory.db.in_transaction
        mind.memory.db.rollback()
        assert mind.memory.shopper_context(0, 0) is None
    finally:
        mind.close_hybrid()
        mind.memory.close()


def test_hybrid_settings_cannot_change_or_be_added_to_completed_student_run(tmp_path):
    mind = make_mind(tmp_path)
    try:
        mind.configure_hybrid("groq", "local-model", planner=Planner(), local=Local())
        mind.memory.db.commit()
        with pytest.raises(ValueError, match="differ"):
            mind.configure_hybrid("groq", "different", planner=Planner(), local=SimpleNamespace(model="different"))
        mind.memory.set("settings", {"mode": "student", "seed": 12})
        mind.sim.day = 1
        with pytest.raises(ValueError, match="saved student run"):
            mind.configure_hybrid("groq", "local-model", planner=Planner(), local=Local())
    finally:
        mind.close_hybrid()
        mind.memory.close()


def test_student_shelf_model_returns_advice_not_a_purchase_action():
    mind = Mind.__new__(Mind)
    mind.sim = SimpleNamespace(shoppers=SimpleNamespace(
        price_sensitivity=[0.5], household_size=[2], kids=[1], income_quintile=[2],
        weekly_budget=[50.0], reorder_prob=[0.5]))
    mind.say = lambda message: None

    class Ranker:
        threshold = 0.7

        def choose(self, npc, route, mission, options, wanted, rng=None):
            assert [option["product"] for option in options] == [1, 2]
            assert rng is None
            return options[1], 0.75, np.array([0.25, 0.75])

    mind.student = Ranker()
    options = [
        {"product": 1, "price": 3.0, "in_stock": True, "stock": 2},
        {"product": 2, "price": 4.5, "in_stock": True, "stock": 1},
        {"product": 3, "price": 1.0, "in_stock": False, "stock": 0},
    ]
    trip = {"plan": [(1, "new")], "mission": "routine"}

    advice = mind.hybrid_student_advice(0, 0, trip, options, remaining_budget=5.0)

    assert advice == {"confidence": 0.75, "high_confidence": False,
                      "top_products": [{"product": 2, "score": 0.75}, {"product": 1, "score": 0.25}]}
    assert "action" not in advice and "qty" not in advice
    assert mind.hybrid_student_advice(0, 0, trip, options, remaining_budget=1.0) is None


def test_hybrid_manifest_keeps_compact_offers_and_grounded_student_advice(monkeypatch):
    from retina.student import features

    class Ranker:
        def choose(self, npc, route, mission, options, wanted, rng=None):
            return options[1], 0.9, np.array([0.05, 0.7, 0.1, 0.1, 0.05])

    options = [{"product": product, "name": f"Product {product}", "price": 2 + product,
                "regular": 3 + product, "deal": product == 2, "off": 25 if product == 2 else 0,
                "in_stock": True, "times": product, "usual": False, "top": True,
                "last_price": None, "sold_out": 0}
               for product in range(5)]
    mind = Mind.__new__(Mind)
    mind.sim = SimpleNamespace(
        shoppers=SimpleNamespace(sensitivity_group=[0]),
        store=SimpleNamespace(floor=SimpleNamespace(product_aisle=[0] * 5, aisle_names=["Grocery"])),
        inv=SimpleNamespace(stock=[4] * 5))
    mind.student = Ranker()
    mind._hybrid_student_list_advice = lambda shopper, day, trip: {}
    mind.options = lambda *args: ("Grocery", options)
    mind.say = lambda message: None
    monkeypatch.setattr(features, "npc_numbers", lambda shoppers, shopper: {"household": 2})
    trip = {"plan": [(0, "need", False, False, 0, 1)], "mission": "top_up",
            "requirements": SimpleNamespace(essential_products=(0,)),
            "intent_candidates": {0: {"source": "usual", "ran_out": True, "days_left": 0}}}
    ctx = {"prices_g": [[0] * 5], "promo_g": [[False] * 5], "tables": [object()],
           "regular": [3] * 5}

    goal = mind._hybrid_manifest_goals(0, 1, trip, ctx)[0]

    assert [offer["product"] for offer in goal["offers"]] == [0, 1, 2]
    assert all(item["product"] in {offer["product"] for offer in goal["offers"]}
               for item in goal["student_ranking"]["top_products"])
    assert len(goal["offers"]) == 3
    assert goal["essential"] is True and goal["ran_out_at_home"] is True
    assert "distance_m" not in goal and "recent_stockouts" not in goal["offers"][0]


def test_paid_shelf_action_preserves_model_and_context_provenance(tmp_path):
    mind = make_mind(tmp_path)
    mind.sim.store = SimpleNamespace(aisle_of={2: "dairy"})
    mind.today = {}
    try:
        decision = {"product": 2, "qty": 1, "model": "llama3.2:3b", "context_provider": "groq",
                    "context_model": "teacher"}
        actual = {"product": 2, "qty": 1, "mind": "llm", "why": "needed milk", "constraint": None}
        ctx = {"hour": {0: 10}, "minute": {0: 620.5}}
        mind.record_hybrid_decision(0, 0, 0, {"plan": [(2, "need")]}, ctx, decision,
                                    [{"product": 2, "price": 3, "stock": 4, "in_stock": True}], actual)
        row = mind.memory.decisions()[0]
        assert row["provider"] == "ollama" and row["model"] == "llama3.2:3b" and row["product"] == 2
        output = mind.today["rows"][0]
        assert output["context_provider"] == "groq" and output["context_model"] == "teacher"
        assert output["minute"] == 620.5 and output["qty"] == 1
    finally:
        mind.memory.close()
