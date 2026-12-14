import pytest

from retina.mind.hybrid_brain import HybridBrain


def test_cloud_context_is_passed_to_local_decision_with_current_shelf():
    class Planner:
        def plan(self, shoppers):
            return {str(s["id"]): {"provider": "groq", "model": "teacher", "mission": "buy milk"}
                    for s in shoppers}

    class Local:
        def decide(self, context, options):
            assert context["plan"]["mission"] == "buy milk"
            assert context["remaining_budget"] == 4
            assert options[0]["in_stock"] is True
            return {"action": "buy", "product": options[0]["product"], "qty": 1, "model": "local"}

    brain = HybridBrain(Planner(), Local())
    with pytest.raises(ValueError, match="not been prepared"):
        brain.decide(1, {}, [])
    brain.prepare([{"id": 1}])
    result = brain.decide(1, {"remaining_budget": 4}, [{"product": 7, "in_stock": True}])
    assert result["product"] == 7 and result["context_provider"] == "groq"
