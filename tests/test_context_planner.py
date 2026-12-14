import json

import pytest

from retina.mind.context_planner import ContextPlanner, ContextPlannerError


def answer(identifier):
    return {"id": identifier, "mission": "Restock food", "priorities": ["milk", "budget"],
            "shopping_style": "price aware", "notes": "Checks usual products"}


def test_batches_keep_each_shopper_context_and_provider():
    calls = []

    def chat(messages, **kwargs):
        batch = json.loads(messages[1]["content"])
        calls.append((batch, kwargs))
        return json.dumps([answer(row["id"]) for row in reversed(batch)])

    shoppers = [{"id": n, "requirements": {"budget": 30 + n}} for n in range(7)]
    contexts = ContextPlanner("groq", model="test-model", batch_size=3, chat=chat).plan(shoppers)
    assert [len(batch) for batch, _ in calls] == [3, 3, 1]
    assert calls[0][0][1]["requirements"]["budget"] == 31
    assert all(options["provider"] == "groq" and options["model"] == "test-model" for _, options in calls)
    assert set(contexts) == {str(n) for n in range(7)}
    assert contexts["1"]["priorities"] == ["milk", "budget"]
    assert contexts["1"]["provider"] == "groq"


@pytest.mark.parametrize("rows", [
    [answer(1)],
    [answer(1), answer(1)],
    [answer(1), answer(999)],
    [answer(1), {**answer(2), "priorities": []}],
])
def test_rejects_incomplete_or_invalid_response(rows):
    planner = ContextPlanner("gemini", chat=lambda *args, **kwargs: json.dumps(rows))
    with pytest.raises(ContextPlannerError):
        planner.plan([{"id": 1}, {"id": 2}])


def test_provider_failure_does_not_silently_fall_back():
    calls = []

    def broken(*args, **kwargs):
        calls.append(kwargs["provider"])
        raise RuntimeError("unavailable")

    with pytest.raises(ContextPlannerError):
        ContextPlanner("gemini", chat=broken).plan([{"id": "npc-1"}])
    assert calls == ["gemini"]


def test_long_context_notes_are_compacted_without_rejecting_the_shopper():
    row = answer(1)
    row["notes"] = "A detailed note about habits and product preferences. " * 20
    context = ContextPlanner("groq", chat=lambda *args, **kwargs: json.dumps([row])).plan([{"id": 1}])["1"]
    assert len(context["notes"]) <= 240


def test_rejects_ambiguous_ids_and_nonfinite_context():
    planner = ContextPlanner("groq", chat=lambda *args, **kwargs: "[]")
    with pytest.raises(ValueError):
        planner.plan([{"id": 1}, {"id": "1"}])
    with pytest.raises(ValueError):
        planner.plan([{"id": 1, "budget": float("inf")}])
