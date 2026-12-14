import pytest

from retina.memory.store import MemoryStore
from retina.mind.context_batch import prepare_contexts


def shopper(n):
    return {"id": n, "facts": {"household_size": 2}, "requirements": {"budget": 8}, "memory": []}


class Planner:
    def __init__(self):
        self.calls = []

    def plan(self, people):
        self.calls.append(people)
        return {str(p["id"]): {"provider": "groq", "model": "example", "mission": "groceries"}
                for p in people}


def test_reuses_existing_context_and_leaves_day_uncommitted(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    try:
        planner = Planner()
        first = prepare_contexts(memory, 2, [shopper(1), shopper(2)], planner)
        assert set(first) == {"1", "2"} and len(planner.calls) == 1
        second = prepare_contexts(memory, 2, [shopper(2), shopper(3)], planner)
        assert [p["id"] for p in planner.calls[1]] == [3]
        assert second["2"] == first["2"]
        prepare_contexts(memory, 2, [shopper(1), shopper(2)], planner)
        assert len(planner.calls) == 2
        assert memory.db.in_transaction
        memory.db.rollback()
        assert memory.shopper_context(1, 2) is None and memory.shopper_context(3, 2) is None
    finally:
        memory.close()


def test_incomplete_response_and_duplicate_ids_never_write(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    try:
        class Incomplete:
            def plan(self, people):
                return {"1": {"provider": "groq", "model": "example"}}

        with pytest.raises(ValueError, match="exactly one"):
            prepare_contexts(memory, 0, [shopper(1), shopper(2)], Incomplete())
        assert memory.count("shopper_context") == 0
        with pytest.raises(ValueError, match="duplicate"):
            prepare_contexts(memory, 0, [shopper(1), shopper(1)], Planner())
    finally:
        memory.close()


def test_day_recovery_discards_only_context_from_interrupted_day(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    try:
        planner = Planner()
        prepare_contexts(memory, 0, [shopper(1)], planner)
        memory.commit(0)
        prepare_contexts(memory, 1, [shopper(1), shopper(2)], planner)
        memory.commit(1)  # Simulate memory committed before the store state.
        memory.rollback_to(1)
        assert memory.shopper_context(1, 0) is not None
        assert memory.shopper_context(1, 1) is None
        assert memory.shopper_context(2, 1) is None
    finally:
        memory.close()


def test_write_failure_rolls_back_batch_and_preserves_prior_day_work(tmp_path, monkeypatch):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    try:
        memory.set("already_in_day", {"value": 1})
        insert = memory.add_shopper_context

        def fail_second(npc, day, context):
            if npc == 2:
                raise RuntimeError("test write failure")
            insert(npc, day, context)

        monkeypatch.setattr(memory, "add_shopper_context", fail_second)
        with pytest.raises(RuntimeError, match="test write failure"):
            prepare_contexts(memory, 0, [shopper(1), shopper(2)], Planner())
        assert memory.count("shopper_context") == 0
        assert memory.get("already_in_day") == {"value": 1} and memory.db.in_transaction
        memory.db.rollback()
        assert memory.get("already_in_day") is None
    finally:
        memory.close()
