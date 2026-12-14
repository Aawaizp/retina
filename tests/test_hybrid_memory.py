from retina.memory.store import MemoryStore


def test_context_survives_completed_day_but_unfinished_day_rolls_back(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    memory.add_shopper_context(4, 0, {"provider": "groq", "model": "teacher", "mission": "milk"})
    memory.commit(0)
    memory.add_shopper_context(4, 1, {"provider": "gemini", "model": "teacher2", "mission": "bread"})
    memory.db.commit()
    memory.close()
    memory = MemoryStore(tmp_path / "memory.sqlite")
    memory.rollback_to(1)
    assert memory.shopper_context(4, 0)["mission"] == "milk"
    assert memory.shopper_context(4, 1) is None
    assert memory.shopper_context(5, 0) is None
    memory.close()
