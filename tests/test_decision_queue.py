import threading
from concurrent.futures import CancelledError

import pytest

from retina.mind.decision_queue import DecisionQueue, QueueClosed, QueueFull


def test_queue_bounds_work_and_detaches_inputs():
    started = threading.Event()
    release = threading.Event()

    def worker(context, options):
        started.set()
        assert release.wait(5)
        return context["needs"][0], options[0]["product"]

    queue = DecisionQueue(worker, max_workers=1, max_pending=2)
    try:
        context = {"needs": ["milk"]}
        options = [{"product": 1}]
        first = queue.submit(context, options)
        assert started.wait(5)
        second = queue.submit(context, options)
        context["needs"][0] = "changed"
        options[0]["product"] = 99
        with pytest.raises(QueueFull):
            queue.submit({}, [])
        release.set()
        assert first.result(timeout=5) == ("milk", 1)
        assert second.result(timeout=5) == ("milk", 1)
        assert queue.submit({"needs": ["eggs"]}, [{"product": 2}]).result(timeout=5) == ("eggs", 2)
    finally:
        release.set()
        queue.close()


def test_worker_failure_is_visible_and_slot_released():
    def worker(context, options):
        if context["fail"]:
            raise RuntimeError("model unavailable")
        return "ok"

    queue = DecisionQueue(worker, max_pending=1)
    try:
        with pytest.raises(RuntimeError, match="model unavailable"):
            queue.submit({"fail": True}, []).result(timeout=5)
        assert queue.submit({"fail": False}, []).result(timeout=5) == "ok"
    finally:
        queue.close()


def test_close_cancels_queued_work_and_rejects_late_result():
    started, release = threading.Event(), threading.Event()

    def worker(context, options):
        started.set()
        assert release.wait(5)
        return "too late"

    queue = DecisionQueue(worker, max_pending=2)
    first = queue.submit({}, [])
    assert started.wait(5)
    second = queue.submit({}, [])
    queue.close(wait=False)
    with pytest.raises(QueueClosed):
        queue.submit({}, [])
    with pytest.raises(CancelledError):
        second.result(timeout=5)
    release.set()
    with pytest.raises(QueueClosed, match="after queue closed"):
        first.result(timeout=5)
