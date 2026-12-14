import threading

import pytest

from retina.mind.decision_queue import QueueFull
from retina.mind.hybrid_brain import HybridBrain
from retina.mind.hybrid_runtime import (DecisionFailed, DecisionPending, HybridRuntime,
                                       InvalidTicket, StaleDecision)


def offer(stock=2, price=3):
    return [{"product": 7, "price": price, "in_stock": stock > 0, "stock": stock}]


class Local:
    def __init__(self):
        self.started, self.release = threading.Event(), threading.Event()

    def decide(self, context, options):
        self.started.set()
        assert self.release.wait(5)
        return {"action": "buy", "product": 7, "qty": 1, "model": "local"}


def runtime(local=None, **kwargs):
    local = local or Local()
    brain = HybridBrain(None, local)
    brain.contexts = {"1": {"mission": "milk", "provider": "groq", "model": "cloud"},
                      "2": {"mission": "eggs", "provider": "groq", "model": "cloud"}}
    return HybridRuntime(brain, "run-A", **kwargs), local


def test_pending_then_exactly_once_with_current_stock():
    system, local = runtime(max_pending=1)
    try:
        ticket = system.submit(1, {"remaining_budget": 8}, offer())
        wake = threading.Event()
        system.notify_when_ready(ticket, wake.set)
        assert local.started.wait(5)
        with pytest.raises(DecisionPending):
            system.take(ticket, "run-A", offer(), 8)
        with pytest.raises(QueueFull):
            system.submit(2, {"remaining_budget": 8}, offer())
        local.release.set()
        assert wake.wait(5)
        system._tickets[ticket]["future"].result(timeout=5)
        assert system.ready(ticket)
        result = system.take(ticket, "run-A", offer(), 8)
        assert (result["product"], result["shopper_id"], result["context_provider"]) == (7, "1", "groq")
        with pytest.raises(InvalidTicket):
            system.take(ticket, "run-A", offer(), 8)
    finally:
        local.release.set()
        system.close()


@pytest.mark.parametrize("now,budget", [(offer(stock=0), 8), (offer(price=4), 8), (offer(), 2),
                                        ([{"product": 7, "price": 3, "in_stock": True}], 8)])
def test_stale_shelf_or_budget_consumes_ticket(now, budget):
    system, local = runtime()
    try:
        ticket = system.submit(1, {"remaining_budget": 8}, offer())
        local.release.set()
        system._tickets[ticket]["future"].result(timeout=5)
        with pytest.raises(StaleDecision):
            system.take(ticket, "run-A", now, budget)
        with pytest.raises(InvalidTicket):
            system.take(ticket, "run-A", offer(), 8)
    finally:
        local.release.set()
        system.close()


def test_wrong_run_and_close_discard_work():
    system, local = runtime(max_pending=2)
    first = system.submit(1, {}, offer())
    assert local.started.wait(5)
    second = system.submit(2, {}, offer())
    with pytest.raises(InvalidTicket, match="different run"):
        system.take(first, "run-B", offer(), 8)
    system.close(wait=False)
    local.release.set()
    with pytest.raises(InvalidTicket):
        system.take(second, "run-A", offer(), 8)


def test_out_of_order_requests_keep_each_shoppers_context():
    class TwoWorkers:
        def __init__(self):
            self.started = {key: threading.Event() for key in ("first", "second")}
            self.release = {key: threading.Event() for key in ("first", "second")}

        def decide(self, context, options):
            key = context["request"]
            self.started[key].set()
            assert self.release[key].wait(5)
            return {"action": "buy", "product": 7, "qty": 1,
                    "reason": context["plan"]["mission"], "model": "local"}

    worker = TwoWorkers()
    system, _ = runtime(worker, max_workers=2, max_pending=2)
    try:
        first = system.submit(1, {"request": "first"}, offer())
        second = system.submit(2, {"request": "second"}, offer())
        assert worker.started["first"].wait(5) and worker.started["second"].wait(5)
        system.brain.contexts["2"]["mission"] = "changed after submit"
        worker.release["second"].set()
        system._tickets[second]["future"].result(timeout=5)
        assert not system.ready(first)
        assert system.take(second, "run-A", offer(), 8)["reason"] == "eggs"
        worker.release["first"].set()
        system._tickets[first]["future"].result(timeout=5)
        assert system.take(first, "run-A", offer(), 8)["reason"] == "milk"
    finally:
        worker.release["first"].set()
        worker.release["second"].set()
        system.close()


def test_failure_is_not_a_purchase_and_ticket_is_consumed():
    class Broken:
        def decide(self, context, options):
            raise RuntimeError("offline")

    system, _ = runtime(Broken())
    try:
        ticket = system.submit(1, {}, offer())
        with pytest.raises(RuntimeError, match="offline"):
            system._tickets[ticket]["future"].result(timeout=5)
        with pytest.raises(DecisionFailed):
            system.take(ticket, "run-A", offer(), 8)
        with pytest.raises(InvalidTicket):
            system.take(ticket, "run-A", offer(), 8)
    finally:
        system.close()
