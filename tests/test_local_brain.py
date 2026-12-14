"""The local model can only buy visible, available and affordable products."""

import json

import pytest
import requests

from retina.mind.local_brain import LocalBrain, LocalBrainError


OPTIONS = [{"product": 4, "name": "Milk", "price": 3.0, "in_stock": True},
           {"product": 7, "name": "Oat milk", "price": 5.0, "in_stock": False}]


def transport(decision):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": json.dumps(decision)}}

    def post(url, *, json, timeout):
        assert url == "http://127.0.0.1:11434/api/chat"
        assert json["stream"] is False and json["format"]["type"] == "object"
        assert json["keep_alive"] == "30m"
        assert timeout == 60.0
        return Response()

    return post


def manifest_transport(manifest):
    class Response:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            content = json.dumps(manifest)
            chunks = [content[index:index + 13] for index in range(0, len(content), 13)]
            for index, piece in enumerate(chunks):
                final = index == len(chunks) - 1
                event = {"message": {"content": piece}, "done": final}
                if final:
                    event.update(total_duration=1_000_000_000, load_duration=200_000_000,
                                 prompt_eval_count=320, eval_count=60, eval_duration=300_000_000)
                yield json.dumps(event).encode("utf-8")

        def close(self):
            pass

    def post(url, *, json, timeout, stream):
        assert url == "http://127.0.0.1:11434/api/chat"
        assert json["stream"] is True and json["format"]["type"] == "object"
        assert json["keep_alive"] == "30m"
        assert timeout == (5.0, 180.0)
        assert stream is True
        return Response()

    return post


MANIFEST_SHOPPERS = [{
    "shopper_id": 8, "budget": 12.0, "goals": [{
        "item": 0, "essential": True,
        "offers": [{"product": 4, "price": 3.0, "stock": 2, "in_stock": True}],
    }],
}]
VALID_MANIFEST = {"plans": [{
    "shopper_id": 8, "item_order": [0], "checkout_after": 0,
    "actions": [{"item": 0, "action": "buy", "product": 4, "qty": 2, "reason": "household need"}],
    "reason": "buy the needed item",
}]}


def test_daily_manifest_validates_and_returns_offered_purchases():
    planner = LocalBrain(post=manifest_transport(VALID_MANIFEST))
    progress = []

    plans = planner.plan_manifest(MANIFEST_SHOPPERS, on_progress=progress.append)

    assert plans[8]["actions"][0]["product"] == 4
    assert plans[8]["actions"][0]["qty"] == 2
    assert plans[8]["model"] == planner.model
    assert planner.last_manifest_stats["ollama_seconds"] == 1.0
    assert planner.last_manifest_stats["model_load_seconds"] == 0.2
    assert planner.last_manifest_stats["prompt_tokens"] == 320
    assert planner.last_manifest_stats["generated_tokens"] == 60
    assert planner.last_manifest_stats["generation_tokens_per_second"] == 200.0
    assert planner.last_manifest_stats["request_wall_seconds"] >= 0
    assert progress and progress[-1] == len(json.dumps(VALID_MANIFEST))


def test_daily_manifest_accepts_five_shoppers_and_rejects_six_before_calling_ollama():
    five = [{"shopper_id": identifier, "budget": 12.0, "goals": []} for identifier in range(5)]
    response = {"plans": [{"shopper_id": identifier, "item_order": [], "checkout_after": 0,
                           "actions": [], "reason": "no goals"} for identifier in range(5)]}
    assert len(LocalBrain(post=manifest_transport(response)).plan_manifest(five)) == 5

    six = [{"shopper_id": identifier, "budget": 12.0, "goals": []} for identifier in range(6)]
    planner = LocalBrain(post=manifest_transport(response))
    with pytest.raises(ValueError, match="between 1 and 5 shoppers"):
        planner.plan_manifest(six)


def test_daily_manifest_rejects_oversized_goal_or_offer_payloads():
    planner = LocalBrain(post=manifest_transport(VALID_MANIFEST))
    too_many_goals = [{"shopper_id": 8, "budget": 12.0, "goals": [
        {"item": item, "essential": False, "offers": []} for item in range(9)
    ]}]
    with pytest.raises(ValueError, match="up to 8 goals"):
        planner.plan_manifest(too_many_goals)

    too_many_offers = [{"shopper_id": 8, "budget": 12.0, "goals": [{
        "item": 0, "essential": False,
        "offers": [{"product": product, "price": 1.0, "stock": 1, "in_stock": True}
                   for product in range(4)],
    }]}]
    with pytest.raises(ValueError, match="offer list"):
        planner.plan_manifest(too_many_offers)


def test_manifest_timeout_suggests_practical_recovery():
    def timeout(*args, **kwargs):
        raise requests.Timeout()

    with pytest.raises(LocalBrainError, match="reduce shopper profiles per day or choose a smaller"):
        LocalBrain(post=timeout).plan_manifest(MANIFEST_SHOPPERS)


def test_manifest_read_timeout_reports_a_stalled_stream():
    class StalledResponse:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            raise requests.ConnectionError("Read timed out.")

        def close(self):
            pass

    def post(*args, **kwargs):
        return StalledResponse()

    with pytest.raises(LocalBrainError, match="Ollama stopped streaming"):
        LocalBrain(post=post).plan_manifest(MANIFEST_SHOPPERS)


@pytest.mark.parametrize("price", [True, -1, float("nan"), "3.00"])
def test_daily_manifest_rejects_invalid_offer_price(price):
    shopper = [{"shopper_id": 8, "budget": 12.0, "goals": [{
        "item": 0, "essential": False,
        "offers": [{"product": 4, "price": price, "stock": 2, "in_stock": True}],
    }]}]
    planner = LocalBrain(post=manifest_transport(VALID_MANIFEST))

    with pytest.raises(ValueError, match="valid product, price, stock and availability"):
        planner.plan_manifest(shopper)


def test_valid_buy_and_skip():
    buyer = LocalBrain(post=transport({"action": "buy", "product": 4, "qty": 2, "reason": "Needed milk"}))
    assert buyer.decide({"remaining_budget": 7}, OPTIONS)["product"] == 4
    skipper = LocalBrain(post=transport({"action": "skip", "product": -1, "qty": 0, "reason": "Too costly"}))
    assert skipper.decide({"remaining_budget": 2}, OPTIONS)["action"] == "skip"


@pytest.mark.parametrize("decision", [
    {"action": "buy", "product": 12, "qty": 1, "reason": "Not offered"},
    {"action": "buy", "product": 7, "qty": 1, "reason": "Sold out"},
    {"action": "buy", "product": 4, "qty": 3, "reason": "Over budget"},
    {"action": "skip", "product": 4, "qty": 0, "reason": "Invalid skip"},
    {"action": "buy", "product": 4, "qty": True, "reason": "Invalid quantity"},
])
def test_invalid_model_decisions_raise(decision):
    with pytest.raises(LocalBrainError):
        LocalBrain(post=transport(decision)).decide({"remaining_budget": 7}, OPTIONS)


def test_unavailable_model_fails_clearly():
    def fail(*args, **kwargs):
        raise requests.Timeout()
    with pytest.raises(LocalBrainError, match="Local Ollama shelf decision failed"):
        LocalBrain(post=fail).decide({}, OPTIONS)


def test_remote_address_is_rejected():
    with pytest.raises(ValueError, match="local HTTP"):
        LocalBrain(url="https://example.com")
