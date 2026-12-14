"""Run hybrid NPC proposals in the background and validate on consumption.

This component does not advance the store clock or mutate store state. Only the
simulation thread may consume and apply a validated proposal.
"""

import math
import uuid

from retina.mind.decision_queue import DecisionQueue, QueueClosed, QueueFull


class DecisionPending(RuntimeError):
    """The local model has not finished."""


class InvalidTicket(RuntimeError):
    """A ticket is unknown, already consumed, or belongs to an old run."""


class StaleDecision(RuntimeError):
    """The shelf or budget changed since the model saw it."""


class DecisionFailed(RuntimeError):
    """The model request failed or produced an invalid proposal."""


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _options(items):
    if not isinstance(items, list):
        raise ValueError("options must be a list")
    result = {}
    for item in items:
        if not isinstance(item, dict) or type(item.get("product")) is not int or item["product"] < 0:
            raise ValueError("each shelf option needs a nonnegative integer product")
        product = item["product"]
        if product in result or not _number(item.get("price")) or type(item.get("in_stock")) is not bool:
            raise ValueError("invalid or duplicate shelf option")
        stock = item.get("stock")
        if stock is not None and (type(stock) is not int or stock < 0 or (stock > 0) != item["in_stock"]):
            raise ValueError("invalid shelf stock")
        result[product] = {"price": item["price"], "in_stock": item["in_stock"], "stock": stock}
    return result


class HybridRuntime:
    """One run's bounded background requests; call public methods on its store thread."""

    def __init__(self, brain, run_id, max_workers=1, max_pending=4):
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("run_id must be a nonempty string unique to this run")
        self.brain, self.run_id = brain, run_id
        self.max_pending = max_pending
        self._tickets = {}
        self._closed = False

        def worker(context, payload):
            task = context.pop("_task", "shelf")
            if task == "trip":
                result = brain.local.plan_trip(context, payload)
            else:
                result = brain.local.decide(context, payload)
            plan = context["plan"]
            return {**result, "context_provider": plan["provider"], "context_model": plan["model"]}

        self.queue = DecisionQueue(worker, max_workers=max_workers, max_pending=max_pending)

    def submit(self, shopper_id, state, options):
        """Queue one shopper at a shelf. State and options are copied before returning."""
        if self._closed:
            raise QueueClosed("hybrid runtime is closed")
        if len(self._tickets) >= self.max_pending:
            raise QueueFull("too many outstanding decision tickets")
        identifier = str(shopper_id)
        plan = self.brain.contexts.get(identifier)
        if plan is None:
            raise ValueError("shopper context has not been prepared")
        if not isinstance(state, dict):
            raise ValueError("state must be a dict")
        offered = _options(options)
        if any(item["shopper_id"] == identifier for item in self._tickets.values()):
            raise ValueError("shopper already has an outstanding decision")
        future = self.queue.submit({**state, "plan": plan}, options)
        ticket = uuid.uuid4().hex
        self._tickets[ticket] = {"future": future, "offered": offered, "shopper_id": identifier}
        return ticket

    def submit_trip(self, shopper_id, state, goals):
        """Queue the NPC's route and basket-completion plan from its current goals."""
        if self._closed:
            raise QueueClosed("hybrid runtime is closed")
        if len(self._tickets) >= self.max_pending:
            raise QueueFull("too many outstanding decision tickets")
        identifier = str(shopper_id)
        plan = self.brain.contexts.get(identifier)
        if plan is None:
            raise ValueError("shopper context has not been prepared")
        if not isinstance(state, dict) or not isinstance(goals, list):
            raise ValueError("trip state must be a dict and goals must be a list")
        if not goals or len(goals) > 30 or any(not isinstance(goal, dict) or type(goal.get("item")) is not int
               or type(goal.get("essential")) is not bool for goal in goals):
            raise ValueError("each trip goal needs an integer item and essential flag")
        goal_ids = [goal["item"] for goal in goals]
        if len(set(goal_ids)) != len(goal_ids) or any(item < 0 for item in goal_ids):
            raise ValueError("trip goal item indexes must be unique and nonnegative")
        if any(item["shopper_id"] == identifier for item in self._tickets.values()):
            raise ValueError("shopper already has an outstanding decision")
        snapshot = {**state, "plan": plan, "_task": "trip"}
        future = self.queue.submit(snapshot, goals)
        ticket = uuid.uuid4().hex
        self._tickets[ticket] = {"future": future, "shopper_id": identifier,
                                 "kind": "trip", "goal_ids": goal_ids,
                                 "essential_ids": [g["item"] for g in goals if g["essential"]]}
        return ticket

    def ready(self, ticket):
        entry = self._tickets.get(ticket)
        if entry is None or self._closed:
            raise InvalidTicket("unknown, consumed, or cancelled ticket")
        return entry["future"].done()

    def notify_when_ready(self, ticket, callback):
        """Wake a scheduler when a result arrives; callback must not touch store state."""
        entry = self._tickets.get(ticket)
        if entry is None or self._closed:
            raise InvalidTicket("unknown, consumed, or cancelled ticket")
        if not callable(callback):
            raise TypeError("callback must be callable")
        entry["future"].add_done_callback(lambda _future: callback())

    def take(self, ticket, run_id, current_options, remaining_budget):
        """Consume one completed proposal after checking the current shelf and budget.

        Pending tickets remain valid. A completed, stale, failed or wrong-run ticket
        is consumed even when validation raises; never apply the same answer twice.
        """
        entry = self._tickets.get(ticket)
        if entry is None or self._closed:
            raise InvalidTicket("unknown, consumed, or cancelled ticket")
        if run_id != self.run_id:
            self._tickets.pop(ticket)
            entry["future"].cancel()
            raise InvalidTicket("ticket belongs to a different run")
        if not entry["future"].done():
            raise DecisionPending("decision is not ready")
        self._tickets.pop(ticket)
        try:
            result = entry["future"].result()
        except Exception as exc:
            message = str(exc).strip() or type(exc).__name__
            if not message.startswith("Local Ollama"):
                message = f"Local Ollama shelf request failed: {message}"
            raise DecisionFailed(message) from exc
        try:
            now = _options(current_options)
            if remaining_budget is not None and not _number(remaining_budget):
                raise ValueError("invalid remaining budget")
        except ValueError as exc:
            raise StaleDecision("invalid current shelf or budget") from exc
        before = entry["offered"]
        if set(before) != set(now) or any(
            before[p]["price"] != now[p]["price"] or before[p]["in_stock"] != now[p]["in_stock"]
            or (before[p]["stock"] is not None and before[p]["stock"] != now[p]["stock"])
            for p in before
        ):
            raise StaleDecision("shelf availability or price changed")
        if not isinstance(result, dict):
            raise DecisionFailed("invalid model proposal")
        action, product, qty = result.get("action"), result.get("product"), result.get("qty")
        if type(product) is not int or type(qty) is not int:
            raise DecisionFailed("invalid model proposal")
        if action == "skip" and product == -1 and qty == 0:
            return {**result, "shopper_id": entry["shopper_id"]}
        if action != "buy" or product not in now or product not in before or not 1 <= qty <= 6:
            raise DecisionFailed("invalid model proposal")
        item = now[product]
        if not item["in_stock"] or item["stock"] is None or qty > item["stock"]:
            raise StaleDecision("current stock cannot satisfy this purchase")
        if remaining_budget is not None and qty * item["price"] > remaining_budget + 1e-9:
            raise StaleDecision("purchase no longer fits remaining budget")
        return {**result, "shopper_id": entry["shopper_id"]}

    def take_trip(self, ticket, run_id):
        """Consume a route plan, allowing optional goals to be omitted safely."""
        entry = self._tickets.get(ticket)
        if entry is None or self._closed or entry.get("kind") != "trip":
            raise InvalidTicket("unknown, consumed, or non-trip ticket")
        if run_id != self.run_id:
            self._tickets.pop(ticket)
            entry["future"].cancel()
            raise InvalidTicket("ticket belongs to a different run")
        if not entry["future"].done():
            raise DecisionPending("trip plan is not ready")
        self._tickets.pop(ticket)
        try:
            result = entry["future"].result()
        except Exception as exc:
            message = str(exc).strip() or type(exc).__name__
            if not message.startswith("Local Ollama"):
                message = f"Local Ollama trip plan failed: {message}"
            raise DecisionFailed(message) from exc
        if not isinstance(result, dict):
            raise DecisionFailed("invalid trip plan")
        order, checkout_after, reason = result.get("item_order"), result.get("checkout_after"), result.get("reason")
        goals = entry["goal_ids"]
        if (not isinstance(order, list) or not order or any(type(item) is not int for item in order)
                or len(set(order)) != len(order) or not set(order).issubset(goals)
                or not set(entry["essential_ids"]).issubset(order) or type(checkout_after) is not int
                or not 0 <= checkout_after <= len(order) or not isinstance(reason, str)):
            raise DecisionFailed("local model returned an invalid trip plan")
        return {**result, "shopper_id": entry["shopper_id"]}

    def close(self, wait=True):
        if self._closed:
            return
        self._closed = True
        self._tickets.clear()
        self.queue.close(wait=wait)
