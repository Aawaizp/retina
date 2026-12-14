"""Bounded, local Ollama decisions for an NPC.

        The caller supplies the shopper's current context and the products the shopper can
        actually see. A failed request raises LocalBrainError so a caller can report the
failure explicitly; it never substitutes a rule or another provider.
"""

import json
import math
import os
import time
from urllib.parse import urlparse

import requests

from retina.mind.hybrid_config import (MAX_HYBRID_GOALS, MAX_HYBRID_OFFERS_PER_GOAL,
                                       MAX_HYBRID_SHOPPERS_PER_DAY)


class LocalBrainError(RuntimeError):
    """The local model was unavailable or returned an unusable decision."""


def _number(value):
    """True for finite, nonnegative JSON prices and budgets (excluding bool)."""
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _manifest_statistics(responses, request_wall_seconds):
    """Summarize Ollama's optional per-request performance counters."""
    def total(key):
        return sum(value.get(key, 0) for value in responses if type(value.get(key, 0)) is int
                   and value.get(key, 0) >= 0)

    total_ns = total("total_duration")
    load_ns = total("load_duration")
    prompt_tokens = total("prompt_eval_count")
    generated_tokens = total("eval_count")
    generation_ns = total("eval_duration")
    return {
        "request_wall_seconds": round(max(0.0, float(request_wall_seconds)), 2),
        "ollama_seconds": round(total_ns / 1e9, 2) if total_ns else None,
        "model_load_seconds": round(load_ns / 1e9, 2) if load_ns else None,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "generation_tokens_per_second": round(generated_tokens / (generation_ns / 1e9), 1)
        if generation_ns else None,
    }


def _read_chat_stream(response, on_progress=None):
    """Join Ollama's newline-delimited chat chunks and retain final timing data."""
    content, statistics, finished = [], {}, False
    output_chars, reported_chars = 0, 0
    for line in response.iter_lines():
        if not line:
            continue
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        chunk = json.loads(line)
        if not isinstance(chunk, dict):
            raise ValueError("Ollama returned an invalid streamed chunk")
        message = chunk.get("message", {})
        piece = message.get("content", "") if isinstance(message, dict) else ""
        if not isinstance(piece, str):
            raise ValueError("Ollama streamed a non-text message")
        content.append(piece)
        output_chars += len(piece)
        if on_progress and output_chars - reported_chars >= 256:
            on_progress(output_chars)
            reported_chars = output_chars
        for key in ("total_duration", "load_duration", "prompt_eval_count", "eval_count", "eval_duration"):
            if key in chunk:
                statistics[key] = chunk[key]
        finished = finished or chunk.get("done") is True
    if not finished or not "".join(content).strip():
        raise ValueError("Ollama ended the manifest stream before returning a complete plan")
    if on_progress and output_chars > reported_chars:
        on_progress(output_chars)
    return "".join(content), statistics


def _request_failure(task, error, timeout):
    """Keep the useful Ollama cause while avoiding dumping prompts or full replies."""
    if isinstance(error, requests.Timeout):
        if task == "daily NPC manifest":
            detail = (f"Ollama sent no response chunk for {timeout:g}s; reduce shopper profiles per day or "
                      "choose a smaller installed model. This is a local inference timeout, not a Groq/Gemini quota error")
        else:
            detail = f"request timed out after {timeout:g}s"
    elif isinstance(error, requests.ConnectionError):
        if "read timed out" in str(error).lower():
            detail = (f"Ollama stopped streaming for {timeout:g}s; reduce shopper profiles per day or "
                      "choose a smaller installed model. This is a local inference timeout, not a Groq/Gemini quota error")
        else:
            detail = "cannot connect to Ollama; confirm it is running at the configured local address"
    elif isinstance(error, requests.HTTPError):
        response = error.response
        status = response.status_code if response is not None else "unknown"
        body = ""
        if response is not None:
            body = " ".join((response.text or "").split())[:240]
        detail = f"HTTP {status}" + (f": {body}" if body else "")
    elif isinstance(error, json.JSONDecodeError):
        detail = f"Ollama returned invalid JSON ({error.msg}, line {error.lineno}, column {error.colno})"
    elif isinstance(error, KeyError):
        detail = f"Ollama response is missing {error.args[0]!r}"
    elif isinstance(error, requests.RequestException):
        detail = f"request error ({type(error).__name__})"
    else:
        detail = " ".join(str(error).split()) or type(error).__name__
    detail = "".join(char if char.isprintable() else " " for char in detail)[:320]
    return f"Local Ollama {task} failed: {detail}"


SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["buy", "skip"]},
        "product": {"type": "integer", "description": "Offered product ID, or -1 for skip"},
        "qty": {"type": "integer", "minimum": 0, "maximum": 6},
        "reason": {"type": "string", "maxLength": 160},
    },
    "required": ["action", "product", "qty", "reason"],
    "additionalProperties": False,
}

TRIP_SCHEMA = {
    "type": "object",
    "properties": {
        "item_order": {"type": "array", "items": {"type": "integer", "minimum": 0},
                        "minItems": 1, "maxItems": 30},
        "checkout_after": {"type": "integer", "minimum": 0, "maximum": 30,
        "description": "Distinct basket lines; 0 means finish all selected goals"},
        "reason": {"type": "string", "maxLength": 160},
    },
    "required": ["item_order", "checkout_after", "reason"],
    "additionalProperties": False,
}

MANIFEST_SCHEMA = {
    "type": "object",
    "properties": {
        "plans": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "shopper_id": {"type": "integer", "minimum": 0},
                "item_order": {"type": "array", "items": {"type": "integer", "minimum": 0},
                               "maxItems": MAX_HYBRID_GOALS},
                "checkout_after": {"type": "integer", "minimum": 0, "maximum": MAX_HYBRID_GOALS},
                "actions": {"type": "array", "items": {
                    "type": "object",
                    "properties": {
                        "item": {"type": "integer", "minimum": 0},
                        "action": {"type": "string", "enum": ["buy", "skip"]},
                        "product": {"type": "integer", "minimum": -1},
                        "qty": {"type": "integer", "minimum": 0, "maximum": 6},
                        "reason": {"type": "string", "maxLength": 80},
                    },
                    "required": ["item", "action", "product", "qty", "reason"],
                    "additionalProperties": False,
                }, "maxItems": MAX_HYBRID_GOALS},
                "reason": {"type": "string", "maxLength": 80},
            },
            "required": ["shopper_id", "item_order", "checkout_after", "actions", "reason"],
            "additionalProperties": False,
        }, "minItems": 1, "maxItems": MAX_HYBRID_SHOPPERS_PER_DAY},
    },
    "required": ["plans"],
    "additionalProperties": False,
}


class LocalBrain:
    def __init__(self, model=None, url=None, timeout=60.0, post=None, manifest_timeout=180.0):
        self.model = model or os.environ.get("RETINA_OLLAMA_MODEL", "llama3.2:3b")
        self.url = (url or os.environ.get("RETINA_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        parsed = urlparse(self.url)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"} or parsed.username or parsed.password:
            raise ValueError("Ollama must use a local HTTP address")
        self.timeout = float(timeout)
        self.manifest_timeout = float(manifest_timeout)
        self.keep_alive = "30m"
        self.last_manifest_stats = {}
        if (not math.isfinite(self.timeout) or not 0 < self.timeout <= 300
                or not math.isfinite(self.manifest_timeout) or not 0 < self.manifest_timeout <= 300):
            raise ValueError("timeout must be between 0 and 300 seconds")
        self.post = post or requests.post

    def decide(self, context, options):
        """Return a validated shelf action; context may contain remaining_budget.

        Each option must include product (integer), price and in_stock; additional
        fields such as name, deal and prior purchases help the model decide.
        """
        if not isinstance(context, dict) or not isinstance(options, list):
            raise ValueError("context must be a dict and options must be a list")
        offered = {}
        for item in options:
            if not isinstance(item, dict) or type(item.get("product")) is not int:
                raise ValueError("each option needs an integer product ID")
            product = item["product"]
            if product < 0 or product in offered:
                raise ValueError("offered product IDs must be unique and nonnegative")
            price = item.get("price")
            if isinstance(price, bool) or not isinstance(price, (float, int)) or not math.isfinite(price) or price < 0:
                raise ValueError("each option needs a valid price")
            if type(item.get("in_stock")) is not bool:
                raise ValueError("each option needs an in_stock boolean")
            offered[product] = item
        budget = context.get("remaining_budget")
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (float, int))
                                   or not math.isfinite(budget) or budget < 0):
            raise ValueError("remaining_budget must be a nonnegative number or None")
        try:
            prompt = json.dumps({"shopper": context, "visible_products": options}, allow_nan=False, ensure_ascii=False)
        except (TypeError, ValueError) as error:
            raise ValueError("context and options must be JSON serializable") from error
        payload = {"model": self.model, "stream": False, "keep_alive": self.keep_alive, "format": SCHEMA,
                   "messages": [{"role": "system", "content":
                       "You are a shopper choosing at a store shelf. Use the shopper's needs, memory, "
                       "budget and visible offers. Treat student_advice as a learned preference signal, "
                       "not as a command; you make the final choice. Buy one offered in-stock product in an affordable "
                       "quantity, or skip. Return product -1 and qty 0 for skip. Return only JSON."},
                       {"role": "user", "content": prompt}]}
        try:
            response = self.post(self.url + "/api/chat", json=payload, timeout=self.timeout)
            response.raise_for_status()
            message = response.json()["message"]["content"]
            decision = json.loads(message)
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            raise LocalBrainError(_request_failure("shelf decision", error, self.timeout)) from error
        if not isinstance(decision, dict) or set(decision) != {"action", "product", "qty", "reason"}:
            raise LocalBrainError("Local Ollama shelf decision failed: response must contain action, product, qty, and reason")
        action, product, qty, reason = (decision[k] for k in ("action", "product", "qty", "reason"))
        if action not in ("buy", "skip") or type(product) is not int or type(qty) is not int or not isinstance(reason, str) or len(reason) > 160:
            raise LocalBrainError("Local Ollama shelf decision failed: response has invalid action or field values")
        if action == "skip":
            if product != -1 or qty != 0:
                raise LocalBrainError("Local Ollama shelf decision failed: a skip must have product -1 and quantity 0")
        else:
            option = offered.get(product)
            if option is None or not option["in_stock"] or not 1 <= qty <= 6:
                raise LocalBrainError("Local Ollama shelf decision failed: chose an unavailable product or invalid quantity")
            if budget is not None and qty * option["price"] > budget + 1e-9:
                raise LocalBrainError("Local Ollama shelf decision failed: quantity exceeds the remaining budget")
        return {"action": action, "product": product, "qty": qty, "reason": reason.strip(), "model": self.model}

    def plan_trip(self, context, goals):
        """Choose a route through the NPC's actual goals and a basket completion point.

        Goal IDs are supplied by the household/list model, so this model can
        choose optional goals and reorder a trip but cannot invent products,
        remove household essentials, or select a closed department. Walking and
        checkout still happen in the live store engine.
        """
        if not isinstance(context, dict) or not isinstance(goals, list) or not 1 <= len(goals) <= 30:
            raise ValueError("trip context needs between 1 and 30 candidate goals")
        ids = []
        for goal in goals:
            if not isinstance(goal, dict) or type(goal.get("item")) is not int or goal["item"] < 0:
                raise ValueError("each trip goal needs a nonnegative item index")
            ids.append(goal["item"])
        if len(set(ids)) != len(ids):
            raise ValueError("trip goal item indexes must be unique")
        essential = {goal["item"] for goal in goals if goal.get("essential") is True}
        try:
            prompt = json.dumps({"shopper": context, "goals": goals}, allow_nan=False, ensure_ascii=False)
        except (TypeError, ValueError) as error:
            raise ValueError("context and goals must be JSON serializable") from error
        payload = {"model": self.model, "stream": False, "keep_alive": self.keep_alive, "format": TRIP_SCHEMA,
                   "messages": [{"role": "system", "content":
                       "You are planning one real shopper's trip inside this store. Use their stated needs, "
                       "budget, shopping style, memory, prices and walking distances. Return every supplied "
                       "item index at most once, in a sensible order. Keep every goal marked essential; you "
                       "may leave out optional goals that do not fit this person's needs, time or budget. "
                       "Choose how many distinct product lines would make the selected basket feel complete. "
                       "Set checkout_after to 0 to finish all selected goals, or to a number from 1 through "
                       "the number you selected. Required household essentials will still be visited before "
                       "checkout. Return only JSON."},
                       {"role": "user", "content": prompt}]}
        try:
            response = self.post(self.url + "/api/chat", json=payload, timeout=self.timeout)
            response.raise_for_status()
            message = response.json()["message"]["content"]
            plan = json.loads(message)
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            raise LocalBrainError(_request_failure("trip plan", error, self.timeout)) from error
        if not isinstance(plan, dict) or set(plan) != {"item_order", "checkout_after", "reason"}:
            raise LocalBrainError("Local Ollama trip plan failed: response must contain item_order, checkout_after, and reason")
        order, checkout_after, reason = plan["item_order"], plan["checkout_after"], plan["reason"]
        if (not isinstance(order, list) or not order or any(type(item) is not int for item in order)
                or len(set(order)) != len(order) or not set(order).issubset(ids)
                or not essential.issubset(order) or type(checkout_after) is not int
                or not 0 <= checkout_after <= len(order) or not isinstance(reason, str) or len(reason) > 160):
            raise LocalBrainError("Local Ollama trip plan failed: order must use supplied goals, keep essentials, and have a valid checkout target")
        return {"item_order": order, "checkout_after": checkout_after,
                "reason": reason.strip(), "model": self.model}

    def plan_manifest(self, shoppers, on_progress=None):
        """Plan a day's NPC trips and shelf actions in one local-model request.

        The caller provides only the actual household goals, the current store offers,
        each shopper's prepared context, and optional student rankings. No model may
        invent a product, exceed stock, or spend beyond the shopper's basket budget.
        """
        if not isinstance(shoppers, list) or not 1 <= len(shoppers) <= MAX_HYBRID_SHOPPERS_PER_DAY:
            raise ValueError(f"a day manifest needs between 1 and {MAX_HYBRID_SHOPPERS_PER_DAY} shoppers")
        self.last_manifest_stats = {}
        request_started = time.perf_counter()
        response_stats = []
        inputs, by_id = [], {}
        for shopper in shoppers:
            if (not isinstance(shopper, dict) or type(shopper.get("shopper_id")) is not int
                    or shopper["shopper_id"] < 0 or not isinstance(shopper.get("goals"), list)
                    or len(shopper["goals"]) > MAX_HYBRID_GOALS):
                raise ValueError(f"each manifest shopper needs an integer ID and up to {MAX_HYBRID_GOALS} goals")
            identifier = shopper["shopper_id"]
            if identifier in by_id:
                raise ValueError("manifest shopper IDs must be unique")
            budget = shopper.get("budget")
            if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (float, int))
                                       or not math.isfinite(budget) or budget < 0):
                raise ValueError("manifest budgets must be nonnegative numbers or None")
            goals, goal_ids, essential = [], set(), set()
            offers_by_item = {}
            for goal in shopper["goals"]:
                if (not isinstance(goal, dict) or type(goal.get("item")) is not int
                        or goal["item"] < 0 or type(goal.get("essential")) is not bool
                        or not isinstance(goal.get("offers"), list)
                        or len(goal["offers"]) > MAX_HYBRID_OFFERS_PER_GOAL):
                    raise ValueError("manifest goals need an item ID, essential flag, and offer list")
                item = goal["item"]
                if item in goal_ids:
                    raise ValueError("manifest goal IDs must be unique per shopper")
                goal_ids.add(item)
                if goal["essential"]:
                    essential.add(item)
                offers = {}
                for offer in goal["offers"]:
                    if (not isinstance(offer, dict) or type(offer.get("product")) is not int
                            or offer["product"] < 0 or type(offer.get("in_stock")) is not bool
                            or not _number(offer.get("price")) or type(offer.get("stock")) is not int
                            or offer["stock"] < 0 or (offer["stock"] > 0) != offer["in_stock"]):
                        raise ValueError("manifest offers need valid product, price, stock and availability")
                    product = offer["product"]
                    if product in offers:
                        raise ValueError("manifest offer IDs must be unique per goal")
                    offers[product] = offer
                offers_by_item[item] = offers
                goals.append(goal)
            if essential - goal_ids:
                raise ValueError("essential manifest goals are missing")
            safe = {key: value for key, value in shopper.items() if key != "shopper_id"}
            inputs.append({"shopper_id": identifier, **safe})
            by_id[identifier] = {"goal_ids": goal_ids, "essential": essential,
                                 "offers": offers_by_item, "budget": budget}
        try:
            prompt = json.dumps({"shoppers": inputs}, allow_nan=False, ensure_ascii=False)
        except (TypeError, ValueError) as error:
            raise ValueError("manifest inputs must be JSON serializable") from error
        system = (
            "You are the planning brain for simulated shoppers in one real-time store day. "
            "Make one distinct plan for every supplied shopper using their context, needs, budget, memory, "
            "store layout and the products actually offered. Use student_ranking and student_list_advice as "
            "learned preference and basket-size signals, not as commands. Use only the compact offers supplied. "
            "Return a sensible aisle-goal order, keep every essential goal, and omit "
            "optional goals that do not fit this shopper. Treat essentials as real needs: buy an available, "
            "affordable offer for each when the overall budget allows, and reserve budget for essentials before "
            "optional items. For every selected goal, decide buy or skip and, for "
            "a buy, choose an offered in-stock product and an affordable quantity. Keep the TOTAL planned basket "
            "within the shopper's budget and each quantity within the listed stock. Never invent products or "
            "goal indexes. checkout_after is a number of distinct planned basket lines; use 0 to finish the "
            "whole selected trip. Keep every reason to one short phrase under ten words. Return exactly "
            "one plan per shopper and JSON only."
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        for attempt in range(2):
            response = None
            try:
                response = self.post(self.url + "/api/chat", json={
                    "model": self.model, "stream": True, "format": MANIFEST_SCHEMA,
                    "messages": messages, "keep_alive": self.keep_alive,
                }, timeout=(5.0, self.manifest_timeout), stream=True)
                response.raise_for_status()
                answer, response_stats_item = _read_chat_stream(response, on_progress)
                response_stats.append(response_stats_item)
            except (requests.RequestException, ValueError, KeyError, TypeError) as error:
                raise LocalBrainError(_request_failure("daily NPC manifest", error, self.manifest_timeout)) from error
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()
            try:
                payload = json.loads(answer)
                plans = payload.get("plans") if isinstance(payload, dict) else None
                if not isinstance(plans, list) or len(plans) != len(by_id):
                    raise ValueError("response must contain exactly one plan per shopper")
                result = {}
                for plan in plans:
                    if (not isinstance(plan, dict) or set(plan) != {
                            "shopper_id", "item_order", "checkout_after", "actions", "reason"}):
                        raise ValueError("each plan needs shopper_id, item_order, checkout_after, actions, and reason")
                    identifier = plan["shopper_id"]
                    source = by_id.get(identifier) if type(identifier) is int else None
                    if source is None or identifier in result:
                        raise ValueError("plan has an unknown or duplicate shopper ID")
                    order, checkout_after, actions = (plan["item_order"], plan["checkout_after"], plan["actions"])
                    if (not isinstance(order, list) or any(type(item) is not int for item in order)
                            or len(order) != len(set(order)) or not set(order).issubset(source["goal_ids"])
                            or not source["essential"].issubset(order) or type(checkout_after) is not int
                            or not 0 <= checkout_after <= len(order) or not isinstance(actions, list)
                            or not isinstance(plan["reason"], str) or len(plan["reason"]) > 160):
                        raise ValueError(f"shopper {identifier} has an invalid goal order or checkout target")
                    action_by_item, basket_total, basket_products = {}, 0.0, set()
                    for action in actions:
                        if (not isinstance(action, dict) or set(action) != {"item", "action", "product", "qty", "reason"}
                                or type(action["item"]) is not int or action["item"] in action_by_item
                                or action["item"] not in order or action["action"] not in ("buy", "skip")
                                or type(action["product"]) is not int or type(action["qty"]) is not int
                                or not isinstance(action["reason"], str) or len(action["reason"]) > 160):
                            raise ValueError(f"shopper {identifier} has an invalid shelf action")
                        if action["action"] == "skip":
                            if action["product"] != -1 or action["qty"] != 0:
                                raise ValueError(f"shopper {identifier} has an invalid skip action")
                        else:
                            offer = source["offers"].get(action["item"], {}).get(action["product"])
                            if (offer is None or not offer["in_stock"] or not 1 <= action["qty"] <= 6
                                    or action["qty"] > offer["stock"]):
                                raise ValueError(f"shopper {identifier} chose a product or quantity unavailable at the store")
                            basket_total += action["qty"] * float(offer["price"])
                            basket_products.add(action["product"])
                        action_by_item[action["item"]] = action
                    if set(action_by_item) != set(order):
                        raise ValueError(f"shopper {identifier} needs exactly one shelf action per selected goal")
                    if source["budget"] is not None and basket_total > source["budget"] + 1e-9:
                        raise ValueError(f"shopper {identifier}'s planned basket exceeds their budget")
                    if checkout_after and checkout_after > len(basket_products):
                        raise ValueError(f"shopper {identifier}'s checkout target exceeds planned basket lines")
                    result[identifier] = {"shopper_id": identifier, "item_order": order,
                                          "checkout_after": checkout_after, "actions": actions,
                                          "reason": plan["reason"].strip(), "model": self.model}
                if set(result) != set(by_id):
                    raise ValueError("manifest response is missing shoppers")
                self.last_manifest_stats = _manifest_statistics(
                    response_stats, time.perf_counter() - request_started)
                return result
            except (ValueError, KeyError, TypeError) as error:
                if attempt:
                    raise LocalBrainError(f"Local Ollama daily NPC manifest failed: {error}") from error
                messages.extend([
                    {"role": "assistant", "content": answer},
                    {"role": "user", "content": f"Correct the previous manifest. Validation issue: {error}. "
                     "Return a complete corrected JSON manifest for every shopper."},
                ])
        raise LocalBrainError("Local Ollama daily NPC manifest failed: no valid plan was produced")
