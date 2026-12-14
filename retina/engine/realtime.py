"""RETINA real-time engine: every shopper on ONE clock, like NPCs in a game.

The classic engine (shopping.simulate_day) finishes one shopper's whole trip before the next starts.
This engine runs all shoppers on a shared, event-driven clock. In LLM-plan mode, Groq or Gemini
creates a short catalog-grounded shopping list. The trained student handles live walking, shelf
choices, substitutions, and browsing without additional LLM calls.

Both modes use the same world: shoppers compete for shelf stock, walk the store, queue at checkout,
pay, and leave. The engine enforces stock and budget; sales rows are written as receipts are paid.

on_event(kind, minute, data) is called as things happen - the live stream for the 3D store page:
  "day"      {day, date}                                        the store opens
  "manifest_start" / "manifest_ready"                            daily LLM list-planning progress
  "enter"    {shopper, mission, group, path: [[minute, x, y]] at the entrance}
  "move"     {shopper, path: [...], to, brain}                  next destination chosen in the store
  "shelf"    {shopper, decisions: [{mind, product, name, why}], events: [...]} choices and actions now
  "checkout" {shopper, lane, start, served}                     queue: starts paying at `start`
  "pay"      {shopper, trip_id, customer, lines: [{product, name, qty, price, promo}], total}
  "leave"    {shopper}
If on_event has a pace(day, minute) method, the clock waits for it before each moment (watching live).
"""

import heapq
import itertools
import threading
import time

import numpy as np
import pandas as pd

from .config import *
from . import config
from .world import *
from . import traffic
from .floor import STREAM_WALK
from .shopping import RECORDER, record, make_list, make_trip_context, trip_times, add_trip_events, true_share
from .student_agent import NPCAgent


def _check_hybrid_minute(hybrid, minute):
    if hybrid is not None and float(minute) >= 1440:
        raise RuntimeError("Hybrid NPCs did not finish before midnight; the day was stopped before recording a later event. Reduce NPCs or the clock rate.")


def _shopping_list(trip):
    planned = trip.get("llm_plan")
    if isinstance(planned, list):
        return [dict(item) for item in planned]
    candidates = trip.get("intent_candidates", {})
    rows = []
    for index, entry in enumerate(trip.get("plan", [])):
        product, route = int(entry[0]), str(entry[1])
        candidate = candidates.get(index, {})
        rows.append({"product": product, "name": str(candidate.get("name", product)),
                     "quantity": int(entry[5]) if len(entry) > 5 else 1,
                     "reason": "required household need" if route == "need" else route})
    return rows


def simulate_day_realtime(day, store, shoppers, params, prices_g, regular, promo_g, tables, inv, mind=None,
                          on_event=None):
    hybrid = getattr(mind, "hybrid_runtime", None)
    try:
        if hybrid is not None and not callable(getattr(on_event, "pace_until", None)):
            raise ValueError("hybrid NPCs require an interruptible paced live stream")
        return _simulate_day_realtime(day, store, shoppers, params, prices_g, regular, promo_g, tables, inv,
                                      mind, on_event, hybrid)
    except BaseException:
        if hybrid is not None:
            hybrid.close(wait=False)
        raise


def _simulate_day_realtime(day, store, shoppers, params, prices_g, regular, promo_g, tables, inv, mind,
                           on_event, hybrid):
    """Same inputs and outputs as shopping.simulate_day; every shopper runs on one clock."""
    plan_only = bool(mind is not None and getattr(mind, "hybrid_requested", False)
                     and callable(getattr(mind, "prepare_hybrid", None)))
    if mind is not None and mind.mode != "student":
        raise ValueError("the real-time engine runs local student or engine-only stores; LLM batch modes use the classic engine")
    floor = store.floor
    settings = floor.settings
    per_metre = 1 / settings["walk_speed_m_per_s"] / 60
    per_item = settings["seconds_per_item"] / 60
    streaming = on_event is not None and not getattr(on_event, "payments_only", False)
    if streaming:                                              # a new store day starts with an empty log
        RECORDER.update(day=day, events=[])
    elif RECORDER["day"] == day and RECORDER["events"]:
        # A completed streamed run can leave its replay in this process-wide log.
        # A new non-streamed run on the same day must not inherit those shoppers.
        # Explicit focus/replay recording starts with an empty event list.
        RECORDER.update(day=None, events=[])
    recording = RECORDER["day"] == day
    emit = on_event or (lambda kind, minute, data: None)
    pace = getattr(on_event, "pace", None)
    skip_idle = getattr(on_event, "skip_idle", None)
    names = store.products["product_name"]
    name = lambda p: str(names.iat[p]) if p >= 0 else ""
    if traffic.enabled():                                      # who comes today and when: as the classic engine
        count = traffic.npcs_today(day)
        if getattr(mind, "bulk_cloud_sample", 0) and getattr(mind, "trip_size", None) is not None:
            # Preserve the store profile's weekday/weekend curve within the
            # sample cap, instead of filling every day to the same count.
            busiest = max(traffic.real_per_day(d) for d in range(7))
            if busiest > 0:
                sample = TRAFFIC["npc_limit"] * traffic.real_per_day(day) / busiest
                count = min(count, int(stream(STREAM_TRAFFIC, day, 2).poisson(sample)))
        visitors = traffic.choose_visitors(day, shoppers.next_visit_day, count)
        hours_table = traffic.hour_table()
        floor.expected_trips_per_day = traffic.expected_npcs(day)
    else:
        visitors = np.flatnonzero(shoppers.next_visit_day == day)
        hours_table = params["orders_by_hour"]
    dice, arrive = {}, {}
    for s in visitors:
        dice[s] = stream(STREAM_TRIPS, day, s)
        hour = int(sample_from(hours_table, 1, dice[s])[0])
        arrive[s] = hour * 60 + stream(STREAM_WALK, day, s).random() * 60
    start_minute = int(getattr(config, "LIVE_START_MINUTE", 0))
    visitors = np.asarray([s for s in visitors if arrive[s] >= start_minute], dtype=int)
    floor.expected_trips_per_day = len(visitors)
    ctx = {"prices_g": prices_g, "regular": regular, "promo_g": promo_g, "tables": tables,
           "hour": {s: int(arrive[s] // 60) for s in visitors},
           "minute": {s: round(float(arrive[s]), 2) for s in visitors}}
    if plan_only:
        # Start fallback lists immediately. The cloud list request runs beside
        # the live clock and can update shoppers who have not entered yet.
        emit("day", start_minute, {"day": int(day),
                                   "date": str(pd.Timestamp(START_DATE) + pd.Timedelta(days=int(day)))[:10],
                                   "wall_started_at": None, "clock_rate": 0})
        emit("manifest_start", start_minute, {"shoppers": int(len(visitors))})
        try:
            mind.prepare_hybrid(day, visitors, dice, ctx)
            # The empty store can jump straight to its first arrival. Let one
            # compact cloud batch finish first so its lists are actually used.
            # Keep the wait bounded when the provider is slow or unavailable.
            initial = mind.wait_for_initial_hybrid_plan(10)
            if initial is not None:
                event = "manifest_ready" if initial.get("kind") == "ready" else "manifest_fallback"
                emit(event, start_minute, {"shoppers": int(initial.get("shoppers", 0)),
                                           "model": initial.get("model"),
                                           "plan_provider": initial.get("plan_provider"),
                                           **getattr(mind, "_hybrid_manifest_stats", {})})
        except Exception as error:
            emit("manifest_fallback", start_minute, {"shoppers": int(len(visitors)),
                                                       "reason": str(error)[:240]})
            # Unprepared shoppers create their local fallback when entering.
        if getattr(mind, "_hybrid_pending", None) is None:
            emit("manifest_ready", start_minute, {"shoppers": int(len(visitors)),
                                                   "model": getattr(mind, "_hybrid_config", {}).get("cloud_model"),
                                                   "plan_provider": getattr(mind, "_hybrid_config", {}).get("provider"),
                                                   **getattr(mind, "_hybrid_manifest_stats", {})})

    clock, order = [], itertools.count()                       # (minute, tie-break, what, shopper)
    for s in visitors:
        heapq.heappush(clock, (arrive[s], next(order), "enter", s))
    agents, free = {}, np.zeros(settings["checkout_lanes"])    # minute each lane is free again
    rows, misses, effects, trips, chunks, not_sold, list_by, list_providers = [], [], [], [], {}, [], [], []
    unit_audits = []
    waiting = {}
    wake = threading.Event() if hybrid is not None else None

    def shelf_options(s, item):
        agent = agents[s]["agent"]
        wanted = int(agent.plan[item][0])
        g = int(shoppers.sensitivity_group[s])
        _, options = mind.options(s, item, day, wanted, tables[g], prices_g[g], promo_g[g], regular)
        return [{**o, "stock": int(inv.stock[int(o["product"])])} for o in options]

    def remaining(agent):
        return max(0.0, float(agent.budget - agent.spent)) if np.isfinite(agent.budget) else None

    def launch_waiting(s):
        from retina.mind.decision_queue import QueueFull
        a, pending = agents[s], waiting[s]
        agent, item = a["agent"], pending["item"]
        options = shelf_options(s, item)
        planned = mind.hybrid_manifest_decision(s, item, agent.trip, options, remaining(agent))
        if planned is not None:
            pending["fast_decision"] = planned
            pending["queued"] = True
            heapq.heappush(clock, (last_minute, next(order), "hybrid_done", s))
            return True
        if not pending.get("student_checked"):
            pending["student_checked"] = True
            pending["student_advice"] = mind.hybrid_student_advice(
                s, item, agent.trip, options, remaining(agent))
        state = {"requester": int(s), "requirements": agent.requirements.public(store), "remaining_budget": remaining(agent),
                 "basket": [{"product": int(p), "qty": int(q)} for p, q in agent.basket.items()],
                 "wanted": int(agent.plan[item][0]), "route": str(agent.plan[item][1]),
                 "memory": mind.remembers(s, day), "student_advice": pending.get("student_advice")}
        try:
            ticket = hybrid.submit(s, state, options)
        except QueueFull:
            return False
        pending["ticket"] = ticket
        hybrid.notify_when_ready(ticket, wake.set)
        return True

    def npc_move(s, a, minute):
        n = len(RECORDER["events"])
        move = a["agent"].next_move(minute, per_metre)
        if recording:
            a["chunk"].extend(RECORDER["events"][n:])
            del RECORDER["events"][n:]
        if move["kind"] == "checkout":
            a["result"] = a["agent"].finish()
        if streaming:
            emit("move", minute, {"shopper": int(s), "path": move["path"],
                                   "to": move["aisle"] if move["aisle"] is not None else "checkout",
                                   "to_name": floor.aisle_names[move["aisle"]] if move["aisle"] is not None else "checkout",
                                   "brain": move["brain"], "decision": move["decision"],
                                   "lines": len(a["agent"].basket),
                                   "browse": dict(move["browse"], name=name(move["browse"]["product"]))
                                   if move["browse"] else None})
        heapq.heappush(clock, (move["minute"], next(order), move["kind"], s))

    _check_hybrid_minute(hybrid, start_minute)
    if pace is not None:
        pace(day, start_minute)
    if plan_only or (hybrid is not None and callable(getattr(mind, "prepare_hybrid", None))):
        emit("clock_start", start_minute, {"wall_started_at": getattr(on_event, "wall_started_at", None),
                                           "clock_rate": getattr(on_event, "rate", None),
                                           "paused": bool(getattr(on_event, "paused", False))})
    elif hybrid is None and not plan_only:
        emit("day", start_minute, {"day": int(day),
                                   "date": str(pd.Timestamp(START_DATE) + pd.Timedelta(days=int(day)))[:10],
                                   "wall_started_at": getattr(on_event, "wall_started_at", None),
                                   "clock_rate": getattr(on_event, "rate", None)})
    last_minute = start_minute
    while clock or waiting:
        if hybrid is not None and waiting:
            # Advance the live clock only as far as the next event, and wake
            # promptly when any model response arrives. A bounded step also
            # permits paused controls and queued shoppers to be reconsidered.
            next_time = clock[0][0] if clock else last_minute + 0.5
            target = min(next_time, last_minute + 0.5, 1440.0)
            if getattr(on_event, "paused", False) and target <= last_minute:
                # Give pace_until a future target so it can observe resume;
                # processing a due event while paused would violate the clock.
                target = last_minute + 1e-6
            if getattr(on_event, "folder", None) is not None and (on_event.folder / "nowait").exists():
                raise RuntimeError("hybrid NPC decisions require a paced clock")
            now = float(on_event.pace_until(day, target, wake))
            _check_hybrid_minute(hybrid, now)
            last_minute = max(last_minute, now)
            wake.clear()
            if getattr(on_event, "paused", False):
                continue
            for shopper, pending in list(waiting.items()):
                if pending["ticket"] is not None and not pending.get("queued") and hybrid.ready(pending["ticket"]):
                    pending["queued"] = True
                    heapq.heappush(clock, (last_minute, next(order), "hybrid_done", shopper))
                elif pending["ticket"] is None and not pending.get("queued"):
                    launch_waiting(shopper)
            if waiting and all(v["ticket"] is None and not v.get("queued") for v in waiting.values()):
                raise RuntimeError("hybrid decision queue is occupied outside this store run")
            if not clock or clock[0][0] > last_minute:
                continue
        t, _, what, s = heapq.heappop(clock)
        _check_hybrid_minute(hybrid, t)
        last_minute = max(last_minute, t)
        if pace is not None and not (hybrid is not None and waiting):
            if not (what == "enter" and not agents and skip_idle and skip_idle(day, t)):
                pace(day, t)
        if plan_only:
            planned = mind.poll_hybrid_plans()
            if planned is not None and planned.get("kind") == "ready":
                emit("manifest_ready", t, {"shoppers": int(planned["shoppers"]),
                                            "model": planned.get("model"),
                                            "plan_provider": planned.get("plan_provider"),
                                            **getattr(mind, "_hybrid_manifest_stats", {})})
            elif planned is not None:
                emit("manifest_fallback", t, {"shoppers": int(planned.get("shoppers", 0)),
                                               "reason": str(planned.get("reason", "LLM plan unavailable"))[:240],
                                               **getattr(mind, "_hybrid_manifest_stats", {})})
        if what == "enter":
            rng, g = dice[s], shoppers.sensitivity_group[s]
            prices, promo = prices_g[g], promo_g[g]
            a = agents[s] = {"chunk": [], "prices": prices, "promo": promo, "group": g}
            n = len(RECORDER["events"])
            record(day, s, "SHOPPER_ENTER", hour=int(arrive[s] // 60), group=int(g))
            # Planned NPCs start from household requirements. The cloud LLM has
            # already made a short list; the student runs the trip in real time.
            trained_list = (hybrid is not None or plan_only
                            or (mind is not None and getattr(mind, "lister", None) is not None))
            trip = (make_trip_context(s, day, shoppers, rng, prices) if trained_list else
                    make_list(s, day, store, shoppers, tables, promo, rng, prices))
            decisions = None
            if mind is not None:                               # the list student plans the list now
                mind.start_trip(day, s, trip, ctx)
                decisions = None if hybrid is not None else mind.at_shelf(day, s, trip, ctx)
            for event, product, info in trip["log"]:
                record(day, s, event, product, **info)
            if recording:
                a["chunk"].extend(RECORDER["events"][n:])
                del RECORDER["events"][n:]
            a["mission"] = trip["mission"]
            a["requirements"] = trip["requirements"]
            llm_list = trip.get("list_by") == "LLM shopping plan"
            list_source = str(trip.get("list_by", ""))
            a["list_brain"] = ("llm" if llm_list else "student" if "student" in list_source
                                else "rules" if plan_only else "student" if trained_list else "rule")
            a["trip_brain"] = ("student" if getattr(mind, "student", None) is not None else "rules") \
                if plan_only else "local_llm" if hybrid is not None else None
            shopper_name = (mind.card(s, day).get("facts", {}).get("name")
                            if plan_only and mind is not None else None)
            a["agent"] = NPCAgent(day, s, store, shoppers, tables, inv, promo, prices, rng,
                                   trip, mind, decisions)
            if streaming:
                emit("enter", arrive[s], {"shopper": int(s), "mission": a["mission"], "group": int(g),
                                          "list_brain": a["list_brain"],
                                          "trip_brain": a["trip_brain"],
                                          "shopper_name": shopper_name,
                                          "shopping_list": _shopping_list(trip),
                                          "planner_provider": trip.get("list_provider") if llm_list else None,
                                          "planner_model": trip.get("list_model") if llm_list else None,
                                          "requirements": a["requirements"].public(store),
                                          "path": [[round(float(arrive[s]), 2),
                                                    round(float(floor.entrance[0]), 1),
                                                    round(float(floor.entrance[1]), 1)]]})
                if plan_only:
                    emit("brain_plan", arrive[s], {"shopper": int(s),
                                                    "brain": ("llm_plan" if llm_list else
                                                              "student_fallback" if a["list_brain"] == "student"
                                                              else "store_fallback"),
                                                    "provider": trip.get("list_provider") if llm_list else None,
                                                    "model": trip.get("list_model") if llm_list else None,
                                                    "shopper_name": shopper_name,
                                                    "shopping_list": _shopping_list(trip)})
            if hybrid is None:
                npc_move(s, a, arrive[s])
            else:
                agent = a["agent"]
                plan = mind.hybrid_manifest(s)
                if plan is None:
                    raise RuntimeError(f"NPC {s} has no prepared day manifest")
                n = len(RECORDER["events"])
                agent.apply_hybrid_trip_plan(plan)
                record_trip_plan = getattr(mind, "record_hybrid_trip_plan", None)
                if callable(record_trip_plan):
                    record_trip_plan(day, s, ctx, mind.hybrid_manifest_goals(s), plan)
                a["trip_brain"] = "local_llm"
                if recording:
                    a["chunk"].extend(RECORDER["events"][n:])
                    del RECORDER["events"][n:]
                if streaming:
                    emit("brain_plan", arrive[s], {"shopper": int(s), "brain": "local_llm",
                                                    "model": plan.get("model"),
                                                    "context_provider": plan.get("context_provider"),
                                                    "context_model": plan.get("context_model"),
                                                    "item_order": plan["item_order"],
                                                    "checkout_after": plan["checkout_after"],
                                                    "reason": plan["reason"]})
                npc_move(s, a, arrive[s])
        elif what == "shelf":
            a = agents[s]
            n = len(a["chunk"])
            ctx["hour"][s] = int(t // 60)
            ctx["minute"][s] = round(float(t), 2)
            if hybrid is not None:
                items = a["agent"].begin_hybrid_shelf(a["agent"].stops[-1])
                if recording:
                    a["chunk"].extend(RECORDER["events"])
                    RECORDER["events"].clear()
                if items:
                    waiting[s] = {"item": items[0], "remaining": items[1:], "ticket": None}
                    launch_waiting(s)
                    if waiting[s].get("ticket") is not None:
                        emit("mind_wait", t, {"shopper": int(s), "brain": "local_llm"})
                else:
                    heapq.heappush(clock, (t, next(order), "choose", s))
                continue
            items = a["agent"].shop(a["agent"].stops[-1])
            if recording:
                a["chunk"].extend(RECORDER["events"])
                RECORDER["events"].clear()
            heapq.heappush(clock, (t + items * per_item, next(order), "choose", s))
            if streaming:                                      # what they just did at this shelf
                choices = [dict(d, name=name(d["product"] if d["product"] >= 0 else d["wanted"]))
                           for d in a["agent"].last_decisions]
                did = []
                for e in a["chunk"][n:]:
                    if e["event"] in ("MOVE_TO_DEPARTMENT", "VIEW_PRODUCT"):
                        continue
                    e = dict(e, name=name(e["product"]), instead_of_name=name(e.get("instead_of", -1)))
                    if e["event"] == "PURCHASE":
                        e["price"] = round(float(a["prices"][e["product"]]), 2)
                    did.append(e)
                aisle = a["agent"].stops[-1]
                emit("shelf", t, {"shopper": int(s), "aisle": int(aisle),
                                  "aisle_name": floor.aisle_names[aisle],
                                  "decisions": choices, "events": did})
        elif what == "hybrid_done":
            from retina.mind.hybrid_runtime import StaleDecision
            a, pending = agents[s], waiting.pop(s)
            agent, item = a["agent"], pending["item"]
            current_options = shelf_options(s, item)
            if pending.get("fast_decision") is not None:
                # Another shopper may have bought the same SKU at this timestamp.
                # Re-evaluate against the exact shelf and budget at commit time.
                decision = mind.hybrid_manifest_decision(s, item, agent.trip,
                                                         current_options, remaining(agent))
                if decision is None:
                    pending.update(ticket=None, queued=False, fast_decision=None, student_checked=False)
                    waiting[s] = pending
                    launch_waiting(s)
                    continue
            else:
                try:
                    decision = hybrid.take(pending["ticket"], hybrid.run_id, current_options, remaining(agent))
                except StaleDecision:
                    # Someone else changed this shelf while the shopper was thinking.
                    # Ask again using the fresh observation; never apply a stale buy.
                    pending.update(ticket=None, queued=False, student_checked=False)
                    waiting[s] = pending
                    launch_waiting(s)
                    continue
            ctx["hour"][s] = int(t // 60)
            ctx["minute"][s] = round(float(t), 2)
            n = len(a["chunk"])
            agent.apply_hybrid_item(item, decision)
            record_decision = getattr(mind, "record_hybrid_decision", None)
            if callable(record_decision):
                record_decision(day, s, item, agent.trip, ctx, decision, current_options, agent.last_decisions[0])
            if recording:
                a["chunk"].extend(RECORDER["events"])
                RECORDER["events"].clear()
            if streaming:
                choices = [dict(d, name=name(d["product"] if d["product"] >= 0 else d["wanted"]))
                           for d in agent.last_decisions]
                did = []
                for event in a["chunk"][n:]:
                    if event["event"] in ("MOVE_TO_DEPARTMENT", "VIEW_PRODUCT"):
                        continue
                    event = dict(event, name=name(event["product"]), instead_of_name=name(event.get("instead_of", -1)))
                    if event["event"] == "PURCHASE":
                        event["price"] = round(float(a["prices"][event["product"]]), 2)
                    did.append(event)
                aisle = agent.stops[-1]
                emit("shelf", t, {"shopper": int(s), "aisle": int(aisle),
                                  "aisle_name": floor.aisle_names[aisle], "decisions": choices, "events": did})
            if pending["remaining"]:
                a["hybrid_remaining"] = pending["remaining"]
                heapq.heappush(clock, (t + per_item, next(order), "hybrid_next", s))
            else:
                heapq.heappush(clock, (t + per_item, next(order), "choose", s))
        elif what == "hybrid_next":
            items = agents[s].pop("hybrid_remaining")
            waiting[s] = {"item": items[0], "remaining": items[1:], "ticket": None,
                           "student_checked": False}
            launch_waiting(s)
            if waiting[s].get("ticket") is not None and not waiting[s].get("queued"):
                emit("mind_wait", t, {"shopper": int(s), "brain": "local_llm"})
        elif what == "choose":
            npc_move(s, agents[s], t)
        elif what == "checkout":                               # first come, first served at the open lanes
            a = agents[s]
            basket = a["result"][0]
            open_lanes = floor.lanes_open(int(t // 60) % 24)
            j = int(np.argmin(free[:open_lanes]))
            start = max(t, free[j])
            served = start + (settings["checkout_seconds_base"] + settings["checkout_seconds_per_item"]
                              * int(sum(basket.values()))) / 60
            free[j] = served
            a.update(ready=t, lane=j, wait=start - t, leave=served)
            heapq.heappush(clock, (served, next(order), "pay", s))
            emit("checkout", t, {"shopper": int(s), "lane": j, "start": round(start, 2), "served": round(served, 2)})
        elif what == "pay":                                    # the receipt lines are written now
            a = agents.pop(s)
            basket, missed, eff, walk, info = a["result"]
            prices, promo, rng = a["prices"], a["promo"], dice[s]
            shoppers.last_trip_day[s] = day
            misses.extend((day, int(arrive[s] // 60), *m) for m in missed)
            effects.extend((day, *e) for e in eff)
            trip_id = f"D{day:03d}-S{s:04d}"
            paid = []
            for product, qty in basket.items():
                row = (day, int(arrive[s] // 60), trip_id, s, product, qty, prices[product], regular[product],
                       promo[product], product in shoppers.counts[s], info["mission"],
                       info["routes"].get(product, "new"))
                if mind is not None:
                    d = info["minds"].get(product)
                    row += (d["mind"], d["why_type"], d["why"]) if d else ("engine", "", "")
                rows.append(row)
                paid.append({"product": int(product), "product_id": str(store.products["product_id"].iat[product]),
                             "name": name(product), "qty": int(qty),
                             "price": round(float(prices[product]), 2), "promo": bool(promo[product]),
                             "mind": d["mind"] if mind is not None and d else "rule"})
            if mind is not None:
                mind.after_trip(day, s, int(arrive[s] // 60), basket, info, missed, prices, regular, promo)
            floor.traffic[walk.passed] += 1
            floor.buyers[np.unique(floor.product_aisle[list(basket)]) if basket else []] += 1
            items = int(sum(basket.values()))
            trips.append([day, trip_id, s, arrive[s], a["ready"], walk.cum_m[-1], len(walk.stops), len(walk.passed),
                          items, len(basket), info["mission"], info["planned"], round(min(info["budget"], 1e6), 2),
                          round(info["spent"], 2), a["lane"], a["wait"], a["leave"],
                          len(info["requirements"].essential_products), info["requirements"].bought_count(basket)])
            not_sold.append(info["not_sold"])
            list_by.append(info.get("list_by"))
            list_providers.append(info.get("list_provider") if info.get("list_by") == "LLM shopping plan"
                                  else "student" if "student" in str(info.get("list_by")) else "rules")
            unit_audits.append(info["unit_audit"])
            if recording:
                chunk = a["chunk"]
                chunk[0]["mission"] = info["mission"]
                for e in chunk:
                    if e["event"] == "PURCHASE":
                        e["price"] = round(float(prices[e["product"]]), 2)
                reach, pause = trip_times(floor, walk, arrive[s])
                chunks[s] = (chunk, walk, reach, pause, basket)
            add_favorites(store, shoppers, s, basket)
            gap = max(1, rng.poisson(shoppers.gap_mean[s]))    # plan the next trip
            shoppers.next_visit_day[s] = plan_visit(day + gap, day + 1, shoppers.favorite_weekday[s], rng)
            emit("pay", t, {"shopper": int(s), "trip_id": trip_id, "customer": f"C{int(s):05d}",
                            "lane": int(a["lane"]), "lines": paid, "list_brain": a["list_brain"],
                            "trip_brain": a.get("trip_brain"),
                            "essential_items": len(info["requirements"].essential_products),
                            "essential_items_bought": info["requirements"].bought_count(basket),
                            "total": round(float(sum(x["qty"] * x["price"] for x in paid)), 2)})
            heapq.heappush(clock, (t + 1.0, next(order), "leave", s))
        elif what == "leave":
            emit("leave", t, {"shopper": int(s)})

    close_minute = int(TRAFFIC["open_hours"][1]) * 60 if traffic.enabled() else last_minute
    end_minute = max(last_minute, close_minute)
    _check_hybrid_minute(hybrid, end_minute)
    if pace is not None and not (skip_idle and skip_idle(day, end_minute)):
        pace(day, end_minute)
    emit("day_end", end_minute, {"day": int(day)})

    trips = pd.DataFrame(trips, columns=["day", "trip_id", "shopper_id", "arrive_min", "ready_min", "walk_m",
                                         "shelves_visited", "aisles_seen", "items", "lines", "mission",
                                         "planned_items", "trip_budget", "spent", "lane", "wait_min", "leave_min",
                                         "essential_items", "essential_items_bought"])
    trips["minutes_in_store"] = trips["leave_min"] - trips["arrive_min"]
    if NOT_SOLD_HERE:
        trips["not_sold_here"] = [len(x) for x in not_sold]
        trips["not_sold_aisles"] = ["; ".join(x) for x in not_sold]
    if any(list_by):
        trips["list_planned_by"] = [b or "store rule" for b in list_by]
        trips["list_provider"] = list_providers
    if plan_only:
        for field in ("planned_units", "planned_units_filled", "units_lost_budget",
                      "units_lost_stockout", "units_lost_shelf_choice", "units_lost_unvisited"):
            trips[field] = [audit[field] for audit in unit_audits]
    if recording:
        add_trip_events(day, floor, trips, chunks)

    empty = inv.stock == 0                                     # closing time: stock check, tonight's orders
    promo_any = np.logical_or.reduce(promo_g)
    eligible = inv.sellable & store.products["promo_eligible"].to_numpy()
    stock_today = {"day": day, "empty_share": true_share(empty[inv.sellable]),
                   "empty_share_promo": true_share(empty[eligible & promo_any]),
                   "empty_share_no_promo": true_share(empty[eligible & ~promo_any])}
    place_orders(day, inv, stream(STREAM_DELIVERIES, day))
    columns = ["day", "hour", "trip_id", "shopper_id", "product_idx", "quantity", "unit_price", "regular_price",
               "on_promo", "is_repeat", "mission", "reason"]
    if mind is not None:
        columns += ["mind", "why_type", "why"]
    miss_columns = ["day", "hour", "shopper_id", "product_idx", "reaction", "substitute_idx"]
    return (pd.DataFrame(rows, columns=columns), pd.DataFrame(misses, columns=miss_columns), stock_today, effects,
            trips)
