"""The mind of thinking NPCs: decides product + reason at the shelf, one batch of NPCs at a time.

Who thinks:  mix = a fixed PANEL of NPCs (default 50, varied by household, income, price
             sensitivity); everyone else shops with the engine. llm = every NPC (small runs only).
For each item on a thinking NPC's list (the list itself comes from the engine) the ROUTER picks
the cheapest mind that can decide:
  autopilot  routine buy: their usual product, in stock, price as remembered, no deal in sight
             -> the engine's own rules choose (free, instant)
  teacher    something to think about: a new item, the usual is sold out or dearer than
             remembered, a deal next to it, or a random 5% check of routine buys -> the LLM
             (mode llm: every item goes to the teacher)
Python checks every LLM answer (offered, not sold out); at the shelf the budget and the stock
are checked again by the engine. Every decision is logged in the NPC memory (retina.memory).
"""

import os
import time
from pathlib import Path

import numpy as np

from retina.engine.config import ROOT, PROFILE, RUN_ID, stream
from retina.engine.personas import npc_facts, template_persona, varied_sample, clean
from retina.memory.store import MemoryStore
from retina.mind.cache import AnswerCache, fingerprint
from retina.mind.hybrid_config import MAX_HYBRID_GOALS, MAX_HYBRID_OFFERS_PER_GOAL
from retina.mind.teacher import (LLMTeacher, FakeTeacher, npc_block, request_tokens, PROMPT_VERSION, LETTERS,
                                 MAX_REQUEST_TOKENS)

STREAM_MIND_ORDER = 10        # dice: the order options are shown in (no "A is always right" bias)
STREAM_MIND_CHECK = 11        # dice: which routine buys get a sampled LLM check
STREAM_MIND_STUDENT = 12      # dice: the student's draw from its probabilities (models with pick "draw")
STREAM_MIND_LIST = 33         # dice: which candidates the list student puts on the list
STREAM_MIND_LIST_ITEM = 34    # dice: each planned item's own fixed block (as make_list gives)
CHECK_RATE = 0.05             # ESTIMATED: share of routine buys the teacher double-checks
PRICE_UP = 1.05               # dearer than remembered by more than 5% = worth a thought (ESTIMATED)
BATCH = 5                     # NPCs per LLM request
PANEL = 50                    # thinking NPCs in a mix run (decided 12 Oct 2026)
MAX_OPTIONS = 5
HYBRID_STUDENT_CONFIDENCE = 0.85  # test agreement 83.7% at 11.3% coverage in the installed student model
CACHE_FILE = (Path(os.environ["RETINA_CACHE_DIR"]) if os.environ.get("RETINA_CACHE_DIR")      # (release builds,
              else ROOT / "data" / "cache") / "mind_cache.sqlite"                               # tests)
WHY_HERE = {"need": "ran out at home", "repeat": "you buy this regularly",
            "new": "new on your list today", "partner": "goes with another item on your list"}


def build_options(sim, s, k, day, wanted, table, prices, promo, regular, recall=None, order_key=None):
    """2-5 real products from the item's aisle: the engine's pick, their usual ones, a deal, the best
    sellers - with today's price, deal, stock and what this NPC remembers (recall(picks) -> {product:
    memory}). Shared by the live mind, collect mode (retina.student) and the student's features.
    The order is shuffled (no "A is always right" bias); order_key overrides the dice key."""
    store, sh, inv = sim.store, sim.shoppers, sim.inv
    aisle = store.aisle_of[wanted]
    cum = table["cum"][aisle]
    if cum is None:
        return aisle, []
    a = store.aisles[aisle]
    share = np.diff(np.r_[0.0, cum])
    ranked = a.product_idx[np.argsort(-share, kind="stable")]
    weight = dict(zip(a.product_idx.tolist(), share.tolist()))         # today, with price effects
    base = dict(zip(a.product_idx.tolist(), (a.pick_prob / a.pick_prob.sum()).tolist()))   # popularity only
    counts = sh.counts[s]
    usual = sorted(sh.by_aisle[s].get(aisle, []), key=lambda p: -counts.get(p, 0))[:2]
    deal = [p for p in ranked[:30] if promo[p]][:1]
    picks = []
    for p in [wanted] + usual + deal + list(ranked[:8]):
        if int(p) not in picks:
            picks.append(int(p))
    picks = picks[:MAX_OPTIONS]
    top = set(ranked[:8].tolist())
    memory = recall(picks) if recall else {}
    order = stream(*(order_key or (STREAM_MIND_ORDER, day, s, k))).permutation(len(picks))
    names = store.products["product_name"]
    out = []
    for letter, i in zip(LETTERS, order):
        p = picks[i]
        price, reg = round(float(prices[p]), 2), round(float(regular[p]), 2)
        mem = memory.get(p, {})
        out.append({"letter": letter, "product": p, "name": clean(names.iat[p]), "price": price,
                    "regular": reg, "deal": bool(promo[p]),
                    "off": round((1 - price / reg) * 100, 1) if reg > 0 else 0.0,
                    "times": int(counts.get(p, 0)), "in_stock": bool(inv.stock[p] > 0),
                    "usual": p in usual, "top": p in top, "w": round(weight.get(p, 0.0), 6),
                    "pop": round(base.get(p, 0.0), 6),
                    "last_price": mem.get("last_price"), "sold_out": int(mem.get("sold_out", 0))})
    return aisle, out


WHY_WORDS = {"habit": "my usual one", "deal": "took the deal", "try_new": "tried something new"}


def role_of(card):
    """The NPC's role from its card: 'Deal hunter', 'Steady regular' or 'Convenience first'."""
    return card["persona"]["shopping_style"].split(" - ")[0] if card else None


class Mind:
    def __init__(self, sim, mode, run_dir, panel_size=PANEL, provider="auto", model=None,
                 cache_file=CACHE_FILE, say=print, student="auto", student_dir=None, labels_file=None,
                 list_dir=None, shelf_action_dir=None, hybrid=False):
        if mode not in ("mix", "llm", "student"):
            raise ValueError(f"unknown mind '{mode}'")
        if student not in ("auto", "off", "only"):
            raise ValueError("student must be auto, off or only")
        self.sim, self.say = sim, say
        if mode == "student" and not hybrid:                   # standard student runs require their model
            student = "only"
        self.hybrid_requested = bool(hybrid)
        # The LLM-plan mode may run without installed student weights, but it
        # must never send uncertain shelf decisions to the remote teacher.
        self.student, self.student_only = None, student == "only" or (mode == "student" and hybrid)
        student_load_error = None
        if mode in ("mix", "student") and student != "off":
            from retina.student.model import Student, MODEL_DIR
            folder = student_dir or MODEL_DIR
            if Student.available(folder):
                try:
                    self.student = Student(folder)
                except Exception as error:
                    if not hybrid:
                        raise
                    student_load_error = error
            elif student == "only":
                raise SystemExit("--student only / --mind student need a trained student: retina collect, "
                                 "then retina train.")
        if hybrid and student == "off":
            say("Student shelf assistant is turned off; the store's local shelf rules will handle live choices.")
        elif hybrid and self.student is None:
            detail = f" ({type(student_load_error).__name__})" if student_load_error else ""
            say(f"Student shelf assistant unavailable{detail}; the store's local shelf rules will handle live choices.")
        self.lister = None                                     # student advice on basket inclusion and quantity
        self.ender = None                                      # local basket-completion model at each shelf
        self.shelf_action = None                              # qualified local buy/skip shelf policy
        self.trip_size = None
        student_list_error = None
        if mode == "student":
            from retina.student.listmodel import ListStudent, MODEL_DIR as LIST_DIR
            list_folder = list_dir or LIST_DIR
            if ListStudent.available(list_folder):
                try:
                    self.lister = ListStudent(list_folder)
                except Exception as error:
                    if not hybrid:
                        raise
                    student_list_error = error
            elif not hybrid:
                say("List student unavailable: NPC lists use the rule brain; shelf choices still use the student.")
        if hybrid:
            if self.lister is None:
                detail = f" ({type(student_list_error).__name__})" if student_list_error else ""
                say(f"Student list model unavailable{detail}; the LLM will create the list and the shelf student still runs live.")
            else:
                say("Student list model ready for local fallback and live aisle guidance.")
        if mode == "student" and not hybrid:
            from retina.student.tripend import TripEndStudent
            from retina.student.shelf_action import ShelfActionPolicy, MODEL_DIR as ACTION_DIR
            if os.environ.get("RETINA_TRIP_SIZE_CALIBRATION") == "1" and PROFILE["id"] in {"retina_supercenter", "supercenter"}:
                from retina.student.trip_size import TripSizePrior
                self.trip_size = TripSizePrior()
            if TripEndStudent.available():
                self.ender = TripEndStudent()
            action_folder = shelf_action_dir or ACTION_DIR
            experimental = os.environ.get("RETINA_SHELF_ACTION_EXPERIMENTAL") == "1"
            if ShelfActionPolicy.available(action_folder) or (
                    experimental and ShelfActionPolicy.experimental_available(action_folder)):
                self.shelf_action = ShelfActionPolicy(action_folder, product_model=self.student)
                if experimental and not ShelfActionPolicy.available(action_folder):
                    say("Experimental shelf action model enabled; its skip behavior is not yet qualified.")
        self.labels_file, self.labels = labels_file, None
        self.memory = MemoryStore(run_dir / "memory.sqlite")
        settings = self.memory.get("settings")
        if settings is None:                                   # a new run: these settings stay with it
            settings = {"mode": mode, "panel_size": int(panel_size), "store": PROFILE["id"], "seed": sim.seed}
            self.memory.set("settings", settings)
        elif settings["mode"] != mode or settings["panel_size"] != panel_size:
            say(f"Note: this run was started with --mind {settings['mode']} --panel {settings['panel_size']};"
                f" those stay (use --reset to change).")
        self.mode, self.panel_size = settings["mode"], settings["panel_size"]
        self.memory.rollback_to(sim.day)                       # forget a half-saved day, if any
        self.cache = AnswerCache(cache_file)
        self.teacher = FakeTeacher(say) if provider == "fake" else LLMTeacher(provider, model, say)
        self.panel = set(self.memory.panel())
        if self.mode == "mix" and not self.panel:              # new run: choose and remember the panel
            for s in varied_sample(sim, self.panel_size):
                self.card(s, sim.day)
            self.panel = set(self.memory.panel())
        self.memory.db.commit()
        self.today = {}
        self.batch = BATCH
        self.roles = {}                                        # npc -> role from its card (student runs)

    # ---------------------------------------------------------------- who
    def thinks(self, s):
        return self.mode in ("llm", "student") or s in self.panel

    def card(self, s, day):
        """The NPC's card: written once (facts on the day they join), read every trip after."""
        card = self.memory.card(s)
        if card is None:
            facts = npc_facts(self.sim, s)
            card = {"facts": facts, "persona": template_persona(facts)}
            self.memory.add_card(s, card, day)
        return card

    # ------------------------------------------------------------ options
    def options(self, s, k, day, wanted, table, prices, promo, regular):
        recall = lambda picks: self.memory.recall(s, picks, day)
        return build_options(self.sim, s, k, day, wanted, table, prices, promo, regular, recall)

    # ------------------------------------------------------------- router
    def route(self, s, k, day, wanted, route, options, prices):
        """None = autopilot (routine buy), else the reason the teacher is asked."""
        if self.mode == "llm":
            return "llm_mode"
        if self.mode == "student":                             # the student decides EVERY shelf choice
            return "student_mode"
        if route in ("new", "partner"):
            return "new_choice"
        own = next(o for o in options if o["product"] == wanted)
        if not own["in_stock"]:
            return "usual_sold_out"
        remembered = self.sim.memory[wanted] if self.sim.memory is not None else prices[wanted]
        if prices[wanted] > remembered * PRICE_UP:
            return "price_up"
        if any(o["deal"] and o["in_stock"] and o["product"] != wanted and (o["top"] or o["usual"]) for o in options):
            return "deal_nearby"
        if stream(STREAM_MIND_CHECK, day, s, k).random() < CHECK_RATE:
            return "check"
        return None

    def remembers(self, s, day):
        out = []
        for d, items, spend, top in self.memory.last_trips(s, day):
            out.append(f"{day - d} days ago {items} items for ${spend:.0f}" + (f" ({top})" if top else ""))
        return out

    def configure_hybrid(self, provider, local_model=None, *, planner=None, local=None,
                         max_workers=1, max_pending=4):
        """Configure the cloud trip planner; the trained student runs every live store action.

        ``local_model`` and ``local`` are accepted for older callers, but are not
        used. A local generative model never blocks the store or decides at shelves.
        """
        from retina.mind.context_planner import ContextPlanner, FallbackContextPlanner

        if self.mode != "student":
            raise ValueError("LLM trip planning requires a student run")
        if provider not in ("groq", "gemini"):
            raise ValueError("trip planner provider must be groq or gemini")
        planner = planner or (FallbackContextPlanner() if provider == "gemini" else ContextPlanner(provider))
        if getattr(planner, "provider", None) != provider:
            raise ValueError("trip planner provider does not match configuration")
        cloud_model = getattr(planner, "model", None)
        if not isinstance(cloud_model, str) or not cloud_model:
            raise ValueError("trip planner needs a model name")
        config = {"provider": provider, "cloud_model": cloud_model}
        settings = self.memory.get("settings")
        if not isinstance(settings, dict):
            raise ValueError("run settings are missing")
        previous = settings.get("hybrid")
        if previous is not None and previous != config:
            # Upgrade runs created by the former Ollama-manifest flow without
            # requiring users to delete their store state.
            if (isinstance(previous, dict) and previous.get("provider") == provider
                    and previous.get("cloud_model") == cloud_model):
                settings = {**settings, "hybrid": config}
                self.memory.set("settings", settings)
            else:
                raise ValueError("LLM trip-planning settings differ from this saved run")
        elif previous is None:
            if self.sim.day > 0:
                raise ValueError("cannot enable hybrid decisions in a saved student run")
            self.memory.set("settings", {**settings, "hybrid": config})
        self._hybrid_config, self._hybrid_planner = config, planner
        self._hybrid_local = None
        self.hybrid_requested = True
        self.hybrid_runtime = None

    def begin_hybrid_day(self, day):
        """Prepare per-day plan storage; no model worker blocks in-store actions."""
        if not hasattr(self, "_hybrid_config"):
            raise ValueError("LLM trip planner has not been configured")
        if type(day) is not int or day != self.sim.day:
            raise ValueError("planned day must match the store day")
        self.close_hybrid()
        self.hybrid_runtime = None
        self._hybrid_day = day
        self._hybrid_prepared_trips = {}
        self._hybrid_contexts = {}
        self._hybrid_trips = {}
        self._hybrid_pending = None
        self._hybrid_executor = None
        self._hybrid_entered = set()
        self._hybrid_llm_list_shoppers = set()
        self._hybrid_fallback_used = set()
        self._hybrid_failed_shoppers = set()
        self._hybrid_manifest_stats = {"fallback_shoppers": 0}

    def prepare_hybrid(self, day, visitors, dice, ctx, on_progress=None):
        """Prepare fallback trips immediately and request the LLM plan in the background."""
        import copy
        from retina.engine.shopping import make_trip_context

        preparation_started = time.perf_counter()
        self._hybrid_planning_started = preparation_started
        if getattr(self, "_hybrid_day", None) != day:
            raise ValueError("trip-planning day has not been started")
        sh = self.sim.shoppers
        inputs, cached_contexts = [], {}
        sample = getattr(self, "bulk_cloud_sample", 0)
        cloud_visitors = set()
        if sample and len(visitors):
            rng = stream(STREAM_MIND_LIST, day, 987)
            cloud_visitors = set(rng.choice(visitors, min(sample, len(visitors)), replace=False))
            visitors = sorted(visitors, key=lambda shopper: shopper not in cloud_visitors)
        for visitor in visitors:
            s = int(visitor)
            prices = ctx["prices_g"][int(sh.sensitivity_group[s])]
            trip = make_trip_context(s, day, sh, copy.deepcopy(dice[s]), prices)
            card = self.card(s, day)
            self._plan_hybrid_candidates(s, day, ctx, trip)
            self._fallback_hybrid_list(s, day, ctx, trip)
            self.roles.setdefault(s, role_of(card))
            self._hybrid_trips[s] = trip
            self._save_prepared_hybrid_trip(s, trip)
            if sample and s not in cloud_visitors:
                continue
            essentials = set(trip["requirements"].essential_products)
            # Keep provider requests compact even when the student has a large candidate pool.
            offers = sorted(trip["browse_candidates"],
                            key=lambda item: item["product"] not in essentials)[:24]
            essentials.intersection_update(item["product"] for item in offers)
            planner_input = {"id": s, "facts": card["facts"], "persona": card["persona"],
                           "requirements": trip["requirements"].public(self.sim.store),
                           "essential_product_ids": sorted(int(p) for p in essentials),
                           "max_list_items": max(
                               len(trip["requirements"].essential_products),
                               min(len(offers), int(trip["requirements"].target_items))),
                           "candidate_products": [self._planner_candidate(item) for item in offers],
                           "memory": self.remembers(s, day)}
            saved = self.memory.shopper_context(s, day)
            if self._saved_hybrid_context_is_usable(saved, planner_input, trip):
                try:
                    self._install_llm_list(s, day, trip, saved)
                    cached_contexts[str(s)] = saved
                    self._hybrid_contexts[s] = saved
                    self._hybrid_llm_list_shoppers.add(s)
                    self._save_prepared_hybrid_trip(s, trip)
                    if sample:
                        cloud_visitors.discard(s)
                        if len(inputs) == len(cloud_visitors):
                            self._submit_hybrid_batches(inputs, day, ctx)
                            inputs = []
                    continue
                except (KeyError, TypeError, ValueError):
                    pass
            inputs.append(planner_input)
            if sample and len(inputs) == len(cloud_visitors):
                self._submit_hybrid_batches(inputs, day, ctx)
                inputs = []

        self._submit_hybrid_batches(inputs, day, ctx)
        self._hybrid_manifest_stats = {
            "day_setup_seconds": round(time.perf_counter() - preparation_started, 2),
            "fallback_shoppers": 0, "plan_provider": self._hybrid_config["provider"],
            "planning_pending": self._hybrid_pending is not None,
        }
        return cached_contexts

    def _submit_hybrid_batches(self, inputs, day, ctx):
        from concurrent.futures import ThreadPoolExecutor

        previous = getattr(self, "_bulk_cloud_future", None)
        if previous is not None and not previous.done():
            return
        if previous is not None and not previous.cancelled():
            error = previous.exception()
            if error and "daily quota exhausted" in str(error):
                self._bulk_cloud_quota_exhausted = True
        if inputs and not getattr(self, "_bulk_cloud_quota_exhausted", False):
            inputs.sort(key=lambda item: ctx["minute"].get(int(item["id"]), 0))
            self._hybrid_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="retina-trip-planner")
            batches = [inputs[start:start + 2] for start in range(0, len(inputs), 2)]
            self._hybrid_pending = [{
                "future": self._hybrid_executor.submit(self._hybrid_planner.plan, batch),
                "shopper_ids": [int(item["id"]) for item in batch],
                "day": int(day),
            } for batch in batches]
            if getattr(self, "bulk_cloud_sample", 0):
                self._bulk_cloud_future = self._hybrid_pending[-1]["future"]

    def _saved_hybrid_context_is_usable(self, context, planner_input, trip):
        if (not isinstance(context, dict)
                or not self._hybrid_context_provider_valid(context)
                or not isinstance(context.get("shopping_list"), list)):
            return False
        try:
            self._install_llm_list(int(planner_input["id"]), self._hybrid_day, trip, context)
            return True
        except (KeyError, TypeError, ValueError):
            return False

    def _hybrid_context_provider_valid(self, context):
        models = getattr(self._hybrid_planner, "models", None) or {
            self._hybrid_config["provider"]: self._hybrid_config["cloud_model"]}
        provider = context.get("provider")
        return isinstance(provider, str) and provider in models and context.get("model") == models[provider]

    def _save_prepared_hybrid_trip(self, shopper, trip):
        fields = ("plan", "planned", "list_by", "list_provider", "list_model", "intent_candidates", "browse_candidates", "llm_plan",
                  "mission", "requirements")
        self._hybrid_prepared_trips[int(shopper)] = {key: trip[key] for key in fields if key in trip}

    def poll_hybrid_plans(self):
        """Drain every batch ready before the current shopper event."""
        latest = None
        while self._hybrid_pending and self._hybrid_pending[0]["future"].done():
            latest = self._apply_hybrid_batch(self._hybrid_pending.pop(0))
        if not self._hybrid_pending:
            self._hybrid_pending = None
        return latest

    def wait_for_initial_hybrid_plan(self, seconds=10):
        """Give one cloud batch a bounded chance to plan before shoppers enter."""
        from concurrent.futures import wait

        if not self._hybrid_pending:
            return None
        wait([self._hybrid_pending[0]["future"]], timeout=max(0, seconds))
        return self.poll_hybrid_plans()

    def _apply_hybrid_batch(self, pending):
        """Apply completed cloud plans on the simulation thread; never wait for a response."""
        future = pending["future"]
        try:
            contexts = future.result()
            expected = {str(shopper) for shopper in pending["shopper_ids"]}
            if not isinstance(contexts, dict) or not contexts or not set(contexts) <= expected:
                raise ValueError("planner returned no usable shopper lists")
        except Exception as error:
            self._hybrid_failed_shoppers.update(pending["shopper_ids"])
            self._hybrid_manifest_stats.update(
                fallback_shoppers=len(self._hybrid_fallback_used), planning_pending=bool(self._hybrid_pending),
                day_setup_seconds=round(time.perf_counter() - self._hybrid_planning_started, 2))
            from retina.mind.context_planner import ContextPlannerError
            detail = str(error) if isinstance(error, ContextPlannerError) else type(error).__name__
            if getattr(self, "bulk_cloud_sample", 0) and "daily quota exhausted" in detail:
                self._bulk_cloud_quota_exhausted = True
            self.say(f"{self._hybrid_config['provider'].title()} trip planning failed; using local lists ({detail}).")
            return {"kind": "fallback", "shoppers": len(pending["shopper_ids"]),
                    "reason": f"{self._hybrid_config['provider']} planning failed ({type(error).__name__})"}

        rejected = []
        for shopper_id in pending["shopper_ids"]:
            shopper = int(shopper_id)
            context = contexts.get(str(shopper))
            trip = self._hybrid_trips[shopper]
            try:
                if not isinstance(context, dict):
                    raise ValueError("planner returned an invalid shopper context")
                if not self._hybrid_context_provider_valid(context):
                    raise ValueError("planner provider does not match this run")
                if shopper not in self._hybrid_entered:
                    self._install_llm_list(shopper, pending["day"], trip, context)
                    self._save_prepared_hybrid_trip(shopper, trip)
                    self._hybrid_llm_list_shoppers.add(shopper)
                self._hybrid_contexts[shopper] = context
                self.memory.add_shopper_context(shopper, pending["day"], context)
            except Exception as error:
                rejected.append(shopper)
                self._hybrid_failed_shoppers.add(shopper)
                self.say(f"Shopper {shopper} received an unusable LLM list; the local plan remains active ({type(error).__name__}).")
        self._hybrid_manifest_stats.update(
            fallback_shoppers=len(self._hybrid_fallback_used), planning_pending=bool(self._hybrid_pending),
            day_setup_seconds=round(time.perf_counter() - self._hybrid_planning_started, 2))
        if rejected:
            return {"kind": "fallback", "shoppers": len(rejected),
                    "reason": "some Gemini or Groq lists were unavailable or invalid"}
        providers = {context["provider"] for context in contexts.values()}
        return {"kind": "ready", "shoppers": len(pending["shopper_ids"]),
                "fallback_shoppers": len(self._hybrid_fallback_used),
                "plan_provider": next(iter(providers)) if len(providers) == 1 else "mixed",
                "model": next(iter(contexts.values()))["model"] if len(providers) == 1 else None}

    @staticmethod
    def _planner_candidate(item):
        """Keep prompt rows small while preserving real product and price details."""
        return {key: item[key] for key in ("product", "name", "department", "aisle", "price", "deal",
                                           "times", "ran_out", "days_left", "source") if key in item}

    def _install_llm_list(self, shopper, day, trip, context):
        candidates = {int(item["product"]): item for item in trip.get("browse_candidates", [])}
        essentials = set(int(p) for p in trip["requirements"].essential_products)
        selected, seen = [], set()
        for item in context["shopping_list"]:
            product, quantity = item["product"], item["quantity"]
            if type(product) is not int or product not in candidates or product in seen:
                raise ValueError("LLM list includes a product outside the shopper's catalog")
            if type(quantity) is not int or not 1 <= quantity <= 6:
                raise ValueError("LLM list has an invalid quantity")
            selected.append((candidates[product], quantity, item.get("reason", "planned need")))
            seen.add(product)
        if not essentials.issubset(seen):
            raise ValueError("LLM list omitted a required household item")
        max_items = max(len(essentials), min(len(candidates), int(trip["requirements"].target_items)))
        while len(selected) > max_items:
            remove = next((index for index in range(len(selected) - 1, -1, -1)
                           if int(selected[index][0]["product"]) not in essentials), None)
            if remove is None:
                break
            selected.pop(remove)
        budget = float(trip["budget"]) if np.isfinite(trip["budget"]) else None
        if budget is not None:
            def planned_total():
                return sum(float(candidate["price"]) * quantity
                           for candidate, quantity, _ in selected)
            while planned_total() > budget + 1e-9:
                remove = next((index for index in range(len(selected) - 1, -1, -1)
                               if int(selected[index][0]["product"]) not in essentials), None)
                if remove is not None:
                    selected.pop(remove)
                    continue
                reduce = next((index for index in range(len(selected) - 1, -1, -1)
                              if selected[index][1] > 1), None)
                if reduce is None:
                    break
                candidate, quantity, reason = selected[reduce]
                selected[reduce] = (candidate, quantity - 1, reason)
        plan, intent_candidates, shopping_list = [], {}, []
        for index, (candidate, quantity, reason) in enumerate(selected):
            product = int(candidate["product"])
            source = str(candidate.get("source", "new idea"))
            route = (("need" if candidate.get("ran_out") or product in essentials else "repeat")
                     if source == "usual" else "partner" if source == "goes with" else "new")
            plan.append((product, route, False, route == "partner",
                         stream(STREAM_MIND_LIST_ITEM, day, shopper, index).random(11), quantity))
            intent_candidates[index] = candidate
            shopping_list.append({"product": product, "name": candidate["name"],
                                  "quantity": quantity, "reason": reason})
        trip.update(plan=plan, planned=len(plan), list_by="LLM shopping plan",
                    list_provider=context["provider"], list_model=context["model"],
                    intent_candidates=intent_candidates, llm_plan=shopping_list)

    def _fallback_hybrid_list(self, shopper, day, ctx, trip):
        """Use the local list student when available, otherwise keep grounded needs."""
        if self.lister is not None:
            try:
                self._plan_list(shopper, day, ctx, trip)
                trip["list_by"] = "student fallback list"
                return
            except Exception as error:
                self.say(f"Student list fallback failed for shopper {shopper}; using household needs ({type(error).__name__}).")
        candidates = list(trip.get("browse_candidates", []))
        essential = set(int(p) for p in trip["requirements"].essential_products)
        candidates.sort(key=lambda item: (int(item["product"]) not in essential,
                                         not bool(item.get("ran_out")),
                                         item.get("source") not in ("usual", "goes with"),
                                         not bool(item.get("deal")),
                                         -int(item.get("times", 0)), int(item["product"])))
        target = max(len(essential), min(len(candidates), int(trip["requirements"].target_items)))
        chosen = candidates[:target]
        intent_candidates, plan = {}, []
        for index, item in enumerate(chosen):
            product = int(item["product"])
            source = str(item.get("source", "new idea"))
            route = (("need" if item.get("ran_out") or product in essential else "repeat")
                     if source == "usual" else "partner" if source == "goes with" else "new")
            plan.append((product, route, False, route == "partner",
                         stream(STREAM_MIND_LIST_ITEM, day, shopper, index).random(11), 1))
            intent_candidates[index] = item
        trip.update(plan=plan, planned=len(plan), list_by="household needs fallback",
                    intent_candidates=intent_candidates)

    @staticmethod
    def _hybrid_arrival_time(ctx, shopper):
        minute = float(ctx.get("minute", {}).get(int(shopper),
                       ctx.get("hour", {}).get(int(shopper), 0) * 60))
        whole = int(minute) % (24 * 60)
        return f"{whole // 60:02d}:{whole % 60:02d}"

    def close_hybrid(self):
        """Discard per-day plans and stop accepting results from a background LLM request."""
        runtime = getattr(self, "hybrid_runtime", None)
        if runtime is not None:
            runtime.close(wait=False)
        executor = getattr(self, "_hybrid_executor", None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        self._hybrid_executor = None
        self._hybrid_pending = None
        self.hybrid_runtime = None
        self._hybrid_prepared_trips = {}
        self._hybrid_contexts = {}
        self._hybrid_trips = {}
        self._hybrid_entered = set()
        self._hybrid_llm_list_shoppers = set()
        self._hybrid_fallback_used = set()
        self._hybrid_failed_shoppers = set()

    # ------------------------------------------------------------ decide
    def decide(self, day, trips, ctx):
        """trips = {npc: trip from make_list} -> {npc: (trip, {list position: decision})}.
        Routine items go to autopilot; the rest of the whole batch goes to the teacher in ONE request."""
        sh = self.sim.shoppers
        out, rows, asking = {}, [], []
        if self.lister is not None:                            # the NPC brain plans the list itself
            for s, trip in trips.items():
                self._plan_list(s, day, ctx, trip)
        for s, trip in trips.items():
            if self.mode == "student":                         # every NPC gets its role card (kept in memory)
                self.roles.setdefault(s, role_of(self.card(s, day)))
            g = int(sh.sensitivity_group[s])
            prices, promo, table = ctx["prices_g"][g], ctx["promo_g"][g], ctx["tables"][g]
            decisions, items = {}, []
            for k, (wanted, route, *_) in enumerate(trip["plan"]):
                aisle, options = self.options(s, k, day, int(wanted), table, prices, promo, ctx["regular"])
                trigger = self.route(s, k, day, int(wanted), route, options, prices) if options else None
                row = {"day": day, "hour": ctx["hour"][s], "npc": int(s), "item": k, "aisle": aisle,
                       "route": route, "trigger": trigger or "routine", "engine_product": int(wanted),
                       "options": [{x: o[x] for x in ("letter", "product", "price", "regular", "deal", "times",
                                                       "in_stock", "usual", "w", "pop")} for o in options],
                       "provider": None, "model": None, "cached": 0, "valid": 1, "problem": None}
                if trigger is None:
                    decisions[k] = {"mind": "autopilot", "product": int(wanted), "why_type": "habit", "why": "usual buy"}
                else:
                    pick = self._student_pick(s, route, trip["mission"], options, int(wanted),
                                              stream(STREAM_MIND_STUDENT, day, s, k))
                    if pick is not None:
                        decisions[k] = pick
                    else:
                        items.append({"k": k, "aisle": aisle, "why_here": WHY_HERE.get(route, route),
                                      "options": options, "row": row})
                rows.append((row, s, k))
            out[s] = (trip, decisions)
            if items:
                card = self.card(s, day)
                memory_lines = self.remembers(s, day)
                situation = npc_block(0, card, memory_lines, trip, items)
                key = fingerprint(RUN_ID, self.sim.seed, PROMPT_VERSION, int(s), day, situation)
                asking.append({"s": s, "items": items, "key": key, "card": card, "memory": memory_lines,
                               "trip": trip, "cached": self.cache.get(key)})
        self._teach(asking, out)
        for row, s, k in rows:
            d = out[s][1][k]
            row.update(mind=d["mind"], product=d["product"], why_type=d["why_type"], why=d["why"])
            if d.get("source"):
                row.update(provider=d["source"][0], model=d["source"][1], cached=int(d["source"][2]))
            if d.get("problem"):
                row.update(valid=0, problem=d["problem"])
        self.memory.add_decisions([r for r, _, _ in rows])
        self.today.setdefault("rows", []).extend(r for r, _, _ in rows)
        return out

    # ------------------------------------------------- real time (realtime.py)
    def start_trip(self, day, s, trip, ctx):
        """Install the day's LLM list or build a normal student list on entry."""
        prepared = getattr(self, "_hybrid_prepared_trips", {}).pop(int(s), None)
        if prepared is not None:
            trip.update(prepared)
        elif getattr(self, "hybrid_requested", False):
            self._plan_hybrid_candidates(s, day, ctx, trip)
            self._fallback_hybrid_list(s, day, ctx, trip)
        elif self.lister is not None:
            self._plan_list(s, day, ctx, trip)
        if getattr(self, "hybrid_requested", False):
            shopper = int(s)
            self._hybrid_entered.add(shopper)
            if trip.get("list_by") == "LLM shopping plan":
                self._hybrid_llm_list_shoppers.add(shopper)
            else:
                self._hybrid_fallback_used.add(shopper)
        self.roles.setdefault(s, role_of(self.card(s, day)))
        return trip

    def _hybrid_manifest_goals(self, s, day, trip, ctx):
        """Give the batched NPC brain live catalog offers plus optional student rankings."""
        from retina.student.features import npc_numbers

        shopper = int(s)
        group = int(self.sim.shoppers.sensitivity_group[shopper])
        prices, promo, table = ctx["prices_g"][group], ctx["promo_g"][group], ctx["tables"][group]
        essential_products = set(int(p) for p in trip["requirements"].essential_products)
        floor = self.sim.store.floor
        list_advice = self._hybrid_student_list_advice(shopper, day, trip)
        goals = []
        for index, entry in enumerate(trip["plan"]):
            wanted, route = int(entry[0]), str(entry[1])
            _, options = self.options(shopper, index, day, wanted, table, prices, promo, ctx["regular"])
            student_ranking = None
            if self.student is not None and options:
                try:
                    chosen, confidence, probabilities = self.student.choose(
                        npc_numbers(self.sim.shoppers, shopper), route, trip["mission"], options, wanted, rng=None)
                    eligible = [option for option in options if option["in_stock"]]
                    if chosen is not None and eligible:
                        ranking = sorted(zip(eligible, probabilities), key=lambda pair: -float(pair[1]))[:3]
                        student_ranking = {"confidence": round(float(confidence), 4),
                                           "suggested_product": int(chosen["product"]),
                                           "top_products": [{"product": int(option["product"]),
                                                             "score": round(float(score), 4)}
                                                            for option, score in ranking]}
                except Exception as error:
                    self.say(f"Student shelf advice failed for shopper {shopper}; Ollama will plan without it ({type(error).__name__}).")
            offer_by_product = {int(option["product"]): option for option in options}
            preferred_products = [wanted]
            if student_ranking:
                preferred_products.append(student_ranking["suggested_product"])
            preferred_products.extend(int(option["product"]) for option in options
                                      if option["usual"] or option["deal"])
            if student_ranking:
                preferred_products.extend(item["product"] for item in student_ranking["top_products"])
            preferred_products.extend(int(option["product"]) for option in options)
            selected_products = []
            for product in preferred_products:
                if product in offer_by_product and product not in selected_products:
                    selected_products.append(product)
                if len(selected_products) == MAX_HYBRID_OFFERS_PER_GOAL:
                    break
            offers = []
            for product in selected_products:
                option = offer_by_product[product]
                offers.append({"product": product, "name": option["name"],
                               "price": float(option["price"]), "regular_price": float(option["regular"]),
                               "last_paid_price": option.get("last_price"),
                               "in_stock": bool(option["in_stock"]),
                               "stock": int(self.sim.inv.stock[product]), "deal": bool(option["deal"]),
                               "usual": bool(option["usual"]), "previous_purchases": int(option["times"])})
            if student_ranking:
                student_ranking["top_products"] = [item for item in student_ranking["top_products"]
                                                    if item["product"] in selected_products]
            candidate = trip.get("intent_candidates", {}).get(index, {})
            product_aisle = int(floor.product_aisle[wanted])
            goals.append({"item": index, "product": wanted,
                          "aisle": str(floor.aisle_names[product_aisle]), "route": route,
                          "essential": wanted in essential_products,
                          "ran_out_at_home": bool(candidate.get("ran_out", False)),
                          "days_left_at_home": int(candidate.get("days_left", 0) or 0),
                          "usual_quantity": int(entry[5]) if len(entry) > 5 else 1,
                          "candidate_source": str(candidate.get("source", "household need")),
                          "offers": offers, "student_ranking": student_ranking,
                          "student_list_advice": list_advice.get(wanted)})
        return goals

    def _hybrid_student_list_advice(self, shopper, day, trip):
        """Return learned basket-inclusion and quantity suggestions without owning the decision."""
        if self.lister is None:
            return {}
        from retina.student.features import npc_numbers
        from retina.student.listtrain import policy, scenario_matrix

        try:
            sh = self.sim.shoppers
            candidates_by_item = trip.get("intent_candidates", {})
            candidates = [candidates_by_item[index] for index in sorted(candidates_by_item)]
            if not candidates:
                return {}
            last = int(sh.last_trip_day[int(shopper)])
            budget = float(trip["budget"]) if np.isfinite(trip["budget"]) else None
            scenario = {"candidates": candidates,
                        "npc_x": npc_numbers(sh, int(shopper)),
                        "usual_items": float(sh.basket_mean[int(shopper)]),
                        "since": int(day - last) if last >= 0 else None,
                        "budget": budget}
            features = scenario_matrix(scenario, self.lister.rebuy)
            scores = policy(self.lister.probabilities(features), features,
                            self.lister.shift, self.lister.habit)
            quantities = np.asarray(self.lister.qty.run(
                None, {self.lister.qty.get_inputs()[0].name: features})[0], dtype=float).reshape(-1)
            advice = {}
            for candidate, score, quantity in zip(candidates, scores, quantities):
                product = int(candidate["product"])
                advice[product] = {"inclusion_probability": round(float(score), 4),
                                  "suggested_quantity": int(np.clip(np.round(quantity), 1, 6))}
            return advice
        except Exception as error:
            self.say(f"Student basket advice failed for shopper {shopper}; Ollama will plan without it ({type(error).__name__}).")
            return {}

    def hybrid_manifest(self, s):
        return getattr(self, "_hybrid_manifest_plans", {}).get(int(s))

    def hybrid_manifest_goals(self, s):
        return getattr(self, "_hybrid_goals_by_shopper", {}).get(int(s), [])

    def hybrid_manifest_decision(self, s, item, trip, options, remaining_budget):
        """Use the day plan if its exact purchase still fits the live shelf and budget."""
        manifest = self.hybrid_manifest(s)
        if manifest is None:
            return None
        planned = next((action for action in manifest["actions"] if action["item"] == int(item)), None)
        if planned is None:
            return None
        context = {"context_provider": manifest.get("context_provider"),
                   "context_model": manifest.get("context_model"), "provider": "ollama",
                   "model": manifest.get("model"), "mind": "llm", "manifest": True,
                   "reason": planned.get("reason", "planned before the store opened")}
        if planned["action"] == "skip":
            return {**planned, **context}
        offer = next((option for option in options if int(option["product"]) == planned["product"]), None)
        if (offer is None or not offer["in_stock"] or int(offer.get("stock", 0)) < planned["qty"]
                or (remaining_budget is not None
                    and float(offer["price"]) * planned["qty"] > remaining_budget + 1e-9)):
            return None
        return {**planned, **context}

    def _plan_hybrid_candidates(self, s, day, ctx, trip):
        """Build a small real-product catalog and a safe fallback list for the LLM."""
        from retina.student.listplan import candidates

        shopper = int(s)
        group = int(self.sim.shoppers.sensitivity_group[shopper])
        prices = ctx["prices_g"][group]
        regular = ctx["regular"]
        promo = ctx["promo_g"][group]
        pool = candidates(self.sim, shopper, day, prices, regular, promo,
                          stream(STREAM_MIND_LIST, day, shopper, 2))
        required = set(int(p) for p in trip["requirements"].essential_products)
        by_product = {int(item["product"]): item for item in pool}
        store, sh, inv = self.sim.store, self.sim.shoppers, self.sim.inv
        names = store.products["product_name"]
        home, pantry = sh.home[shopper] or {}, sh.pantry[shopper] or {}
        counts = sh.counts[shopper] or {}
        for product in trip["requirements"].essential_products:
            product = int(product)
            if product in by_product or not inv.sellable[product]:
                continue
            left = max(home.get(product, -1), pantry.get(product, -1))
            regular_price = float(regular[product])
            price = float(prices[product])
            by_product[product] = {"product": product, "name": str(names.iat[product]),
                                   "brand": str(store.products["brand"].iat[product] or ""),
                                   "aisle": str(store.aisle_of[product]),
                                   "department": str(store.products["department"].iat[product]),
                                   "price": round(price, 2), "regular": round(regular_price, 2),
                                   "deal": bool(promo[product]),
                                   "off": round((1 - price / regular_price) * 100, 1)
                                   if regular_price > 0 else 0,
                                   "times": int(counts.get(product, 0)),
                                   "ran_out": left <= day,
                                   "days_left": max(0, int(left - day)), "source": "usual"}
        essentials = [by_product[int(p)] for p in trip["requirements"].essential_products
                      if int(p) in by_product]
        essential_ids = {int(item["product"]) for item in essentials}
        optional = [item for item in pool if int(item["product"]) not in essential_ids]
        pool = essentials + optional[:max(0, MAX_HYBRID_GOALS - len(essentials))]

        plan, intent_candidates = [], {}
        for index, item in enumerate(pool):
            source = item["source"]
            route = ("need" if item["ran_out"] else "repeat") if source == "usual" else \
                    "partner" if source == "goes with" else "new"
            plan.append((int(item["product"]), route, False, route == "partner",
                         stream(STREAM_MIND_LIST_ITEM, day, shopper, index).random(11), 1))
            intent_candidates[index] = item
        trip.update(plan=plan, planned=len(plan), list_by="catalog fallback",
                    intent_candidates=intent_candidates, browse_candidates=pool)

    def at_shelf(self, day, s, trip, ctx):
        """{list position: decision} that decides WHEN the shopper stands at the shelf - with the stock,
        prices and options of that moment (student runs; the student never needs an LLM)."""
        mind = self

        class Shelf(dict):
            def __bool__(self):                                # empty until the first shelf - still a brain
                return True

            def get(self, k, default=None):
                if k not in self:
                    self[k] = mind.decide_item(day, s, k, trip, ctx)
                return dict.get(self, k, default)

            def act(self, k, spent, budget):
                return mind.decide_shelf_action(day, s, k, trip, ctx, spent, budget)
        return Shelf()

    def decide_item(self, day, s, k, trip, ctx):
        g = int(self.sim.shoppers.sensitivity_group[s])
        prices, promo, table = ctx["prices_g"][g], ctx["promo_g"][g], ctx["tables"][g]
        wanted, route = trip["plan"][k][:2]
        aisle, options = self.options(s, k, day, int(wanted), table, prices, promo, ctx["regular"])
        trigger = self.route(s, k, day, int(wanted), route, options, prices) if options else None
        row = {"day": day, "hour": ctx["hour"][s], "npc": int(s), "item": k, "aisle": aisle,
               "route": route, "trigger": trigger or "routine", "engine_product": int(wanted),
               "options": [{x: o[x] for x in ("letter", "product", "price", "regular", "deal", "times",
                                               "in_stock", "usual", "w", "pop")} for o in options],
               "provider": None, "model": None, "cached": 0, "valid": 1, "problem": None}
        if s in ctx.get("minute", {}):
            row["minute"] = ctx["minute"][s]
        d = None
        if trigger is not None:
            d = self._student_pick(s, "new" if route == "impulse" else route, trip["mission"], options,
                                   int(wanted), stream(STREAM_MIND_STUDENT, day, s, k))
        if d is None:
            d = {"mind": "autopilot" if trigger is None else "engine", "product": int(wanted),
                 "why_type": "habit" if trigger is None else "", "why": "usual buy" if trigger is None else ""}
        row.update(mind=d["mind"], product=d["product"], why_type=d["why_type"], why=d["why"])
        self.memory.add_decisions([row])
        self.today.setdefault("rows", []).append(row)
        return d

    def record_hybrid_decision(self, day, s, k, trip, ctx, decision, current_options, actual):
        """Record the local proposal and the store's applied outcome after a shelf visit."""
        wanted, route = int(trip["plan"][k][0]), trip["plan"][k][1]
        actual_product = int(actual["product"])
        source = decision.get("mind", "llm")
        provider = decision.get("provider", "ollama")
        row = {"day": int(day), "hour": int(ctx["hour"][s]), "npc": int(s), "item": int(k),
               "aisle": str(self.sim.store.aisle_of[wanted]), "route": route,
               "trigger": ("day_manifest_action" if decision.get("manifest") else
                           "student_confident_shelf" if source == "student" else "local_llm_shelf"),
               "engine_product": wanted,
               "options": [{key: option.get(key) for key in ("letter", "product", "price", "regular", "deal",
                             "times", "in_stock", "usual", "w", "pop", "stock")} for option in current_options],
               "provider": provider, "model": decision.get("model"), "cached": 0, "valid": 1,
               "problem": None, "mind": actual.get("mind", source), "product": actual_product,
               "why_type": "skip" if actual_product < 0 else "buy", "why": actual.get("why", ""),
               "qty": int(actual.get("qty", 0)), "proposed_product": int(decision["product"]),
               "proposed_qty": int(decision["qty"]), "constraint": actual.get("constraint"),
               "confidence": decision.get("confidence"),
               "context_provider": decision.get("context_provider"), "context_model": decision.get("context_model"),
               "manifest": int(bool(decision.get("manifest")))}
        if s in ctx.get("minute", {}):
            row["minute"] = ctx["minute"][s]
        self.memory.add_decisions([row])
        self.today.setdefault("rows", []).append(row)

    def hybrid_student_advice(self, s, item, trip, options, remaining_budget):
        """Give Ollama a learned ranking when the live shelf differs from its day plan."""
        if self.student is None or not options:
            return None
        from retina.student.features import npc_numbers

        entry = trip["plan"][item]
        wanted, route = int(entry[0]), str(entry[1])
        eligible = [option for option in options if option.get("in_stock")
                    and (remaining_budget is None or float(option["price"]) <= remaining_budget + 1e-9)]
        if not eligible:
            return None
        try:
            _, confidence, probabilities = self.student.choose(
                npc_numbers(self.sim.shoppers, int(s)), route, trip["mission"], eligible, wanted, rng=None)
        except Exception as error:
            self.say(f"Student live shelf advice failed for shopper {s}; Ollama will decide ({type(error).__name__}).")
            return None
        if len(probabilities) == 0:
            return None
        ranking = sorted(zip(eligible, probabilities), key=lambda pair: -float(pair[1]))[:3]
        return {"confidence": round(float(confidence), 4),
                "high_confidence": bool(confidence >= max(
                    HYBRID_STUDENT_CONFIDENCE, float(self.student.threshold))),
                "top_products": [{"product": int(option["product"]), "score": round(float(score), 4)}
                                 for option, score in ranking]}

    def record_hybrid_trip_plan(self, day, s, ctx, goals, plan):
        """Persist the NPC's daily LLM manifest and its planned shelf actions."""
        selected = set(plan["item_order"])
        row = {"day": int(day), "hour": int(ctx["hour"][s]), "npc": int(s), "item": -1,
               "aisle": "", "route": "day_manifest", "trigger": "day_manifest",
               "engine_product": -1, "options": goals, "provider": "ollama",
               "model": plan.get("model"), "cached": 0, "valid": 1, "problem": None,
               "mind": "llm", "product": -1, "why_type": "trip_plan",
               "why": str(plan.get("reason", "")),
               "context_provider": plan.get("context_provider"),
               "context_model": plan.get("context_model"),
               "item_order": plan["item_order"], "selected_goals": sorted(selected),
               "checkout_after": int(plan["checkout_after"]),
               "planned_actions": plan.get("actions", [])}
        self.memory.add_decisions([row])
        self.today.setdefault("rows", []).append(row)

    def decide_shelf_action(self, day, s, k, trip, ctx, spent, budget):
        """Let the qualified local policy act on the shelf as it exists this minute.

        Its proposal is logged separately from the store's final stock and budget
        checks. This path is used only when a qualified action model is installed.
        """
        if self.shelf_action is None:
            raise RuntimeError("no shelf action policy is installed")
        from retina.student.features import npc_numbers

        g = int(self.sim.shoppers.sensitivity_group[s])
        prices, promo, table = ctx["prices_g"][g], ctx["promo_g"][g], ctx["tables"][g]
        entry = trip["plan"][k]
        wanted, route = int(entry[0]), entry[1]
        desired_qty = int(entry[5]) if len(entry) > 5 else 1
        aisle, options = self.options(s, k, day, wanted, table, prices, promo, ctx["regular"])
        remaining_budget = max(0.0, float(budget - spent)) if np.isfinite(budget) else None
        decision = self.shelf_action.choose(
            npc_numbers(self.sim.shoppers, s), "new" if route == "impulse" else route,
            trip["mission"], options, wanted, remaining_budget, desired_qty,
            stream(STREAM_MIND_STUDENT, day, s, k),
        )
        if decision["action"] not in ("buy", "skip"):
            raise ValueError("the NPC shelf policy returned an unknown action")
        product = int(decision["product"])
        if decision["action"] == "buy" and not any(
                int(o["product"]) == product and o["in_stock"] for o in options):
            raise ValueError("the NPC shelf policy chose a product unavailable at this shelf")
        if decision["action"] == "skip" and product != -1:
            raise ValueError("a skip action must not select a product")
        if decision["action"] == "buy" and int(decision["qty"]) < 1:
            raise ValueError("a buy action must request at least one unit")
        row = {"day": day, "hour": ctx["hour"][s], "npc": int(s), "item": k, "aisle": aisle,
               "route": route, "trigger": "shelf_action", "engine_product": wanted,
               "options": [{x: o[x] for x in ("letter", "product", "price", "regular", "deal", "times",
                                               "in_stock", "usual", "w", "pop")} for o in options],
               "provider": "local", "model": self.shelf_action.meta.get("version", "shelf_action"),
               "cached": 0, "valid": 1, "problem": None,
               "mind": "student", "product": product, "why_type": decision["action"],
               "why": decision.get("reason", "local NPC shelf action"),
               "qty": int(decision["qty"]),
               "skip_probability": float(decision.get("skip_probability", 0.0))}
        if s in ctx.get("minute", {}):
            row["minute"] = ctx["minute"][s]
        self.memory.add_decisions([row])
        self.today.setdefault("rows", []).append(row)
        return decision

    def _plan_list(self, s, day, ctx, trip):
        """Replace the habit-rule list by the list student's: products and quantities from the NPC's
        scenario (same candidates as the teachers saw). Routes keep the engine's meaning."""
        from retina.student.features import npc_numbers
        from retina.student.listplan import STREAM_LIST, candidates
        sh = self.sim.shoppers
        g = int(sh.sensitivity_group[s])
        prior = self.trip_size
        target = prior.sample(stream(STREAM_MIND_LIST, day, s, 1), len(self.sim.inv.stock)) if prior else None
        cands = candidates(self.sim, s, day, ctx["prices_g"][g], ctx["regular"], ctx["promo_g"][g],
                           stream(STREAM_LIST, day, s), target_lines=target)
        last = sh.last_trip_day[s]
        budget = trip["budget"] if np.isfinite(trip["budget"]) else None
        scenario = {"candidates": cands, "npc_x": npc_numbers(sh, s), "usual_items": float(sh.basket_mean[s]),
                    "since": int(day - last) if last >= 0 else None, "budget": budget}
        target = min(target, len(cands)) if target is not None and cands else None
        requirements = trip.get("requirements")
        if requirements is None:
            from retina.engine.requirements import NPCRequirements
            from retina.engine.shopping import trip_mission
            planned = max(1, int(round(sh.basket_mean[s])))
            requirements = NPCRequirements.for_trip(
                sh, s, day, planned, trip_mission(planned, sh.basket_mean[s]), trip["budget"])
            trip["requirements"] = requirements
        if target is not None:
            from dataclasses import replace
            from retina.engine.shopping import trip_mission
            mission = trip_mission(target, sh.basket_mean[s])
            trip["mission"] = mission
            essential_count = min(len(requirements.due_products), max(1, min(3, (target + 4) // 5)), target)
            trip["requirements"] = requirements = replace(
                requirements, mission=mission, target_items=target,
                essential_products=requirements.due_products[:essential_count])
        chosen = list(self.lister.plan(scenario, stream(STREAM_MIND_LIST, day, s), target_lines=target,
                                       required_products=requirements.essential_products if target is not None else ()))
        if target is not None and target >= 18:
            # FoodAPS large trips need a quantity tail as well as more distinct items.
            # Use the student's selected products and add affordable pantry quantities.
            remaining = float(trip["budget"]) - sum(c["price"] * qty for c, qty in chosen)
            ranked = sorted(range(len(chosen)), key=lambda i: (
                not chosen[i][0]["ran_out"], chosen[i][0]["price"]))
            units = sum(qty for _, qty in chosen)
            goal = max(29, target + 7)
            for i in ranked:
                c, qty = chosen[i]
                if units >= goal:
                    break
                if qty < 6 and c["price"] <= remaining:
                    chosen[i] = c, qty + 1
                    remaining -= c["price"]
                    units += 1
        picked = {int(c["product"]) for c, _ in chosen}
        available = {int(c["product"]): c for c in cands}
        for product in reversed(requirements.essential_products if target is None else ()):
            if product not in picked and product in available:
                chosen.insert(0, (available[product], 1))
                picked.add(product)
        plan, intent_candidates = [], {}
        for k, (c, qty) in enumerate(chosen):
            route = ("need" if c["ran_out"] else "repeat") if c["source"] == "usual" else                 "partner" if c["source"] == "goes with" else "new"
            plan.append((c["product"], route, False, route == "partner",
                         stream(STREAM_MIND_LIST_ITEM, day, s, k).random(11), qty))
            intent_candidates[k] = c
        trip.update(plan=plan, planned=len(plan), list_by="list student",
                    intent_candidates=intent_candidates, browse_candidates=cands)

    def next_aisle(self, s, trip, aisles, pos, spent, prices, promo):
        """Reconsider remaining aisles in the store using the local list model and current state."""
        floor = self.sim.store.floor
        candidates = trip.get("intent_candidates") or {}
        if self.lister is None or not candidates:
            return min(aisles, key=lambda a: floor._dist(pos, a))
        from retina.student.features import npc_numbers
        from retina.student.listtrain import scenario_matrix, policy

        available = set(aisles)
        indices = [k for k, c in candidates.items()
                   if int(floor.product_aisle[int(c["product"])]) in available]
        if not indices:
            return min(aisles, key=lambda a: floor._dist(pos, a))
        cands = []
        for k in indices:
            c = dict(candidates[k])
            product = int(c["product"])
            c["price"] = float(prices[product])
            c["deal"] = bool(promo[product])
            c["off"] = max(0.0, (1 - c["price"] / max(float(c["regular"]), 0.01)) * 100)
            cands.append(c)
        last = self.sim.shoppers.last_trip_day[s]
        budget = trip["budget"] - spent if np.isfinite(trip["budget"]) else None
        scenario = {"candidates": cands, "npc_x": npc_numbers(self.sim.shoppers, s),
                    "usual_items": float(self.sim.shoppers.basket_mean[s]),
                    "since": int(self.sim.day - last) if last >= 0 else None, "budget": budget}
        X = scenario_matrix(scenario, self.lister.rebuy)
        chance = policy(self.lister.probabilities(X), X, self.lister.shift, self.lister.habit)
        scores = {}
        for c, p in zip(cands, chance):
            aisle = int(floor.product_aisle[int(c["product"])])
            in_stock = self.sim.inv.stock[int(c["product"])] > 0
            scores[aisle] = scores.get(aisle, 0.0) + float(p) * (1.0 if in_stock else 0.35)
        return max(aisles, key=lambda a: (scores.get(a, 0.0) / (1 + floor._dist(pos, a) / 30), -a))

    def checkout_chance(self, s, day, lines):
        """Local inference after a shelf. No LLM request or look-ahead to unvisited stock."""
        if self.ender is None:
            return 0.0
        shoppers = self.sim.shoppers
        last = int(shoppers.last_trip_day[s])
        since = day - last if last >= 0 else shoppers.gap_mean[s]
        return float(self.ender.meta["in_store_scale"]) * self.ender.probability(
            lines, shoppers.basket_mean[s], since)

    def browse_offer(self, s, day, trip, visible, spent, prices, promo, in_basket):
        """Rescore previously declined products when their aisle comes into view."""
        from retina.engine.config import IMPULSE_RATE
        if self.lister is None or IMPULSE_RATE <= 0 or not visible:
            return None
        from retina.student.features import npc_numbers
        from retina.student.listtrain import scenario_matrix, policy

        store, shoppers = self.sim.store, self.sim.shoppers
        floor = store.floor
        planned = {int(entry[0]) for entry in trip["plan"]}
        candidates = trip.get("browse_candidates") or []
        visible = set(visible)
        eligible = {int(c["product"]) for c in candidates
                    if int(c["product"]) not in planned and int(c["product"]) not in in_basket
                    and int(floor.product_aisle[int(c["product"])]) in visible
                    and self.sim.inv.stock[int(c["product"])] > 0
                    and shoppers.pantry[s].get(int(c["product"]), -1) <= day}
        if not eligible:
            return None
        current = []
        for old in candidates:
            c = dict(old)
            product = int(c["product"])
            c["price"] = float(prices[product])
            c["deal"] = bool(promo[product])
            c["off"] = max(0.0, (1 - c["price"] / max(float(c["regular"]), 0.01)) * 100)
            current.append(c)
        last = int(shoppers.last_trip_day[s])
        budget = trip["budget"] - spent if np.isfinite(trip["budget"]) else None
        scenario = {"candidates": current, "npc_x": npc_numbers(shoppers, s),
                    "usual_items": float(shoppers.basket_mean[s]),
                    "since": day - last if last >= 0 else None, "budget": budget}
        X = scenario_matrix(scenario, self.lister.rebuy)
        chance = policy(self.lister.probabilities(X), X, self.lister.shift, self.lister.habit)
        choices = [(c, float(p)) for c, p in zip(current, chance)
                   if int(c["product"]) in eligible and (budget is None or c["price"] <= budget)]
        if not choices:
            return None
        chosen, p = max(choices, key=lambda item: (item[1] * (1.5 if item[0]["deal"] else 1.0),
                                                   -int(item[0]["product"])))
        # ESTIMATED: interest is learned from the list student; seeing a shelf turns that
        # interest into a new stop at a rate controlled by the store's impulse_rate.
        browse_probability = min(0.4, IMPULSE_RATE * 0.4 * p * (1.5 if chosen["deal"] else 1.0))
        return {"aisle": int(floor.product_aisle[int(chosen["product"])]),
                "product": int(chosen["product"]), "probability": browse_probability,
                "deal": bool(chosen["deal"])}

    def _student_pick(self, s, route, mission, options, wanted, rng=None):
        """The student's decision when it is sure enough (or always with --student only), else None."""
        if self.student is None:
            return None
        from retina.student.features import npc_numbers
        from retina.student.model import why_type
        option, p, _ = self.student.choose(npc_numbers(self.sim.shoppers, s), route, mission, options, wanted, rng)
        if option is None and self.student_only:          # nothing choosable (all sold out): the engine's
            return {"mind": "engine", "product": wanted,   # empty-shelf rules decide - never the LLM
                    "why_type": "", "why": "nothing in stock to choose"}
        if option is None or (p < self.student.threshold and not self.student_only):
            return None
        kind = why_type(option, wanted)
        role = self.roles.get(s)
        why = f"student, {p:.0%} sure" if role is None else f"{role}: {WHY_WORDS.get(kind, kind)} (student, {p:.0%} sure)"
        return {"mind": "student", "product": int(option["product"]), "why_type": kind, "why": why}

    def _save_labels(self, a, day, answers, provider, model):
        """Active learning: a teacher answer from THE teacher becomes a training label (source 'run')."""
        from retina.student.features import npc_numbers
        from retina.student.labels import LabelStore, TEACHER
        if (provider, model) != TEACHER:
            return
        if self.labels is None:
            self.labels = LabelStore(self.labels_file)
        s, rows = a["s"], []
        for i, it in enumerate(a["items"], 1):
            ans = answers.get(i)
            rows.append({"id": f"r-{RUN_ID}-{self.sim.seed}-{day}-{s}-{it['k']}", "repeat": 0, "source": "run",
                         "provider": provider, "model": model, "prompt_version": PROMPT_VERSION, "npc": int(s),
                         "day": day, "valid": ans is not None, "store": PROFILE["id"], "aisle": it["aisle"],
                         "route": it["row"]["route"], "mission": a["trip"]["mission"], "variation": "natural",
                         "npc_x": npc_numbers(self.sim.shoppers, s), "options": it["options"],
                         "engine_product": it["row"]["engine_product"],
                         "choice": None if ans is None else ans["product"], "letter": None if ans is None else ans["choice"],
                         "why_type": None if ans is None else ans["why_type"], "why": None if ans is None else ans["why"]})
        self.labels.add(rows)

    def _requests(self, fresh):
        """Pack the NPCs that need an answer into requests that stay under MAX_REQUEST_TOKENS."""
        groups, current = [], []
        for a in fresh:
            trial = current + [a]
            blocks = [npc_block(n, x["card"], x["memory"], x["trip"], x["items"]) for n, x in enumerate(trial, 1)]
            if current and request_tokens(blocks) > MAX_REQUEST_TOKENS:
                groups.append(current)
                current = [a]
            else:
                current = trial
        return groups + ([current] if current else [])

    def _teach(self, asking, out):
        """Cached NPCs: reuse their answers. The rest: as few requests as fit (none if the teacher is offline)."""
        answers, sources, problems = {}, {}, {}
        for group in self._requests([a for a in asking if a["cached"] is None]):
            if self.teacher.offline:
                for a in group:
                    problems[a["s"]] = "teacher offline"
                continue
            batch = [{"block": npc_block(n, a["card"], a["memory"], a["trip"], a["items"]), "items": a["items"]}
                     for n, a in enumerate(group, 1)]
            got, provider, model, problem = self.teacher.ask(batch)
            for n, a in enumerate(group, 1):
                answers[a["s"]] = {i: got.get((n, i)) for i in range(1, len(a["items"]) + 1)}
                sources[a["s"]], problems[a["s"]] = (provider, model, False), problem
                if problem is None:                             # failures are not cached: try again next time
                    self.cache.put(a["key"], {"answers": {str(i): v for i, v in answers[a["s"]].items()},
                                              "provider": provider, "model": model})
                    self._save_labels(a, a["items"][0]["row"]["day"], answers[a["s"]], provider, model)
        for a in asking:
            if a["cached"] is not None:
                got = {int(i): v for i, v in a["cached"]["answers"].items()}
                src, problem = (a["cached"]["provider"], a["cached"]["model"], True), None
            else:
                got, src, problem = answers.get(a["s"], {}), sources.get(a["s"], (None, None, False)), problems.get(a["s"])
            for i, it in enumerate(a["items"], 1):
                ans = got.get(i)
                if ans is None:                                # missing / invalid / no answer: engine decides
                    out[a["s"]][1][it["k"]] = {"mind": "llm_fallback", "product": it["row"]["engine_product"],
                                               "why_type": "", "why": "", "source": src,
                                               "problem": problem or "no valid answer for this item"}
                else:
                    out[a["s"]][1][it["k"]] = {"mind": "llm", "product": int(ans["product"]),
                                               "why_type": ans["why_type"], "why": ans["why"], "source": src}

    # ------------------------------------------------------------ remember
    def after_trip(self, day, s, hour, basket, info, missed, prices, regular, promo):
        """Write the trip into the NPC's memory: what they bought (and why), what was sold out."""
        store = self.sim.store
        names = store.products["product_name"]
        minds = info["minds"]
        top = ", ".join(clean(names.iat[p]) for p, _ in sorted(basket.items(), key=lambda x: -x[1])[:3])
        self.memory.add_trip(s, day, hour, info["mission"], sum(basket.values()), info["spent"], info["budget"], top)
        rows = []
        for p, qty in basket.items():
            d = minds.get(p) or {"mind": "engine", "why_type": "", "why": ""}
            rows.append((int(s), day, int(p), clean(names.iat[p]), store.aisle_of[p], int(qty), float(prices[p]),
                         float(regular[p]), int(bool(promo[p])), d["mind"], d["why_type"], d["why"]))
        self.memory.add_purchases(rows)
        self.memory.add_stockouts([(int(s), day, int(w), clean(names.iat[w]), r) for _, w, r, _ in missed])

    def end_day(self, day):
        """Make the day permanent in memory. Returns the day's decision rows (for decisions.csv)."""
        self.memory.commit(day)
        rows, self.today = self.today.get("rows", []), {}
        return rows

    def close(self):
        self.memory.close()
        self.cache.close()
        if self.labels is not None:
            self.labels.close()
