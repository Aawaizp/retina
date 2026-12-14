"""RETINA live: run the store day by day, like a real store - not a whole year in one go.

Run it with the `retina` command (retina/cli.py), which picks the store first:
  retina                       simulate the NEXT day (opens a new store the first time)
  retina --days 7              the next 7 days
  retina --watch               show each hour's batch of NPCs walking in, slowly
  retina --status              where the store is now
  retina --reset               close this store and start a new one
  retina --days 7 --view       also show the NPCs walking in your browser (view.html)
  Another store format:  retina --store supercenter   (or python -m retina.engine.studio to choose)
  New store only:  --scale 0.1 (1 NPC = 10 real shoppers)   --per-week 13583 (real shoppers a week)

Each run carries on where the last one stopped: shelves, stock, prices and every NPC's habits,
pantry and price memory are saved in data/live/<store>/state.pkl. New data is ADDED to:
  receipts.csv   one row per product line (date, hour, trip, NPC, product, quantity, price, promo...)
  trips.csv      one row per trip (arrival, walk, checkout queue, leaving time)
  stockouts.csv  every empty shelf a shopper met, and what they did
  hourly.csv     one row per opening hour: NPCs, real-store equivalent, items, revenue
Running 3 x 10 days gives exactly the same data as one 30-day run (every NPC has fixed dice).
Every row is SIMULATED.
"""

import argparse
import csv
import json
import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, csvsafe
from .config import ROOT, PROFILE, TRAFFIC, shown
from . import business, traffic
from . import shopping
from .engine import Simulation
from .reports import build_sales_log, build_stockout_log
from retina.mind.hybrid_config import MAX_HYBRID_SHOPPERS_PER_DAY

LIVE_DIR = ROOT / "data" / "live" / PROFILE["id"]
STATE = LIVE_DIR / "state.pkl"


PERIODS = {"1w": 7, "2w": 14, "1m": 30, "3m": 91, "6m": 182, "1y": 365}


def use_run_dir(mind, hybrid=False, bulk=False):
    """fast runs keep data/live/<store>/; thinking runs get their own folder (<store>_mix, <store>_llm),
    and uploaded products too (<store>+<upload tag>), so different data never mixes in one file."""
    global LIVE_DIR, STATE
    name = config.RUN_ID
    root = Path(os.environ["RETINA_LIVE_ROOT"]) if os.environ.get("RETINA_LIVE_ROOT") else ROOT / "data" / "live"
    LIVE_DIR = root / (f"{name}_dataset" if bulk else f"{name}_hybrid" if hybrid else name if mind == "fast" else f"{name}_{mind}")
    STATE = LIVE_DIR / "state.pkl"


def not_sold_department(aisle):
    from retina.products.aisles import aisle_table
    t = aisle_table()
    return t.at[aisle, "department"] if aisle in t.index else ""


def clock(minutes):
    m = np.asarray(minutes)
    return [f"{int(x // 60):02d}:{int(x % 60):02d}" for x in m]


def open_store(scale, per_week, npc_limit=None, seed=None):
    """A new store with its NPC pool. Traffic settings are saved with it."""
    if not traffic.enabled():
        raise SystemExit("This store profile has no 'traffic' section - live mode needs one.")
    if per_week:
        TRAFFIC["real_shoppers_per_week"] = per_week
    if npc_limit:
        # An explicit sample scale remains the weight; the cap limits only the
        # number simulated and does not create more independent transactions.
        TRAFFIC["npc_scale"] = scale if scale else min(1.0, npc_limit / max(traffic.real_per_day(0), 1.0))
        TRAFFIC["npc_limit"] = npc_limit
    elif scale:
        TRAFFIC["npc_scale"] = scale
    print(f"Opening a new store: {PROFILE['name']} (building shelves, floor and NPCs)...")
    sim = Simulation(seed=seed, verbose=False)
    sim.traffic_settings = dict(TRAFFIC)
    traffic.summarize_traffic(len(sim.shoppers.shopper_id))
    return sim


def load_store():
    mind = next((m for m in ("mix", "llm", "student") if LIVE_DIR.name.endswith(f"_{m}")), "fast")
    products = " --products <your file>" if config.CATALOG_TAG else ""
    reset = (f"This saved store was made by an older RETINA version. Start a new one: "
             f"retina --store {PROFILE['id']}{products} --mind {mind} --reset")
    try:
        with open(STATE, "rb") as f:
            sim = pickle.load(f)
    except (ModuleNotFoundError, AttributeError):      # saved before v2 moved the code into retina/engine
        raise SystemExit(reset)
    if getattr(sim.shoppers, "home", None) is None:
        raise SystemExit(reset)
    config.set_seed(sim.seed)                    # same dice as when the store opened
    TRAFFIC.update(sim.traffic_settings)
    return sim


def save_store(sim):
    # keep only last week's sales (the store's weekly forecast needs them); the rest is on disk
    sim.daily_sales = sim.daily_sales[-7:]
    sim.daily_misses, sim.daily_stock, sim.daily_trips = [], [], []
    sim.waste, sim.effects, sim.memory_stats = [], [], []
    tmp = STATE.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(sim, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(STATE)                           # never leave a half-written state behind


# The store state is committed at the end of a day, while these files are
# appended during that day. Keep their starting offsets so a stopped day can be
# safely replayed from the last saved store state.
DAY_OUTPUTS = (
    "checkout_events.csv", "sales.csv", "visits.csv", "npc_actions.csv",
    "receipts.csv", "trips.csv", "not_sold_here.csv", "stockouts.csv", "hourly.csv",
    "inventory_moves.csv", "stock_daily.csv", "decisions.csv",
)
DAY_JOURNAL = ".day_journal.json"


def _day_output_path(folder, name):
    """Resolve only an explicitly permitted output directly inside this run."""
    if name not in DAY_OUTPUTS:
        raise ValueError("unexpected output in day journal")
    root = Path(folder).resolve()
    path = root / name
    if path.is_symlink() or path.resolve().parent != root:
        raise ValueError("day output must be a regular file inside the run folder")
    if path.exists() and not path.is_file():
        raise ValueError("day output is not a regular file")
    return path


def begin_day_journal(folder, day):
    """Atomically remember the files' byte lengths before the day starts."""
    root = Path(folder).resolve()
    if type(day) is not int or day < 0:
        raise ValueError("day must be a nonnegative integer")
    journal = root / DAY_JOURNAL
    temporary = root / (DAY_JOURNAL + ".tmp")
    if journal.exists() or journal.is_symlink() or temporary.is_symlink():
        raise RuntimeError("a day journal already exists; recover it before starting a day")
    offsets = {}
    for name in DAY_OUTPUTS:
        path = _day_output_path(root, name)
        offsets[name] = path.stat().st_size if path.exists() else None
    payload = {"version": 1, "day": day, "offsets": offsets}
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(journal)


def recover_day_journal(folder, saved_day):
    """Undo an interrupted day or clear a journal for a day already saved."""
    root = Path(folder).resolve()
    journal = root / DAY_JOURNAL
    if journal.is_symlink():
        raise ValueError("day journal cannot be a symbolic link")
    if not journal.exists():
        return False
    try:
        payload = json.loads(journal.read_text(encoding="utf-8"))
        day, offsets = payload["day"], payload["offsets"]
        valid = (payload.get("version") == 1 and type(day) is int and day >= 0
                 and type(saved_day) is int and saved_day >= 0 and isinstance(offsets, dict)
                 and set(offsets) == set(DAY_OUTPUTS)
                 and all(value is None or (type(value) is int and value >= 0) for value in offsets.values()))
        if not valid or saved_day not in (day, day + 1):
            raise ValueError("invalid day journal or saved store day")
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("cannot read day journal") from exc
    if saved_day == day:
        # Validate every file before changing any. A too-short or missing old
        # file indicates external damage; never extend it or invent data.
        paths = {name: _day_output_path(root, name) for name in DAY_OUTPUTS}
        for name, path in paths.items():
            offset = offsets[name]
            if offset is not None and (not path.exists() or path.stat().st_size < offset):
                raise ValueError(f"cannot restore {name}: file is missing or shorter than its checkpoint")
        for name, path in paths.items():
            offset = offsets[name]
            if offset is None:
                path.unlink(missing_ok=True)
            else:
                with path.open("r+b") as handle:
                    handle.truncate(offset)
    journal.unlink()
    return saved_day == day


def append(df, name):
    path = LIVE_DIR / name
    csvsafe.to_csv(df, path, mode="a", header=not path.exists(), index=False)


def hourly_table(sim, day, sales, trips):
    scale = TRAFFIC["npc_scale"]
    hour = (trips["arrive_min"] // 60).astype(int)
    shape = traffic.hour_shape()
    lines = sales.assign(revenue=sales["quantity"] * sales["unit_price"])
    by_hour = pd.DataFrame({
        "npcs": trips.groupby(hour).size(),
        "items": lines.groupby("hour")["quantity"].sum(),
        "revenue": lines.groupby("hour")["revenue"].sum().round(2),
        "avg_wait_min": trips.groupby(hour)["wait_min"].mean().round(1),
    }).reindex(np.flatnonzero(shape)).fillna(0)
    by_hour[["npcs", "items"]] = by_hour[["npcs", "items"]].astype(int)
    by_hour["planned_npcs"] = (traffic.expected_npcs(day) * shape[by_hour.index]).round(1)
    by_hour["real_equivalent"] = (by_hour["npcs"] / scale).round()
    by_hour.index.name = "hour"
    by_hour = by_hour.reset_index()
    by_hour.insert(0, "date", sim.book.dates[day].date())
    by_hour["data_label"] = "SIMULATED"
    return by_hour


def show_day(sim, day, hourly, watch, pace, trips=None):
    date = sim.book.dates[day]
    scale = TRAFFIC["npc_scale"]
    total = int(hourly["npcs"].sum())
    print(f"\n{date:%a %d %b %Y}  (day {day + 1}) - real store ~{traffic.real_per_day(day):,.0f} shoppers "
          f"-> {total} NPCs (1 NPC = {1 / scale:.0f} people)")
    for r in hourly.itertuples():
        print(f"  {r.hour:02d}:00  {'#' * int(r.npcs):<30} {int(r.npcs):>3} NPCs  {int(r.items):>4} items  "
              f"${r.revenue:>8,.2f}  queue {r.avg_wait_min:.1f} min")
        if watch:
            time.sleep(pace)
    estimate = ("capped sample; no full-store estimate" if TRAFFIC.get("npc_limit") else
                f"real-store equivalent ~${hourly['revenue'].sum() / scale:,.0f}")
    print(f"  day total: {total} trips | {int(hourly['items'].sum()):,} items | ${hourly['revenue'].sum():,.2f}"
          f"  ({estimate})")
    if trips is not None and "mission" in trips:
        kinds = trips["mission"].value_counts()
        print(f"  trips: {kinds.get('top_up', 0)} top-up | {kinds.get('routine', 0)} routine | "
              f"{kinds.get('stock_up', 0)} stock-up | {int((trips['spent'] > trips['trip_budget']).sum())} over budget")


def write_view(sim, day, events, first_time=False):
    """view.html = the replay page for the day just simulated. It plays the day, then reloads itself
    to pick up the next day as soon as the simulator has written it."""
    from . import replay
    from types import SimpleNamespace
    data = replay.page_data(SimpleNamespace(store=sim.store), day, events, None)
    data["live"] = True
    path = LIVE_DIR / "view.html"
    replay.write_page(data, path)
    days = LIVE_DIR / "view"                               # the same day as data, for the 3D store page
    days.mkdir(exist_ok=True)
    if first_time:                                         # a new run: older watching notes no longer count
        for note in ("watched.txt", "nowait"):
            (days / note).unlink(missing_ok=True)
    (days / f"day_{day:03d}.json").write_text(json.dumps(data, separators=(",", ":"), default=replay.plain),
                                              encoding="utf-8")
    for old in sorted(days.glob("day_*.json"))[:-3]:       # keep the last 3 days (about 2 MB each)
        old.unlink()
    if first_time and not os.environ.get("RETINA_NO_BROWSER"):
        print(f"  NPCs walking: open {shown(path)} in your browser (it follows the days by itself)")
        try:
            import webbrowser
            webbrowser.open(path.resolve().as_uri())
        except Exception:
            pass


class CheckoutCSV:
    """Append a product line at the moment a shopper pays, including in full-speed runs."""
    payments_only = True

    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        checkout_path = folder / "checkout_events.csv"
        fresh = not checkout_path.exists() or checkout_path.stat().st_size == 0
        self.checkout = open(checkout_path, "a", encoding="utf-8", newline="")
        self.checkout_writer = csv.writer(self.checkout)
        if fresh:
            self.checkout_writer.writerow(["date", "pay_minute", "trip_id", "customer_id", "shopper_id",
                                           "product_id", "product_name", "quantity", "unit_price", "line_total",
                                           "on_promo", "list_brain", "shelf_brain", "data_label"])
            self.checkout.flush()
            self.provenance_columns = True
        else:
            with open(checkout_path, encoding="utf-8", newline="") as existing:
                self.provenance_columns = "list_brain" in next(csv.reader(existing), [])
        self.date = ""

    def __call__(self, kind, minute, data):
        if kind == "day":
            self.date = data["date"]
        if kind == "pay":
            for line in data["lines"]:
                row = [self.date, round(float(minute), 2), data["trip_id"], data["customer"],
                       data["shopper"], csvsafe.neutralise_text(line.get("product_id", "")),
                       csvsafe.neutralise_text(line["name"]), line["qty"], line["price"],
                       round(line["qty"] * line["price"], 2), int(line["promo"])]
                if self.provenance_columns:
                    row.extend([data.get("list_brain", "rule"), line.get("mind", "rule")])
                self.checkout_writer.writerow([*row, "SIMULATED"])
            self.checkout.flush()

    def close(self):
        self.checkout.flush()
        self.checkout.close()


class LiveStream(CheckoutCSV):
    """--live: stream actions as they occur on a fixed, automatically advancing store clock."""
    payments_only = False
    MINUTES_PER_SECOND = 5.0

    def __init__(self, folder, sim, clock_rate=None):
        folder.mkdir(parents=True, exist_ok=True)
        for old in ("stream.ndjson", "layout.json", "clock.json", "watched.txt", "nowait", "control.json"):
            (folder / old).unlink(missing_ok=True)
        run_folder = folder.parent if folder.name == "view" else folder
        super().__init__(run_folder)
        self.sim, self.folder, self.file = sim, folder, open(folder / "stream.ndjson", "a", encoding="utf-8")
        self.day, self.base, self.wall_started_at = None, None, None
        self.rate = float(clock_rate or self.MINUTES_PER_SECOND)
        self.clock_minute = 0.0
        self.wall_last = None
        self.paused = False
        self.clock_written_at = 0.0
        self.event_day = 0
        self.entered = {}
        self.sales, self.sales_writer = self._open_csv(run_folder / "sales.csv", [
            "date", "paid_at", "transaction_id", "customer_id", "product_id", "product_name",
            "quantity", "unit_price_usd", "line_total_usd", "on_promo", "brain", "sample_weight", "data_label"])
        self.visits, self.visits_writer = self._open_csv(run_folder / "visits.csv", [
            "date", "transaction_id", "customer_id", "entered_at", "paid_at", "checkout_lane",
            "items", "product_lines", "total_usd", "brain", "sample_weight", "data_label"])
        self.actions, self.actions_writer = self._open_csv(run_folder / "npc_actions.csv", [
            "date", "store_time", "transaction_id", "customer_id", "action", "aisle",
            "wanted_product_id", "wanted_product_name", "chosen_product_id", "chosen_product_name", "brain",
            "reason", "stock_seen", "data_label"])

    @staticmethod
    def _open_csv(path, header):
        fresh = not path.exists() or path.stat().st_size == 0
        handle = open(path, "a", encoding="utf-8", newline="")
        writer = csv.writer(handle)
        if fresh:
            writer.writerow(header)
            handle.flush()
        return handle, writer

    @staticmethod
    def _time(minute):
        seconds = int(round(float(minute) * 60))
        return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"

    @staticmethod
    def _trip(day, shopper):
        return f"D{int(day):03d}-S{shopper:04d}"

    def _product_id(self, index):
        if index is None or int(index) < 0:
            return ""
        products = getattr(getattr(self.sim, "store", None), "products", None)
        if products is None:
            return str(index)
        return csvsafe.neutralise_text(str(products["product_id"].iat[int(index)]))

    def _product_name(self, index):
        if index is None or int(index) < 0:
            return ""
        products = getattr(getattr(self.sim, "store", None), "products", None)
        return csvsafe.neutralise_text(str(products["product_name"].iat[int(index)])) if products is not None else ""

    def __call__(self, kind, minute, data):
        from . import replay
        super().__call__(kind, minute, data)
        if kind == "day":
            self.event_day = int(data["day"])
        if kind == "enter":
            self.entered[data["shopper"]] = minute
        elif kind == "move":
            self.actions_writer.writerow([self.date, self._time(minute),
                self._trip(self.event_day, data["shopper"]), f"C{data['shopper']:05d}", "move",
                csvsafe.neutralise_text(data["to_name"]), "", "", "", "", data["brain"],
                "choose next aisle", "", "SIMULATED"])
            self.actions.flush()
        elif kind == "shelf":
            for choice in data["decisions"]:
                product = int(choice.get("product", -1))
                self.actions_writer.writerow([self.date, self._time(minute),
                    self._trip(self.event_day, data["shopper"]), f"C{data['shopper']:05d}",
                    choice.get("action", "pick" if product >= 0 else "skip"),
                    csvsafe.neutralise_text(data.get("aisle_name", "")),
                    self._product_id(choice.get("wanted", product)),
                    self._product_name(choice.get("wanted", product)),
                    self._product_id(product),
                    csvsafe.neutralise_text(choice.get("name", "")) if product >= 0 else "",
                    choice.get("mind", "rule"), csvsafe.neutralise_text(choice.get("why", "")),
                    choice.get("stock_before", ""),
                    "SIMULATED"])
            self.actions.flush()
        elif kind == "pay":
            items = sum(int(line["qty"]) for line in data["lines"])
            brains = sorted({line.get("mind", "rule") for line in data["lines"]})
            self.visits_writer.writerow([self.date, data.get("trip_id", self._trip(self.event_day, data["shopper"])),
                data.get("customer", f"C{data['shopper']:05d}"),
                self._time(self.entered.pop(data["shopper"], minute)), self._time(minute), data.get("lane", ""),
                items, len(data["lines"]), data.get("total", 0),
                "+".join(brains) or data.get("list_brain", "rule"),
                round(1 / float(TRAFFIC["npc_scale"]), 4), "SIMULATED"])
            for line in data["lines"]:
                self.sales_writer.writerow([self.date, self._time(minute), data["trip_id"], data["customer"],
                    csvsafe.neutralise_text(line.get("product_id", "")), csvsafe.neutralise_text(line["name"]),
                    line["qty"], line["price"], round(line["qty"] * line["price"], 2),
                    int(line["promo"]), line.get("mind", "rule"),
                    round(1 / float(TRAFFIC["npc_scale"]), 4), "SIMULATED"])
            self.sales.flush()
            self.visits.flush()
        if kind == "day" and not (self.folder / "layout.json").exists():   # lanes open per hour: known now
            layout = replay.build_layout(self.sim.store)
            (self.folder / "layout.json").write_text(json.dumps({"store": PROFILE["name"], "layout": layout},
                                                                default=replay.plain), encoding="utf-8")
        self.file.write(json.dumps({"k": kind, "t": round(float(minute), 2), **data}, separators=(",", ":"),
                                   default=replay.plain) + "\n")
        self.file.flush()

    def _clock(self, force=False):
        now = time.time()
        if not force and now - self.clock_written_at < 0.25:
            return
        value = {"day": self.day, "minute": round(self.clock_minute, 4),
                 "rate": self.rate, "paused": self.paused, "wall_at": now}
        path = self.folder / "clock.json"
        tmp = self.folder / "clock.tmp"
        payload = json.dumps(value)
        try:
            tmp.write_text(payload, encoding="utf-8")
            try:
                tmp.replace(path)
            except OSError:
                # Some Windows sync/sandbox folders permit writes but deny an atomic rename.
                path.write_text(payload, encoding="utf-8")
            self.clock_written_at = now
        except OSError:
            # Cloud sync or a reader can briefly lock a file on Windows. The next tick retries.
            pass

    def pace(self, day, minute):
        """Wait for a scheduled store event, as in normal live playback."""
        return self.pace_until(day, minute)

    def skip_idle(self, day, minute):
        """Advance an empty store directly to its next event at Fast speed."""
        if self.day != day:
            return False
        try:
            control = json.loads((self.folder / "control.json").read_text(encoding="utf-8"))
            if control.get("paused", self.paused) or control.get("rate", self.rate) != 20:
                return False
        except (OSError, ValueError):
            if self.paused or self.rate != 20:
                return False
        self.clock_minute = max(self.clock_minute, float(minute))
        self.wall_last = time.monotonic()
        self._clock(force=True)
        return True

    def pace_until(self, day, minute, wake_event=None):
        """Wait for a store time or a worker completion; return the current store minute.

        The caller owns and clears wake_event. A completion may wake the store
        before its next scheduled event without advancing the clock to that event.
        """
        if day != self.day or self.base is None:
            self.day, self.base = day, (time.monotonic(), minute)
            self.wall_started_at = time.time()
            self.clock_minute = float(minute)
            self.wall_last = time.monotonic()
            try:
                control = json.loads((self.folder / "control.json").read_text(encoding="utf-8"))
                candidate = float(control.get("rate", self.rate))
                if 0 < candidate <= 120:
                    self.rate = candidate
                self.paused = bool(control.get("paused", False))
            except (OSError, ValueError, TypeError):
                pass
            self._clock(force=True)
            return self.clock_minute
        if self.wall_last is None:
            self.wall_last = self.base[0]
            self.rate = float(self.MINUTES_PER_SECOND)
        target = float(minute)
        while self.clock_minute < target:
            now = time.monotonic()
            elapsed = max(0.0, now - self.wall_last)
            self.wall_last = now
            if not self.paused:
                self.clock_minute = min(target, self.clock_minute + elapsed * self.rate)
            try:
                control = json.loads((self.folder / "control.json").read_text(encoding="utf-8"))
                candidate = float(control.get("rate", self.rate))
                if 0 < candidate <= 120:
                    self.rate = candidate
                self.paused = bool(control.get("paused", False))
            except (OSError, ValueError, TypeError):
                pass
            if (self.folder / "nowait").exists():
                self.clock_minute = target
                self.paused = False
            woke = wake_event is not None and wake_event.is_set()
            self._clock(force=woke)
            if self.clock_minute >= target or woke:
                return self.clock_minute
            remaining = (target - self.clock_minute) / self.rate if not self.paused else 0.1
            delay = max(0.0, min(0.1, remaining))
            if wake_event is None:
                time.sleep(delay)
            else:
                wake_event.wait(delay)
        return self.clock_minute

    def close(self):
        self.file.flush()
        self.file.close()
        for handle in (self.sales, self.visits, self.actions):
            handle.flush()
            handle.close()
        super().close()


SYNC_PATIENCE = 15 * 60                     # seconds without any sign of the page before going on alone


def wait_until_watched(day):
    """--sync-view: the NPCs make the data as they are watched - wait until the 3D page reports that it
    has played `day` (view/watched.txt), or says not to wait any more (view/nowait). If the page is
    closed, go on after SYNC_PATIENCE seconds without news."""
    folder = LIVE_DIR / "view"
    watched, nowait = folder / "watched.txt", folder / "nowait"
    last_news, seen = time.time(), None
    while not nowait.exists():
        try:
            n = int(watched.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            n = -1
        if n >= day:
            return
        if n != seen:
            seen, last_news = n, time.time()
        if time.time() - last_news > SYNC_PATIENCE:
            print(f"  (no news from the 3D page for {SYNC_PATIENCE // 60} min - going on without waiting)")
            nowait.touch()
            return
        time.sleep(0.5)


def status(sim):
    done = sim.day
    print(f"Store: {PROFILE['name']} | NPC pool {len(sim.shoppers.shopper_id):,} | "
          f"1 NPC = {1 / TRAFFIC['npc_scale']:.0f} real shoppers")
    if done:
        print(f"Simulated {done} days: {sim.book.dates[0]:%d %b %Y} to {sim.book.dates[done - 1]:%d %b %Y}. "
              f"Next day: {sim.book.dates[done]:%a %d %b %Y}" if done < sim.days else
              f"Simulated all {done} days.")
    else:
        print("Open, no days simulated yet.")
    for name in ("receipts.csv", "trips.csv", "stockouts.csv", "hourly.csv"):
        path = LIVE_DIR / name
        if path.exists():
            print(f"  {name:<14} {path.stat().st_size / 1e6:6.1f} MB")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the RETINA store day by day.")
    ap.add_argument("--days", type=int, default=1, help="how many days to simulate now (default 1)")
    ap.add_argument("--seed", type=int, help="new store only: random seed for repeatable results")
    ap.add_argument("--watch", action="store_true", help="print each hour slowly, as it happens")
    ap.add_argument("--pace", type=float, default=0.4, help="seconds per hour with --watch")
    ap.add_argument("--status", action="store_true", help="show where the store is and stop")
    ap.add_argument("--reset", action="store_true", help="close the saved store and open a new one")
    ap.add_argument("--scale", type=float, help="new store only: NPCs per real shopper (0.1 = 1 in 10)")
    ap.add_argument("--per-week", type=int, help="new store only: real shoppers a week")
    ap.add_argument("--npc-limit", type=int, help="new store only: maximum simulated NPCs per day (changes sample weight)")
    ap.add_argument("--start-time", help="first store time each day, HH:MM; earlier arrivals are excluded")
    ap.add_argument("--clock-rate", type=float, default=5.0, help="store minutes per real second in live mode")
    ap.add_argument("--view", action="store_true", help="write view.html: the NPCs walking, day by day")
    ap.add_argument("--wait", type=float, default=0, help="seconds to wait between days (to watch --view)")
    ap.add_argument("--sync-view", action="store_true",
                    help="with --view: make the next day only after the 3D page has played this one")
    ap.add_argument("--live", action="store_true",
                    help="real-time stores: stream every NPC move and decision on an automatically paced store clock")
    ap.add_argument("--payments", action="store_true",
                    help="real-time stores: append each paid product line immediately without pacing the clock")
    ap.add_argument("--mind", choices=("fast", "student", "mix", "llm"), default="fast",
                    help="fast = engine only; student = EVERY NPC decides with the trained student (no LLM); "
                         "mix = a panel of thinking NPCs; llm = every NPC asks the LLM (small runs)")
    ap.add_argument("--period", choices=tuple(PERIODS), help="how much data: " + ", ".join(
        f"{k} = {v} days" for k, v in PERIODS.items()) + " (instead of --days)")
    ap.add_argument("--panel", type=int, default=50, help="new mix run only: thinking NPCs (default 50)")
    ap.add_argument("--provider", default="auto", help="LLM teacher: auto (chain), groq, gemini, ollama, cerebras, "
                                                       "or fake (fixed rules, no LLM - for tests)")
    ap.add_argument("--model", help="model name for that provider")
    ap.add_argument("--yes", action="store_true", help="run even if the estimate is above today's free LLM limits")
    ap.add_argument("--report", action="store_true", help="thinking runs: print the panel-vs-crowd report and stop")
    ap.add_argument("--student", choices=("auto", "off", "only"), default="auto",
                    help="mix runs: auto = a trained student decides when sure; off; only = student, no LLM")
    ap.add_argument("--hybrid", action="store_true",
                    help="use a cloud LLM for short catalog-grounded lists and the student for live NPC behavior")
    ap.add_argument("--hybrid-provider", choices=("groq", "gemini"), default="groq")
    ap.add_argument("--hybrid-local-model", default="llama3.2:3b", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.hybrid:
        if args.mind != "student" or not (args.live or args.payments):
            raise SystemExit("Hybrid runs require --mind student with --live or --payments.")
        limit = MAX_HYBRID_SHOPPERS_PER_DAY if args.live else 100
        if args.npc_limit is not None and not 1 <= args.npc_limit <= limit:
            raise SystemExit(f"The LLM NPC version allows at most {limit} shoppers per day.")
        args.npc_limit = args.npc_limit or (MAX_HYBRID_SHOPPERS_PER_DAY if args.live else 60)
        if args.scale is None:
            args.scale = 0.1
    if not 0 < args.clock_rate <= 120:
        raise SystemExit("--clock-rate must be between 0 and 120 store minutes per real second")
    if args.period:
        args.days = PERIODS[args.period]
    if args.start_time:
        try:
            hour, minute = map(int, args.start_time.split(":"))
        except ValueError as exc:
            raise SystemExit("--start-time must be HH:MM") from exc
        if not (0 <= hour < 24 and 0 <= minute < 60):
            raise SystemExit("--start-time must be HH:MM")
        config.LIVE_START_MINUTE = hour * 60 + minute
    else:
        config.LIVE_START_MINUTE = 0
    use_run_dir(args.mind, hybrid=args.hybrid, bulk=args.hybrid and args.payments)

    if args.reset and LIVE_DIR.exists():
        shutil.rmtree(LIVE_DIR)
        print(f"Closed the old store ({shown(LIVE_DIR)} removed).")
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    if STATE.exists():
        if args.scale or args.per_week or args.npc_limit or args.seed is not None:
            print("Note: --scale / --per-week / --npc-limit / --seed only apply to a new store (use --reset). Ignored.")
        sim = load_store()
    else:
        if (LIVE_DIR / DAY_JOURNAL).exists() or (LIVE_DIR / DAY_JOURNAL).is_symlink():
            raise SystemExit("Cannot recover the interrupted day because its saved store state is missing.")
        sim = open_store(args.scale, args.per_week, args.npc_limit, args.seed)
        save_store(sim)
    if recover_day_journal(LIVE_DIR, sim.day):
        print(f"Recovered interrupted day {sim.day + 1}; partial output was removed before resuming.")
    if args.mind != "fast":
        from retina.mind import run as mind_run
        if args.hybrid:
            from retina.mind.mind import Mind
            sim.mind = Mind(sim, args.mind, LIVE_DIR, args.panel, args.provider, args.model,
                            student=args.student, hybrid=args.hybrid)
            print(f"NPC brain: {args.hybrid_provider} plans a short product list for each shopper batch; "
                  "the trained student handles live walking, shelf choices, substitutions, and checkout. "
                  "No Ollama or per-shelf LLM calls are used.")
        else:
            sim.mind = mind_run.attach(sim, args.mind, LIVE_DIR, args.panel, args.provider, args.model, args.student)
        if args.hybrid:
            if not 1 <= int(sim.traffic_settings.get("npc_limit", 0)) <= limit:
                raise SystemExit("Saved hybrid store has no safe NPC limit; start a new hybrid run.")
            sim.mind.configure_hybrid(args.hybrid_provider)
            sim.mind.bulk_cloud_sample = 2 if args.payments else 0
            if args.payments and PROFILE["id"] == "retina_supercenter":
                from retina.student.trip_size import TripSizePrior
                sim.mind.trip_size = TripSizePrior()
    if args.status:
        status(sim)
        return
    if args.report:
        if args.mind == "fast":
            raise SystemExit("--report is for thinking runs (--mind student, mix or llm).")
        mind_run.finish(sim.mind, LIVE_DIR)
        return

    days = min(args.days, sim.days - sim.day)
    if days <= 0:
        print(f"The price calendar ends after {sim.days} days. Use --reset, or raise simulation.days "
              f"in the store profile.")
        return
    if args.mind != "fast" and not args.hybrid and not mind_run.check_estimate(sim, days, args.yes):
        return
    if args.hybrid:
        print("Store traffic sets arrival times. The LLM plans catalog-grounded shopping lists in small batches; "
              f"the student handles every live store action. Current limit: "
              f"{args.npc_limit} NPCs/day, weighted as 10 real visitors each.")
    if args.live or args.payments:
        if config.ENGINE != "realtime":
            raise SystemExit(f"--live/--payments need a real-time store ({PROFILE['name']} uses the classic engine).")
        if args.mind not in ("fast", "student"):
            raise SystemExit("Real-time payment streaming supports --mind fast or student.")
        sim.on_event = LiveStream(LIVE_DIR / "view", sim, args.clock_rate) if args.live else CheckoutCSV(LIVE_DIR)
    t = time.time()
    first = sim.day
    for k in range(days):
        day = sim.day
        begin_day_journal(LIVE_DIR, day)
        if args.hybrid:
            sim.mind.begin_hybrid_day(day)
        if args.view:
            shopping.RECORDER.update(day=day, events=[])     # write down every step of today's shoppers
        stock_before = sim.inv.stock.copy()                # for the business inventory table
        delivered = business.due_today(sim.inv, day)
        waste_from = len(sim.waste)
        try:
            sales, trips = sim.run_day()
            events = list(shopping.RECORDER["events"])
        finally:
            shopping.RECORDER.update(day=None, events=[])
            if args.hybrid:
                sim.mind.close_hybrid()
        misses = sim.daily_misses[-1]
        hourly = hourly_table(sim, day, sales, trips)
        show_day(sim, day, hourly, args.watch, args.pace, trips)
        log = build_sales_log(sales, sim.store, sim.book)
        log.insert(log.columns.get_loc("department") + 1, "aisle",
                   sim.store.products["aisle"].to_numpy()[sales["product_idx"].to_numpy()])
        append(log.drop(columns=["cpi_item_code"]), "receipts.csv")
        trips = trips.assign(date=sim.book.dates[day].date(), arrive_time=clock(trips["arrive_min"]),
                             leave_time=clock(trips["leave_min"]), data_label="SIMULATED")
        append(trips.round(2), "trips.csv")
        if config.NOT_SOLD_HERE:                          # custom store: lost demand, one row per want
            lost = trips.loc[trips["not_sold_here"] > 0, ["date", "trip_id", "shopper_id", "arrive_time",
                                                          "not_sold_aisles"]]
            lost = lost.assign(aisle=lost["not_sold_aisles"].str.split("; ")).explode("aisle")
            if len(lost):
                lost = lost.drop(columns="not_sold_aisles").assign(
                    department=lambda x: x["aisle"].map(not_sold_department), data_label="SIMULATED")
                append(lost, "not_sold_here.csv")
        if len(misses):
            append(build_stockout_log(misses, sim.store, sim.book).assign(data_label="SIMULATED"), "stockouts.csv")
        append(hourly, "hourly.csv")
        append(business.inventory_moves(sim, day, stock_before, delivered, waste_from, sales, misses),
               business.INVENTORY_FILE)
        append(business.stock_snapshot(sim, day), business.STOCK_FILE)
        if args.mind != "fast":                           # memory first: a newer memory is rolled back
            mind_run.day_done(sim.mind, day, LIVE_DIR)    # on load, an older one could not catch up
        save_store(sim)                                   # after every day: safe to stop at any time
        recover_day_journal(LIVE_DIR, sim.day)             # state is committed; discard the checkpoint
        if args.view:
            write_view(sim, day, events, first_time=(k == 0))
            if args.sync_view and not args.live:             # (live: the clock itself was paced)
                wait_until_watched(day)
            if args.wait and k < days - 1:
                print(f"  (watching day {day + 1} in the browser - next day in {args.wait:.0f}s; Ctrl+C stops safely)")
                time.sleep(args.wait)
    if args.live or args.payments:
        sim.on_event.close()
    if business.build(LIVE_DIR, sim):                     # the business-ready tables (business/)
        from .validation import generate_report

        reference = LIVE_DIR / "reference"
        generate_report(LIVE_DIR / "business", reference if reference.is_dir() else None)
    print(f"\nSaved {days} day(s) ({sim.book.dates[first]:%d %b} to {sim.book.dates[sim.day - 1]:%d %b %Y}) "
          f"in {time.time() - t:.0f}s -> {shown(LIVE_DIR)}. Run again to continue.")
    if args.mind != "fast" and not args.hybrid:
        mind_run.finish(sim.mind, LIVE_DIR)


if __name__ == "__main__":
    main()
