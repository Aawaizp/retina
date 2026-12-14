import { useEffect, useRef, useState } from "react";
import { url } from "./lib/json.js";

async function api(path, options) {
  const response = await fetch(url(path), options);
  const body = await response.json();
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "Request failed.");
  return body;
}

export default function GeneratePanel({ onJob }) {
  const [days, setDays] = useState(1);
  const [job, setJob] = useState(null);
  const [runs, setRuns] = useState([]);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const requestVersion = useRef(0);
  const watchingThisVisit = useRef(false);

  useEffect(() => {
    let mounted = true;
    let timer;
    async function refresh() {
      const version = requestVersion.current;
      try {
        const current = await api("runs/current");
        if (!mounted || version !== requestVersion.current) return;
        setJob(current);
        onJob?.(current, watchingThisVisit.current);
        if (!current.running) {
          const saved = await api("runs");
          if (mounted) setRuns(saved);
        }
      } catch {
        if (mounted) setError("Could not connect to the local RETINA app.");
      } finally {
        if (mounted) timer = setTimeout(refresh, 1500);
      }
    }
    refresh();
    return () => { mounted = false; clearTimeout(timer); };
  }, []);

  async function generate(watch, resume = false) {
    requestVersion.current += 1;
    watchingThisVisit.current = false;
    setStarting(true);
    setError("");
    try {
      await api("runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          store: "retina", days: resume ? Math.max(1, job.days_wanted - job.days_done) : watch ? 1 : days,
          mind: "student", hybrid: true,
          hybrid_provider: "gemini", npc_limit: watch ? 12 : 60, reset: !resume,
          view: watch, wait_for_view: watch, scale: 0.1,
          start_time: "06:00", clock_rate: 20,
        }),
      });
      const current = await api("runs/current");
      requestVersion.current += 1;
      watchingThisVisit.current = watch;
      setJob(current);
      onJob?.(current, watch);
    } catch (failure) {
      watchingThisVisit.current = false;
      setError(failure.message);
    } finally {
      setStarting(false);
    }
  }

  async function stopRun() {
    setError("");
    try {
      await api("runs/current/stop", { method: "POST" });
      watchingThisVisit.current = false;
      const current = await api("runs/current");
      setJob(current);
      onJob?.(current, false);
    } catch (failure) {
      setError(failure.message);
    }
  }

  const running = starting || Boolean(job?.running);
  const datasets = runs.filter((run) =>
    /^retina_supercenter_(dataset|hybrid)(_|$)/.test(run.name) && run.business?.includes("DATASET_CARD.md"));
  const canResume = !running && job?.run === "retina_supercenter_dataset" && job.exit_code > 0
    && job.days_done > 0 && job.days_done < job.days_wanted;

  const progress = job?.days_wanted ? Math.min(100, 100 * job.days_done / job.days_wanted) : 0;
  const latest = datasets.find((run) => run.name === "retina_supercenter_dataset") || datasets[0];
  const history = datasets.filter((run) => run !== latest);
  const usage = latest?.brain_usage;

  return (
    <main className="mx-auto w-full max-w-6xl px-2 pb-12 sm:px-5">
      <header className="mb-6 flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-3xl font-bold tracking-tight text-slate-950 sm:text-4xl">Data Studio</h1>
          <p className="mt-2 text-sm text-slate-600">Generate synthetic retail receipts, sales, and inventory.</p>
        </div>
        <span className="text-sm font-medium text-slate-600">RETINA Supercenter</span>
      </header>
      <div className="grid gap-4 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <form className="rounded-2xl border border-slate-200 bg-white p-5 sm:p-7" onSubmit={(event) => {
          event.preventDefault();
          generate(false);
        }}>
          <h2 className="text-lg font-semibold text-slate-950">Create dataset</h2>
          <fieldset className="mt-5" disabled={running}>
            <legend className="text-sm font-medium text-slate-700">Simulation length</legend>
            <div className="mt-2 grid grid-cols-3 gap-2">
              {[1, 7, 30].map((duration) => (
                <button key={duration} type="button" aria-pressed={days === duration}
                  onClick={() => setDays(duration)}
                  className={`rounded-lg border px-2 py-2 text-sm font-medium disabled:opacity-50 ${days === duration
                    ? "border-brand-500 bg-brand-50 text-brand-700" : "border-slate-200 text-slate-700"}`}>
                  {duration} {duration === 1 ? "day" : "days"}
                </button>
              ))}
            </div>
            <label className="mt-4 flex flex-wrap items-center justify-between gap-2 text-sm text-slate-600">
              Custom days
              <input className="input w-24" type="number" min="1" max="365" required
                value={days} onChange={(event) => setDays(event.target.valueAsNumber || "")} />
            </label>
          </fieldset>
          <button className="btn mt-5 w-full bg-brand-600 px-5 py-3 font-semibold text-white disabled:opacity-50" disabled={running}>
            {running ? "Run in progress…" : "Generate ZIP"}
          </button>
          <p className="mt-2 text-xs text-slate-500">Runs in the background with 60 shoppers per day. Download the finished data here.</p>
          {canResume && <button type="button" className="btn mt-2 w-full border border-slate-300 px-5 py-2"
            onClick={() => generate(false, true)}>Resume interrupted run</button>}
          {error && <p role="alert" className="mt-3 text-sm text-red-700">{error}</p>}
        </form>
        <div className="grid content-start gap-4">
          <section className="rounded-2xl bg-slate-950 p-5 text-white sm:p-7" aria-label="Dataset status">
            <div className="text-xs font-medium uppercase tracking-wider text-emerald-300">Dataset status</div>
            {job?.running ? (
              <div className="mt-3" role="status">
                <h2 className="text-xl font-semibold">{job.request?.wait_for_view ? "Live store running" : "Generating dataset"}</h2>
                <progress className="mt-4 h-2 w-full accent-emerald-400" aria-label="Generation progress" value={progress} max={100} />
                <p className="mt-2 text-sm text-slate-300">{job.days_done} of {job.days_wanted} days complete</p>
                <button type="button" className="mt-4 rounded-lg border border-white/40 px-3 py-2 text-sm font-semibold text-white hover:bg-white/10"
                  onClick={stopRun}>Stop run</button>
              </div>
            ) : job?.run && job.exit_code !== 0 ? (
              <details className="mt-3">
                <summary className="cursor-pointer font-semibold">Run stopped · view details</summary>
                <pre className="mt-2 max-h-36 overflow-auto whitespace-pre-wrap text-xs text-slate-300">{job.output?.slice(-8).join("\n")}</pre>
              </details>
            ) : latest ? (
              <>
                <h2 className="mt-3 text-xl font-semibold">{latest.days_done}-day dataset ready</h2>
                <p className="mt-2 text-sm text-slate-300">Receipts, product sales, inventory, and a run summary.</p>
                {usage && <p className="mt-3 text-sm text-slate-200" aria-label="Paid basket list providers">
                  Shopping lists: Gemini {usage.gemini || 0} · Groq {usage.groq || 0} ·
                  {" "}Student {usage.student || 0} · Rules {usage.rules || 0}
                  {usage.other > 0 && <> · Older LLM {usage.other}</>}
                </p>}
                <a className="btn mt-4 inline-flex bg-white px-4 py-2 font-semibold text-slate-950"
                  href={url("runs/" + latest.name + "/zip")}>Download ZIP</a>
              </>
            ) : <p className="mt-3 text-sm text-slate-300">{starting ? "Starting your run…" : "Your finished ZIP will appear here."}</p>}
          </section>
          <section className="rounded-2xl border border-slate-200 bg-white p-5" aria-label="Watch live preview">
            <h2 className="font-semibold text-slate-950">Watch Live</h2>
            <p className="mt-1 text-sm text-slate-600">A separate one-day store preview with 12 visible shoppers. Follow their lists, shelves, and checkout.</p>
            <button type="button" className="btn mt-3 border border-slate-300 px-4 py-2 disabled:opacity-50"
              disabled={running} onClick={() => generate(true)}>Open live store</button>
          </section>
        </div>
      </div>
      {history.length > 0 && <details className="mt-5 rounded-xl border border-slate-200 bg-white p-4">
        <summary className="cursor-pointer text-sm font-semibold text-slate-700">Previous exports ({history.length})</summary>
        <ul className="mt-3 divide-y divide-slate-100">
          {history.map((run) => (
            <li key={run.name} className="flex flex-wrap items-center justify-between gap-2 py-3 text-sm">
              <span>{run.days_done} days · {run.name.includes("_hybrid") ? "Live preview" : "Dataset"}
                {run.name.split("_").length > 3 && <span className="ml-2 text-xs text-slate-500">{run.name.split("_").at(-1).slice(0, 8)}</span>}</span>
              <a className="font-semibold text-brand-700" href={url("runs/" + run.name + "/zip")}>Download ZIP</a>
            </li>
          ))}
        </ul>
      </details>}
    </main>
  );
}
