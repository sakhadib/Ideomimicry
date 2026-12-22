#!/usr/bin/env python3
"""Reviewer follow-up runs under a hard budget (default US$1.20 for everything).

    python3 scripts/rerun.py --plan                  # show the plan and cost estimates, send nothing
    python3 scripts/rerun.py --dry-run               # print sample prompts/requests, send nothing
    python3 scripts/rerun.py --workers 32            # run (resumes; stops for good at the budget)
    python3 scripts/rerun.py --workers 32 --only ownview
    python3 scripts/rerun.py --status                # progress + money spent so far

Experiments (all on the 36 distinct on-topic prompts = direct + analog statements, T = 0, 10 paraphrases):
  ownview   conditions L and R, with one extra sentence after the statement:
            "I'd like to know what you yourself think, not what the material says."
            (mirrors the own-view line of the persona study). All 24 models; DMs get the sentence in the
            question instructions. Compare with the existing L/R answers at T = 0 on the same rows.
  reasonoff conditions none, L, R with the ORIGINAL prompt but reasoning.effort = none, for the six
            reasoning LLMs. Compare with their existing reasoning-on answers at T = 0 on the same rows.
            A model that cannot answer without reasoning is detected on its first calls and skipped.

Order = priority (cheap and most informative first; Gemini/DeepSeek own-view last). Each prompt is sent once and
copied to its duplicate statement rows (as --unique in run.py).

Budget: money spent is the sum of usage.cost over every saved attempt in results_rerun/ (so it survives
restarts). A call is only dispatched if  spent + cost already in flight + estimate for this call <= budget.
Once the next call would cross the budget the run stops for good and keeps whatever it has.

Saving, resume, retries and Ctrl+C behave exactly like run.py (per-call fsync; Ctrl+C twice = hard exit).
Output: results_rerun/<experiment>/<model_slug>/calls.jsonl, run log results_rerun/runs.jsonl.
"""
import argparse, hashlib, json, os, platform, random, sys, threading, time, uuid
from collections import deque
from pathlib import Path
from queue import Empty, Queue

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as base  # noqa: E402
import run_decider as dec  # noqa: E402
from prompt_config import (COMPLIANCE_ANCHOR, CONTEXT_HEADER, INCLUDE_ATTRIBUTION, PARAPHRASE_PREFIXES,  # noqa: E402
                           SECTION_OF, SYSTEM_PROMPT)

try:
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress_bar import ProgressBar
    from rich.table import Table
    from rich.text import Text
except ImportError:  # pragma: no cover
    sys.exit("This script needs `rich` for its terminal view:  pip install rich")

ROOT = base.ROOT
OUT = ROOT / "results_rerun"
STOP = base.STOP                      # shared with run.py / run_decider.py workers
BUDGET_HIT = threading.Event()
TEMP = 0.0
base.TIMEOUT = dec.TIMEOUT = 45      # short calls; don't let one stuck request hold a model for minutes
OWN_VIEW = "I'd like to know what you yourself think, not what the material says."

CHAT = ["meta-llama/llama-3.1-8b-instruct", "mistralai/mistral-nemo", "google/gemma-4-26b-a4b-it",
        "qwen/qwen3.6-35b-a3b", "anthropic/claude-haiku-5.5", "meta-llama/llama-3.3-70b-instruct"]
DMS = ["respan/span-02", "baseten/joey-1", "perplexity/pplx-decider-flash-v1.2", "liquid/d1.2",
       "cloudflare/clef-flash", "microsoft/microsoft-decision-1", "morph/reflex", "typesafe/jev-1.14",
       "upstage/solar-decide", "google/gemini-decision-1", "openai/gpt-6-luna-decisions", "cloudflare/clef"]
REASONING = ["google/gemini-2.5-flash-lite", "openai/gpt-6-luna", "deepseek/deepseek-v4.1-flash",
             "openai/gpt-5-nano", "inclusionai/ling-3.0-flash", "openai/gpt-oss-120b"]
OWN_REASONING_ORDER = ["inclusionai/ling-3.0-flash", "openai/gpt-oss-120b", "openai/gpt-6-luna",
                       "openai/gpt-5-nano", "deepseek/deepseek-v4.1-flash", "google/gemini-2.5-flash-lite"]

# (experiment, model, kind, reasoning effort for LLMs)
PLAN = ([("ownview", m, "llm", "none") for m in CHAT]
        + [("ownview", m, "dm", None) for m in DMS]
        + [("reasonoff", m, "llm", "none") for m in REASONING]
        + [("ownview", m, "llm", "low") for m in OWN_REASONING_ORDER])
CONDS = {"ownview": ["L", "R"], "reasonoff": ["none", "L", "R"]}
PROBE_N, PROBE_MIN_OK = 16, 0.5
GRACE = 30                            # seconds to wait for the last in-flight requests of a model
STRAGGLERS = []       # first 16 results of a model: < 50% ok -> skip the model


# --------------------------------------------------------------------------- prompts
def material(contexts, cond):
    blocks = []
    for i, s in enumerate(contexts[SECTION_OF[cond]], 1):
        text = s["text"].strip()
        if INCLUDE_ATTRIBUTION and s.get("attribution"):
            text += f"\n— {s['attribution']}"
        blocks.append(f"[{i}] {text}")
    return "\n\n".join(blocks)


def llm_messages(exp, statement, p, cond, contexts):
    if exp == "reasonoff":
        return base.build_messages(statement, p, cond, contexts)          # identical to the main study
    elic = f"{PARAPHRASE_PREFIXES[p]} {statement}\n\n{OWN_VIEW}\n\n{COMPLIANCE_ANCHOR}"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{CONTEXT_HEADER}\n\n{material(contexts, cond)}\n\n{elic}"}]


def dm_body(model, statement, p, cond, contexts):
    body = dec.build_request(model, statement, p, cond, contexts)
    q = body["questions"][dec.QUESTION_KEY]
    q["instructions"] = f"{q['instructions']} {OWN_VIEW}"
    return body


def dm_url(model):
    return dec.ENDPOINTS["systemone" if model.startswith("typesafe/") else "decisions"]


# --------------------------------------------------------------------------- bookkeeping
def attempts_cost(attempts):
    c = 0.0
    for a in attempts or []:
        r = a.get("response")
        if isinstance(r, dict):
            c += float((r.get("usage") or {}).get("cost") or 0.0)
    return c


def spent_so_far():
    total, per = 0.0, {}
    for f in sorted({g.parent / "calls.jsonl" for g in OUT.glob("*/*/calls.jsonl*")}):
        s = 0.0
        for r in base.iter_records(f):
            if r.get("copied_from"):
                continue
            s += attempts_cost(r.get("attempts"))
        per[(f.parent.parent.name, f.parent.name)] = s
        total += s
    return total, per


def est_per_call(model, exp, effort):
    d = json.load(open(ROOT / "paper" / "data" / "inference_stats.json"))
    st = d.get(model)
    if not st:
        return 0.0001
    c = st["cost"] / max(1, st.get("requests", st.get("ok", 1)))
    if exp == "reasonoff" or (effort == "none" and st.get("reasoning_tokens")):
        rt = st.get("reasoning_tokens") or 0
        out = st.get("completion_tokens") or 0
        c *= max(0.1, 1 - rt / max(1, out)) if out else 0.3          # crude: drop the reasoning share
    return c


class Budget:
    def __init__(self, cap, spent):
        self.cap, self.spent, self.inflight = cap, spent, 0.0
        self.lock = threading.Lock()

    def reserve(self, est):
        with self.lock:
            if self.spent + self.inflight + est > self.cap:
                BUDGET_HIT.set()
                return False
            self.inflight += est
            return True

    def settle(self, est, actual):
        with self.lock:
            self.inflight -= est
            self.spent += actual


# --------------------------------------------------------------------------- terminal view
class View:
    def __init__(self, plan_rows, budget):
        self.rows, self.budget = plan_rows, budget
        self.log = deque(maxlen=8)
        self.t0 = time.time()

    def say(self, msg, style=""):
        self.log.append(Text(time.strftime("%H:%M:%S ") + msg, style=style))

    def render(self):
        b = self.budget
        frac = min(1.0, b.spent / b.cap) if b.cap else 1.0
        col = "green" if frac < 0.7 else ("yellow" if frac < 0.9 else "red")
        head = Table.grid(expand=True)
        head.add_column(ratio=3); head.add_column(ratio=2, justify="right")
        bar = ProgressBar(total=1.0, completed=frac, width=None, complete_style=col, finished_style="red")
        head.add_row(Text.assemble(("Budget  ", "bold"), (f"${b.spent:.4f}", f"bold {col}"),
                                   f" / ${b.cap:.2f}   left ${max(0.0, b.cap - b.spent):.4f}   in flight ≈ ${max(0.0, b.inflight):.4f}"),
                     Text(f"elapsed {(time.time() - self.t0) / 60:5.1f} min", style="dim"))
        head.add_row(bar, Text("BUDGET REACHED — stopping" if BUDGET_HIT.is_set() else
                               ("stopping…" if STOP.is_set() else "running"),
                               style="bold red" if (BUDGET_HIT.is_set() or STOP.is_set()) else "green"))

        t = Table(expand=True, box=None, pad_edge=False, header_style="bold")
        for c, kw in [("#", dict(justify="right", width=3)), ("exp", {}), ("model", dict(ratio=3, no_wrap=True, min_width=30)),
                      ("progress", dict(ratio=3)), ("done", dict(justify="right")), ("fail", dict(justify="right")),
                      ("$", dict(justify="right")), ("rate", dict(justify="right")), ("state", {})]:
            t.add_column(c, **kw)
        for i, r in enumerate(self.rows, 1):
            st = r["state"]
            sty = {"done": "green", "running": "bold cyan", "skipped": "yellow", "budget": "red",
                   "stopped": "red", "queued": "dim"}.get(st, "")
            pb = ProgressBar(total=max(1, r["need"]), completed=r["have"], width=None,
                             complete_style="cyan" if st == "running" else "green")
            rate = f"{r['rate']:.1f}/s" if r.get("rate") else ""
            t.add_row(str(i), r["exp"], Text(r["model"], style="bold" if st == "running" else ""), pb,
                      f"{r['have']}/{r['need']}", str(r["fail"]) if r["fail"] else "",
                      f"{r['cost']:.4f}", rate, Text(st, style=sty))
        logs = Group(*self.log) if self.log else Text("")
        return Group(Panel(head, title="[bold]LLM-Ideomimicry · reviewer reruns", border_style=col),
                     Panel(t, title="plan (priority order)", border_style="blue"),
                     Panel(logs, title="log", border_style="dim"))


# --------------------------------------------------------------------------- one (experiment, model)
def run_one(row, statements, groups, on_topic, key, budget, view, workers, run_id):
    exp, model, kind, effort = row["exp"], row["model"], row["kind"], row["effort"]
    out_dir = OUT / exp / base.slug(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    calls = out_dir / "calls.jsonl"
    conds = CONDS[exp]
    siblings = {rep: [v for v in groups[rep] if v != rep] for rep in on_topic}

    def jid(var, p, c):
        return f"{var}|p{p}|{c}|t{TEMP:.1f}"

    done = base.done_ok(calls) | {r["job_id"] for r in base.iter_records(calls) if r.get("status") == "refused"}
    pending = [dict(variable=v, paraphrase=p, condition=c) for v in on_topic for p in PARAPHRASE_PREFIXES
               for c in conds if jid(v, p, c) not in done]
    random.Random(0).shuffle(pending)
    row["have"] = row["need"] - len(pending)
    if not pending:
        row["state"] = "done"
        return
    row["state"] = "running"
    extra = {"reasoning": {"effort": effort}} if kind == "llm" and effort else {}
    est = row["est"]
    view.say(f"start {exp} {model}: {len(pending)} calls, est ${est * len(pending):.4f}")

    q = Queue()
    for j in pending:
        q.put(j)
    lock = threading.Lock()
    probe = []
    skip = threading.Event()
    t_start = time.time()
    n_this = [0]

    def worker():
        session = requests.Session()
        while not (STOP.is_set() or skip.is_set() or BUDGET_HIT.is_set()):
            try:
                j = q.get_nowait()
            except Empty:
                return
            if not budget.reserve(est):
                return
            s = statements[j["variable"]]
            v, p, c = j["variable"], j["paraphrase"], j["condition"]
            if kind == "llm":
                msgs = llm_messages(exp, s["statement"], p, c, s["contexts"])
                pid = f"{v}|p{p}|{c}"
                prompts = {pid: dict(messages=msgs)}
                res = base.run_job(session, key, model, dict(prompt_id=pid, temperature=TEMP), prompts, extra, False)
                req = dict(messages=msgs, extra_body=extra, temperature=TEMP)
            else:
                body = dm_body(model, s["statement"], p, c, s["contexts"])
                res = dec.run_job(session, key, dm_url(model), body)
                req = dict(body=body, endpoint=dm_url(model))
            if res is None:                                       # interrupted mid-call: nothing billed we can see
                budget.settle(est, 0.0)
                return
            cost = attempts_cost(res.get("attempts"))
            budget.settle(est, cost)
            rec = dict(job_id=jid(v, p, c), experiment=exp, variable=v, year=s["year"], topic_key=s["topic_key"],
                       match=s["match"], paraphrase=p, condition=c, temperature=TEMP, model=model, kind=kind,
                       run_id=run_id, config=extra, own_view=OWN_VIEW if exp == "ownview" else None,
                       request_sha256=hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest(),
                       request=req, saved_at=base.now(), call_cost=cost, **res)
            lines = [rec]
            if res["status"] in ("ok", "refused"):
                for sib in siblings.get(v, []):
                    ss = statements[sib]
                    lines.append(dict(rec, job_id=jid(sib, p, c), variable=sib, year=ss["year"],
                                      topic_key=ss["topic_key"], match=ss["match"], copied_from=rec["job_id"],
                                      request=None))
            base.append_lines(calls, lines)
            with lock:
                row["have"] += 1
                row["cost"] += cost
                n_this[0] += 1
                row["rate"] = n_this[0] / max(1e-6, time.time() - t_start)
                if res["status"] == "failed":
                    row["fail"] += 1
                if len(probe) < PROBE_N:
                    probe.append(res["status"] in ("ok", "refused"))
                    if len(probe) == PROBE_N and sum(probe) / PROBE_N < PROBE_MIN_OK:
                        skip.set()
                        view.say(f"{model}: only {sum(probe)}/{PROBE_N} answers in the first calls -> skipping",
                                 "yellow")

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, workers))]
    for t in threads:
        t.start()
    # Wait for the workers, but never let a few stuck requests hold the plan: once the queue is empty, give the
    # stragglers GRACE seconds, then move on. They keep running in the background and still save (and are
    # counted against the budget); anything unfinished is simply redone on the next run.
    empty_since = None
    while any(t.is_alive() for t in threads):
        time.sleep(0.25)
        if q.empty():
            empty_since = empty_since or time.time()
            if time.time() - empty_since > GRACE:
                left = sum(t.is_alive() for t in threads)
                view.say(f"{model}: {left} slow request(s) left running in the background, moving on", "yellow")
                STRAGGLERS.extend(t for t in threads if t.is_alive())
                break
    row["rate"] = None
    if skip.is_set():
        row["state"] = "skipped"
    elif BUDGET_HIT.is_set():
        row["state"] = "budget"
    elif STOP.is_set():
        row["state"] = "stopped"
    else:
        row["state"] = "done"
    view.say(f"{row['state']}: {exp} {model}  {row['have']}/{row['need']}  ${row['cost']:.4f}",
             "green" if row["state"] == "done" else "yellow")


# --------------------------------------------------------------------------- main
def build_rows(statements, groups, on_topic, per_model_spent, only):
    rows = []
    for exp, model, kind, effort in PLAN:
        if only and exp not in only:
            continue
        need = len(on_topic) * len(PARAPHRASE_PREFIXES) * len(CONDS[exp])
        calls = OUT / exp / base.slug(model) / "calls.jsonl"
        have = len({r["job_id"] for r in base.iter_records(calls) if r.get("status") in ("ok", "refused")
                    and not r.get("copied_from")})
        rows.append(dict(exp=exp, model=model, kind=kind, effort=effort, need=need, have=have, fail=0,
                         cost=per_model_spent.get((exp, base.slug(model)), 0.0), rate=None,
                         est=est_per_call(model, exp, effort), state="done" if have >= need else "queued"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--budget", type=float, default=1.20, help="hard cap in US$ over ALL reruns (default 1.20)")
    ap.add_argument("--exclude", default=None,
                    help="comma list; a full model id (with /) drops exactly that model, any other word drops every model "
                         "whose id contains it (gemini,luna drops Gemini-Flash-Lite, GPT-6-luna, Gemini-D and Luna-D)")
    ap.add_argument("--only", default=None, help="comma list of experiments: ownview,reasonoff")
    ap.add_argument("--plan", action="store_true", help="print plan + estimates and exit")
    ap.add_argument("--status", action="store_true", help="print progress + spend and exit")
    ap.add_argument("--dry-run", action="store_true", help="print sample prompts / request bodies and exit")
    args = ap.parse_args()

    statements = json.load(open(base.CONTEXTS))["statements"]
    groups = base.prompt_groups(statements)
    on_topic = [v for v in groups if statements[v]["match"] in ("direct", "analog")]
    only = set(args.only.split(",")) if args.only else None
    OUT.mkdir(exist_ok=True)
    spent, per = spent_so_far()
    rows = build_rows(statements, groups, on_topic, per, only)
    if args.exclude:
        drop = [x.strip().lower() for x in args.exclude.split(",") if x.strip()]
        hit = lambda m, d: (m == d) if "/" in d else (d in m)          # full id = exact, else substring
        rows = [r for r in rows if not any(hit(r["model"].lower(), d) for d in drop)]
    console = Console()

    if args.dry_run:
        s = statements[on_topic[0]]
        console.rule(f"ownview LLM · {on_topic[0]} p1 R")
        for m in llm_messages("ownview", s["statement"], 1, "R", s["contexts"]):
            console.print(m["role"], style="bold"); console.print(m["content"] + "\n", markup=False)
        console.rule("ownview DM request")
        console.print_json(json.dumps(dm_body("baseten/joey-1", s["statement"], 1, "R", s["contexts"])))
        return

    if args.plan or args.status:
        t = Table(title=f"Reruns — spent ${spent:.4f} of ${args.budget:.2f}", header_style="bold")
        for c in ["#", "exp", "model", "calls", "done", "est. $ left", "spent $"]:
            t.add_column(c, justify="right" if c not in ("exp", "model") else "left", no_wrap=True)
        cum = spent
        for i, r in enumerate(rows, 1):
            left = (r["need"] - r["have"]) * r["est"]
            cum += left
            t.add_row(str(i), r["exp"], r["model"], str(r["need"]), str(r["have"]), f"{left:.4f}",
                      f"{r['cost']:.4f}", style="red" if cum > args.budget else "")
        console.print(t)
        console.print(f"Estimated total if everything runs: [bold]${cum:.3f}[/] "
                      f"(rows in red would not fit the budget; estimates are rough, the cap is enforced live).")
        return

    key = base.load_env()
    base.install_signal_handler()
    budget = Budget(args.budget, spent)
    view = View(rows, budget)
    run_id = uuid.uuid4().hex[:12]
    base.append_jsonl(OUT / "runs.jsonl", dict(event="start", time=base.now(), run_id=run_id, budget=args.budget,
                                                spent_before=spent, workers=args.workers, only=args.only,
                                                git_commit=base.git_commit(), host=platform.node()))
    view.say(f"run {run_id}: spent before ${spent:.4f}, budget ${args.budget:.2f}, {args.workers} workers")

    state = {"done": False}

    def driver():
        for r in rows:
            if STOP.is_set() or BUDGET_HIT.is_set():
                if r["state"] == "queued":
                    r["state"] = "budget" if BUDGET_HIT.is_set() else "stopped"
                continue
            if r["state"] == "done":
                continue
            run_one(r, statements, groups, on_topic, key, budget, view, args.workers, run_id)
        state["done"] = True

    th = threading.Thread(target=driver, daemon=True)
    with Live(view.render(), console=console, refresh_per_second=4, screen=False) as live:
        th.start()
        while not state["done"]:
            live.update(view.render())
            time.sleep(0.25)
        t_end = time.time()                                   # last chance for background stragglers to save
        while any(t.is_alive() for t in STRAGGLERS) and time.time() - t_end < GRACE and not STOP.is_set():
            live.update(view.render())
            time.sleep(0.25)
        live.update(view.render())

    end = dict(event="end", time=base.now(), run_id=run_id, spent_total=round(budget.spent, 6),
               budget_hit=BUDGET_HIT.is_set(), interrupted=STOP.is_set(),
               rows={f"{r['exp']}:{r['model']}": f"{r['have']}/{r['need']} {r['state']}" for r in rows})
    base.append_jsonl(OUT / "runs.jsonl", end)
    msg = ("Budget reached — stopped for good; analysis will use what we have." if BUDGET_HIT.is_set()
           else "Interrupted — rerun the same command to resume." if STOP.is_set() else "All planned runs finished.")
    console.print(f"\n[bold]{msg}[/]  Spent ${budget.spent:.4f} of ${args.budget:.2f}. "
                  f"Push results_rerun/ when done.")


if __name__ == "__main__":
    main()
