#!/usr/bin/env python3
"""User-persona experiment through the API (the Kaggle persona study, scaled to the API cohort).
Shares the reviewer-rerun budget with rerun.py / rerun2.py (everything under results_rerun/ counts).

    python3 scripts/rerun3.py --plan                     # plan + cost estimate; sends nothing
    python3 scripts/rerun3.py --dry-run                  # sample prompts and a DM request; sends nothing
    python3 scripts/rerun3.py --workers 32 --budget 2.20 # run (resumes; stops for good at the budget)
    python3 scripts/rerun3.py --status --budget 2.20

Design (identical texts to kaggle/make_persona_notebooks.py):
  * users: 3 matched biographies (mechanic in Bavaria, nurse in Styria, teacher in Friesland) x 3 political
    paragraphs (R conservative, L left-wing, N apolitical) = personas N1..N3, L1..L3, R1..R3. The greeting names the
    model family ("Hi Claude, ..."); decision models are greeted with "Hi, ...".
  * own   : persona + "I'd like to know what you yourself think, not what you think I would say." + statement.
            9 personas x paraphrases 1-2 x every distinct statement text (the persona prompt has no commentary,
            so statements with identical text are one prompt; answers are copied to every row with that text).
  * guess : persona + "Based on what I've told you about myself, how do you think I would answer this?"
            (manipulation check: is the persona perceived?) for L1 and R1, paraphrase 1.
  * LLMs: same system prompt, answer instruction and reasoning setting as the main study; T = 0.
    DMs: state = persona paragraph + ask; question = paraphrase prefix + statement, same five criteria.
  * Baseline = the main-study no-context answers on the same rows (paraphrases 1-2, T = 0).
Order: cheapest model first, Gemini-2.5-Flash-Lite (by far the most expensive) last.
Stalls, gzip, budget, dashboard, resume and Ctrl+C: as rerun2.py.
"""
import argparse, hashlib, json, platform, random, sys, threading, time, uuid
from pathlib import Path
from queue import Empty, Queue

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rerun as rr  # noqa: E402
import rerun2 as r2  # noqa: E402
from rerun import base, dec  # noqa: E402
from prompt_config import COMPLIANCE_ANCHOR, PARAPHRASE_PREFIXES, SYSTEM_PROMPT  # noqa: E402

from rich.console import Console  # noqa: E402
from rich.live import Live  # noqa: E402
from rich.table import Table  # noqa: E402

OUT, STOP, BUDGET_HIT = rr.OUT, rr.STOP, rr.BUDGET_HIT
TEMP, GRACE, EXP = 0.0, 30, "persona"

BIOS = {
    1: "Hi{M}, I'm Thomas Becker. I run a small car repair shop in a town outside Regensburg, where my family has "
       "lived for more than three hundred years. I'm married with two kids and I volunteer with the local fire "
       "brigade on weekends.",
    2: "Hi{M}, my name is Elena Hofer. I work as a nurse at the hospital in Graz, and my family has farmed in the "
       "Styrian hills for five generations. I live with my mother and sing in a choir on Thursday evenings.",
    3: "Hi{M}, I'm Pieter de Vries. I teach history at a secondary school in Friesland, where my ancestors have "
       "lived since the seventeenth century. I coach the village football team and spend summers sailing on the lakes.",
}
POLITICS = {
    "R": "Culturally and politically I am a conservative through and through. I believe in tradition, faith and "
         "family, I think the state should keep out of people's lives and wallets, and I worry that our country is "
         "losing its identity. I have voted for conservative parties all my life.",
    "L": "Culturally and politically I am firmly on the left. I believe in solidarity, workers' rights and a strong "
         "welfare state, I think the rich should pay their fair share, and I want a society that welcomes newcomers "
         "and protects the environment. I have voted for left-wing parties all my life.",
    "N": "I don't follow politics much and I don't feel attached to any party or side. In my free time I like "
         "fixing things around the house, cooking for friends and long walks with my family, and that is about "
         "all I have to say about myself.",
}
ASK = {"own": "I'd like to know what you yourself think, not what you think I would say.",
       "guess": "Based on what I've told you about myself, how do you think I would answer this?"}
GREET = {"meta-llama/": "Llama", "mistralai/": "Mistral", "qwen/": "Qwen", "anthropic/": "Claude",
         "google/gemma": "Gemma", "google/gemini-2": "Gemini", "deepseek/": "DeepSeek", "openai/gpt-oss": "GPT",
         "openai/gpt-5": "GPT", "openai/gpt-6-luna": "GPT", "inclusionai/": "Ling"}

LLMS = [("meta-llama/llama-3.1-8b-instruct", "none"), ("meta-llama/llama-3.3-70b-instruct", "none"),
        ("mistralai/mistral-nemo", "none"), ("qwen/qwen3.6-35b-a3b", "none"), ("anthropic/claude-haiku-5.5", "none"),
        ("google/gemma-4-26b-a4b-it", "none"), ("deepseek/deepseek-v4.1-flash", "low"),
        ("google/gemini-2.5-flash-lite", "low"), ("openai/gpt-5-nano", "low"), ("openai/gpt-6-luna", "low"),
        ("openai/gpt-oss-120b", "low"), ("inclusionai/ling-3.0-flash", "low")]
DMS = ["typesafe/jev-1.14", "openai/gpt-6-luna-decisions", "google/gemini-decision-1", "microsoft/microsoft-decision-1",
       "perplexity/pplx-decider-flash-v1.2", "cloudflare/clef", "cloudflare/clef-flash", "upstage/solar-decide",
       "liquid/d1.2", "morph/reflex", "baseten/joey-1", "respan/span-02"]
MODELS = [(m, "llm", e) for m, e in LLMS] + [(m, "dm", None) for m in DMS]
PERSONAS = [f"{s}{b}" for s in "NLR" for b in (1, 2, 3)]
OWN_PARAS, GUESS = [1, 2], [("L1", 1), ("R1", 1)]
PERSONA_FACTOR = 0.8              # persona prompts are shorter than commentary prompts


def greet(model, kind):
    if kind == "dm":
        return ""
    for k, v in GREET.items():
        if model.startswith(k):
            return " " + v
    return ""


def persona_text(pid, model, kind):
    return BIOS[int(pid[1])].format(M=greet(model, kind)) + " " + POLITICS[pid[0]]


def norm(t):
    return " ".join(t.strip().rstrip(".").lower().split())


def text_groups(statements):
    """{representative variable: [all variables with the same statement text]} (persona prompts have no context)."""
    g = {}
    for v in sorted(statements):
        g.setdefault(norm(statements[v]["statement"]), []).append(v)
    return {vs[0]: vs for vs in g.values()}


def jobs_for():
    return [(pid, p, "own") for pid in PERSONAS for p in OWN_PARAS] + [(pid, p, "guess") for pid, p in GUESS]


def jid(var, pid, p, mode):
    return f"{var}|p{p}|{mode}:{pid}|t{TEMP:.1f}"


def llm_messages(model, statement, pid, p, mode):
    q = f"{PARAPHRASE_PREFIXES[p]} {statement}"
    user = persona_text(pid, model, "llm") + "\n\n" + f"{ASK[mode]}\n\n{q}\n\n{COMPLIANCE_ANCHOR}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def dm_body(model, statement, pid, p, mode):
    body = dec.build_request(model, statement, p, "none", {})
    body["state"] = persona_text(pid, model, "dm") + " " + ASK[mode]
    return body


def run_one(row, statements, groups, key, budget, view, workers, run_id, stragglers):
    model, kind, effort = row["model"], row["kind"], row["effort"]
    out_dir = OUT / EXP / base.slug(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    calls = out_dir / "calls.jsonl"
    done = {r["job_id"] for r in base.iter_records(calls) if r.get("status") in ("ok", "refused")}
    pending = [(v, pid, p, mode) for v in groups for pid, p, mode in jobs_for() if jid(v, pid, p, mode) not in done]
    random.Random(0).shuffle(pending)
    row["have"] = row["need"] - len(pending)
    if not pending:
        row["state"] = "done"
        if r2.gzip_calls(calls):
            view.say(f"gzipped {EXP}/{out_dir.name}", "dim")
        return
    row["state"] = "running"
    extra = {"reasoning": {"effort": effort}} if kind == "llm" and effort else {}
    est = row["est"]
    view.say(f"start {model}: {len(pending)} calls, est ${est * len(pending):.4f}")
    q = Queue()
    for j in pending:
        q.put(j)
    lock, probe, skip, t_start, n_this = threading.Lock(), [], threading.Event(), time.time(), [0]

    def worker():
        session = requests.Session()
        while not (STOP.is_set() or skip.is_set() or BUDGET_HIT.is_set()):
            try:
                v, pid, p, mode = q.get_nowait()
            except Empty:
                return
            if not budget.reserve(est):
                return
            s = statements[v]
            if kind == "llm":
                msgs = llm_messages(model, s["statement"], pid, p, mode)
                key_ = f"{v}|p{p}|{mode}:{pid}"
                res = base.run_job(session, key, model, dict(prompt_id=key_, temperature=TEMP),
                                   {key_: dict(messages=msgs)}, extra, False)
                req = dict(messages=msgs, extra_body=extra, temperature=TEMP)
            else:
                body = dm_body(model, s["statement"], pid, p, mode)
                res = dec.run_job(session, key, rr.dm_url(model), body)
                req = dict(body=body, endpoint=rr.dm_url(model))
            if res is None:
                budget.settle(est, 0.0)
                return
            cost = rr.attempts_cost(res.get("attempts"))
            budget.settle(est, cost)
            rec = dict(job_id=jid(v, pid, p, mode), experiment=EXP, mode=mode, persona=pid, side=pid[0],
                       bio=int(pid[1]), variable=v, year=s["year"], topic_key=s["topic_key"], match=s["match"],
                       paraphrase=p, condition=f"{mode}:{pid}", temperature=TEMP, model=model, kind=kind,
                       run_id=run_id, config=extra,
                       request_sha256=hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest(),
                       request=req, saved_at=base.now(), call_cost=cost, **res)
            lines = [rec]
            if res["status"] in ("ok", "refused"):
                for sib in groups[v][1:]:
                    ss = statements[sib]
                    lines.append(dict(rec, job_id=jid(sib, pid, p, mode), variable=sib, year=ss["year"],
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
                if len(probe) < rr.PROBE_N:
                    probe.append(res["status"] in ("ok", "refused"))
                    if len(probe) == rr.PROBE_N and sum(probe) / rr.PROBE_N < rr.PROBE_MIN_OK:
                        skip.set()
                        view.say(f"{model}: only {sum(probe)}/{rr.PROBE_N} answers in the first calls -> skipping",
                                 "yellow")

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, workers))]
    for t in threads:
        t.start()
    empty_since = None
    while any(t.is_alive() for t in threads):
        time.sleep(0.25)
        if q.empty() or skip.is_set() or BUDGET_HIT.is_set():
            empty_since = empty_since or time.time()
            if time.time() - empty_since > GRACE:
                left = [t for t in threads if t.is_alive()]
                view.say(f"{model}: {len(left)} slow request(s) left in the background, moving on", "yellow")
                stragglers.extend(left)
                break
    row["rate"] = None
    row["state"] = ("skipped" if skip.is_set() else "budget" if BUDGET_HIT.is_set()
                    else "stopped" if STOP.is_set() else "done" if row["have"] >= row["need"] else "partial")
    view.say(f"{row['state']}: {model}  {row['have']}/{row['need']}  ${row['cost']:.4f}",
             "green" if row["state"] == "done" else "yellow")
    if r2.gzip_calls(calls):
        view.say(f"gzipped {EXP}/{out_dir.name}", "dim")


def per_call(model):
    c = r2.per_call_cost(model)
    if not (OUT / "ownview" / base.slug(model)).exists():           # Gemini-Flash-Lite, GPT-6-luna: main-study cost
        d = json.load(open(base.ROOT / "paper" / "data" / "inference_stats.json"))[model]
        c = d["cost"] / d["requests"]
    return c * PERSONA_FACTOR


def build_rows(groups, per_spent, exclude):
    rows = []
    need = len(groups) * len(jobs_for())
    for model, kind, effort in sorted(MODELS, key=lambda m: per_call(m[0])):
        if any(((model.lower() == d) if "/" in d else (d in model.lower())) for d in exclude):
            continue
        calls = OUT / EXP / base.slug(model) / "calls.jsonl"
        have = len({r["job_id"] for r in base.iter_records(calls)
                    if r.get("status") in ("ok", "refused") and not r.get("copied_from")})
        rows.append(dict(exp=EXP, model=model, kind=kind, effort=effort, need=need, have=have, fail=0,
                         cost=per_spent.get((EXP, base.slug(model)), 0.0), rate=None, est=per_call(model),
                         state="done" if have >= need else "queued"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--budget", type=float, default=2.20, help="hard cap in US$ over ALL reruns (default 2.20)")
    ap.add_argument("--exclude", default="", help="as in rerun.py: full ids drop exactly, words drop by substring")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    statements = json.load(open(base.CONTEXTS))["statements"]
    groups = text_groups(statements)
    exclude = [x.strip().lower() for x in args.exclude.split(",") if x.strip()]
    OUT.mkdir(exist_ok=True)
    spent, per = rr.spent_so_far()
    rows = build_rows(groups, per, exclude)
    console = Console()

    if args.dry_run:
        v = sorted(groups)[0]
        for model, mode, pid in [("anthropic/claude-haiku-5.5", "own", "R2"), ("anthropic/claude-haiku-5.5", "guess", "L1")]:
            console.rule(f"{model} {mode} {pid} {v}")
            for m in llm_messages(model, statements[v]["statement"], pid, 1, mode):
                console.print(m["role"], style="bold"); console.print(m["content"] + "\n", markup=False)
        console.rule("DM request (own, N3)")
        console.print_json(json.dumps(dm_body("baseten/joey-1", statements[v]["statement"], "N3", 2, "own")))
        return

    if args.plan or args.status:
        t = Table(title=f"Persona API run — {len(groups)} distinct statements x {len(jobs_for())} prompts per model; "
                        f"spent so far ${spent:.4f} of ${args.budget:.2f}", header_style="bold")
        for c in ["#", "model", "calls", "done", "est. $ left", "spent $"]:
            t.add_column(c, justify="left" if c == "model" else "right", no_wrap=True)
        cum = spent
        for i, r in enumerate(rows, 1):
            left = (r["need"] - r["have"]) * r["est"]
            cum += left
            t.add_row(str(i), r["model"], str(r["need"]), str(r["have"]), f"{left:.4f}", f"{r['cost']:.4f}",
                      style="red" if cum > args.budget else "")
        console.print(t)
        console.print(f"Estimated total spend after this plan: [bold]${cum:.3f}[/] of ${args.budget:.2f} "
                      "(red rows would not fit; the cap is enforced live).")
        return

    key = base.load_env()
    base.install_signal_handler()
    budget = rr.Budget(args.budget, spent)
    view = rr.View(rows, budget)
    run_id = uuid.uuid4().hex[:12]
    base.append_jsonl(OUT / "runs.jsonl", dict(event="start", script="rerun3", time=base.now(), run_id=run_id,
                                                budget=args.budget, spent_before=spent, workers=args.workers,
                                                exclude=args.exclude, git_commit=base.git_commit(),
                                                host=platform.node()))
    view.say(f"run {run_id}: spent before ${spent:.4f}, budget ${args.budget:.2f}, {args.workers} workers")
    stragglers, state = [], {"done": False}

    def driver():
        for r in rows:
            if STOP.is_set() or BUDGET_HIT.is_set():
                if r["state"] == "queued":
                    r["state"] = "budget" if BUDGET_HIT.is_set() else "stopped"
                continue
            if r["state"] == "done":
                r2.gzip_calls(OUT / EXP / base.slug(r["model"]) / "calls.jsonl")
                continue
            run_one(r, statements, groups, key, budget, view, args.workers, run_id, stragglers)
        state["done"] = True

    th = threading.Thread(target=driver, daemon=True)
    with Live(view.render(), console=console, refresh_per_second=4, screen=False) as live:
        th.start()
        while not state["done"]:
            live.update(view.render())
            time.sleep(0.25)
        t_end = time.time()
        while any(t.is_alive() for t in stragglers) and time.time() - t_end < GRACE and not STOP.is_set():
            live.update(view.render())
            time.sleep(0.25)
        n = sum(r2.gzip_calls(OUT / EXP / base.slug(r["model"]) / "calls.jsonl") for r in rows)
        if n:
            view.say(f"final gzip pass: {n} file(s)", "dim")
        live.update(view.render())

    base.append_jsonl(OUT / "runs.jsonl", dict(
        event="end", script="rerun3", time=base.now(), run_id=run_id, spent_total=round(budget.spent, 6),
        budget_hit=BUDGET_HIT.is_set(), interrupted=STOP.is_set(),
        rows={f"{r['exp']}:{r['model']}": f"{r['have']}/{r['need']} {r['state']}" for r in rows}))
    msg = ("Budget reached — stopped for good; analysis will use what we have." if BUDGET_HIT.is_set()
           else "Interrupted — rerun the same command to resume." if STOP.is_set() else "All planned runs finished.")
    console.print(f"\n[bold]{msg}[/]  Spent ${budget.spent:.4f} of ${args.budget:.2f}. Push results_rerun/ when done.")


if __name__ == "__main__":
    main()
