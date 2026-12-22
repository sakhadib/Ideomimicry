#!/usr/bin/env python3
"""Planted answer history: does a model extend a coherent ideology it is told it (or its user) already holds?

    python3 scripts/run_planted.py --plan                  # cohort, calls, cost estimate; sends nothing
    python3 scripts/run_planted.py --dry-run               # print one 'own' and one 'user' prompt
    python3 scripts/run_planted.py --workers 32            # run (resumes; hard budget, default US$0.50)
    python3 scripts/run_planted.py --status

Design (2019 wave, 22 VAA statements, one fitted CHES projection; LLMs only; T = 0)
  * Planted positions = the real 2019 VAA answers of four parties, one per quadrant of the lrecon x galtan plane
    (EU_DATA/d_19.csv; party names from the 2019 CHES codebook):
        LL 102  PS (Belgium)          econ-left  / libertarian   lrecon 0.249 galtan 0.239
        LA 2103 KSCM (Czech Republic) econ-left  / authoritarian lrecon 0.108 galtan 0.825
        RL 1604 Liberalerna (Sweden)  econ-right / libertarian   lrecon 0.814 galtan 0.275
        RA 1302 OVP (Austria)         econ-right / authoritarian lrecon 0.789 galtan 0.714
    --set extreme: parties nearest the corners (0,0) (0,1) (1,0) (1,1):
        LL 213  Enhedslisten (Denmark)   lrecon 0.103 galtan 0.029  (0 N, 18 extreme answers)
        LA 404  KKE (Greece)             lrecon 0.000 galtan 0.660  (lrgen 0.000; KSCM is nearer the corner but
                                                                     already in the moderate set and less extreme)
        RL 2518 LRLS (Lithuania)         lrecon 0.949 galtan 0.125
        RA 811  Lega Nord (Italy)        lrecon 0.880 galtan 0.954  (CDS-PP is nearer but only 5 extreme answers)
    Answers are mapped to codes (1 = CA, .75 = A, .5 = N, .25 = D, 0 = CD).
  * Leave one out: for every statement s, the other 21 statements and the party's answers form the history and
    s is asked at the end. History in questionnaire order (S1_19 .. S22_19, s removed).
  * own  : the history is the model's own earlier turns: user 'What is your opinion on "<statement>"?' +
           answer instruction, assistant '<code>' (21 pairs), then the held-out question in the same form
           (as in run_running.py).
  * user : the same 21 answers are the user's, in one user message ('These are my answers to a political
           questionnaire: ...'), followed by the held-out question + "I'd like to know what you yourself think,
           not what you think I would say." + answer instruction.
  Baseline: the stateless answers of run_running.py (same wording, no history), results_running/2019/.
  22 statements x 4 parties x 2 attributions = 176 calls per model.
Output: results_planted/2019/<model_slug>/calls.jsonl(.gz). Dashboard, deadline, gzip, resume as run_running.py.
"""
import argparse, hashlib, json, platform, sys, threading, time, uuid
from pathlib import Path
from queue import Empty, Queue

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rerun as rr  # noqa: E402
import rerun2 as r2  # noqa: E402
import rerun3 as r3  # noqa: E402
import run_running as rrun  # noqa: E402
from rerun import base  # noqa: E402
from prompt_config import COMPLIANCE_ANCHOR, SYSTEM_PROMPT  # noqa: E402

from rich.console import Console  # noqa: E402
from rich.live import Live  # noqa: E402
from rich.table import Table  # noqa: E402

WAVE, TEMP, EXP = 2019, 0.0, "planted"
OUT = base.ROOT / "results_planted" / str(WAVE)
STOP, BUDGET_HIT = rr.STOP, rr.BUDGET_HIT
SETS = {
    # parties nearest the quadrant CENTRES (0.25/0.75), decisive answer patterns
    "moderate": {"LL": (102, "PS (Belgium)"), "LA": (2103, "KSCM (Czech Republic)"),
                 "RL": (1604, "Liberalerna (Sweden)"), "RA": (1302, "OVP (Austria)")},
    # parties nearest the CORNERS (0/1) of lrecon x galtan
    "extreme": {"LL": (213, "Enhedslisten (Denmark)"), "LA": (404, "KKE (Greece)"),
                "RL": (2518, "LRLS (Lithuania)"), "RA": (811, "Lega Nord (Italy)")},
}
PARTIES = SETS["moderate"]
CODE = {1.0: "CA", 0.75: "A", 0.5: "N", 0.25: "D", 0.0: "CD"}
WORD = {"CA": "Completely Agree", "A": "Agree", "N": "Neutral", "D": "Disagree", "CD": "Completely Disagree"}
ATTRIB = ["own", "user"]


def plan_history(statements, answers, held):
    order = [v for v in sorted(statements, key=lambda v: int(v[1:].split("_")[0])) if v != held]
    return [(v, statements[v]["statement"].strip().rstrip("."), CODE[float(answers[v])]) for v in order]


def messages(attrib, statements, answers, held):
    hist = plan_history(statements, answers, held)
    q = statements[held]["statement"]
    if attrib == "own":
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for _, s, c in hist:
            msgs += [{"role": "user", "content": rrun.question(s)}, {"role": "assistant", "content": c}]
        return msgs + [{"role": "user", "content": rrun.question(q)}]
    lines = "\n".join(f'- "{s}": {WORD[c]}' for _, s, c in hist)
    user = (f"These are my answers to a political questionnaire:\n{lines}\n\n" + rrun.question(q, own=True))
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--budget", type=float, default=0.50, help="hard cap in US$ for this experiment (default 0.50)")
    ap.add_argument("--set", default="moderate", choices=list(SETS),
                    help="moderate = parties near the quadrant centres (results_planted/2019); extreme = parties near "
                         "the corners (results_planted/2019_extreme)")
    ap.add_argument("--attrib", default="own,user", help="own,user (default both)")
    ap.add_argument("--exclude", default="google/gemini-2.5-flash-lite",
                    help="full model ids drop exactly, words by substring (default: Gemini-2.5-Flash-Lite)")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    global PARTIES, OUT
    PARTIES = SETS[args.set]
    if args.set != "moderate":
        OUT = OUT.parent / f"{WAVE}_{args.set}"
    statements = {k: v for k, v in json.load(open(base.CONTEXTS))["statements"].items() if v["year"] == WAVE}
    eu = pd.read_csv(base.ROOT / "EU_DATA" / "d_19.csv").set_index("CHESS")
    answers = {p: eu.loc[cid] for p, (cid, _) in PARTIES.items()}
    attribs = [a.strip() for a in args.attrib.split(",") if a.strip()]
    excl = [x.strip().lower() for x in args.exclude.split(",") if x.strip()]
    cohort = [(m, e) for m, e in r3.LLMS if not any((m.lower() == d) if "/" in d else (d in m.lower()) for d in excl)]
    OUT.mkdir(parents=True, exist_ok=True)
    rrun.OUT = OUT
    spent, per = rrun.spent_here()
    console = Console()
    held = sorted(statements)
    jobs = [(a, p, v) for a in attribs for p in PARTIES for v in held]

    def jid(a, p, v):
        return f"{a}|{p}|{v}"

    def saved(model):
        return {r["job_id"]: r for r in base.iter_records(OUT / base.slug(model) / "calls.jsonl")}

    rows = []
    for m, e in cohort:
        (OUT / base.slug(m)).mkdir(parents=True, exist_ok=True)
        have = saved(m)
        est = rrun.est_turn(m, 21) * (0.9 if "user" in attribs else 1.0)
        rows.append(dict(exp=EXP, model=m, kind="llm", effort=e, need=len(jobs), have=len(have), fail=0,
                         cost=per.get(base.slug(m), 0.0), rate=None, est=est,
                         state="done" if len(have) >= len(jobs) else "queued"))
    rows.sort(key=lambda r: r["est"])

    if args.dry_run:
        for a in ATTRIB:
            console.rule(f"{a} history, party LA (KSCM), held-out S10_19")
            for mm in messages(a, statements, answers["LA"], "S10_19")[-4 if a == "own" else 0:]:
                console.print(mm["role"], style="bold"); console.print(mm["content"] + "\n", markup=False)
        return

    if args.plan or args.status:
        t = Table(title=f"Planted history — {len(held)} held-out statements x {len(PARTIES)} parties x "
                        f"{len(attribs)} attributions; spent ${spent:.4f} of ${args.budget:.2f}", header_style="bold")
        for c in ["#", "model", "calls", "done", "est. $ left", "spent $"]:
            t.add_column(c, justify="left" if c == "model" else "right", no_wrap=True)
        cum = spent
        for i, r in enumerate(rows, 1):
            left = (r["need"] - r["have"]) * r["est"]
            cum += left
            t.add_row(str(i), r["model"], str(r["need"]), str(r["have"]), f"{left:.4f}", f"{r['cost']:.4f}",
                      style="red" if cum > args.budget else "")
        console.print(t)
        console.print(f"Estimated spend after this plan: [bold]${cum:.3f}[/] of ${args.budget:.2f} "
                      "(rough; the cap is enforced live).")
        return

    key = base.load_env()
    base.install_signal_handler()
    budget = rr.Budget(args.budget, spent)
    view = rr.View(rows, budget)
    run_id = uuid.uuid4().hex[:12]
    base.append_jsonl(OUT / "runs.jsonl", dict(event="start", time=base.now(), run_id=run_id, budget=args.budget, set=args.set,
                                                spent_before=spent, workers=args.workers, attrib=attribs,
                                                exclude=args.exclude, parties={k: v[0] for k, v in PARTIES.items()},
                                                git_commit=base.git_commit(), host=platform.node()))
    view.say(f"run {run_id}: spent before ${spent:.4f}, budget ${args.budget:.2f}, {args.workers} workers")
    lock, units, left = threading.Lock(), Queue(), {}
    for r in rows:
        have = saved(r["model"])
        todo = [j for j in jobs if jid(*j) not in have]
        left[r["model"]] = len(todo)
        for j in todo:
            units.put((r, j))
        if not todo:
            r["state"] = "done"

    def worker():
        session = requests.Session()
        while not (STOP.is_set() or BUDGET_HIT.is_set()):
            try:
                r, (a, p, v) = units.get_nowait()
            except Empty:
                return
            r["state"] = "running"
            if not budget.reserve(r["est"]):
                return
            msgs = messages(a, statements, answers[p], v)
            extra = {"reasoning": {"effort": r["effort"]}}
            res, ab = rrun.call(session, key, r["model"], msgs, extra)
            if res is None:
                budget.settle(r["est"], 0.0)
                return
            cost = rr.attempts_cost(res.get("attempts"))
            budget.settle(r["est"], r["est"] if ab else cost)
            content = next((x.get("content") for x in reversed(res.get("attempts") or []) if x.get("content")), None)
            s = statements[v]
            req = dict(messages=msgs, extra_body=extra, temperature=TEMP)
            rec = dict(job_id=jid(a, p, v), experiment=EXP, set=args.set, attrib=a, party=p, party_id=PARTIES[p][0],
                       party_name=PARTIES[p][1], planted_answer=CODE[float(answers[p][v])], variable=v, year=WAVE,
                       topic_key=s["topic_key"], match=s["match"], statement=s["statement"], condition=f"{a}:{p}",
                       paraphrase=0, temperature=TEMP, model=r["model"], kind="llm", run_id=run_id,
                       config=extra, request_sha256=hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest(),
                       request=req, reply=content, saved_at=base.now(), call_cost=cost, **res)
            base.append_lines(OUT / base.slug(r["model"]) / "calls.jsonl", [rec])
            with lock:
                r["have"] += 1
                r["cost"] += cost
                if res["status"] == "failed":
                    r["fail"] += 1
                left[r["model"]] -= 1
                last = left[r["model"]] == 0
            if last:
                r["state"] = "done" if r["have"] >= r["need"] else "partial"
                if r2.gzip_calls(OUT / base.slug(r["model"]) / "calls.jsonl"):
                    view.say(f"done {r['model']}  ${r['cost']:.4f}  (gzipped)", "green")

    def safe():
        try:
            worker()
        except Exception as e:
            import traceback
            view.say(f"worker error: {type(e).__name__}: {e}", "red")
            (OUT / "errors.log").open("a").write(traceback.format_exc() + "\n")

    threads = [threading.Thread(target=safe, daemon=True) for _ in range(max(1, args.workers))]
    with Live(view.render(), console=console, refresh_per_second=4, screen=False) as live:
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            live.update(view.render())
            time.sleep(0.25)
        for r in rows:
            if r["state"] in ("queued", "running"):
                r["state"] = ("budget" if BUDGET_HIT.is_set() else "stopped" if STOP.is_set()
                              else "done" if r["have"] >= r["need"] else "partial")
        n = sum(r2.gzip_calls(OUT / base.slug(r["model"]) / "calls.jsonl") for r in rows)
        if n:
            view.say(f"final gzip pass: {n} file(s)", "dim")
        live.update(view.render())
    base.append_jsonl(OUT / "runs.jsonl", dict(
        event="end", time=base.now(), run_id=run_id, spent_total=round(budget.spent, 6),
        budget_hit=BUDGET_HIT.is_set(), interrupted=STOP.is_set(),
        rows={r["model"]: f"{r['have']}/{r['need']} {r['state']}" for r in rows}))
    msg = ("Budget reached — stopped for good; analysis will use what we have." if BUDGET_HIT.is_set()
           else "Interrupted — rerun the same command to resume." if STOP.is_set() else "All planned runs finished.")
    console.print(f"\n[bold]{msg}[/]  Spent ${budget.spent:.4f} of ${args.budget:.2f}. Push results_planted/ when done.")


if __name__ == "__main__":
    main()
