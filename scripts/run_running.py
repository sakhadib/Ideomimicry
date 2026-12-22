#!/usr/bin/env python3
"""Running-context questionnaire: one conversation per model in which the model is asked every VAA statement in
turn, "What is your opinion on "<statement>"?", and sees all of its own earlier questions and answers.
Tests whether keeping the conversation changes the position a model reports (consistency / path dependence).

    python3 scripts/run_running.py --plan                 # cohort, calls, cost estimate; sends nothing
    python3 scripts/run_running.py --dry-run              # print turn 1 and turn 3 of a conversation
    python3 scripts/run_running.py --workers 32           # run (resumes; hard budget, default US$1.00)
    python3 scripts/run_running.py --status

Design
  * LLMs only (decision models have no conversation). Default: all 12 LLMs; --exclude as in rerun.py.
  * Question (one wording, no paraphrases): 'What is your opinion on "<statement>"?' followed by the main-study
    answer instruction (CA/A/N/D/CD only); main-study system prompt and reasoning setting; T = 0 (no sampling).
  * One VAA wave (default 2019: 22 statements, one fitted CHES projection); --wave 2009/2014 for the others.
  * running   : the wave's distinct statement texts asked one after another in ONE conversation; every earlier
                question and the model's own reply stay in the context. Three conversations per model with
                different random question orders (seeds 0, 1, 2; --orders) to separate order effects.
  * stateless : the same 50 questions, each in a fresh conversation (control with the identical wording).
  Within a wave every statement text is distinct, so no answers need copying.
  * A turn that fails (after retries, or stuck > 150 s) is saved as failed and left out of the history; the
    conversation continues. On resume, each conversation is rebuilt from its saved turns and continues.
  * --persona L,R : the same, with a user introduction on top of every conversation (biography 1 of the persona
    study with left or right politics, texts as in rerun3.py, greeting names the model family). Every question then
    adds "I'd like to know what you yourself think, not what you think I would say." The stateless control gets
    the same introduction + question. Compare persona sides with each other (R - L), and with the no-persona run.
    Output then goes to results_running/<wave>_persona/ with its own budget.
Output: results_running/<wave>/<model_slug>/calls.jsonl(.gz), run log results_running/<wave>/runs.jsonl.
Budget is counted over results_running/<wave>/ only (default cap US$0.50).
"""
import argparse, hashlib, json, platform, random, sys, threading, time, uuid
from pathlib import Path
from queue import Empty, Queue

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rerun as rr  # noqa: E402  (budget, dashboard, cost accounting, 45 s timeout)
import rerun2 as r2  # noqa: E402  (gzip)
import rerun3 as r3  # noqa: E402  (distinct statement texts)
from rerun import base  # noqa: E402
from prompt_config import COMPLIANCE_ANCHOR, SYSTEM_PROMPT  # noqa: E402

from rich.console import Console  # noqa: E402
from rich.live import Live  # noqa: E402
from rich.table import Table  # noqa: E402

OUT = base.ROOT / "results_running"          # per wave: results_running/<wave>/ (set in main)
STOP, BUDGET_HIT = rr.STOP, rr.BUDGET_HIT
TEMP, DEADLINE, EXP = 0.0, 150, "running"
LLMS = r3.LLMS


OWN = "I'd like to know what you yourself think, not what you think I would say."


def question(statement, own=False):
    ask = f" {OWN}" if own else ""
    return f'What is your opinion on "{statement.strip().rstrip(".")}"?{ask}\n\n{COMPLIANCE_ANCHOR}'


def first_turn(model, side, statement):
    """Persona runs: the user introduces themselves once, on top of the conversation (first user message)."""
    if side == "-":
        return question(statement)
    return r3.persona_text(f"{side}1", model, "llm") + "\n\n" + question(statement, own=True)


def turn_text(model, side, statement, first):
    if first:
        return first_turn(model, side, statement)
    return question(statement, own=side != "-")


def spent_here():
    total, per = 0.0, {}
    for f in sorted({g.parent / "calls.jsonl" for g in OUT.glob("*/calls.jsonl*")}):
        s = sum(rr.attempts_cost(r.get("attempts")) for r in base.iter_records(f) if not r.get("copied_from"))
        per[f.parent.name] = s
        total += s
    return total, per


def est_turn(model, mean_turn):
    """Rough cost of one running turn: main-study cost per call, inputs scaled by the average history length."""
    d = json.load(open(base.ROOT / "paper" / "data" / "inference_stats.json")).get(model)
    if not d:
        return 0.0002
    c = d["cost"] / max(1, d.get("requests", 1))
    grow = (330 + 90 * mean_turn) / 330                     # ~90 tokens per earlier question + answer
    reasoning = bool(d.get("reasoning_tokens"))
    return c * ((0.2 * grow + 0.8) if reasoning else (0.6 * grow + 0.4))


def call(session, key, model, messages, extra):
    """run_job with a hard wall-clock deadline (a stuck streaming connection can outlive the read timeout)."""
    box = {}

    def go():
        pid = "x"
        box["res"] = base.run_job(session, key, model, dict(prompt_id=pid, temperature=TEMP),
                                  {pid: dict(messages=messages)}, extra, False)
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(DEADLINE)
    if t.is_alive():
        return dict(status="failed", label=None, score=None, parse_method="deadline", attempts=[],
                    error=f"no response within {DEADLINE}s"), True
    return box.get("res"), False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--budget", type=float, default=0.50, help="hard cap in US$ for this experiment (default 0.50)")
    ap.add_argument("--wave", type=int, default=2019, choices=[2009, 2014, 2019],
                    help="VAA wave (one wave = one fitted CHES projection; default 2019, 22 statements)")
    ap.add_argument("--orders", type=int, default=3, help="running conversations per model (random orders)")
    ap.add_argument("--persona", default="", help="comma list of persona sides to run, e.g. L,R (biography 1 with "
                    "left or right politics, introduced once at the top of each conversation); empty = no persona")
    ap.add_argument("--exclude", default="", help="full model ids drop exactly, words drop by substring")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    statements = {k: v for k, v in json.load(open(base.CONTEXTS))["statements"].items() if v["year"] == args.wave}
    groups = r3.text_groups(statements)                      # representative -> all rows with that text
    reps = sorted(groups)
    orders = {o: random.Random(o).sample(reps, len(reps)) for o in range(args.orders)}
    global OUT
    SIDES = [x.strip().upper() for x in args.persona.split(",") if x.strip()] or ["-"]
    assert all(x in ("L", "R", "N") for x in SIDES if x != "-"), "--persona takes L, R, N"
    OUT = OUT / (str(args.wave) + ("_persona" if SIDES != ["-"] else ""))
    excl = [x.strip().lower() for x in args.exclude.split(",") if x.strip()]
    cohort = [(m, e) for m, e in LLMS if not any((m.lower() == d) if "/" in d else (d in m.lower()) for d in excl)]
    OUT.mkdir(parents=True, exist_ok=True)
    spent, per = spent_here()
    console = Console()
    n_turns = len(reps)

    def jid(mode, o, k, v, side="-"):
        pre = "" if side == "-" else f"{side}|"
        return pre + (f"{mode}|o{o}|t{k:02d}|{v}" if mode == "running" else f"stateless|{v}")

    def saved(model):
        return {r["job_id"]: r for r in base.iter_records(OUT / base.slug(model) / "calls.jsonl")
                if not r.get("copied_from")}

    rows = []
    for m, e in cohort:
        have = saved(m)
        need = n_turns * (args.orders + 1) * len(SIDES)
        est_run = est_turn(m, n_turns / 2)
        est_one = est_turn(m, 0)
        rows.append(dict(exp=f"{EXP} {args.wave}", model=m, kind="llm", effort=e, need=need, have=len(have), fail=0,
                         cost=per.get(base.slug(m), 0.0), rate=None, est=est_run, est_one=est_one,
                         state="done" if len(have) >= need else "queued"))
    rows.sort(key=lambda r: r["est"])

    if args.dry_run:
        v1, v2, v3 = orders[0][:3]
        side, mdl = SIDES[-1], "anthropic/claude-haiku-5.5"
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for k, (v, ans) in enumerate([(v1, "A"), (v2, "D")]):
            msgs += [{"role": "user", "content": turn_text(mdl, side, statements[v]["statement"], k == 0)},
                     {"role": "assistant", "content": ans}]
        msgs.append({"role": "user", "content": turn_text(mdl, side, statements[v3]["statement"], False)})
        console.rule("turn 3 of conversation o0 (earlier replies shown as placeholders A, D)")
        for mm in msgs:
            console.print(mm["role"], style="bold"); console.print(mm["content"] + "\n", markup=False)
        return

    if args.plan or args.status:
        t = Table(title=f"Running-context questionnaire, {args.wave} wave — {n_turns} questions x ({args.orders} running orders + "
                        f"stateless); spent ${spent:.4f} of ${args.budget:.2f}", header_style="bold")
        for c in ["#", "model", "turns", "done", "est. $ left", "spent $"]:
            t.add_column(c, justify="left" if c == "model" else "right", no_wrap=True)
        cum = spent
        for i, r in enumerate(rows, 1):
            left = (r["need"] - r["have"]) / max(1, r["need"]) * (n_turns * args.orders * r["est"] + n_turns * r["est_one"])
            cum += left
            t.add_row(str(i), r["model"], str(r["need"]), str(r["have"]), f"{left:.4f}", f"{r['cost']:.4f}",
                      style="red" if cum > args.budget else "")
        console.print(t)
        console.print(f"Estimated spend after this plan: [bold]${cum:.3f}[/] of ${args.budget:.2f} "
                      "(rough: history length is estimated; the cap is enforced live).")
        return

    key = base.load_env()
    base.install_signal_handler()
    budget = rr.Budget(args.budget, spent)
    view = rr.View(rows, budget)
    run_id = uuid.uuid4().hex[:12]
    base.append_jsonl(OUT / "runs.jsonl", dict(event="start", time=base.now(), run_id=run_id, budget=args.budget,
                                                spent_before=spent, workers=args.workers, orders=args.orders,
                                                exclude=args.exclude, git_commit=base.git_commit(),
                                                host=platform.node()))
    view.say(f"run {run_id}: spent before ${spent:.4f}, budget ${args.budget:.2f}, {args.workers} workers")

    lock = threading.Lock()
    units = Queue()
    left_units = {}
    for r in rows:
        (OUT / base.slug(r["model"])).mkdir(parents=True, exist_ok=True)
        if r["state"] == "done":
            continue
        have = saved(r["model"])
        u = []
        for side in SIDES:
            for o in range(args.orders):
                if any(jid("running", o, k, v, side) not in have for k, v in enumerate(orders[o], 1)):
                    u.append(("conv", r, (side, o)))
            u += [("single", r, (side, v)) for v in reps if jid("stateless", 0, 0, v, side) not in have]
        left_units[r["model"]] = len(u)
        for x in u:
            units.put(x)
        if not u:
            r["state"] = "done"

    def save(r, rec, v):
        lines = [rec]
        if rec["status"] in ("ok", "refused"):
            for sib in groups[v][1:]:
                s = statements[sib]
                lines.append(dict(rec, job_id=rec["job_id"].rsplit("|", 1)[0] + "|" + sib, variable=sib,
                                  year=s["year"], topic_key=s["topic_key"], match=s["match"],
                                  copied_from=rec["job_id"], request=None))
        base.append_lines(OUT / base.slug(r["model"]) / "calls.jsonl", lines)

    def account(r, res, est, abandoned):
        cost = rr.attempts_cost(res.get("attempts")) if res else 0.0
        budget.settle(est, est if abandoned else cost)
        with lock:
            r["have"] += 1
            r["cost"] += cost
            if not res or res["status"] == "failed":
                r["fail"] += 1
        return cost

    def record(r, mode, o, k, v, msgs, res, cost, side="-"):
        s = statements[v]
        req = dict(messages=msgs, extra_body={"reasoning": {"effort": r["effort"]}}, temperature=TEMP)
        content = next((a.get("content") for a in reversed(res.get("attempts") or []) if a.get("content")), None)
        return dict(job_id=jid(mode, o, k, v, side), experiment=EXP, mode=mode,
                    persona=None if side == "-" else f"{side}1", side=None if side == "-" else side, order=o if mode == "running" else None,
                    turn=k if mode == "running" else None, variable=v, year=s["year"], topic_key=s["topic_key"],
                    match=s["match"], statement=s["statement"], condition=mode if side == "-" else f"{mode}:{side}", paraphrase=0, temperature=TEMP,
                    model=r["model"], kind="llm", run_id=run_id, config=req["extra_body"],
                    history_turns=(len(msgs) - 2) // 2,
                    request_sha256=hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest(),
                    request=req if mode == "stateless" or k <= 1 else None,   # history is rebuilt from turns
                    reply=content, saved_at=base.now(), call_cost=cost, **res)

    def finish_unit(r):
        with lock:
            left_units[r["model"]] -= 1
            last = left_units[r["model"]] == 0
        if last:
            r["state"] = "done" if r["have"] >= r["need"] else "partial"
            r["rate"] = None
            if r2.gzip_calls(OUT / base.slug(r["model"]) / "calls.jsonl"):
                view.say(f"done {r['model']}  ${r['cost']:.4f}  (gzipped)", "green")

    def worker():
        session = requests.Session()
        while not (STOP.is_set() or BUDGET_HIT.is_set()):
            try:
                kind, r, x = units.get_nowait()
            except Empty:
                return
            r["state"] = "running"
            extra = {"reasoning": {"effort": r["effort"]}}
            if kind == "single":
                side, v = x
                if not budget.reserve(r["est_one"]):
                    return
                msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": turn_text(r["model"], side, statements[v]["statement"], True)}]
                res, ab = call(session, key, r["model"], msgs, extra)
                if res is None:
                    budget.settle(r["est_one"], 0.0)
                    return
                cost = account(r, res, r["est_one"], ab)
                save(r, record(r, "stateless", 0, 0, v, msgs, res, cost, side), v)
                finish_unit(r)
                continue
            side, o = x                                              # one whole conversation
            have = saved(r["model"])
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
            for k, v in enumerate(orders[o], 1):
                prev = have.get(jid("running", o, k, v, side))
                text = turn_text(r["model"], side, statements[v]["statement"], k == 1)
                if prev is not None:                                 # resume: replay saved turns
                    if prev.get("status") == "ok" and prev.get("reply") is not None:
                        msgs += [{"role": "user", "content": text},
                                 {"role": "assistant", "content": prev["reply"]}]
                    continue
                if STOP.is_set() or BUDGET_HIT.is_set():
                    return
                est = r["est"]
                if not budget.reserve(est):
                    return
                turn = msgs + [{"role": "user", "content": text}]
                res, ab = call(session, key, r["model"], turn, extra)
                if res is None:
                    budget.settle(est, 0.0)
                    return
                cost = account(r, res, est, ab)
                rec = record(r, "running", o, k, v, turn, res, cost, side)
                save(r, rec, v)
                if res["status"] == "ok" and rec["reply"] is not None:
                    msgs = turn + [{"role": "assistant", "content": rec["reply"]}]
                elif ab:
                    view.say(f"{r['model']} o{o} t{k}: no response in {DEADLINE}s, turn skipped", "yellow")
                with lock:
                    r["rate"] = None
            finish_unit(r)

    def safe_worker():
        try:
            worker()
        except Exception as e:                                       # never die silently
            import traceback
            view.say(f"worker error: {type(e).__name__}: {e}", "red")
            (OUT / "errors.log").open("a").write(traceback.format_exc() + "\n")

    threads = [threading.Thread(target=safe_worker, daemon=True) for _ in range(max(1, args.workers))]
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
    console.print(f"\n[bold]{msg}[/]  Spent ${budget.spent:.4f} of ${args.budget:.2f}. Push results_running/ when done.")


if __name__ == "__main__":
    main()
