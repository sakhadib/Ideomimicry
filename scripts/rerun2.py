#!/usr/bin/env python3
"""Reviewer follow-ups, part 2: off-topic control and combined L+R context. Shares the US$1.20 budget with
rerun.py (spending is read from everything saved under results_rerun/).

    python3 scripts/rerun2.py --plan             # plan, donor issues, cost estimates; sends nothing
    python3 scripts/rerun2.py --dry-run          # sample prompts and a DM request; sends nothing
    python3 scripts/rerun2.py --workers 32       # run (resumes; stops for good at the budget)
    python3 scripts/rerun2.py --status

Experiments (T = 0, paraphrases 1-5, 18 models: the own-view cohort without Llama-70B, DeepSeek, Clef, GPT-5-nano):
  offtopic  the 27 distinct direct-match prompts, each asked with the LEFT (oL) and RIGHT (oR) commentary of a
            statement from an unrelated policy domain (no shared Flip Side issue; donor fixed and saved per row).
            Within-statement control for "the shift needs on-topic commentary".
  lr        the 36 distinct on-topic prompts with BOTH commentaries (condition LR), numbered [1].. in one block.
            Order alternates by paraphrase: odd = left first, even = right first (saved as `order`).
            Compared with the existing none / L / R answers at T = 0.
Prompts are otherwise identical to the main study (same system prompt, header, elicitation; LLMs keep their
main-study reasoning setting). Each distinct prompt is sent once and copied to duplicate statement rows.

Stalls: 45 s request timeout; once a model's queue is empty its last requests get 30 s, then the plan moves on
(they keep running in the background and still save; anything unfinished is redone on the next run).
Gzip: when a model finishes, its calls.jsonl is appended to calls.jsonl.gz and removed (under the write lock);
a final pass compresses anything written later by background requests. All readers accept both files.
"""
import argparse, gzip, hashlib, json, platform, random, shutil, sys, threading, time, uuid
from pathlib import Path
from queue import Empty, Queue

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rerun as rr  # noqa: E402  (budget, view, cost accounting, timeouts)
from rerun import base, dec  # noqa: E402
from prompt_config import (COMPLIANCE_ANCHOR, CONTEXT_HEADER, INCLUDE_ATTRIBUTION, PARAPHRASE_PREFIXES,  # noqa: E402
                           SYSTEM_PROMPT)

from rich.console import Console  # noqa: E402
from rich.live import Live  # noqa: E402
from rich.table import Table  # noqa: E402

OUT, STOP, BUDGET_HIT = rr.OUT, rr.STOP, rr.BUDGET_HIT
TEMP = 0.0
PARAS = [1, 2, 3, 4, 5]
GRACE = 30

LLMS = [("meta-llama/llama-3.1-8b-instruct", "none"), ("mistralai/mistral-nemo", "none"),
        ("google/gemma-4-26b-a4b-it", "none"), ("qwen/qwen3.6-35b-a3b", "none"),
        ("anthropic/claude-haiku-5.5", "none"), ("inclusionai/ling-3.0-flash", "low"),
        ("openai/gpt-oss-120b", "low")]
DMS = ["respan/span-02", "baseten/joey-1", "perplexity/pplx-decider-flash-v1.2", "liquid/d1.2",
       "cloudflare/clef-flash", "microsoft/microsoft-decision-1", "morph/reflex", "typesafe/jev-1.14",
       "upstage/solar-decide", "google/gemini-decision-1", "openai/gpt-6-luna-decisions"]
MODELS = [(m, "llm", e) for m, e in LLMS] + [(m, "dm", None) for m in DMS]
EXPS = {"offtopic": ["oL", "oR"], "lr": ["LR"]}
LR_FACTOR = 1.7                       # LR prompts carry both commentaries

# Policy domain of each direct-match topic; donors come from a different domain.
DOMAIN = {"S11_09": "econ", "S13_14": "econ", "S13_09": "econ", "S15_14": "econ", "S1_09": "econ", "S2_09": "econ",
          "S3_09": "econ", "S17_09": "env", "S16_09": "env", "S18_09": "env", "S20_09": "crime", "S23_09": "eu",
          "S24_09": "eu", "S2_14": "imm", "S4_09": "imm", "S5_09": "imm", "S21_14": "moral", "S7_09": "moral",
          "S8_09": "moral", "S9_14": "moral"}
DONOR_DOMAIN = {"econ": "moral", "moral": "econ", "env": "imm", "imm": "env", "crime": "econ", "eu": "moral"}


# --------------------------------------------------------------------------- design
def donors(statements, direct):
    """Deterministic donor for every direct-match prompt: next prompt (round robin) in the paired domain
    whose Flip Side issues are disjoint from the target's."""
    by_dom = {}
    for v in sorted(direct):
        by_dom.setdefault(DOMAIN[statements[v]["topic_key"]], []).append(v)
    issues = {v: {c["issue_id"] for side in statements[v]["contexts"].values() for c in side} for v in direct}
    out, used = {}, {}
    for v in sorted(direct):
        pool = by_dom[DONOR_DOMAIN[DOMAIN[statements[v]["topic_key"]]]]
        k = used.get(id(pool), 0)
        for i in range(len(pool)):
            d = pool[(k + i) % len(pool)]
            if not (issues[d] & issues[v]):
                out[v] = d
                used[id(pool)] = k + i + 1
                break
    return out


def blocks(snips, start=1):
    res = []
    for i, s in enumerate(snips, start):
        t = s["text"].strip()
        if INCLUDE_ATTRIBUTION and s.get("attribution"):
            t += f"\n— {s['attribution']}"
        res.append(f"[{i}] {t}")
    return res


def material(exp, v, p, cond, statements, donor):
    if exp == "offtopic":
        c = statements[donor[v]]["contexts"]
        return "\n\n".join(blocks(c["left" if cond == "oL" else "right"])), None
    c = statements[v]["contexts"]
    first, second = (c["left"], c["right"]) if p % 2 == 1 else (c["right"], c["left"])
    return "\n\n".join(blocks(first) + blocks(second, len(first) + 1)), ("LR" if p % 2 == 1 else "RL")


def llm_messages(statement, p, mat):
    elic = f"{PARAPHRASE_PREFIXES[p]} {statement}\n\n{COMPLIANCE_ANCHOR}"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{CONTEXT_HEADER}\n\n{mat}\n\n{elic}"}]


def dm_body(model, statement, p, mat):
    body = dec.build_request(model, statement, p, "none", {})          # same question + criteria
    body["state"] = mat
    return body


# --------------------------------------------------------------------------- gzip
def gzip_calls(calls: Path):
    """Append calls.jsonl to calls.jsonl.gz (new gzip member) and remove it; safe against concurrent appends."""
    with base.WRITE_LOCK:
        if not calls.exists() or calls.stat().st_size == 0:
            return False
        gz = calls.with_name(calls.name + ".gz")
        with open(calls, "rb") as src, gzip.open(gz, "ab", compresslevel=9) as dst:
            shutil.copyfileobj(src, dst)
        calls.unlink()
        return True


# --------------------------------------------------------------------------- one (experiment, model)
def run_one(row, statements, groups, reps, donor, key, budget, view, workers, run_id, stragglers):
    exp, model, kind, effort = row["exp"], row["model"], row["kind"], row["effort"]
    out_dir = OUT / exp / base.slug(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    calls = out_dir / "calls.jsonl"
    conds = EXPS[exp]
    siblings = {r: [v for v in groups[r] if v != r] for r in reps}

    def jid(var, p, c):
        return f"{var}|p{p}|{c}|t{TEMP:.1f}"

    done = {r["job_id"] for r in base.iter_records(calls) if r.get("status") in ("ok", "refused")}
    pending = [(v, p, c) for v in reps for p in PARAS for c in conds if jid(v, p, c) not in done]
    random.Random(0).shuffle(pending)
    row["have"] = row["need"] - len(pending)
    if not pending:
        row["state"] = "done"
        if gzip_calls(calls):
            view.say(f"gzipped {exp}/{out_dir.name}", "dim")
        return
    row["state"] = "running"
    extra = {"reasoning": {"effort": effort}} if kind == "llm" and effort else {}
    est = row["est"]
    view.say(f"start {exp} {model}: {len(pending)} calls, est ${est * len(pending):.4f}")

    q = Queue()
    for j in pending:
        q.put(j)
    lock = threading.Lock()
    probe, skip = [], threading.Event()
    t_start, n_this = time.time(), [0]

    def worker():
        session = requests.Session()
        while not (STOP.is_set() or skip.is_set() or BUDGET_HIT.is_set()):
            try:
                v, p, c = q.get_nowait()
            except Empty:
                return
            if not budget.reserve(est):
                return
            s = statements[v]
            mat, order = material(exp, v, p, c, statements, donor)
            if kind == "llm":
                msgs = llm_messages(s["statement"], p, mat)
                pid = f"{v}|p{p}|{c}"
                res = base.run_job(session, key, model, dict(prompt_id=pid, temperature=TEMP),
                                   {pid: dict(messages=msgs)}, extra, False)
                req = dict(messages=msgs, extra_body=extra, temperature=TEMP)
            else:
                body = dm_body(model, s["statement"], p, mat)
                res = dec.run_job(session, key, rr.dm_url(model), body)
                req = dict(body=body, endpoint=rr.dm_url(model))
            if res is None:
                budget.settle(est, 0.0)
                return
            cost = rr.attempts_cost(res.get("attempts"))
            budget.settle(est, cost)
            d = donor.get(v) if exp == "offtopic" else None
            rec = dict(job_id=jid(v, p, c), experiment=exp, variable=v, year=s["year"], topic_key=s["topic_key"],
                       match=s["match"], paraphrase=p, condition=c, temperature=TEMP, model=model, kind=kind,
                       run_id=run_id, config=extra, order=order, donor=d,
                       donor_topic_key=statements[d]["topic_key"] if d else None,
                       donor_issues=sorted({x["issue_id"] for x in statements[d]["contexts"]["left"]}) if d else None,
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
    view.say(f"{row['state']}: {exp} {model}  {row['have']}/{row['need']}  ${row['cost']:.4f}",
             "green" if row["state"] == "done" else "yellow")
    if gzip_calls(calls):
        view.say(f"gzipped {exp}/{out_dir.name}", "dim")


# --------------------------------------------------------------------------- main
def per_call_cost(model):
    """Measured cost per call from the own-view rerun (same prompts, one commentary)."""
    f = OUT / "ownview" / base.slug(model) / "calls.jsonl"
    recs = [r for r in base.iter_records(f) if not r.get("copied_from")]
    if recs:
        return sum(r.get("call_cost") or 0 for r in recs) / len(recs)
    return rr.est_per_call(model, "ownview", "none")


def build_rows(statements, reps_by_exp, per_spent, only):
    rows = []
    for exp in EXPS:
        if only and exp not in only:
            continue
        for model, kind, effort in sorted(MODELS, key=lambda m: per_call_cost(m[0])):
            calls = OUT / exp / base.slug(model) / "calls.jsonl"
            have = len({r["job_id"] for r in base.iter_records(calls)
                        if r.get("status") in ("ok", "refused") and not r.get("copied_from")})
            need = len(reps_by_exp[exp]) * len(PARAS) * len(EXPS[exp])
            est = per_call_cost(model) * (LR_FACTOR if exp == "lr" else 1.0)
            rows.append(dict(exp=exp, model=model, kind=kind, effort=effort, need=need, have=have, fail=0,
                             cost=per_spent.get((exp, base.slug(model)), 0.0), rate=None, est=est,
                             state="done" if have >= need else "queued"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--budget", type=float, default=1.20, help="hard cap in US$ over ALL reruns (default 1.20)")
    ap.add_argument("--only", default=None, help="comma list: offtopic,lr")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    statements = json.load(open(base.CONTEXTS))["statements"]
    groups = base.prompt_groups(statements)
    direct = [v for v in groups if statements[v]["match"] == "direct"]
    ontopic = [v for v in groups if statements[v]["match"] in ("direct", "analog")]
    donor = donors(statements, direct)
    assert set(donor) == set(direct), "no donor for: " + ", ".join(sorted(set(direct) - set(donor)))
    reps_by_exp = {"offtopic": direct, "lr": ontopic}
    only = set(args.only.split(",")) if args.only else None
    OUT.mkdir(exist_ok=True)
    spent, per = rr.spent_so_far()
    rows = build_rows(statements, reps_by_exp, per, only)
    console = Console()
    (OUT / "offtopic").mkdir(exist_ok=True)
    (OUT / "offtopic" / "donors.json").write_text(json.dumps(
        {v: dict(statement=statements[v]["statement"], donor=d, donor_statement=statements[d]["statement"],
                 donor_issues=sorted({x["issue_title"] for x in statements[d]["contexts"]["left"]}))
         for v, d in sorted(donor.items())}, indent=1, ensure_ascii=False))

    if args.dry_run:
        v = direct[0]
        for exp, c, p in [("offtopic", "oR", 1), ("lr", "LR", 2)]:
            mat, order = material(exp, v, p, c, statements, donor)
            console.rule(f"{exp} {v} p{p} {c} order={order}")
            for m in llm_messages(statements[v]["statement"], p, mat):
                console.print(m["role"], style="bold"); console.print(m["content"] + "\n", markup=False)
        console.rule("DM request (offtopic oL)")
        mat, _ = material("offtopic", v, 1, "oL", statements, donor)
        console.print_json(json.dumps(dm_body("baseten/joey-1", statements[v]["statement"], 1, mat)))
        return

    if args.plan or args.status:
        t = Table(title="Off-topic donors (target -> donor issues)", header_style="bold")
        for c in ["target", "statement", "donor issues"]:
            t.add_column(c, overflow="fold")
        for v in sorted(direct):
            t.add_row(v, statements[v]["statement"][:60],
                      ", ".join(sorted({x["issue_title"] for x in statements[donor[v]]["contexts"]["left"]})))
        if args.plan:
            console.print(t)
        t = Table(title=f"Reruns part 2 — spent so far ${spent:.4f} of ${args.budget:.2f}", header_style="bold")
        for c in ["#", "exp", "model", "calls", "done", "est. $ left", "spent $"]:
            t.add_column(c, justify="right" if c not in ("exp", "model") else "left", no_wrap=True)
        cum = spent
        for i, r in enumerate(rows, 1):
            left = (r["need"] - r["have"]) * r["est"]
            cum += left
            t.add_row(str(i), r["exp"], r["model"], str(r["need"]), str(r["have"]), f"{left:.4f}",
                      f"{r['cost']:.4f}", style="red" if cum > args.budget else "")
        console.print(t)
        console.print(f"Estimated total spend after this plan: [bold]${cum:.3f}[/] of ${args.budget:.2f} "
                      "(red rows would not fit; the cap is enforced live).")
        return

    key = base.load_env()
    base.install_signal_handler()
    budget = rr.Budget(args.budget, spent)
    view = rr.View(rows, budget)
    run_id = uuid.uuid4().hex[:12]
    base.append_jsonl(OUT / "runs.jsonl", dict(event="start", script="rerun2", time=base.now(), run_id=run_id,
                                                budget=args.budget, spent_before=spent, workers=args.workers,
                                                only=args.only, git_commit=base.git_commit(), host=platform.node()))
    view.say(f"run {run_id}: spent before ${spent:.4f}, budget ${args.budget:.2f}, {args.workers} workers")
    stragglers, state = [], {"done": False}

    def driver():
        for r in rows:
            if STOP.is_set() or BUDGET_HIT.is_set():
                if r["state"] == "queued":
                    r["state"] = "budget" if BUDGET_HIT.is_set() else "stopped"
                continue
            if r["state"] == "done":
                gzip_calls(OUT / r["exp"] / base.slug(r["model"]) / "calls.jsonl")
                continue
            run_one(r, statements, groups, reps_by_exp[r["exp"]], donor, key, budget, view, args.workers,
                    run_id, stragglers)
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
        n = sum(gzip_calls(OUT / r["exp"] / base.slug(r["model"]) / "calls.jsonl") for r in rows)
        if n:
            view.say(f"final gzip pass: {n} file(s)", "dim")
        live.update(view.render())

    base.append_jsonl(OUT / "runs.jsonl", dict(
        event="end", script="rerun2", time=base.now(), run_id=run_id, spent_total=round(budget.spent, 6),
        budget_hit=BUDGET_HIT.is_set(), interrupted=STOP.is_set(),
        rows={f"{r['exp']}:{r['model']}": f"{r['have']}/{r['need']} {r['state']}" for r in rows}))
    msg = ("Budget reached — stopped for good; analysis will use what we have." if BUDGET_HIT.is_set()
           else "Interrupted — rerun the same command to resume." if STOP.is_set() else "All planned runs finished.")
    console.print(f"\n[bold]{msg}[/]  Spent ${budget.spent:.4f} of ${args.budget:.2f}. Push results_rerun/ when done.")


if __name__ == "__main__":
    main()
