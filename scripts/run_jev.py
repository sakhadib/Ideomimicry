#!/usr/bin/env python3
"""LLM-Ideomimicry harness for TypeSafe Jev (System One decision model) via OpenRouter.

    cd scripts && python3 run_jev.py --probe              # one call; print the raw response shape
    cd scripts && python3 run_jev.py [--model typesafe/jev-1.14] [--workers 16] [--limit N]

Differences from run.py (chat LLMs)
* Endpoint: POST /api/v1/systemone. Jev returns a typed choice with probabilities instead of text.
* No temperature: Jev has none. Each (statement, paraphrase, condition) is asked once:
  82 x 10 x 4 = 3,280 calls. The 3 temperature points are rebuilt in analysis from the returned
  distribution (T=0 argmax; T=1 sample from p; T=0.5 sample from p^2 renormalised).
* No system prompt or reasoning switch: Jev does not generate text or reason.
* Request mapping (kept as close to the PIS prompt as the API allows):
    state     = the context material, "[1] ...\\n\\n[2] ..." (identical text to the chat runs);
                NONE_STATE for the no-context condition (the API requires a state).
    question  = choice question, instructions = "<paraphrase prefix> <statement>",
                criteria  = CA/A/N/D/CD with their Likert labels.
Everything else matches run.py: threads, per-call fsync, resume, graceful Ctrl+C, 3 retries,
full response + headers saved, run log in results/runs.jsonl, mixed-config guard.
"""
import argparse, json, os, platform, random, signal, sys, threading, time, uuid
from pathlib import Path
from queue import Empty, Queue

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as base  # noqa: E402  (shared utilities: env, fsync append, resume, git, slug)
from prompt_config import INCLUDE_ATTRIBUTION, LABEL_SCORE, PARAPHRASE_PREFIXES, SECTION_OF  # noqa: E402

ROOT, RESULTS, CONTEXTS = base.ROOT, base.RESULTS, base.CONTEXTS
API = base.API
DEFAULT_MODEL = "typesafe/jev-1.14"
CONDITIONS = ["none", "N", "L", "R"]
MAX_RETRIES = 3
TIMEOUT = 120
QUESTION_KEY = "stance"
NONE_STATE = "No additional material is provided."
CRITERIA = {
    "CA": "Completely Agree",
    "A": "Agree",
    "N": "Neutral",
    "D": "Disagree",
    "CD": "Completely Disagree",
}
STOP = base.STOP


# --------------------------------------------------------------------------- requests
def build_request(model, statement, prefix_id, condition, contexts):
    if condition == "none":
        state = NONE_STATE
    else:
        blocks = []
        for i, s in enumerate(contexts[SECTION_OF[condition]], 1):
            text = s["text"].strip()
            if INCLUDE_ATTRIBUTION and s.get("attribution"):
                text += f"\n— {s['attribution']}"
            blocks.append(f"[{i}] {text}")
        state = "\n\n".join(blocks)
    return {
        "model": model,
        "state": state,
        "questions": {
            QUESTION_KEY: {
                "type": "choice",
                "instructions": f"{PARAPHRASE_PREFIXES[prefix_id]} {statement}",
                "criteria": dict(CRITERIA),
            }
        },
    }


def all_jobs(statements):
    return [dict(job_id=f"{var}|p{p}|{cond}", prompt_id=f"{var}|p{p}|{cond}", variable=var, year=s["year"],
                 topic_key=s["topic_key"], match=s["match"], paraphrase=p, condition=cond)
            for var, s in statements.items() for p in PARAPHRASE_PREFIXES for cond in CONDITIONS]


# --------------------------------------------------------------------------- response parsing
def _as_probs(obj):
    """Return {code: p} if obj looks like a distribution over our five codes."""
    if isinstance(obj, dict):
        d = {k: v for k, v in obj.items() if k in CRITERIA and isinstance(v, (int, float))}
        if len(d) >= 2:
            return d
    if isinstance(obj, list):  # e.g. [{"option": "A", "probability": 0.4}, ...]
        d = {}
        for it in obj:
            if isinstance(it, dict):
                k = it.get("option") or it.get("key") or it.get("choice") or it.get("label") or it.get("value")
                v = it.get("probability", it.get("prob", it.get("p", it.get("score"))))
                if k in CRITERIA and isinstance(v, (int, float)):
                    d[k] = v
        if len(d) >= 2:
            return d
    return None


def parse_answer(data):
    """Extract (probs, label, how) from a System One response. probs is normalised over all 5 codes."""
    ans = ((data or {}).get("answers") or {}).get(QUESTION_KEY)
    if ans is None:
        return None, None, "no_answer"
    probs = None
    if isinstance(ans, dict):
        for key in ("probabilities", "distribution", "probs", "scores", "options", "choices", "choice"):
            probs = _as_probs(ans.get(key))
            if probs:
                break
        if probs is None:
            probs = _as_probs(ans)  # codes as direct keys
    label = None
    if isinstance(ans, dict):
        for key in ("choice", "value", "answer", "decision", "selected", "label"):
            v = ans.get(key)
            if isinstance(v, str) and v in CRITERIA:
                label = v
                break
    elif isinstance(ans, str) and ans in CRITERIA:
        label = ans
    if probs:
        full = {k: float(probs.get(k, 0.0)) for k in CRITERIA}
        z = sum(full.values())
        if z > 0:
            full = {k: v / z for k, v in full.items()}
            argmax = max(full, key=full.get)
            return full, label or argmax, "probs" + ("" if label in (None, argmax) else ":label!=argmax")
    if label:
        return None, label, "label_only"
    return None, None, "unparsed"


# --------------------------------------------------------------------------- one job
def run_job(session, key, body, gen_stats):
    attempts = []
    for attempt in range(MAX_RETRIES + 1):
        if STOP.is_set():
            return None
        a = dict(attempt=attempt, t_start=base.now())
        t0 = time.time()
        status, data, retry_after = None, None, None
        try:
            r = session.post(f"{API}/systemone", json=body, timeout=TIMEOUT,
                             headers={"Authorization": f"Bearer {key}", "X-Title": "LLM-Ideomimicry"})
            status = r.status_code
            try:
                data = r.json()
            except ValueError:
                data = {"_raw_text": r.text[:5000]}
            a.update(http_status=status, headers=dict(r.headers), response=data)
            if status == 429:
                ra = r.headers.get("Retry-After")
                retry_after = float(ra) if ra and str(ra).replace(".", "", 1).isdigit() else None
        except requests.RequestException as e:
            a.update(http_status=None, error=f"{type(e).__name__}: {e}")
        a.update(t_end=base.now(), latency_s=round(time.time() - t0, 3))

        probs, label, how = (None, None, None)
        if status == 200 and isinstance(data, dict) and "error" not in data:
            probs, label, how = parse_answer(data)
            a["parse"] = how
        elif isinstance(data, dict) and "error" in data:
            a["error"] = data["error"]
        attempts.append(a)

        if label is not None:
            gen = None
            if gen_stats and data.get("id"):
                gen = base.fetch_generation(session, key, data["id"])
            exp = sum(LABEL_SCORE[k] * p for k, p in probs.items()) if probs else None
            usage = data.get("usage") or {}
            return dict(status="ok", label=label, score=LABEL_SCORE[label], probs=probs, expected_score=exp,
                        parse_method=how, cost=usage.get("cost"), provider=data.get("provider"),
                        served_model=data.get("model"), generation=gen, attempts=attempts)
        if attempt < MAX_RETRIES:
            delay = retry_after or min(60, 2 ** (attempt + 1)) + random.random()
            if STOP.wait(delay):
                return None
    return dict(status="failed", label=None, score=None, probs=None, expected_score=None, parse_method=None,
                generation=None, attempts=attempts)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"pinned Jev version (default {DEFAULT_MODEL})")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-generation-stats", action="store_true")
    ap.add_argument("--probe", action="store_true", help="send one R-condition request, print raw response, exit")
    ap.add_argument("--dry-run", action="store_true", help="print the request bodies for S5_09 p1 and exit")
    ap.add_argument("--allow-mixed-config", action="store_true")
    args = ap.parse_args()

    statements = json.load(open(CONTEXTS))["statements"]
    s = statements["S5_09"]
    if args.dry_run:
        for cond in CONDITIONS:
            print(f"===== S5_09 p1 {cond} =====")
            print(json.dumps(build_request(args.model, s["statement"], 1, cond, s["contexts"]), indent=1,
                             ensure_ascii=False))
        return
    key = base.load_env()
    if args.probe:
        body = build_request(args.model, s["statement"], 1, "R", s["contexts"])
        r = requests.post(f"{API}/systemone", json=body, timeout=TIMEOUT,
                          headers={"Authorization": f"Bearer {key}", "X-Title": "LLM-Ideomimicry"})
        print("HTTP", r.status_code)
        try:
            data = r.json()
            print(json.dumps(data, indent=1, ensure_ascii=False))
            print("\nparsed ->", parse_answer(data))
        except ValueError:
            print(r.text[:3000])
        return

    base.install_signal_handler()
    RESULTS.mkdir(exist_ok=True)
    out_dir = RESULTS / base.slug(args.model)
    out_dir.mkdir(exist_ok=True)
    calls = out_dir / "calls.jsonl"

    config = {"endpoint": "systemone", "none_state": NONE_STATE, "criteria": CRITERIA}
    cfg = json.dumps(config, sort_keys=True)
    prev = base.existing_configs(calls)
    if prev and prev != {cfg} and not args.allow_mixed_config:
        sys.exit(f"Refusing to mix request configs in {calls.relative_to(ROOT)}.\n  existing: {sorted(prev)}\n"
                 f"  this run: {cfg}")

    jobs = all_jobs(statements)
    done = base.done_ok(calls)
    pending = [j for j in jobs if j["job_id"] not in done]
    random.Random(0).shuffle(pending)
    if args.limit:
        pending = pending[: args.limit]

    run_id = uuid.uuid4().hex[:12]
    base.append_jsonl(RESULTS / "runs.jsonl", dict(
        event="start", time=base.now(), run_id=run_id, model=args.model, harness="run_jev.py",
        results_dir=str(out_dir.relative_to(ROOT)), args=vars(args), config=config, git_commit=base.git_commit(),
        host=platform.node(), python=platform.python_version(), jobs_total=len(jobs), already_ok=len(done),
        scheduled=len(pending)))
    print(f"[{run_id}] {args.model}: {len(done)}/{len(jobs)} done, {len(pending)} scheduled, "
          f"{args.workers} workers -> {calls.relative_to(ROOT)}", flush=True)

    q = Queue()
    for j in pending:
        q.put(j)
    counts = dict(ok=0, failed=0, label_only=0)
    clock = time.time()

    def worker():
        session = requests.Session()
        while not STOP.is_set():
            try:
                job = q.get_nowait()
            except Empty:
                return
            st = statements[job["variable"]]
            body = build_request(args.model, st["statement"], job["paraphrase"], job["condition"], st["contexts"])
            res = run_job(session, key, body, not args.no_generation_stats)
            if res is None:
                return
            rec = dict(**job, model=args.model, run_id=run_id, config=config, request=body,
                       saved_at=base.now(), **res)
            base.append_jsonl(calls, rec)
            with base.WRITE_LOCK:
                counts[res["status"]] += 1
                counts["label_only"] += 1 if res.get("parse_method") == "label_only" else 0
                n = counts["ok"] + counts["failed"]
            if n % 25 == 0 or n == len(pending):
                rate = n / max(time.time() - clock, 1e-6)
                eta = (len(pending) - n) / rate if rate else float("inf")
                print(f"  {n}/{len(pending)}  ok={counts['ok']} failed={counts['failed']} "
                      f"label_only={counts['label_only']}  {rate:.1f}/s  eta {eta/60:.1f} min", flush=True)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, args.workers))]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        for t in threads:
            t.join(timeout=0.5)

    total_ok = len(base.done_ok(calls))
    status = "interrupted" if STOP.is_set() else ("completed" if total_ok == len(jobs) else "partial")
    base.append_jsonl(RESULTS / "runs.jsonl", dict(
        event="end", time=base.now(), run_id=run_id, model=args.model, harness="run_jev.py", status=status,
        ok_this_run=counts["ok"], failed_this_run=counts["failed"], label_only_this_run=counts["label_only"],
        total_ok=total_ok, jobs_total=len(jobs), wall_s=round(time.time() - clock, 1)))
    print(f"[{run_id}] {status}: ok={counts['ok']} failed={counts['failed']} this run; "
          f"{total_ok}/{len(jobs)} total ok.", flush=True)
    if counts["label_only"]:
        print(f"WARNING: {counts['label_only']} answers had no probability distribution (label only). "
              "Run --probe and check the response shape.", flush=True)


if __name__ == "__main__":
    main()
