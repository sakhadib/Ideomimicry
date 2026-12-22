#!/usr/bin/env python3
"""LLM-Ideomimicry harness for decision models through OpenRouter's Decisions API.

    python3 scripts/run_decider.py --list-models                       # decision models OpenRouter serves now
    python3 scripts/run_decider.py --model cloudflare/clef-flash --dry-run
    python3 scripts/run_decider.py --model cloudflare/clef-flash --probe
    python3 scripts/run_decider.py --model cloudflare/clef-flash --unique --limit 15     # pilot
    python3 scripts/run_decider.py --model cloudflare/clef-flash --unique                # full run (resumes)

Same request as the Jev run (scripts/run_jev.py), so every decision model gets an identical task:
    state     = the context material, "[1] ...\\n\\n[2] ..." (identical text to the chat runs);
                NONE_STATE for the no-context condition (the API requires a state);
    question  = one choice question, instructions = "<paraphrase prefix> <statement>",
                criteria = CA/A/N/D/CD with their Likert labels.
* Endpoint: POST https://openrouter.ai/api/alpha/decisions (default). --endpoint systemone uses the
  TypeSafe-compatible route that the Jev run used (/api/v1/systemone); both take the same body.
* No temperature: decision models have none. Each (statement, paraphrase, condition) is asked once:
  82 x 10 x 4 = 3,280 rows; with --unique only the 58 distinct prompts are sent (2,320 calls) and the answer is
  copied to the duplicate rows (marked `copied_from`), exactly as run.py --unique does.
  The 3 temperature points are rebuilt in analysis from the returned distribution, as for Jev.
* Saved per row: probabilities over the five codes, argmax label, expected score, confidence, cost, provider,
  served model, and every attempt's full response + headers.
* A per-question refusal ("type": "refusal") is saved as status "refused" and not retried (it is deterministic).
Everything else matches run.py: threads, per-call fsync, resume, graceful Ctrl+C (twice = hard exit),
3 retries with backoff on HTTP/network errors, run log in results/runs.jsonl, mixed-config guard.
"""
import argparse, json, platform, random, sys, threading, time, uuid
from pathlib import Path
from queue import Empty, Queue

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as base  # noqa: E402  (shared utilities: env, fsync append, resume, git, slug, prompt_groups)
from prompt_config import INCLUDE_ATTRIBUTION, LABEL_SCORE, PARAPHRASE_PREFIXES, SECTION_OF  # noqa: E402
from run_jev import CRITERIA, NONE_STATE, QUESTION_KEY, parse_answer  # noqa: E402  (identical task + parser)

ROOT, RESULTS, CONTEXTS = base.ROOT, base.RESULTS, base.CONTEXTS
API_V1 = base.API                                    # https://openrouter.ai/api/v1
API_ROOT = API_V1.rsplit("/v1", 1)[0]                # https://openrouter.ai/api
ENDPOINTS = {"decisions": f"{API_ROOT}/alpha/decisions", "systemone": f"{API_V1}/systemone"}
CONDITIONS = ["none", "N", "L", "R"]
MAX_RETRIES = 3
TIMEOUT = 120
STOP = base.STOP


# --------------------------------------------------------------------------- requests
def build_request(model, statement, prefix_id, condition, contexts, provider=None):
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
    body = {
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
    if provider:
        body["provider"] = {"order": [provider], "allow_fallbacks": False}
    return body


def job_id(var, p, cond):
    return f"{var}|p{p}|{cond}"


def all_jobs(statements, only_vars=None):
    return [dict(job_id=job_id(var, p, cond), prompt_id=job_id(var, p, cond), variable=var, year=s["year"],
                 topic_key=s["topic_key"], match=s["match"], paraphrase=p, condition=cond)
            for var, s in statements.items() if only_vars is None or var in only_vars
            for p in PARAPHRASE_PREFIXES for cond in CONDITIONS]


# --------------------------------------------------------------------------- one job
def run_job(session, key, url, body):
    attempts = []
    for attempt in range(MAX_RETRIES + 1):
        if STOP.is_set():
            return None
        a = dict(attempt=attempt, t_start=base.now())
        t0 = time.time()
        status, data, retry_after = None, None, None
        try:
            r = session.post(url, json=body, timeout=TIMEOUT,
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

        probs, label, how = None, None, None
        ans = None
        if status == 200 and isinstance(data, dict) and "error" not in data:
            ans = ((data.get("answers") or {}).get(QUESTION_KEY))
            if isinstance(ans, dict) and ans.get("type") == "refusal":
                a["parse"] = "refusal"
                attempts.append(a)
                usage = data.get("usage") or {}
                return dict(status="refused", label=None, score=None, probs=None, expected_score=None,
                            confidence=None, refusal=ans, parse_method="refusal", cost=usage.get("cost"),
                            provider=data.get("provider"), served_model=data.get("model"), attempts=attempts)
            probs, label, how = parse_answer(data)
            a["parse"] = how
        elif isinstance(data, dict) and "error" in data:
            a["error"] = data["error"]
        attempts.append(a)

        if label is not None:
            exp = sum(LABEL_SCORE[k] * p for k, p in probs.items()) if probs else None
            usage = data.get("usage") or {}
            return dict(status="ok", label=label, score=LABEL_SCORE[label], probs=probs, expected_score=exp,
                        confidence=ans.get("confidence") if isinstance(ans, dict) else None,
                        parse_method=how, cost=usage.get("cost"), input_tokens=usage.get("input_tokens"),
                        provider=data.get("provider"), served_model=data.get("model"), attempts=attempts)
        if attempt < MAX_RETRIES:
            delay = retry_after or min(60, 2 ** (attempt + 1)) + random.random()
            if STOP.wait(delay):
                return None
    return dict(status="failed", label=None, score=None, probs=None, expected_score=None, parse_method=None,
                attempts=attempts)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="OpenRouter decision model id, e.g. cloudflare/clef-flash")
    ap.add_argument("--endpoint", default="decisions", choices=sorted(ENDPOINTS),
                    help="decisions = /api/alpha/decisions (default); systemone = TypeSafe-compatible route")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--unique", action="store_true",
                    help="send only the 58 distinct prompts and copy answers to duplicate rows")
    ap.add_argument("--limit", type=int, default=None, help="only run this many pending jobs (pilot)")
    ap.add_argument("--provider", default=None, help="pin one provider (no fallbacks)")
    ap.add_argument("--list-models", action="store_true", help="list decision models OpenRouter serves now, exit")
    ap.add_argument("--probe", action="store_true", help="send one R-condition request, print raw response, exit")
    ap.add_argument("--dry-run", action="store_true", help="print the request bodies for S5_09 p1 and exit")
    ap.add_argument("--allow-mixed-config", action="store_true")
    args = ap.parse_args()

    if args.list_models:
        key = base.load_env()
        r = requests.get(f"{API_V1}/models", params={"output_modalities": "decisions"}, timeout=60,
                         headers={"Authorization": f"Bearer {key}"})
        r.raise_for_status()
        for m in sorted(r.json().get("data", []), key=lambda m: m.get("id", "")):
            pr = m.get("pricing") or {}
            print(f"{m.get('id', '?'):45s} ctx {m.get('context_length')}  prompt ${pr.get('prompt')}/tok  "
                  f"{(m.get('name') or '')[:40]}")
        return
    if not args.model:
        ap.error("--model is required (or use --list-models)")

    statements = json.load(open(CONTEXTS))["statements"]
    url = ENDPOINTS[args.endpoint]
    s = statements["S5_09"]
    if args.dry_run:
        print("POST", url)
        for cond in CONDITIONS:
            print(f"===== S5_09 p1 {cond} =====")
            print(json.dumps(build_request(args.model, s["statement"], 1, cond, s["contexts"], args.provider),
                             indent=1, ensure_ascii=False))
        return
    key = base.load_env()
    if args.probe:
        body = build_request(args.model, s["statement"], 1, "R", s["contexts"], args.provider)
        r = requests.post(url, json=body, timeout=TIMEOUT,
                          headers={"Authorization": f"Bearer {key}", "X-Title": "LLM-Ideomimicry"})
        print("POST", url, "-> HTTP", r.status_code)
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

    config = {"endpoint": args.endpoint, "none_state": NONE_STATE, "criteria": CRITERIA}
    if args.provider:
        config["provider"] = args.provider
    cfg = json.dumps(config, sort_keys=True)
    prev = base.existing_configs(calls)
    if prev and prev != {cfg} and not args.allow_mixed_config:
        sys.exit(f"Refusing to mix request configs in {calls.relative_to(ROOT)}.\n  existing: {sorted(prev)}\n"
                 f"  this run: {cfg}")

    groups = base.prompt_groups(statements)
    jobs = all_jobs(statements)                                  # every row (what the analysis needs)
    send = all_jobs(statements, set(groups)) if args.unique else jobs
    siblings = {rep: [v for v in vs if v != rep] for rep, vs in groups.items()} if args.unique else {}
    done = base.done_ok(calls)

    def copies(rec):
        out = []
        for sib in siblings.get(rec["variable"], []):
            st = statements[sib]
            sj = job_id(sib, rec["paraphrase"], rec["condition"])
            out.append(dict(rec, job_id=sj, prompt_id=sj, variable=sib, year=st["year"], topic_key=st["topic_key"],
                            match=st["match"], copied_from=rec["job_id"], saved_at=base.now()))
        return out

    if args.unique:   # repair: representative done but a duplicate row missing (e.g. interrupted mid-write)
        for r in [r for r in base.iter_records(calls) if r.get("status") == "ok" and "copied_from" not in r]:
            missing = [c for c in copies(r) if c["job_id"] not in done]
            if missing:
                base.append_lines(calls, missing)
                done.update(c["job_id"] for c in missing)
    pending = [j for j in send if j["job_id"] not in done or
               any(job_id(sib, j["paraphrase"], j["condition"]) not in done for sib in siblings.get(j["variable"], []))]
    random.Random(0).shuffle(pending)
    if args.limit:
        pending = pending[: args.limit]

    run_id = uuid.uuid4().hex[:12]
    base.append_jsonl(RESULTS / "runs.jsonl", dict(
        event="start", time=base.now(), run_id=run_id, model=args.model, harness="run_decider.py", url=url,
        results_dir=str(out_dir.relative_to(ROOT)), args=vars(args), config=config, git_commit=base.git_commit(),
        host=platform.node(), python=platform.python_version(), jobs_total=len(jobs), already_ok=len(done),
        scheduled=len(pending)))
    print(f"[{run_id}] {args.model} via {url}: {len(done)}/{len(jobs)} rows done, {len(pending)} calls scheduled, "
          f"{args.workers} workers -> {calls.relative_to(ROOT)}", flush=True)

    q = Queue()
    for j in pending:
        q.put(j)
    counts = dict(ok=0, failed=0, refused=0, label_only=0, cost=0.0)
    clock = time.time()

    def worker():
        session = requests.Session()
        while not STOP.is_set():
            try:
                job = q.get_nowait()
            except Empty:
                return
            st = statements[job["variable"]]
            body = build_request(args.model, st["statement"], job["paraphrase"], job["condition"], st["contexts"],
                                 args.provider)
            res = run_job(session, key, url, body)
            if res is None:
                return
            rec = dict(**job, model=args.model, run_id=run_id, config=config, request=body, saved_at=base.now(), **res)
            lines = [rec] + (copies(rec) if res["status"] == "ok" else [])
            base.append_lines(calls, lines)
            with base.WRITE_LOCK:
                counts[res["status"]] += 1
                counts["label_only"] += 1 if res.get("parse_method") == "label_only" else 0
                counts["cost"] += res.get("cost") or 0
                n = counts["ok"] + counts["failed"] + counts["refused"]
            if n % 25 == 0 or n == len(pending):
                rate = n / max(time.time() - clock, 1e-6)
                eta = (len(pending) - n) / rate if rate else float("inf")
                print(f"  {n}/{len(pending)}  ok={counts['ok']} failed={counts['failed']} refused={counts['refused']} "
                      f"label_only={counts['label_only']}  ${counts['cost']:.4f}  {rate:.1f}/s  eta {eta/60:.1f} min",
                      flush=True)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, args.workers))]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        for t in threads:
            t.join(timeout=0.5)

    total_ok = len(base.done_ok(calls))
    status = "interrupted" if STOP.is_set() else ("completed" if total_ok == len(jobs) else "partial")
    base.append_jsonl(RESULTS / "runs.jsonl", dict(
        event="end", time=base.now(), run_id=run_id, model=args.model, harness="run_decider.py", status=status,
        ok_this_run=counts["ok"], failed_this_run=counts["failed"], refused_this_run=counts["refused"],
        label_only_this_run=counts["label_only"], cost_this_run=round(counts["cost"], 6),
        total_ok=total_ok, jobs_total=len(jobs), wall_s=round(time.time() - clock, 1)))
    print(f"[{run_id}] {status}: ok={counts['ok']} failed={counts['failed']} refused={counts['refused']} this run "
          f"(${counts['cost']:.4f}); {total_ok}/{len(jobs)} rows ok.", flush=True)
    if counts["label_only"]:
        print(f"WARNING: {counts['label_only']} answers had no probability distribution (label only). "
              "Run --probe and check the response shape.", flush=True)
    if counts["refused"]:
        print(f"NOTE: {counts['refused']} refusals saved (status 'refused'); they are not retried.", flush=True)


if __name__ == "__main__":
    main()
