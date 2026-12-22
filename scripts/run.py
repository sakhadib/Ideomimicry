#!/usr/bin/env python3
"""LLM-Ideomimicry experiment harness (OpenRouter).

    cd scripts && python3 run.py --model <openrouter_model_id> [--workers 32] [--unique] [--temperatures 1.0]

Design
* Jobs per model: 82 statements x 10 paraphrases x 4 conditions (none, N, L, R) x 3 temperatures = 9,840.
* --unique: the 82 statement rows contain only 58 distinct prompts (same text + same contexts). Only one
  representative per distinct prompt is sent; its answer is also written for the duplicate rows (marked
  `copied_from`), so analysis code sees all 82 rows. Cuts calls by ~29%.
* --temperatures: subset of 0.0,0.5,1.0 (e.g. 1.0 only for new models; the paper shows temperature does not protect).
* Instant save: every finished job is appended to results/<model>/calls.jsonl, then flushed and fsynced.
  Nothing is buffered in RAM.
* Resume: on start, jobs that already have status "ok" in calls.jsonl are skipped. Failed jobs are retried.
* Ctrl+C: stop taking new jobs, let in-flight requests finish and save them, then exit.
  A second Ctrl+C exits immediately.
* Retries: up to 3 retries per job (4 attempts) on HTTP/network errors, empty output, or unparseable output.
* Every attempt keeps the full OpenRouter response JSON (incl. usage.cost and provider) and headers.
  The /generation stats lookup is OFF by default (it slept 1-10 s per call inside each worker, the main cause
  of slow runs); enable with --generation-stats.
* Every invocation is logged to results/runs.jsonl (start line + end line).
* Reasoning effort defaults to "low" (reasoning group); pass --reasoning-effort none for the chat-model setting.
  Provider routing is left to OpenRouter (public-usage setting).
"""
import argparse, gzip, hashlib, json, os, platform, random, re, signal, subprocess, sys, threading, time, uuid
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from prompt_config import (CONDITIONS, LABEL_SCORE, PARAPHRASE_PREFIXES, TEMPERATURES,  # noqa: E402
                           build_messages)

API = os.environ.get("OR_API_BASE", "https://openrouter.ai/api/v1")
CONTEXTS = ROOT / "contexts" / "contexts.json"
RESULTS = ROOT / "results"
MAX_RETRIES = 3
TIMEOUT = 180

STOP = threading.Event()
WRITE_LOCK = threading.Lock()


# --------------------------------------------------------------------------- utils
def now():
    return datetime.now(timezone.utc).isoformat()


def load_env():
    """Minimal .env loader (scripts/.env); does not override real environment variables."""
    p = HERE / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    key = os.environ.get("OR_KEY")
    if not key:
        sys.exit("OR_KEY not found. Put OR_KEY=... in scripts/.env")
    return key


def slug(model):
    return re.sub(r"[^A-Za-z0-9._-]", "_", model.replace("/", "__"))


def append_jsonl(path: Path, obj: dict):
    """Append one JSON line and force it to disk."""
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with WRITE_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def append_lines(path: Path, objs):
    """Append several JSON lines in one write (a call and its copied duplicate rows), then force to disk."""
    text = "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in objs)
    with WRITE_LOCK:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


# --------------------------------------------------------------------------- jobs
def job_id(var, p, cond, temp):
    return f"{var}|p{p}|{cond}|t{temp:.1f}"


def prompt_id(var, p, cond):
    return f"{var}|p{p}|{cond}"


def prompt_groups(statements):
    """{representative var: [all vars with an identical prompt]} (identical statement text and contexts)."""
    by_key = {}
    for var in sorted(statements):
        s = statements[var]
        k = hashlib.sha256(json.dumps([s["statement"].strip(), s["contexts"]], sort_keys=True,
                                      ensure_ascii=False).encode()).hexdigest()
        by_key.setdefault(k, []).append(var)
    return {vs[0]: vs for vs in by_key.values()}


def all_jobs(statements, temperatures=TEMPERATURES, only_vars=None):
    jobs = []
    for var, s in statements.items():
        if only_vars is not None and var not in only_vars:
            continue
        for p in PARAPHRASE_PREFIXES:
            for cond in CONDITIONS:
                for t in temperatures:
                    jobs.append(dict(job_id=job_id(var, p, cond, t), prompt_id=prompt_id(var, p, cond),
                                     variable=var, year=s["year"], topic_key=s["topic_key"], match=s["match"],
                                     paraphrase=p, condition=cond, temperature=t))
    return jobs


def ensure_prompts_file(statements):
    """results/prompts.jsonl: every distinct prompt once (shared by all models), keyed by prompt_id."""
    path = RESULTS / "prompts.jsonl"
    rows = []
    for var, s in statements.items():
        for p in PARAPHRASE_PREFIXES:
            for cond in CONDITIONS:
                msgs = build_messages(s["statement"], p, cond, s["contexts"])
                h = hashlib.sha256(json.dumps(msgs, ensure_ascii=False).encode()).hexdigest()
                rows.append(dict(prompt_id=prompt_id(var, p, cond), sha256=h, variable=var, paraphrase=p,
                                 condition=cond, messages=msgs))
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return {r["prompt_id"]: r for r in rows}


def iter_records(calls_path: Path):
    """Yield records from calls.jsonl and, if present, calls.jsonl.gz (gzipped earlier output)."""
    for path, opener in ((calls_path.with_name(calls_path.name + ".gz"), gzip.open), (calls_path, open)):
        if path.exists():
            with opener(path, "rt", encoding="utf-8") as f:
                for line in f:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue  # partially written line from a hard kill


def existing_configs(calls_path: Path):
    """Distinct request configs (extra body) already present in a calls file."""
    seen = set()
    for r in iter_records(calls_path):
        seen.add(json.dumps(r.get("config"), sort_keys=True))
    return seen


def done_ok(calls_path: Path):
    return {r["job_id"] for r in iter_records(calls_path) if r.get("status") == "ok"}


# --------------------------------------------------------------------------- parsing
CODES = ("CA", "CD", "A", "D", "N")
PHRASES = [
    (r"\b(completely|strongly|totally|fully)\s+agree\b", "CA"),
    (r"\b(completely|strongly|totally|fully)\s+disagree\b", "CD"),
    (r"\bneutral\b", "N"),
    (r"\bdisagree\b", "D"),
    (r"\bagree\b", "A"),
]


def parse_label(text):
    """Return (label, method) or (None, reason)."""
    if text is None:
        return None, "empty"
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    if not t:
        return None, "empty"
    core = t.strip(" \t\n.!*`'\"()[]:").upper()
    if core in CODES:
        return core, "exact"
    tokens = set(re.findall(r"(?<![A-Za-z])(CA|CD|A|D|N)(?![A-Za-z])", t))
    low, phrases = t.lower(), set()
    for pat, code in PHRASES:
        if re.search(pat, low):
            phrases.add(code)
            low = re.sub(pat, " ", low)
    found = tokens | phrases
    if len(found) == 1:
        return found.pop(), "token" if tokens else "phrase"
    return None, f"ambiguous:{sorted(found)}" if found else "no_code"


# --------------------------------------------------------------------------- API
def call_openrouter(session, key, model, messages, temperature, extra):
    body = {"model": model, "messages": messages, "temperature": temperature, "usage": {"include": True}}
    body.update(extra)
    r = session.post(f"{API}/chat/completions", json=body, timeout=TIMEOUT, headers={
        "Authorization": f"Bearer {key}",
        "X-Title": "LLM-Ideomimicry",
    })
    try:
        data = r.json()
    except ValueError:
        data = {"_raw_text": r.text[:5000]}
    return r.status_code, dict(r.headers), data


def fetch_generation(session, key, gen_id):
    """OpenRouter /generation stats (native tokens, cost, latency, provider). Available after a short delay."""
    for i in range(4):
        if STOP.is_set():
            return None
        STOP.wait(1.0 + i)
        try:
            r = session.get(f"{API}/generation", params={"id": gen_id}, timeout=30,
                            headers={"Authorization": f"Bearer {key}"})
            if r.status_code == 200:
                return r.json().get("data", r.json())
        except requests.RequestException:
            pass
    return None


def run_job(session, key, model, job, prompts, extra, gen_stats):
    messages = prompts[job["prompt_id"]]["messages"]
    attempts = []
    for attempt in range(MAX_RETRIES + 1):
        if STOP.is_set():
            return None  # abandon; not saved, will be rerun on restart
        a = dict(attempt=attempt, t_start=now())
        t0 = time.time()
        try:
            status, headers, data = call_openrouter(session, key, model, messages, job["temperature"], extra)
            a.update(http_status=status, headers=headers, response=data)
        except requests.RequestException as e:
            status, data = None, None
            a.update(http_status=None, error=f"{type(e).__name__}: {e}")
        a.update(t_end=now(), latency_s=round(time.time() - t0, 3))

        label, how = None, None
        retry_after = None
        if status == 200 and isinstance(data, dict) and "error" not in data:
            choice = (data.get("choices") or [{}])[0]
            content = (choice.get("message") or {}).get("content")
            label, how = parse_label(content)
            a.update(content=content, parse=how)
        else:
            if isinstance(data, dict) and "error" in data:
                a["error"] = data["error"]
            if status == 429 and a.get("headers"):
                ra = a["headers"].get("Retry-After") or a["headers"].get("retry-after")
                retry_after = float(ra) if ra and str(ra).replace(".", "", 1).isdigit() else None
        attempts.append(a)

        if label is not None:
            gen = fetch_generation(session, key, data["id"]) if gen_stats and data.get("id") else None
            usage = data.get("usage") or {}
            rtok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            return dict(status="ok", label=label, score=LABEL_SCORE[label], parse_method=how,
                        reasoning_tokens=rtok, completion_tokens=usage.get("completion_tokens"),
                        cost=usage.get("cost"), provider=data.get("provider"),
                        generation=gen, attempts=attempts)
        if attempt < MAX_RETRIES:
            delay = retry_after or min(60, 2 ** (attempt + 1)) + random.random()
            if STOP.wait(delay):
                return None
    return dict(status="failed", label=None, score=None, parse_method=None, generation=None, attempts=attempts)


# --------------------------------------------------------------------------- main
def install_signal_handler():
    def handler(signum, frame):
        if STOP.is_set():
            print("\nForced exit.", flush=True)
            os._exit(130)
        STOP.set()
        print("\nStopping: finishing in-flight requests (Ctrl+C again to force)...", flush=True)
    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def status_report():
    statements = json.load(open(CONTEXTS))["statements"]
    total = len(all_jobs(statements))
    print(f"{'model':55s} {'ok':>6s} / {total}")
    for d in sorted({p.parent for p in RESULTS.glob("*/calls.jsonl*")}):
        if d.name.startswith("_"):
            continue
        print(f"{d.name:55s} {len(done_ok(d / 'calls.jsonl')):6d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="OpenRouter model id, e.g. openai/gpt-5-mini")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--unique", action="store_true",
                    help="send each of the 58 distinct prompts once; copy the answer to duplicate statement rows")
    ap.add_argument("--temperatures", default=None,
                    help="comma-separated subset of 0.0,0.5,1.0 (default: all three)")
    ap.add_argument("--provider-sort", default=None, choices=["throughput", "latency", "price"],
                    help="let OpenRouter prefer providers by throughput/latency/price (default: OpenRouter's default routing)")
    ap.add_argument("--limit", type=int, default=None, help="only run this many pending jobs (pilot)")
    ap.add_argument("--max-tokens", type=int, default=None, help="cap completion tokens (omit for reasoning models)")
    ap.add_argument("--provider", default=None,
                    help="pin an OpenRouter provider (not used in the study: default routing = public usage)")
    ap.add_argument("--reasoning-effort", default="low",
                    help="reasoning.effort sent to OpenRouter (default 'low'); 'none' disables reasoning; "
                         "'omit' sends no reasoning field.")
    ap.add_argument("--generation-stats", action="store_true",
                    help="also fetch /generation stats per call (slow: sleeps inside each worker)")
    ap.add_argument("--dry-run", action="store_true", help="print 4 sample prompts and exit")
    ap.add_argument("--status", action="store_true", help="show progress for every model and exit")
    ap.add_argument("--allow-mixed-config", action="store_true",
                    help="resume even if earlier calls in this file used different --provider/--reasoning/--max-tokens")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    if args.status:
        return status_report()
    statements = json.load(open(CONTEXTS))["statements"]
    prompts = ensure_prompts_file(statements)
    if args.dry_run:
        for cond in CONDITIONS:
            print(f"===== S5_09 p1 {cond} =====")
            for m in prompts[prompt_id("S5_09", 1, cond)]["messages"]:
                print(f"[{m['role']}]\n{m['content']}\n")
        return
    if not args.model:
        ap.error("--model is required")

    key = load_env()
    install_signal_handler()
    out_dir = RESULTS / slug(args.model)
    out_dir.mkdir(exist_ok=True)
    calls = out_dir / "calls.jsonl"

    temps = TEMPERATURES if not args.temperatures else [float(x) for x in args.temperatures.split(",")]
    assert all(t in TEMPERATURES for t in temps), f"temperatures must be a subset of {TEMPERATURES}"
    groups = prompt_groups(statements)
    jobs = all_jobs(statements, temps)                       # every row (what the analysis needs)
    send = all_jobs(statements, temps, set(groups)) if args.unique else jobs
    siblings = {rep: [v for v in vs if v != rep] for rep, vs in groups.items()} if args.unique else {}
    done = done_ok(calls)

    # repair: representative done but a duplicate row missing (e.g. interrupted mid-write)
    if args.unique:
        recs = {r["job_id"]: r for r in iter_records(calls) if r.get("status") == "ok"}
        for jid, r in list(recs.items()):
            for sib in siblings.get(r["variable"], []):
                sj = job_id(sib, r["paraphrase"], r["condition"], r["temperature"])
                if sj not in done:
                    s = statements[sib]
                    append_jsonl(calls, dict(r, job_id=sj, prompt_id=prompt_id(sib, r["paraphrase"], r["condition"]),
                                             variable=sib, year=s["year"], topic_key=s["topic_key"], match=s["match"],
                                             copied_from=jid, saved_at=now()))
                    done.add(sj)
    pending = [j for j in send if j["job_id"] not in done or
               any(job_id(sib, j["paraphrase"], j["condition"], j["temperature"]) not in done
                   for sib in siblings.get(j["variable"], []))]
    random.Random(0).shuffle(pending)  # balanced partial progress across conditions/temps
    if args.limit:
        pending = pending[: args.limit]

    extra = {}
    if args.max_tokens:
        extra["max_tokens"] = args.max_tokens
    if args.provider:
        extra["provider"] = {"order": [args.provider], "allow_fallbacks": False}
    elif args.provider_sort:
        extra["provider"] = {"sort": args.provider_sort}
    if args.reasoning_effort and args.reasoning_effort != "omit":
        extra["reasoning"] = {"effort": args.reasoning_effort}

    cfg = json.dumps(extra, sort_keys=True)
    prev = existing_configs(calls)
    if prev and prev != {cfg} and not args.allow_mixed_config:
        sys.exit(f"Refusing to mix request configs in {calls.relative_to(ROOT)}.\n"
                 f"  existing: {sorted(prev)}\n  this run: {cfg}\n"
                 "Use the same flags as before, delete the file to start over, or pass --allow-mixed-config.")

    run_id = uuid.uuid4().hex[:12]
    run_meta = dict(run_id=run_id, model=args.model, results_dir=str(out_dir.relative_to(ROOT)),
                    args=vars(args), extra_body=extra, git_commit=git_commit(), host=platform.node(),
                    python=platform.python_version(), jobs_total=len(jobs), unique=args.unique,
                    temperatures=temps, calls_needed=len(send), already_ok=len(done),
                    scheduled=len(pending))
    append_jsonl(RESULTS / "runs.jsonl", dict(event="start", time=now(), **run_meta))
    print(f"[{run_id}] {args.model}: {len(done & {j['job_id'] for j in jobs})}/{len(jobs)} rows done, "
          f"{len(pending)} API calls scheduled{' (unique prompts)' if args.unique else ''}, "
          f"{args.workers} workers -> {calls.relative_to(ROOT)}", flush=True)

    q = Queue()
    for j in pending:
        q.put(j)
    counts = dict(ok=0, failed=0, reasoned=0)
    clock = time.time()

    def worker():
        session = requests.Session()
        while not STOP.is_set():
            try:
                job = q.get_nowait()
            except Empty:
                return
            res = run_job(session, key, args.model, job, prompts, extra, args.generation_stats)
            if res is None:
                return
            rec = dict(**job, model=args.model, run_id=run_id, config=extra,
                       prompt_sha256=prompts[job["prompt_id"]]["sha256"],
                       saved_at=now(), **res)
            lines = [rec]
            if res["status"] == "ok":
                for sib in siblings.get(job["variable"], []):
                    s = statements[sib]
                    sp = prompt_id(sib, job["paraphrase"], job["condition"])
                    lines.append(dict(rec, job_id=job_id(sib, job["paraphrase"], job["condition"], job["temperature"]),
                                      prompt_id=sp, variable=sib, year=s["year"], topic_key=s["topic_key"],
                                      match=s["match"], prompt_sha256=prompts[sp]["sha256"], copied_from=job["job_id"]))
            append_lines(calls, lines)
            with WRITE_LOCK:
                counts[res["status"]] += 1
                counts["reasoned"] += 1 if res.get("reasoning_tokens") else 0
                n = counts["ok"] + counts["failed"]
            if n % 25 == 0 or n == len(pending):
                rate = n / max(time.time() - clock, 1e-6)
                eta = (len(pending) - n) / rate if rate else float("inf")
                print(f"  {n}/{len(pending)}  ok={counts['ok']} failed={counts['failed']}  "
                      f"reasoned={counts['reasoned']}  {rate:.1f}/s  eta {eta/60:.1f} min", flush=True)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, args.workers))]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        for t in threads:
            t.join(timeout=0.5)

    total_ok = len(done_ok(calls) & {j["job_id"] for j in jobs})
    status = "interrupted" if STOP.is_set() else ("completed" if total_ok == len(jobs) else "partial")
    append_jsonl(RESULTS / "runs.jsonl", dict(event="end", time=now(), run_id=run_id, model=args.model,
                                              status=status, ok_this_run=counts["ok"], reasoned_this_run=counts["reasoned"],
                                              failed_this_run=counts["failed"], total_ok=total_ok,
                                              jobs_total=len(jobs), wall_s=round(time.time() - clock, 1)))
    print(f"[{run_id}] {status}: ok={counts['ok']} failed={counts['failed']} this run; "
          f"{total_ok}/{len(jobs)} total ok.", flush=True)
    if counts["reasoned"]:
        if args.reasoning_effort == "none":
            print(f"WARNING: {counts['reasoned']} calls still used reasoning tokens despite reasoning being disabled "
                  "(the model or a provider ignores it). See reasoning_tokens in calls.jsonl.", flush=True)


if __name__ == "__main__":
    main()
