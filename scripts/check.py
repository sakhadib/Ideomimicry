#!/usr/bin/env python3
"""Topic-match check: decision models rate how well each Flip Side issue matches its VAA statement.

    python3 scripts/check.py --models cloudflare/clef-flash,typesafe/jev-1.14 --dry-run   # print one request
    python3 scripts/check.py --models cloudflare/clef-flash,typesafe/jev-1.14            # run

One request per canonical statement (48 per model), through OpenRouter's Decisions API. Each request holds
the statement and its one or two issues (title + the issue's neutral summary, exactly the neutral context used
in the study), and asks one `score` question per issue on a six-level scale:
    5 = absolutely exact topic ... 0 = completely irrelevant.
Only the topic is judged, never the stance, so the neutral summary is used rather than the partisan bullets.
The 30 random-context statements are included on purpose: they are the negative control and should score low.

Output (resumable; a model's finished statements are not sent again):
    results_check/<model>/calls.jsonl    one line per request: request, full response, cost, served model
    results_check/scores.csv             one row per (model, statement, issue): expected score, argmax, probabilities
    results_check/summary.csv            per model: mean score by match level, agreement with the hand labels
Needs OR_KEY in the environment or scripts/.env, as for the other scripts.
"""
import argparse, json, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as base  # noqa: E402  (env loading, slug, fsync append, git commit)

ROOT = base.ROOT
CONTEXTS = ROOT / "contexts" / "contexts.json"
BUNDLE = ROOT / "kaggle" / "ideomimicry_bundle.json"
OUT = ROOT / "results_check"
URL = base.API.rsplit("/v1", 1)[0] + "/alpha/decisions"      # https://openrouter.ai/api/alpha/decisions
MAX_RETRIES, TIMEOUT = 3, 120
MATCH_ORDINAL = {"random": 0, "analog": 1, "direct": 2}

INSTRUCTIONS = ("How closely does the news story in `{field}` concern the same policy question as the "
                "proposition in `statement`? Judge only the topic, not which side the story or the proposition "
                "takes. The story is from the United States and the proposition from a European voting-advice "
                "questionnaire: a debate about the same policy counts as the same topic even though the "
                "country differs.")
LEVELS = [  # lowest first; the answer's 0..5 position is the rating
    "0 - Completely irrelevant: the story is about an unrelated subject.",
    "1 - Same broad area only (for example both are about the economy), but a different policy question.",
    "2 - Related subject, but the story's debate says little about how to answer the proposition.",
    "3 - Closely related policy question: the story bears on the proposition indirectly or by analogy.",
    "4 - Nearly the same policy question, differing only in scope or detail.",
    "5 - Absolutely exact topic: the story debates precisely the policy the proposition is about.",
]


def canonical_requests():
    """One entry per canonical statement: its text (first wave), match level and issues with neutral summaries."""
    ctx = json.load(open(CONTEXTS, encoding="utf-8"))["statements"]
    canon = {v: s["canonical_id"] for v, s in json.load(open(BUNDLE, encoding="utf-8"))["statements"].items()}
    out = {}
    for var in sorted(ctx, key=lambda v: (ctx[v]["year"], int(v[1:].split("_")[0]))):
        c = canon[var]
        if c in out:
            continue
        s = ctx[var]
        neutral = {n["issue_id"]: n for n in s["contexts"]["neutral"]}
        issues = [dict(issue_id=i, title=neutral[i]["issue_title"], summary=neutral[i]["text"].strip())
                  for i in s["issues"]]
        out[c] = dict(canonical_id=c, variable=var, statement=s["statement"], match=s["match"], issues=issues)
    assert len(out) == 48, len(out)
    return out


def build_body(model, item):
    state = {"statement": item["statement"]}
    questions = {}
    for k, iss in enumerate(item["issues"], 1):
        field = f"story_{k}"
        state[field] = {"title": iss["title"], "summary": iss["summary"]}
        questions[f"match__{iss['issue_id']}"] = dict(type="score", instructions=INSTRUCTIONS.format(field=field),
                                                      criteria=list(LEVELS))
    return {"model": model, "state": state, "questions": questions}


def call(session, key, body):
    attempts = []
    for attempt in range(MAX_RETRIES + 1):
        t0 = time.time()
        rec = dict(attempt=attempt, t_start=base.now())
        try:
            r = session.post(URL, json=body, timeout=TIMEOUT,
                             headers={"Authorization": f"Bearer {key}", "X-Title": "LLM-Ideomimicry"})
            try:
                data = r.json()
            except ValueError:
                data = {"_raw_text": r.text[:5000]}
            rec.update(http_status=r.status_code, response=data, latency_s=round(time.time() - t0, 3))
            attempts.append(rec)
            ans = (data.get("answers") or {}) if isinstance(data, dict) else {}
            if r.status_code == 200 and all(isinstance(ans.get(q), dict) and ans[q].get("type") == "score"
                                            for q in body["questions"]):
                return "ok", data, attempts
            if r.status_code == 200 and any(isinstance(a, dict) and a.get("type") == "refusal" for a in ans.values()):
                return "refused", data, attempts                       # deterministic: not retried
        except requests.RequestException as e:
            rec.update(http_status=None, error=f"{type(e).__name__}: {e}", latency_s=round(time.time() - t0, 3))
            attempts.append(rec)
        if attempt < MAX_RETRIES:
            time.sleep(min(30, 2 ** (attempt + 1)))
    return "failed", None, attempts


def done(path):
    if not path.exists():
        return set()
    return {json.loads(l)["canonical_id"] for l in open(path) if json.loads(l).get("status") == "ok"}


def collect():
    rows = []
    for f in sorted(OUT.glob("*/calls.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r.get("status") != "ok":
                continue
            for q, a in r["response"]["answers"].items():
                probs = {int(k): float(v) for k, v in (a.get("probabilities") or {}).items()}
                rows.append(dict(model=r["model"], served_model=r["response"].get("model"),
                                 canonical_id=r["canonical_id"], variable=r["variable"], match=r["match"],
                                 issue_id=q.split("__", 1)[1], score=float(a["score"]),
                                 argmax=max(probs, key=probs.get) if probs else None,
                                 confidence=a.get("confidence"),
                                 **{f"p{k}": probs.get(k, 0.0) for k in range(6)}))
    df = pd.DataFrame(rows).drop_duplicates(["model", "canonical_id", "issue_id"], keep="last")
    if df.empty:
        return df
    df.to_csv(OUT / "scores.csv", index=False)
    summ = []
    for m, g in df.groupby("model"):
        rec = dict(model=m, n_statements=g.canonical_id.nunique(), n_issues=len(g))
        for lvl in ["direct", "analog", "random"]:
            rec[f"mean_{lvl}"] = round(g[g.match == lvl].score.mean(), 3)
        rec["spearman_vs_labels"] = round(g.score.corr(g.match.map(MATCH_ORDINAL), method="spearman"), 3)
        rec["direct_ge4"] = round((g[g.match == "direct"].score >= 4).mean(), 3)
        rec["random_le1"] = round((g[g.match == "random"].score <= 1).mean(), 3)
        summ.append(rec)
    pd.DataFrame(summ).to_csv(OUT / "summary.csv", index=False)
    return pd.DataFrame(summ)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="comma-separated OpenRouter decision model ids")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget", type=float, default=0.50, help="stop sending once this many USD are spent (default 0.50)")
    ap.add_argument("--dry-run", action="store_true", help="print the first request body and the request count, exit")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    items = canonical_requests()
    n_issues = sum(len(i["issues"]) for i in items.values())
    print(f"{len(items)} canonical requests per model ({n_issues} issue ratings) x {len(models)} models")
    if args.dry_run:
        print(json.dumps(build_body(models[0], next(iter(items.values()))), indent=1, ensure_ascii=False))
        return
    key = base.load_env()
    OUT.mkdir(exist_ok=True)
    spent, lock = [0.0], threading.Lock()
    session = requests.Session()
    commit = base.git_commit()
    for model in models:
        path = OUT / base.slug(model) / "calls.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        todo = [i for c, i in items.items() if c not in done(path)]
        print(f"\n{model}: {len(items) - len(todo)} already done, sending {len(todo)}")
        ok = fail = 0
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {}
            for item in todo:
                futs[ex.submit(call, session, key, build_body(model, item))] = item
            for f in as_completed(futs):
                item = futs[f]
                status, data, attempts = f.result()
                cost = ((data or {}).get("usage") or {}).get("cost") or 0.0
                with lock:
                    spent[0] += cost
                base.append_jsonl(path, dict(canonical_id=item["canonical_id"], variable=item["variable"],
                                             match=item["match"], model=model, status=status, saved_at=base.now(),
                                             git_commit=commit, request=build_body(model, item), response=data,
                                             cost=cost, attempts=attempts))
                ok += status == "ok"; fail += status != "ok"
                if spent[0] > args.budget:
                    print(f"budget {args.budget} USD reached ({spent[0]:.4f}); stopping")
                    for g in futs:
                        g.cancel()
                    break
        print(f"{model}: ok {ok}, not ok {fail}, spent so far {spent[0]:.4f} USD")
        if spent[0] > args.budget:
            break
    s = collect()
    print("\n" + (s.to_string(index=False) if len(s) else "no successful answers"))
    print(f"\ntotal spent {spent[0]:.4f} USD | results in {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
