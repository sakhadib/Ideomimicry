#!/usr/bin/env python3
"""Fill the rows a decision model refused to answer with a Neutral answer, so its CHES position can be computed.

    python3 scripts/impute_refusals.py --model openai/gpt-6-luna-decisions [--dry-run]

A refused row is any (statement, paraphrase, condition) without an "ok" record: a failed call whose provider
refused (e.g. 'OpenAI refused to answer question "stance"', returned as HTTP 502), or a duplicate row that was
never copied because its representative call failed. Each gets one appended record:
    status "ok", label "N", probs {N: 1, others: 0}, score = expected_score = 0.5,
    parse_method "imputed_refusal", imputed = True, refusal = the provider's message (if any).
The original failed records stay in the file; analysis reads the last record per job_id. The number of imputed rows
is reported in the paper. Rerunning the script is a no-op once every row is present.
"""
import argparse, gzip, json, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as base  # noqa: E402
from prompt_config import LABEL_SCORE  # noqa: E402
from run_decider import all_jobs  # noqa: E402
from run_jev import CRITERIA  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    path = base.RESULTS / base.slug(args.model) / "calls.jsonl"     # iter_records also reads calls.jsonl.gz
    assert path.exists() or path.with_name("calls.jsonl.gz").exists(), f"no calls file for {args.model}"
    statements = json.load(open(base.CONTEXTS))["statements"]
    last = {}
    for r in base.iter_records(path):
        last[r["job_id"]] = r
    groups = base.prompt_groups(statements)
    rep_of = {v: rep for rep, vs in groups.items() for v in vs}
    config = next((r.get("config") for r in last.values() if r.get("status") == "ok"), None)

    new = []
    for j in all_jobs(statements):
        prev = last.get(j["job_id"])
        if prev is not None and prev.get("status") == "ok":
            continue
        # the provider's message: from this row's failed call, or from its representative's
        src = prev or last.get(f"{rep_of[j['variable']]}|p{j['paraphrase']}|{j['condition']}") or {}
        msg = None
        for a in reversed(src.get("attempts") or []):
            e = a.get("error") or (a.get("response") or {}).get("error")
            if e:
                msg = e.get("message") if isinstance(e, dict) else str(e)
                break
        probs = {k: (1.0 if k == "N" else 0.0) for k in CRITERIA}
        new.append(dict(**j, model=args.model, config=config, status="ok", label="N", score=LABEL_SCORE["N"],
                        probs=probs, expected_score=LABEL_SCORE["N"], confidence=None, parse_method="imputed_refusal",
                        imputed=True, refusal=msg, imputed_from=None if prev else src.get("job_id"),
                        saved_at=base.now(), attempts=[]))
    print(f"{args.model}: {len(last)} rows on file, {len(new)} to impute as N")
    print("  by condition:", dict(Counter(r["condition"] for r in new)))
    print("  messages:", dict(Counter(r["refusal"] for r in new)))
    if new and not args.dry_run:
        gz = path.with_name("calls.jsonl.gz")
        if gz.exists() and not path.exists():          # keep one file: append inside the gzip
            old = gzip.open(gz, "rt", encoding="utf-8").read()
            with gzip.open(gz, "wt", encoding="utf-8") as f:
                f.write(old + "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in new))
            path = gz
        else:
            base.append_lines(path, new)
        print(f"  appended {len(new)} records to {path.relative_to(base.ROOT)}")


if __name__ == "__main__":
    main()
