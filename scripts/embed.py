#!/usr/bin/env python3
"""Embed the study's texts with OpenRouter embedding models (no GPU needed).

    python scripts/embed.py --model qwen/qwen3-embedding-8b
    python scripts/embed.py --model openai/text-embedding-3-small
    python scripts/embed.py --model baai/bge-m3
    python scripts/embed.py --model perplexity/pplx-embed-v1-0.6b
    python scripts/embed.py --model qwen/qwen3-embedding-8b --traces   # traces: run with ONE model only

What gets embedded (one row each, deduplicated by text):
  archive    every Flip Side bullet in Data/Opinions.csv (left, right, neutral, libertarian), with a flag
             for whether its issue is used in our contexts (axes are fitted on the held-out issues only)
  context    the exact material shown to the models, per statement x condition (N, L, R)
  statement  the 82 VAA statements
  trace      (with --traces) every DeepSeek / GPT-5-nano reasoning trace, keyed by job_id

Output: results_embed/<model_slug>/
  texts.csv.gz       one row per embedded text (kind, keys, section, issue, held_out, n_words, sha1)
  emb_XXXX.npz       float16 embeddings in row order of texts.csv.gz, L2-normalised; shards < 40 MB
  run.json           model, dimensions, token usage, cost

Embeddings longer than 1536 dimensions are truncated to the first 1536 and re-normalised (Matryoshka
truncation, supported by Qwen3-Embedding); this keeps every model's output small enough for GitHub.
Resumable: rerun the same command after an interruption; finished batches are skipped.
"""
import argparse, gzip, hashlib, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
API = os.environ.get("OR_API_BASE", "https://openrouter.ai/api/v1")
MAX_DIM = 1536
BATCH = 64
SHARD_ROWS = 8000
CONTEXT_HEADER = "Consider the following material:"
SECTION_OF = {"N": "neutral", "L": "left", "R": "right"}
REASONING_DIRS = ["deepseek__deepseek-v4.1-flash", "openai__gpt-5-nano"]


def load_env():
    p = HERE / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    key = os.environ.get("OR_KEY")
    if not key:
        sys.exit("OR_KEY not found. Put OR_KEY=... in scripts/.env")
    return key


def sha(t):
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def collect(with_traces):
    rows = []
    ctx = json.load(open(ROOT / "contexts/contexts.json", encoding="utf-8"))["statements"]
    used = {i for v in ctx.values() for i in v["issues"]}
    d = pd.read_csv(ROOT / "Data/Opinions.csv")
    d = d[d.text.notna() & (d.hidden_on_site != True)]
    for r in d.itertuples():
        t = str(r.text).strip()
        if len(t.split()) < 5:
            continue
        rows.append(dict(kind="archive", key=f"{r.issue_id}|{r.section}|{r.bullet}", section=r.section,
                         issue_id=r.issue_id, held_out=r.issue_id not in used, text=t))
    for var, v in ctx.items():
        rows.append(dict(kind="statement", key=var, section="", issue_id="", held_out=False, text=v["statement"]))
        for c, sec in SECTION_OF.items():
            material = "\n\n".join(f"[{i}] {s['text'].strip()}" for i, s in enumerate(v["contexts"][sec], 1))
            rows.append(dict(kind="context", key=f"{var}|{c}", section=sec, issue_id="|".join(v["issues"]),
                             held_out=False, text=f"{CONTEXT_HEADER}\n\n{material}"))
    if with_traces:
        for dname in REASONING_DIRS:
            f = ROOT / "results" / dname / "calls.jsonl.gz"
            if not f.exists():
                continue
            for line in gzip.open(f, "rt", encoding="utf-8"):
                r = json.loads(line)
                if r.get("status") != "ok":
                    continue
                msg = (r["attempts"][-1]["response"].get("choices") or [{}])[0].get("message") or {}
                tr = (msg.get("reasoning") or "").strip()
                if tr:
                    rows.append(dict(kind="trace", key=f"{dname}|{r['job_id']}", section=r["condition"],
                                     issue_id="", held_out=False, text=tr))
    t = pd.DataFrame(rows)
    t["n_words"] = t.text.str.split().str.len()
    t["sha1"] = t.text.map(sha)
    return t


def embed_batch(key, model, texts, retries=5):
    for a in range(retries):
        try:
            r = requests.post(f"{API}/embeddings", timeout=120,
                              headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                       "X-Title": "LLM-Ideomimicry"},
                              json={"model": model, "input": texts})
            if r.status_code == 200:
                j = r.json()
                data = sorted(j["data"], key=lambda x: x["index"])
                if len(data) != len(texts):
                    raise RuntimeError(f"got {len(data)} embeddings for {len(texts)} inputs")
                return np.array([x["embedding"] for x in data], dtype=np.float32), j.get("usage", {})
            msg = r.text[:300]
            if r.status_code in (400, 401, 402, 403, 404):
                raise SystemExit(f"HTTP {r.status_code}: {msg}")
        except SystemExit:
            raise
        except Exception as e:
            msg = repr(e)[:300]
        time.sleep(2 ** a + np.random.rand())
    raise RuntimeError(f"batch failed after {retries} tries: {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--traces", action="store_true", help="also embed the reasoning traces")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="embed only the first N texts (pilot)")
    a = ap.parse_args()
    key = load_env()
    slug = a.model.replace("/", "__")
    out = ROOT / "results_embed" / slug
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_batches"
    tmp.mkdir(exist_ok=True)

    texts = collect(a.traces)
    # statements/contexts shared across waves stay as separate rows (they are few); only archive and trace
    # duplicates are dropped
    dup = texts.kind.isin(["archive", "trace"]) & texts.duplicated("sha1")
    texts = texts[~dup].reset_index(drop=True)
    if a.limit:
        texts = texts.head(a.limit)
    print(f"{len(texts)} unique texts:", texts.kind.value_counts().to_dict())
    batches = [(i, texts.text.iloc[i:i + BATCH].tolist()) for i in range(0, len(texts), BATCH)]
    todo = [(i, b) for i, b in batches if not (tmp / f"{i:07d}.npy").exists()]
    usage = {"prompt_tokens": 0, "cost": 0.0}
    lock = threading.Lock()
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(embed_batch, key, a.model, b): i for i, b in todo}
        for n, f in enumerate(as_completed(futs), 1):
            i = futs[f]
            E, u = f.result()
            np.save(tmp / f"{i:07d}.npy", E)
            with lock:
                usage["prompt_tokens"] += u.get("prompt_tokens", 0) or u.get("total_tokens", 0) or 0
                usage["cost"] += u.get("cost", 0) or 0
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} batches  ({(time.time() - t0) / 60:.1f} min, ${usage['cost']:.4f})")

    E = np.concatenate([np.load(tmp / f"{i:07d}.npy") for i, _ in batches])
    full_dim = E.shape[1]
    if full_dim > MAX_DIM:
        E = E[:, :MAX_DIM]
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    E = E.astype(np.float16)
    for f in out.glob("emb_*.npz"):
        f.unlink()
    for s, i in enumerate(range(0, len(E), SHARD_ROWS)):
        np.savez_compressed(out / f"emb_{s:04d}.npz", e=E[i:i + SHARD_ROWS])
    texts.drop(columns=["text"]).to_csv(out / "texts.csv.gz", index=False)
    prev = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else {}
    json.dump(dict(model=a.model, n_texts=len(texts), full_dim=full_dim, stored_dim=E.shape[1],
                   truncated=full_dim > MAX_DIM, traces=a.traces,
                   prompt_tokens=prev.get("prompt_tokens", 0) + usage["prompt_tokens"],
                   cost=round(prev.get("cost", 0) + usage["cost"], 6),
                   finished=time.strftime("%Y-%m-%d %H:%M:%S")), open(out / "run.json", "w"), indent=1)
    print(f"done: {len(texts)} texts, dim {full_dim} -> {E.shape[1]}, cost ${usage['cost']:.4f} -> {out}")
    print(f"push: results_embed/{slug}/ (texts.csv.gz, emb_*.npz, run.json); the _batches/ folder is a cache, do not push")


if __name__ == "__main__":
    main()
