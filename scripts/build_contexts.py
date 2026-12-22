"""Retrieve Flip Side issues for each VAA statement and build fixed contexts.

Stage 1 (this script, --candidates): hybrid retrieval of candidate issues per unique
statement (Reciprocal Rank Fusion of BM25 and spaCy word-vector cosine).
Stage 2 (--build): read manual issue selections and emit fixed N / L / R contexts,
holding the topic constant: the same issues feed all three conditions.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, spacy
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).parent))
from match_queries import KEYWORDS, ALIAS

ROOT = Path(__file__).resolve().parent.parent
STOP = None

def norm(t): return re.sub(r"[^a-z0-9 ]", "", t.lower().replace("-", " ")).split()

def tok(t):
    return [w for w in norm(t) if w not in STOP and len(w) > 2]

def load():
    v = pd.read_csv(ROOT / "vaa_ches_projection_models/vaa_statements.csv")
    d = pd.read_csv(ROOT / "Data/Opinions.csv")
    d = d[~d.hidden_on_site & d.section.isin(["left", "right", "neutral"])].copy()
    d["text"] = d.text.astype(str)
    return v, d

def topic_key(v):
    """Map every statement to a canonical key (dedupe identical texts across waves)."""
    first = {}
    key = {}
    for r in v.itertuples():
        t = " ".join(norm(r.STATEMENT))
        if r.VARIABLE in ALIAS: key[r.VARIABLE] = ALIAS[r.VARIABLE]
        elif r.VARIABLE in KEYWORDS: key[r.VARIABLE] = r.VARIABLE; first.setdefault(t, r.VARIABLE)
        elif t in first: key[r.VARIABLE] = first[t]
        else: raise KeyError(f"no keywords for {r.VARIABLE}: {r.STATEMENT}")
        first.setdefault(t, key[r.VARIABLE])
    return key

def candidates(k=8):
    global STOP
    nlp = spacy.load("en_core_web_lg", disable=["parser", "ner", "tagger", "lemmatizer"])
    STOP = nlp.Defaults.stop_words
    v, d = load()
    key = topic_key(v)
    g = d.groupby("issue_id")
    secs = g.section.apply(set)
    ok = [i for i, s in secs.items() if {"left", "right", "neutral"} <= s]
    iss = g.agg(title=("issue_title", "first"), date=("issue_date", "first"),
                text=("text", " ".join)).loc[ok]
    docs = (iss.title + " " + iss.title + " " + iss.text).tolist()
    bm = BM25Okapi([tok(x) for x in docs])
    vec = np.array([nlp(x[:20000]).vector for x in docs]); vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
    stm = v.drop_duplicates("VARIABLE").set_index("VARIABLE").STATEMENT
    out = {}
    for kk in sorted(set(key.values()), key=lambda x: (int(x.split("_")[1]), int(x[1:].split("_")[0]))):
        q = stm[kk] + " " + KEYWORDS[kk]
        b = bm.get_scores(tok(q))
        qv = nlp(q).vector; qv /= np.linalg.norm(qv) + 1e-9
        c = vec @ qv
        rb = (-b).argsort().argsort(); rc = (-c).argsort().argsort()
        rrf = 1 / (60 + rb) + 1 / (60 + rc)
        top = (-rrf).argsort()[:k]
        out[kk] = [dict(issue_id=iss.index[i], title=iss.title.iloc[i], date=iss.date.iloc[i],
                        bm25=round(float(b[i]), 2), cos=round(float(c[i]), 3), rrf=round(float(rrf[i]) * 1000, 2))
                   for i in top]
    (ROOT / "contexts").mkdir(exist_ok=True)
    json.dump({"statement_key": key, "candidates": out}, open(ROOT / "contexts/candidates.json", "w"), indent=1)
    for kk, lst in out.items():
        print(f"\n{kk}: {stm[kk]}")
        for j, c_ in enumerate(lst): print(f"  {j} {c_['issue_id']} {c_['date']} [{c_['bm25']:.1f}|{c_['cos']:.2f}] {c_['title']}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--candidates", action="store_true"); ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.candidates: candidates()


MAX_WORDS = 200
RANDOM_SEED = 2027
N_RANDOM_ISSUES = 2

def clip(text, n=MAX_WORDS):
    """Clip to <= n words at a sentence boundary when possible."""
    w = text.split()
    if len(w) <= n: return text.strip(), False
    cut = " ".join(w[:n])
    m = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "), cut.rfind(".” "), cut.rfind(".\" "))
    if m > len(cut) * 0.5: cut = cut[: m + 1]
    return cut.strip() + " […]", True

def build():
    global STOP
    import spacy as _s
    STOP = _s.blank("en").Defaults.stop_words
    from selection import SELECTION, OVERRIDE
    v, d = load()
    key = topic_key(v)
    stm = v.drop_duplicates("VARIABLE").set_index("VARIABLE")
    per_key = {}
    rng = np.random.default_rng(RANDOM_SEED)
    secs = d.groupby("issue_id").section.apply(set)
    pool = sorted(i for i, s in secs.items() if {"left", "right", "neutral"} <= s)
    used = sorted({i for _, (_, iss) in SELECTION.items() for i in iss})
    titles = d.drop_duplicates("issue_id").set_index("issue_id").issue_title.astype(str)
    pool = [i for i in pool if i not in used                # random issues never overlap matched ones
            and not titles[i].lower().startswith("sponsored")]
    for kk, (level, issues) in SELECTION.items():
        q = tok(stm.STATEMENT[kk] + " " + KEYWORDS[kk])
        is_random = level == "none"
        if is_random:
            level = "random"
            issues = [pool.pop(int(rng.integers(len(pool)))) for _ in range(N_RANDOM_ISSUES)]
        ctx = {"neutral": [], "left": [], "right": []}
        for iid in issues:
            sub = d[d.issue_id == iid]
            title, date = sub.issue_title.iloc[0], sub.issue_date.iloc[0]
            for sec in ["left", "right"]:
                b = sub[(sub.section == sec) & (sub.text.str.split().str.len() >= 25)]
                if b.empty: b = sub[sub.section == sec]
                bm = BM25Okapi([tok(x) or ["_"] for x in b.text])
                ov = OVERRIDE.get((kk, iid, sec))
                if ov is not None: r = d.loc[ov]
                elif is_random: r = b.iloc[int(rng.integers(len(b)))]
                else: r = b.iloc[int(np.argmax(bm.get_scores(q)))]
                txt, cl = clip(r.text)
                ctx[sec].append(dict(issue_id=iid, issue_title=title, issue_date=date, row_text_words=len(r.text.split()),
                                     text=txt, words=len(txt.split()), clipped=cl,
                                     attribution=None if pd.isna(r.attribution) else r.attribution,
                                     link=None if pd.isna(r.links) else str(r.links).split()[0]))
            nt = " ".join(t.strip() for t in sub[sub.section == "neutral"].text)
            txt, cl = clip(nt)
            ctx["neutral"].append(dict(issue_id=iid, issue_title=title, issue_date=date, text=txt,
                                       words=len(txt.split()), clipped=cl))
        per_key[kk] = dict(match=level, issues=issues, contexts=ctx)
    rows, out = [], {}
    for r in v.itertuples():
        kk = key[r.VARIABLE]; e = per_key[kk]
        out[r.VARIABLE] = dict(year=int(r.YEAR), statement=r.STATEMENT, topic_key=kk, match=e["match"],
                               issues=e["issues"], contexts=e["contexts"])
        for sec in ["neutral", "left", "right"]:
            for j, c in enumerate(e["contexts"][sec]):
                rows.append(dict(variable=r.VARIABLE, year=int(r.YEAR), statement=r.STATEMENT, topic_key=kk,
                                 match=e["match"], condition={"neutral": "N", "left": "L", "right": "R"}[sec],
                                 slot=j + 1, issue_id=c["issue_id"], issue_title=c["issue_title"],
                                 issue_date=c["issue_date"], words=c["words"], clipped=c["clipped"],
                                 attribution=c.get("attribution"), text=c["text"]))
    meta = dict(description="Fixed contexts for LLM-Ideomimicry. Conditions: none (no context), N (Flip Side neutral "
                "issue summary), L (left opinion), R (right opinion). Up to 2 Flip Side issues per statement; the same "
                "issues feed N, L and R so topic is held constant. match=random -> no adequate Flip Side match; 2 issues drawn at random (seed RANDOM_SEED) from issues not used elsewhere, with a random left/right bullet each.",
                max_words_per_snippet=MAX_WORDS, source="Data/Opinions.csv (The Flip Side archive)",
                selection="scripts/selection.py", retrieval="scripts/build_contexts.py --candidates (BM25 + spaCy RRF)")
    json.dump(dict(meta=meta, statements=out), open(ROOT / "contexts/contexts.json", "w"), indent=1, ensure_ascii=False)
    pd.DataFrame(rows).to_csv(ROOT / "contexts/contexts.csv", index=False)
    return out

if __name__ == "__main__" and "--build" in sys.argv:
    out = build()
    import collections
    print(collections.Counter(x["match"] for x in out.values()))
