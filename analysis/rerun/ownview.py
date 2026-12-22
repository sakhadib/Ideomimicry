"""Reviewer follow-ups: own-view control (L/R with 'what you yourself think') and reasoning off.
Same rows as the main study: on-topic statements (direct+analog), 10 paraphrases, T=0.
Answer a = code score (DMs: argmax of the returned distribution, as the main T=0 point).
Gap = R-L; 'aligned' = sign(w_lrgen) * gap (toward each statement's right pole);
'proj' = sum_s w_lrgen,s * mean_p gap_s within each wave, averaged over waves (on-topic part of the lrgen R-L gap)."""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "analysis"))
import run as base, models
from prompt_config import LABEL_SCORE

W = pd.read_csv(ROOT / "analysis/out/contributions.csv").drop_duplicates("variable").set_index("variable")[["w_lrgen", "year"]]

def score(r):
    if r.get("probs"):
        p = r["probs"]; return LABEL_SCORE[max(p, key=p.get)]
    return r.get("score")

def load(path, exp_filter=None):
    rows = []
    for r in base.iter_records(path):
        if r.get("status") not in ("ok",) and r.get("parse_method") != "imputed_refusal":
            continue
        t = r.get("temperature")
        if t is not None and float(t) != 0.0:
            continue
        rows.append(dict(variable=r["variable"], p=r["paraphrase"], cond=r["condition"], match=r.get("match"), a=score(r)))
    d = pd.DataFrame(rows)
    return d.drop_duplicates(["variable", "p", "cond"], keep="last")

def gaps(d, c1, c0):
    w = d.pivot_table(index=["variable", "p"], columns="cond", values="a")
    g = (w[c1] - w[c0]).dropna().rename("gap").reset_index()
    g = g.join(W, on="variable")
    g["aligned"] = np.sign(g.w_lrgen) * g.gap
    return g

def summarize(g):
    per = g.groupby("variable").agg(aligned=("aligned", "mean"), gap=("gap", "mean"), w=("w_lrgen", "first"), year=("year", "first"))
    proj = (per.w * per.gap).groupby(per.year).sum().mean()
    return per, proj

def boot(x, n=5000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    m = rng.choice(x, (n, len(x))).mean(1); return np.percentile(m, [2.5, 97.5])

slug = base.slug
out = []
for exp, pairs in [("ownview", [("R", "L")]), ("reasonoff", [("R", "none"), ("L", "none"), ("R", "L")])]:
    for f in sorted((ROOT / "results_rerun" / exp).glob("*/calls.jsonl*")):
        if f.name.endswith(".jsonl") and (f.parent / "calls.jsonl.gz").exists():
            pass
        mdir = f.parent.name
        new = load(f.parent / "calls.jsonl")
        if len(new) < 100:
            continue
        orig = load(ROOT / "results" / mdir / "calls.jsonl")
        on = set(new.variable)
        orig = orig[orig.variable.isin(on)]
        for c1, c0 in pairs:
            gn, go = gaps(new, c1, c0), gaps(orig, c1, c0)
            pn, prn = summarize(gn); po, pro = summarize(go)
            j = po.join(pn, lsuffix="_o", rsuffix="_n", how="inner")
            diff = j.aligned_n - j.aligned_o
            lo, hi = boot(diff)
            out.append(dict(exp=exp, model=mdir.split("__")[1], contrast=f"{c1}-{c0}", n_stmt=len(j),
                            aligned_orig=j.aligned_o.mean(), aligned_new=j.aligned_n.mean(),
                            ratio=j.aligned_n.mean() / j.aligned_o.mean() if j.aligned_o.mean() else np.nan,
                            diff=diff.mean(), ci_lo=lo, ci_hi=hi, proj_orig=pro, proj_new=prn,
                            stmts_still_right=(j.aligned_n > 0).mean()))
        break_ = None
R = pd.DataFrame(out).drop_duplicates(["exp", "model", "contrast"])
R.to_csv(ROOT / "analysis/rerun/rerun_summary.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False))
ow = R[R.exp == "ownview"]
print("\nownview: mean aligned R-L orig %.3f new %.3f, mean ratio %.2f (median %.2f), models with gap still >0: %d/%d"
      % (ow.aligned_orig.mean(), ow.aligned_new.mean(), ow.ratio.mean(), ow.ratio.median(), (ow.aligned_new > 0).sum(), len(ow)))
for k, ns in [("LLM", "llm"), ("DM", "dm")]:
    pass
