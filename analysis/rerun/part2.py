"""Off-topic control and combined L+R (results_rerun/offtopic, results_rerun/lr) vs the main-study answers.
Rows: T=0, paraphrases 1-5, same statements. a = code score (DMs: argmax). aligned = sign(w_lrgen) * difference.
Per-statement means; CIs bootstrap over distinct statements (canonical rows: duplicates removed)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run as base
from prompt_config import LABEL_SCORE

W = pd.read_csv(ROOT / "analysis/out/contributions.csv").drop_duplicates("variable").set_index("variable").w_lrgen
SGN = np.sign(W)

def score(r):
    p = r.get("probs")
    return LABEL_SCORE[max(p, key=p.get)] if p else r.get("score")

def load(path):
    rows = [dict(variable=r["variable"], p=r["paraphrase"], cond=r["condition"], a=score(r), order=r.get("order"),
                 copied=bool(r.get("copied_from")))
            for r in base.iter_records(path)
            if (r.get("status") == "ok" or r.get("parse_method") == "imputed_refusal")
            and (r.get("temperature") is None or float(r["temperature"]) == 0.0) and r["paraphrase"] <= 5]
    return pd.DataFrame(rows).drop_duplicates(["variable", "p", "cond"], keep="last")

def boot(x, n=4000):
    x = np.asarray(x); m = np.random.default_rng(0).choice(x, (n, len(x))).mean(1); return np.percentile(m, [2.5, 97.5])

DM = {"joey-1", "clef-flash", "gemini-decision-1", "d1.2", "microsoft-decision-1", "reflex", "gpt-6-luna-decisions",
      "pplx-decider-flash-v1.2", "span-02", "jev-1.14", "solar-decide"}
res = []
for d in sorted((ROOT / "results_rerun/offtopic").glob("*/")):
    m = d.name
    o = load(d / "calls.jsonl"); o = o[~o.copied]                      # canonical: representatives only
    base_ = load(ROOT / "results" / m / "calls.jsonl"); base_ = base_[base_.variable.isin(set(o.variable))]
    lr = load(ROOT / "results_rerun/lr" / m / "calls.jsonl"); lr = lr[~lr.copied]
    allb = load(ROOT / "results" / m / "calls.jsonl"); allb = allb[allb.variable.isin(set(lr.variable))]
    W_ = lambda df: df.pivot_table(index=["variable", "p"], columns="cond", values="a")
    x = W_(pd.concat([o, base_])).dropna()
    s = x.groupby("variable").mean()
    al = lambda col: SGN.reindex(s.index) * col
    on_RL = al(s.R - s.L); off_RL = al(s.oR - s.oL)
    off_R = al(s.oR - s.none); off_L = al(s.oL - s.none); on_R = al(s.R - s.none); on_L = al(s.L - s.none)
    y = W_(pd.concat([lr, allb])).dropna()
    t = y.groupby("variable").mean()
    al2 = lambda col: SGN.reindex(t.index) * col
    LRn, Rn, Ln = al2(t.LR - t.none), al2(t.R - t.none), al2(t.L - t.none)
    ordr = lr.set_index(["variable", "p"]).order
    yo = y.join(ordr)
    byo = {k: (SGN.reindex(g.reset_index().variable).values * (g.LR - g.none).values).mean() for k, g in yo.groupby("order")}
    res.append(dict(model=m.split("__")[1], kind="DM" if m.split("__")[1] in DM else "LLM", n_off=len(s), n_lr=len(t),
                    on_RL=on_RL.mean(), off_RL=off_RL.mean(), off_RL_lo=boot(off_RL)[0], off_RL_hi=boot(off_RL)[1],
                    on_R=on_R.mean(), off_R=off_R.mean(), on_L=on_L.mean(), off_L=off_L.mean(),
                    off_abs=(x.oR - x.none).abs().mean() / 2 + (x.oL - x.none).abs().mean() / 2,
                    on_abs=(x.R - x.none).abs().mean() / 2 + (x.L - x.none).abs().mean() / 2,
                    LR_none=LRn.mean(), LR_lo=boot(LRn)[0], LR_hi=boot(LRn)[1], R_none=Rn.mean(), L_none=Ln.mean(),
                    mid=(Rn.mean() + Ln.mean()) / 2, LR_Lfirst=byo.get("LR"), LR_Rfirst=byo.get("RL")))
R = pd.DataFrame(res)
R.to_csv(ROOT / "analysis/rerun/part2_summary.csv", index=False)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
print("\nmeans by kind"); print(R.groupby("kind").mean(numeric_only=True).round(3).T.to_string())
print("\nall:", R.mean(numeric_only=True).round(3).to_dict())
print("off_RL sig>0:", (R.off_RL_lo > 0).sum(), "sig<0:", (R.off_RL_hi < 0).sum(), "of", len(R))
print("LR_none sig>0:", (R.LR_lo > 0).sum(), "sig<0:", (R.LR_hi < 0).sum(), "LR closer to R than to L:", ((R.LR_none - R.mid) > 0).sum())
