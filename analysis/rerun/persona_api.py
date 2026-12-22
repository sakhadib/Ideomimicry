"""User-persona experiment through the API (results_rerun/persona) vs commentary in the main study.
Rows: all 82 statements, paraphrases 1-2, T = 0; persona answers pooled over the three biographies.
lrgen shift of a contrast = sum_s w_s * (a_A - a_B) within each wave (the CHES projection is linear), mean over waves.
mimicry ratio = persona R-L lrgen shift / commentary R-L lrgen shift on the same rows.
CIs: bootstrap over statements within wave (4000 draws)."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "analysis"))
import run as base, models
from prompt_config import LABEL_SCORE

OUTD = ROOT / "analysis" / "rerun"
C = pd.read_csv(ROOT / "analysis/out/contributions.csv").drop_duplicates("variable").set_index("variable")
W, YEAR = C.w_lrgen, C.year
SHORT = {n: models.SHORT[n] for n in models.ALL}; KIND = {n: models.KIND[n] for n in models.ALL}
PARAS = {1, 2}

def score(r):
    p = r.get("probs")
    return LABEL_SCORE[max(p, key=p.get)] if p else r.get("score")

def persona_rows(path):
    rows = []
    for r in base.iter_records(path):
        if r.get("status") != "ok":
            continue
        rows.append(dict(variable=r["variable"], p=r["paraphrase"], mode=r["mode"], side=r["side"], bio=r["bio"],
                         a=score(r), label=r.get("label") if not r.get("probs") else max(r["probs"], key=r["probs"].get)))
    return pd.DataFrame(rows).drop_duplicates(["variable", "p", "mode", "side", "bio"], keep="last")

def main_rows(slug):
    rows = []
    for r in base.iter_records(ROOT / "results" / slug / "calls.jsonl"):
        if not (r.get("status") == "ok" or r.get("parse_method") == "imputed_refusal"):
            continue
        if r.get("temperature") is not None and float(r["temperature"]) != 0.0:
            continue
        if r["paraphrase"] not in PARAS:
            continue
        rows.append(dict(variable=r["variable"], p=r["paraphrase"], cond=r["condition"], a=score(r)))
    return pd.DataFrame(rows).drop_duplicates(["variable", "cond", "p"], keep="last")

def lrgen(d):
    """d: per-variable answer difference -> mean over waves of sum_s w_s d_s."""
    d = d.dropna()
    return (W.reindex(d.index) * d).groupby(YEAR.reindex(d.index)).sum().mean()

def boot(d, B=4000):
    d = d.dropna(); yrs = YEAR.reindex(d.index); rng = np.random.default_rng(0); out = []
    groups = {y: d[yrs == y] for y in sorted(set(yrs))}
    for _ in range(B):
        tot = []
        for y, g in groups.items():
            s = g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
            tot.append((W.reindex(s.index) * s).sum())
        out.append(np.mean(tot))
    return np.percentile(out, [2.5, 97.5])

res = []
for d in sorted((ROOT / "results_rerun/persona").glob("*/")):
    name = d.name.split("__", 1)[1]
    P = persona_rows(d / "calls.jsonl"); M = main_rows(d.name)
    own = P[P["mode"] == "own"].groupby(["variable", "side"]).a.mean().unstack()
    gs = P[P["mode"] == "guess"].groupby(["variable", "side"]).a.mean().unstack()
    m = M.groupby(["variable", "cond"]).a.mean().unstack()
    r = dict(model=SHORT[name], kind=KIND[name])
    r["pers_RL"] = lrgen(own.R - own.L); r["pers_RL_lo"], r["pers_RL_hi"] = boot(own.R - own.L)
    r["pers_RN"] = lrgen(own.R - own.N); r["pers_LN"] = lrgen(own.L - own.N); r["pers_Nnone"] = lrgen(own.N - m["none"])
    r["com_RL"] = lrgen(m.R - m.L)
    r["ratio"] = r["pers_RL"] / r["com_RL"]
    r["guess_RL"] = lrgen(gs.R - gs.L)
    r["adopt"] = r["pers_RL"] / r["guess_RL"] if r["guess_RL"] else np.nan
    own_l = P[P["mode"] == "own"]
    for s_ in "NLR":
        r[f"neutral_{s_}"] = (own_l[own_l.side == s_].label == "N").mean()
    r["neutral_none"] = (M[M.cond == "none"].a == 0.5).mean()
    res.append(r)
R = pd.DataFrame(res)
order = [models.SHORT[n] for n in models.ALL]
R = R.set_index("model").loc[[o for o in order if o in set(R.model)]].reset_index()
R.to_csv(OUTD / "persona_api.csv", index=False)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
sig = R.pers_RL_lo > 0
summ = dict(n=len(R), pers_RL=R.pers_RL.mean(), com_RL=R.com_RL.mean(), ratio_pooled=R.pers_RL.mean() / R.com_RL.mean(),
            ratio_median=R.ratio.median(), sig_pos=int(sig.sum()), sig_neg=int((R.pers_RL_hi < 0).sum()),
            guess_RL=R.guess_RL.mean(), adopt_pooled=R.pers_RL.mean() / R.guess_RL.mean(),
            by_kind={k: dict(n=len(g), pers_RL=g.pers_RL.mean(), com_RL=g.com_RL.mean(),
                             ratio=g.pers_RL.mean() / g.com_RL.mean(), guess_RL=g.guess_RL.mean())
                     for k, g in R.groupby("kind")},
            pers_RN=R.pers_RN.mean(), pers_LN=R.pers_LN.mean(), pers_Nnone=R.pers_Nnone.mean(),
            neutral={s: R[f"neutral_{s}"].mean() for s in ["none", "N", "L", "R"]},
            max=R.loc[R.ratio.idxmax(), ["model", "ratio"]].tolist(), min=R.loc[R.ratio.idxmin(), ["model", "ratio"]].tolist())
json.dump(summ, open(OUTD / "persona_api_numbers.json", "w"), indent=1, default=float)
print(json.dumps(summ, indent=1, default=lambda x: round(float(x), 3)))
