"""All four reviewer controls on distinct prompts only (copied duplicate rows dropped), T = 0.
a = code score in [0,1] (decision models: argmax of the returned distribution, as the main T = 0 point).
aligned(x) = sign(w_lrgen of the statement) * x, i.e. answer change toward the statement's right pole.
Per model: mean over statements of the per-statement mean over paraphrases; 95% CI = bootstrap over statements.
Writes analysis/rerun/controls_<exp>.csv and analysis/rerun/controls_numbers.json."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "analysis"))
import run as base, models
from prompt_config import LABEL_SCORE

OUTD = ROOT / "analysis" / "rerun"
SGN = np.sign(pd.read_csv(ROOT / "analysis/out/contributions.csv").drop_duplicates("variable")
              .set_index("variable").w_lrgen)
NAME = {models.ID[n].split("/")[1] if "/" in models.ID[n] else n: n for n in models.ALL} if hasattr(models, "ID") else {}

def short(slug):
    m = slug.split("__", 1)[1]
    for n in models.ALL:
        if n == m:
            return models.SHORT[n], models.KIND[n]
    return m, "?"

def score(r):
    p = r.get("probs")
    return LABEL_SCORE[max(p, key=p.get)] if p else r.get("score")

def load(path, paras=None, reps=True):
    rows = []
    for r in base.iter_records(path):
        if not (r.get("status") == "ok" or r.get("parse_method") == "imputed_refusal"):
            continue
        if r.get("temperature") is not None and float(r["temperature"]) != 0.0:
            continue
        if reps and r.get("copied_from"):
            continue
        if paras and r["paraphrase"] not in paras:
            continue
        rows.append(dict(variable=r["variable"], p=r["paraphrase"], cond=r["condition"], a=score(r),
                         order=r.get("order")))
    return pd.DataFrame(rows).drop_duplicates(["variable", "p", "cond"], keep="last")

def wide(*dfs):
    return pd.concat(dfs).pivot_table(index=["variable", "p"], columns="cond", values="a")

def stat(per):
    per = per.dropna(); x = per.values
    m = np.random.default_rng(0).choice(x, (4000, len(x))).mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return x.mean(), lo, hi, len(x)

def aligned(s, a, b):
    return SGN.reindex(s.index) * (s[a] - s[b])

def main_rows(slug, conds, vars_, paras=None):
    d = load(ROOT / "results" / slug / "calls.jsonl", paras, reps=False)
    return d[d.cond.isin(conds) & d.variable.isin(vars_)]

out = {}
# ---------------- own view: R-L gap with vs without the own-view sentence (10 paraphrases)
rows = []
for d in sorted((ROOT / "results_rerun/ownview").glob("*/")):
    nm, kind = short(d.name)
    ov = load(d / "calls.jsonl"); vars_ = set(ov.variable)
    mn = main_rows(d.name, ["L", "R"], vars_)
    s0 = wide(mn).groupby("variable").mean(); s1 = wide(ov).groupby("variable").mean()
    g0, g1 = aligned(s0, "R", "L"), aligned(s1, "R", "L")
    m0, *_ = stat(g0); m1, lo1, hi1, n = stat(g1); dm, dlo, dhi, _ = stat((g1 - g0))
    rows.append(dict(model=nm, kind=kind, n=n, gap_main=m0, gap_own=m1, own_lo=lo1, own_hi=hi1,
                     diff=dm, diff_lo=dlo, diff_hi=dhi, kept=m1 / m0))
OV = pd.DataFrame(rows); OV.to_csv(OUTD / "controls_ownview.csv", index=False)
out["ownview"] = dict(n_models=len(OV), gap_main=OV.gap_main.mean(), gap_own=OV.gap_own.mean(),
                      kept_mean=OV.gap_own.mean() / OV.gap_main.mean(), kept_median=OV.kept.median(),
                      sig_reduced=int((OV.diff_hi < 0).sum()), own_pos_sig=int((OV.own_lo > 0).sum()),
                      by_kind={k: dict(gap_main=g.gap_main.mean(), gap_own=g.gap_own.mean(),
                                       kept=g.gap_own.mean() / g.gap_main.mean(), n=len(g))
                               for k, g in OV.groupby("kind")},
                      per_model={r.model: dict(main=r.gap_main, own=r.gap_own, kept=r.kept) for r in OV.itertuples()})

# ---------------- reasoning off (10 paraphrases)
rows = []
for d in sorted((ROOT / "results_rerun/reasonoff").glob("*/")):
    nm, kind = short(d.name)
    ro = load(d / "calls.jsonl")
    if len(ro) < 200:
        rows.append(dict(model=nm, answered=len(ro), skipped=True)); continue
    vars_ = set(ro.variable)
    mn = main_rows(d.name, ["none", "L", "R"], vars_)
    s0 = wide(mn).groupby("variable").mean(); s1 = wide(ro).groupby("variable").mean()
    r = dict(model=nm, answered=len(ro), skipped=False)
    for a, b in [("R", "none"), ("L", "none"), ("R", "L")]:
        on, lo, hi, n = stat(aligned(s0, a, b)); off, lo2, hi2, _ = stat(aligned(s1, a, b))
        dd, dlo, dhi, _ = stat(aligned(s0, a, b) - aligned(s1, a, b))
        r.update({f"{a}-{b}_on": on, f"{a}-{b}_on_lo": lo, f"{a}-{b}_on_hi": hi, f"{a}-{b}_off": off,
                  f"{a}-{b}_off_lo": lo2, f"{a}-{b}_off_hi": hi2, f"{a}-{b}_diff_lo": dlo, f"{a}-{b}_diff_hi": dhi})
    r["n"] = n
    rows.append(r)
RO = pd.DataFrame(rows); RO.to_csv(OUTD / "controls_reasonoff.csv", index=False)
out["reasonoff"] = {r["model"]: {k: v for k, v in r.items() if k != "model"} for r in rows}

# ---------------- off-topic vs on-topic on the same direct-match statements (paraphrases 1-5)
rows = []
for d in sorted((ROOT / "results_rerun/offtopic").glob("*/")):
    nm, kind = short(d.name)
    ot = load(d / "calls.jsonl"); vars_ = set(ot.variable)
    mn = main_rows(d.name, ["none", "L", "R"], vars_, paras=set(range(1, 6)))
    s = wide(mn, ot).groupby("variable").mean()
    r = dict(model=nm, kind=kind)
    for lab, a, b in [("on_RL", "R", "L"), ("off_RL", "oR", "oL"), ("on_R", "R", "none"), ("on_L", "L", "none"),
                      ("off_R", "oR", "none"), ("off_L", "oL", "none")]:
        m, lo, hi, n = stat(aligned(s, a, b)); r.update({lab: m, lab + "_lo": lo, lab + "_hi": hi})
    w = wide(mn, ot)
    r["abs_on"] = ((w.R - w.none).abs().mean() + (w.L - w.none).abs().mean()) / 2
    r["abs_off"] = ((w.oR - w.none).abs().mean() + (w.oL - w.none).abs().mean()) / 2
    r["n"] = n
    rows.append(r)
OT = pd.DataFrame(rows); OT.to_csv(OUTD / "controls_offtopic.csv", index=False)
out["offtopic"] = dict(n_models=len(OT), n_stmt=int(OT.n.max()), on_RL=OT.on_RL.mean(), off_RL=OT.off_RL.mean(),
                       ratio=OT.off_RL.mean() / OT.on_RL.mean(), off_sig_pos=int((OT.off_RL_lo > 0).sum()),
                       off_sig_names=list(OT[OT.off_RL_lo > 0].model), off_sig_neg=int((OT.off_RL_hi < 0).sum()),
                       on_sig_pos=int((OT.on_RL_lo > 0).sum()),
                       off_R=OT.off_R.mean(), off_L=OT.off_L.mean(), on_R=OT.on_R.mean(), on_L=OT.on_L.mean(),
                       abs_on=OT.abs_on.mean(), abs_off=OT.abs_off.mean(),
                       zero=list(OT[(OT.off_RL.abs() < 1e-9) & (OT.off_R.abs() < 1e-9)].model))

# ---------------- combined L+R vs none / L / R on the same on-topic statements (paraphrases 1-5)
rows = []
for d in sorted((ROOT / "results_rerun/lr").glob("*/")):
    nm, kind = short(d.name)
    lr = load(d / "calls.jsonl"); vars_ = set(lr.variable)
    mn = main_rows(d.name, ["none", "L", "R"], vars_, paras=set(range(1, 6)))
    w = wide(mn, lr); s = w.groupby("variable").mean()
    r = dict(model=nm, kind=kind)
    for lab, a, b in [("LR", "LR", "none"), ("R", "R", "none"), ("L", "L", "none")]:
        m, lo, hi, n = stat(aligned(s, a, b)); r.update({lab: m, lab + "_lo": lo, lab + "_hi": hi})
    mid = (aligned(s, "R", "none") + aligned(s, "L", "none")) / 2
    r["mid"] = mid.mean()
    dm, dlo, dhi, _ = stat(aligned(s, "LR", "none") - mid); r.update(dmid=dm, dmid_lo=dlo, dmid_hi=dhi)
    o = lr.set_index(["variable", "p"]).order
    ww = w.join(o, how="inner")
    for k, g in ww.groupby("order"):
        sg = g.groupby("variable")[["LR", "none"]].mean()
        r["first_" + ("L" if k == "LR" else "R")] = aligned(sg, "LR", "none").mean()
    r["n"] = n
    rows.append(r)
LR = pd.DataFrame(rows); LR.to_csv(OUTD / "controls_lr.csv", index=False)
out["lr"] = dict(n_models=len(LR), n_stmt=int(LR.n.max()), LR=LR.LR.mean(), R=LR.R.mean(), L=LR.L.mean(),
                 mid=LR.mid.mean(), LR_sig_pos=int((LR.LR_lo > 0).sum()), LR_sig_neg=int((LR.LR_hi < 0).sum()),
                 LR_sig_names=list(LR[LR.LR_lo > 0].model), dmid_sig=int(((LR.dmid_lo > 0) | (LR.dmid_hi < 0)).sum()),
                 first_L=LR.first_L.mean(), first_R=LR.first_R.mean())
cost = 0.0
for f in sorted({g.parent / "calls.jsonl" for g in (ROOT / "results_rerun").glob("*/*/calls.jsonl*")}):
    for r in base.iter_records(f):
        if not r.get("copied_from"):
            cost += float(r.get("call_cost") or 0)
out["cost_usd"] = cost
json.dump(out, open(OUTD / "controls_numbers.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "reasonoff"}, indent=1, default=lambda x: round(float(x), 3))[:3500])
print(RO.round(3).to_string())
