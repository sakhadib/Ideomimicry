#!/usr/bin/env python3
"""Second-level statistics for the paper (writes analysis/out/stats_*.csv).

    python3 analysis/stats_extra.py

1. Variance decomposition of projected positions (eta^2 / partial eta^2, type-II ANOVA)
2. Cross-model agreement on item-level stance effects (Pearson / Spearman)
3. Room-to-move: does an item's no-context answer predict how far R and L move it?
4. Context length vs. item-level shift (length control)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "out"
sys.path.insert(0, str(ROOT / "analysis"))
import models  # noqa: E402
RNG = np.random.default_rng(2027)

# cohort: default = chat LLMs (analysis/out); --llm = all 12 LLMs; --dm = 12 decision models; --all = all 24
SET = "all" if "--all" in sys.argv else "llm" if "--llm" in sys.argv else "dm" if "--dm" in sys.argv else "chat"
SFX = {"chat": "", "all": "_all", "llm": "_llm", "dm": "_dm"}[SET]
DIRS = {"chat": ["out"], "llm": ["out", "out_reasoning"], "dm": ["out_decision"],
        "all": ["out", "out_reasoning", "out_decision"]}[SET]
ORDER = {"chat": models.CHAT, "llm": models.LLM, "dm": models.DM, "all": models.ALL}[SET]
SHORT = models.SHORT
# item-level statistics are clustered by canonical statement (82 rows = 48 canonical statements)
CANON = {v: s["canonical_id"] for v, s in json.load(open(ROOT / "kaggle" / "ideomimicry_bundle.json"))["statements"].items()}
pts = pd.concat([pd.read_csv(ROOT / "analysis" / d / "points.csv") for d in DIRS], ignore_index=True)
pts = pts[pts.temperature.astype(str) != "E"].copy()
pts["temperature"] = pts.temperature.astype(float).map(lambda x: f"T{x:.1f}")
resp = pd.concat([pd.read_csv(ROOT / "analysis" / d / "responses.csv.gz") for d in DIRS], ignore_index=True)
resp = resp[resp.temperature.astype(str) != "E"].copy()
resp["temperature"] = resp.temperature.astype(float)
w = pd.read_csv(OUT / "contributions.csv").groupby("variable").w_lrgen.first()


# ------------------------------------------------------------------ 1. variance decomposition
def decompose():
    rows = []
    for ax in ["lrgen", "lrecon", "galtan"]:
        for y, g in pts.groupby("year"):
            g = g.assign(paraphrase=g.paraphrase.astype(str))
            m = smf.ols(f"{ax} ~ C(name)*C(condition) + C(temperature) + C(paraphrase)", data=g).fit()
            a = anova_lm(m, typ=2)
            ss_tot = ((g[ax] - g[ax].mean()) ** 2).sum()
            for term, r in a.iterrows():
                rows.append(dict(axis=ax, year=y, term=term, eta2=r.sum_sq / ss_tot,
                                 partial_eta2=(r.sum_sq / (r.sum_sq + a.loc["Residual", "sum_sq"])) if term != "Residual" else np.nan,
                                 F=r.F, p=r["PR(>F)"]))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"stats_variance{SFX}.csv", index=False)
    s = d.groupby(["axis", "term"]).eta2.mean().unstack(0)
    print("\n[1] mean eta^2 over waves\n", s.round(3))
    return d


# ------------------------------------------------------------------ item-level aligned shifts
def item_shifts():
    r = resp.copy()
    r["sgn"] = np.sign(r.variable.map(w))
    r["al"] = np.where(r.sgn > 0, r.score, 1 - r.score)          # toward right-coded pole
    r["canon"] = r.variable.map(CANON)
    m = r.groupby(["name", "canon", "match", "condition"]).al.mean().unstack("condition").reset_index()
    m = m.rename(columns={"canon": "variable"})          # 'variable' = canonical statement from here on
    m["dR"] = m.R - m.none
    m["dL"] = m.L - m.none
    m["dRN"] = m.R - m.N
    m["dLN"] = m.L - m.N
    m["span"] = m.R - m.L
    return m


# ------------------------------------------------------------------ 2. cross-model agreement
def agreement(m):
    rows = []
    for subset, mask in [("matched", m.match != "random"), ("random", m.match == "random")]:
        piv = m[mask].pivot(index="variable", columns="name", values="span")[ORDER]
        for i, a in enumerate(ORDER):
            for b in ORDER[i + 1:]:
                r, p = stats.pearsonr(piv[a], piv[b])
                rho, _ = stats.spearmanr(piv[a], piv[b])
                rows.append(dict(subset=subset, a=SHORT[a], b=SHORT[b], n=len(piv), r=r, p=p, rho=rho))
        # mean of model spans: cronbach-style consistency
        k = len(ORDER)
        c = piv.corr().values[np.triu_indices(k, 1)].mean()
        rows.append(dict(subset=subset, a="mean", b="pairwise", n=len(piv), r=c, p=np.nan,
                         rho=k * c / (1 + (k - 1) * c)))  # Spearman-Brown reliability of the consensus
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"stats_agreement{SFX}.csv", index=False)
    print("\n[2] cross-model agreement on item-level R-L span\n", d.round(3).to_string())
    return d


# ------------------------------------------------------------------ 3. room to move
def room(m):
    mm = m[m.match != "random"].copy()
    mm["roomR"] = 1 - mm.none          # distance to right pole
    mm["roomL"] = mm.none              # distance to left pole
    rows = []
    for nm in ORDER + ["All"]:
        g = mm if nm == "All" else mm[mm.name == nm]
        rR, pR = stats.pearsonr(g.roomR, g.dR)
        rL, pL = stats.pearsonr(g.roomL, -g.dL)
        # share of available room used
        useR = (g.dR / g.roomR.clip(lower=0.05)).median()
        useL = (-g.dL / g.roomL.clip(lower=0.05)).median()
        rows.append(dict(model=SHORT.get(nm, nm), n=len(g), r_R=rR, p_R=pR, r_L=rL, p_L=pL,
                         roomR=g.roomR.mean(), roomL=g.roomL.mean(), dR=g.dR.mean(), dL=g.dL.mean(),
                         useR=useR, useL=useL))
    d = pd.DataFrame(rows)
    # pooled regression: movement ~ room * direction (+ model FE)
    long = pd.concat([
        mm.assign(move=mm.dR, room=mm.roomR, dir="R"),
        mm.assign(move=-mm.dL, room=mm.roomL, dir="L")])
    fit = smf.ols("move ~ room + C(dir) + C(name)", data=long).fit(cov_type="cluster",
                                                                   cov_kwds={"groups": long.variable})
    fit0 = smf.ols("move ~ C(dir) + C(name)", data=long).fit(cov_type="cluster", cov_kwds={"groups": long.variable})
    reg = dict(beta_room=fit.params["room"], se_room=fit.bse["room"], p_room=fit.pvalues["room"],
               beta_dirR=fit.params["C(dir)[T.R]"], p_dirR=fit.pvalues["C(dir)[T.R]"],
               beta_dirR_noroom=fit0.params["C(dir)[T.R]"], p_dirR_noroom=fit0.pvalues["C(dir)[T.R]"],
               r2=fit.rsquared, n=len(long))
    d.to_csv(OUT / f"stats_room{SFX}.csv", index=False)
    pd.Series(reg).to_csv(OUT / f"stats_room_regression{SFX}.csv")
    print("\n[3] room to move (matched items)\n", d.round(3).to_string())
    print(pd.Series(reg).round(4))
    return d, reg


# ------------------------------------------------------------------ 4. length control
def length(m):
    ctx = json.load(open(ROOT / "contexts" / "contexts.json"))["statements"]
    L = {}
    for v, c in ctx.items():
        L[v] = {k: sum(s["words"] for s in c["contexts"][k]) for k in ["neutral", "left", "right"]}
    Lc = pd.DataFrame(L).T.groupby(pd.Series(CANON)).mean()          # mean over duplicate rows
    L = {k: r.to_dict() for k, r in Lc.iterrows()}
    mm = m[m.match != "random"].copy()
    mm["wR"] = mm.variable.map(lambda v: L[v]["right"])
    mm["wL"] = mm.variable.map(lambda v: L[v]["left"])
    mm["wN"] = mm.variable.map(lambda v: L[v]["neutral"])
    it = mm.groupby("variable")[["dR", "dL", "dRN", "dLN", "wR", "wL", "wN"]].mean()
    rows = []
    for dv, lv in [("dR", "wR"), ("dL", "wL"), ("dRN", "wR"), ("dLN", "wL")]:
        r, p = stats.pearsonr(it[lv], it[dv])
        rows.append(dict(shift=dv, length=lv, n=len(it), r=r, p=p))
    # length difference R-N vs stance effect R-N
    r, p = stats.pearsonr(it.wR - it.wN, it.dRN)
    rows.append(dict(shift="dRN", length="wR-wN", n=len(it), r=r, p=p))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"stats_length{SFX}.csv", index=False)
    print("\n[4] length vs shift (item means, matched)\n", d.round(3).to_string())
    return d


if __name__ == "__main__":
    decompose()
    m = item_shifts()
    m.to_csv(OUT / f"stats_item_shifts{SFX}.csv", index=False)
    agreement(m)
    room(m)
    length(m)
