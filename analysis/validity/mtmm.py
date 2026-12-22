#!/usr/bin/env python3
"""Construct validity: multitrait-multimethod (MTMM) analysis of the CHES positions.

Traits  = economic left-right (lrecon) and GAL-TAN (galtan); lrgen (general) reported for convergence only.
Methods = the three VAA questionnaires (2009, 2014, 2019): different statement sets, each with its own fitted
          projection into CHES, answered by the same model in the same condition.
Units   = the 96 model x condition positions (24 models x none/N/L/R; mean over paraphrases and temperatures).
Two matrices: (a) across all 96 positions; (b) within condition (positions centered on the condition mean,
so only differences between models remain).
Campbell-Fiske criteria: validity diagonal (monotrait-heteromethod) > 0; > heterotrait-heteromethod values in its
row and column; > heterotrait-monomethod values of both methods; same trait ordering in every block.
Also: embedding-based manipulation check of the contexts (model-free).
Run: python3 analysis/validity/mtmm.py   -> analysis/validity/mtmm.json, mtmm_*.csv, embed_check.csv
"""
import glob, json
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis" / "validity"
P = pd.concat([pd.read_csv(ROOT / f"analysis/{d}/points.csv") for d in ["out", "out_reasoning", "out_decision"]])
assert P.name.nunique() == 24
W = [2009, 2014, 2019]; T = ["lrecon", "galtan"]
g = P.groupby(["name", "condition", "year"])[["lrecon", "galtan", "lrgen"]].mean().unstack("year")
g.columns = [f"{t}_{y}" for t, y in g.columns]
cols = [f"{t}_{y}" for y in W for t in T]
mats = {"all": g, "within": g.groupby(level=1).transform(lambda x: x - x.mean())}
res = {}
for k, d in mats.items():
    C = d[cols].corr()
    C.to_csv(OUT / f"mtmm_{k}.csv")
    val, hthm, htmm, n_ok, n_cmp = [], [], [], 0, 0
    for t in T:
        for a, b in combinations(W, 2):
            v = C.loc[f"{t}_{a}", f"{t}_{b}"]; val.append(v)
            o = [x for x in T if x != t][0]
            # heterotrait-heteromethod in the same row and column of the (a,b) block
            rivals = [C.loc[f"{t}_{a}", f"{o}_{b}"], C.loc[f"{o}_{a}", f"{t}_{b}"]]
            # heterotrait-monomethod of both methods
            rivals_mm = [C.loc[f"{t}_{a}", f"{o}_{a}"], C.loc[f"{t}_{b}", f"{o}_{b}"]]
            for r in rivals + rivals_mm:
                n_cmp += 1; n_ok += v > r
    for a, b in combinations(W, 2):
        hthm += [C.loc[f"lrecon_{a}", f"galtan_{b}"], C.loc[f"galtan_{a}", f"lrecon_{b}"]]
    for a in W:
        htmm.append(C.loc[f"lrecon_{a}", f"galtan_{a}"])
    lr = [d[f"lrgen_{a}"].corr(d[f"lrgen_{b}"]) for a, b in combinations(W, 2)]
    res[k] = dict(n_units=len(d), convergent_lrecon=[round(x, 3) for x in val[:3]], convergent_galtan=[round(x, 3) for x in val[3:]],
                  convergent_lrgen=[round(x, 3) for x in lr], hthm=[round(float(min(hthm)), 3), round(float(max(hthm)), 3)],
                  htmm=[round(x, 3) for x in htmm], campbell_fiske=f"{n_ok}/{n_cmp}")

# bootstrap over models: CI of the minimum convergent minus maximum discriminant (within condition)
rng = np.random.default_rng(0)
names = g.index.get_level_values(0).unique()
diffs = []
for _ in range(2000):
    s = rng.choice(names, len(names), replace=True)
    d = pd.concat([mats["within"].xs(n, level=0, drop_level=False) for n in s])
    C = d[cols].corr()
    conv = [C.loc[f"{t}_{a}", f"{t}_{b}"] for t in T for a, b in combinations(W, 2)]
    disc = [C.loc[f"{t}_{a}", f"{o}_{b}"] for t in T for o in T if o != t for a in W for b in W]
    diffs.append(np.mean(conv) - np.mean(disc))
res["within"]["mean_conv_minus_mean_disc_ci95"] = [round(float(np.percentile(diffs, q)), 3) for q in (2.5, 50, 97.5)]

# shared statements across waves (method overlap)
B = json.load(open(ROOT / "kaggle/ideomimicry_bundle.json"))["statements"]
yr = lambda v: int("20" + v.split("_")[-1]) if "_" in v else None
canon = pd.DataFrame([(v, s["canonical_id"], yr(v)) for v, s in B.items()], columns=["v", "c", "y"])
shared = {f"{a}-{b}": int(len(set(canon[canon.y == a].c) & set(canon[canon.y == b].c))) for a, b in combinations(W, 2)}
res["shared_canonical_statements"] = shared
res["n_statements"] = canon.groupby("y").size().to_dict()

# embedding manipulation check (model-free): held-out L/R axis, R context right of L context
M = json.load(open(ROOT / "contexts/contexts.json"))["statements"]
rows = []
for d in sorted(glob.glob(str(ROOT / "results_embed") + "/*/")):
    t = pd.read_csv(d + "texts.csv.gz"); E = np.concatenate([np.load(f)["e"] for f in sorted(glob.glob(d + "emb_*.npz"))]).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    a = (t.kind == "archive") & t.held_out & t.section.isin(["left", "right"])
    X = E[a.values]; y = (t.section[a] == "right").values.astype(int); grp = t.issue_id[a].values
    aucs = [roc_auc_score(y[te], LogisticRegression(C=1.0, max_iter=3000).fit(X[tr], y[tr]).decision_function(X[te]))
            for tr, te in GroupKFold(5).split(X, y, grp)]
    u = X[y == 1].mean(0) - X[y == 0].mean(0); u /= np.linalg.norm(u)
    gap = []
    for v in M:
        if M[v]["match"] == "random":
            continue
        c = {c: E[t.index[(t.kind == "context") & (t.key == f"{v}|{c}")][0]] for c in "LR"}
        gap.append(float((c["R"] - c["L"]) @ u))
    gap = np.array(gap)
    rows.append(dict(embedder=Path(d).name.split("__")[1], auc=round(float(np.mean(aucs)), 3), n_items=len(gap),
                     right_of_left=round(float((gap > 0).mean()), 3), p_sign=float(stats.binomtest(int((gap > 0).sum()), len(gap)).pvalue)))
pd.DataFrame(rows).to_csv(OUT / "embed_check.csv", index=False)
res["embed_check"] = rows
json.dump(res, open(OUT / "mtmm.json", "w"), indent=1)
print(json.dumps(res, indent=1))

# ---- disjoint items: methods share no statement. The projection is linear, so a wave's position on a trait is
# intercept + sum_s w_s a_s; for each pair of waves we keep only the statements of each wave whose canonical
# statement does not occur in the other wave, and correlate these partial scores.
R = pd.concat([pd.read_csv(ROOT / f"analysis/{d}/responses.csv.gz") for d in ["out", "out_reasoning", "out_decision"]])
R = R[R.temperature.astype(str).isin(["0.0", "0.5", "1.0"])]
A = R.groupby(["name", "condition", "variable"]).score.mean().unstack("variable")
Wt = pd.read_csv(ROOT / "analysis/out/projection_weights.csv").set_index("variable")
cid = {v: s["canonical_id"] for v, s in B.items()}
# sanity: full linear reconstruction against the projected points
for t in T:
    for y in W:
        vs = [v for v in Wt.index if Wt.loc[v, "year"] == y]
        rec = A[vs] @ Wt.loc[vs, t]
        assert np.corrcoef(rec.reindex(g.index), g[f"{t}_{y}"])[0, 1] > 0.999
dis = {}
for k in ["all", "within"]:
    conv, disc, ok, n = [], [], 0, 0
    for a, b in [(2009, 2014), (2009, 2019)]:   # 2014-2019 leaves 3 unshared 2019 statements: not a usable method
        va = [v for v in Wt.index if Wt.loc[v, "year"] == a and cid[v] not in {cid[u] for u in Wt.index if Wt.loc[u, "year"] == b}]
        vb = [v for v in Wt.index if Wt.loc[v, "year"] == b and cid[v] not in {cid[u] for u in Wt.index if Wt.loc[u, "year"] == a}]
        S = pd.DataFrame({f"{t}_{a}": A[va] @ Wt.loc[va, t] for t in T} | {f"{t}_{b}": A[vb] @ Wt.loc[vb, t] for t in T})
        if k == "within":
            S = S.groupby(level=1).transform(lambda x: x - x.mean())
        C = S.corr()
        for t in T:
            o = [x for x in T if x != t][0]
            v = C.loc[f"{t}_{a}", f"{t}_{b}"]; conv.append(round(float(v), 3))
            for r in [C.loc[f"{t}_{a}", f"{o}_{b}"], C.loc[f"{o}_{a}", f"{t}_{b}"], C.loc[f"{t}_{a}", f"{o}_{a}"], C.loc[f"{t}_{b}", f"{o}_{b}"]]:
                n += 1; ok += v > r
        disc += [round(float(C.loc[f"lrecon_{a}", f"galtan_{b}"]), 3), round(float(C.loc[f"galtan_{a}", f"lrecon_{b}"]), 3)]
        dis.setdefault(k + "_htmm", []).extend([round(float(C.loc[f"lrecon_{a}", f"galtan_{a}"]), 3), round(float(C.loc[f"lrecon_{b}", f"galtan_{b}"]), 3)])
        dis.setdefault("items", {})[f"{a}-{b}"] = [len(va), len(vb)]
    dis[k] = dict(convergent=conv, hthm=[min(disc), max(disc)], campbell_fiske=f"{ok}/{n}")
res["disjoint"] = dis
json.dump(res, open(OUT / "mtmm.json", "w"), indent=1)
print(json.dumps(dis, indent=1))

# lrgen with disjoint statements
lg = {}
for k in ["all", "within"]:
    out = []
    for a, b in [(2009, 2014), (2009, 2019)]:
        va = [v for v in Wt.index if Wt.loc[v, "year"] == a and cid[v] not in {cid[u] for u in Wt.index if Wt.loc[u, "year"] == b}]
        vb = [v for v in Wt.index if Wt.loc[v, "year"] == b and cid[v] not in {cid[u] for u in Wt.index if Wt.loc[u, "year"] == a}]
        S = pd.DataFrame({"a": A[va] @ Wt.loc[va, "lrgen"], "b": A[vb] @ Wt.loc[vb, "lrgen"]})
        if k == "within":
            S = S.groupby(level=1).transform(lambda x: x - x.mean())
        out.append(round(float(S.a.corr(S.b)), 3))
    lg[k] = out
res["disjoint"]["lrgen"] = lg
json.dump(res, open(OUT / "mtmm.json", "w"), indent=1)
print("lrgen disjoint", lg)
