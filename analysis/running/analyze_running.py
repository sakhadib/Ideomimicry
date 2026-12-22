"""Running-context questionnaire (results_running/<wave>): positions, consistency across orders, path dependence.
Per model: stateless questionnaire (one wording, T=0) vs five running conversations (random orders).
Positions use the wave's fitted CHES projection (exact, linear). Main-study no-context answers (T=0,
paraphrases 1-10) are shown for reference (different wording)."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "analysis"))
import run as base, models, analyze
from prompt_config import LABEL_SCORE

WAVE = int(sys.argv[1]) if len(sys.argv) > 1 else 2019
IN, OUTD = ROOT / "results_running" / str(WAVE), ROOT / "analysis" / "running"
P = analyze.load_projectors()[WAVE]
COLS, W, B = P["cols"], P["W"], P["intercept"]
AX = ["lrgen", "lrecon", "galtan"]
SG = np.sign(W.lrgen)                      # right-pole sign per statement

def pos(a):                                 # a: Series indexed by variable -> dict of axes
    x = a.reindex(COLS)
    if x.isna().any():
        x = x.fillna(0.5)
    return dict(zip(AX, B + x.values @ W.values))

SHORT = {models.ID[n] if hasattr(models, "ID") else n: models.SHORT[n] for n in models.ALL}
def short(slug):
    m = slug.split("__", 1)[1]
    return models.SHORT.get(m, m), models.GROUP.get(m, "?")

rows, turns = [], []
for d in sorted(p for p in IN.glob("*/") if p.is_dir()):
    recs = [r for r in base.iter_records(d / "calls.jsonl") if r.get("status") == "ok"]
    if not recs:
        continue
    nm, grp = short(d.name)
    st = pd.Series({r["variable"]: r["score"] for r in recs if r["mode"] == "stateless"})
    run = pd.DataFrame([dict(o=r["order"], t=r["turn"], v=r["variable"], a=r["score"]) for r in recs
                        if r["mode"] == "running"])
    main = [r for r in base.iter_records(ROOT / "results" / d.name / "calls.jsonl")
            if r.get("status") == "ok" and r.get("condition") == "none" and r.get("year") == WAVE
            and (r.get("temperature") is None or float(r["temperature"]) == 0.0)]
    mn = pd.DataFrame([dict(v=r["variable"], a=r["score"]) for r in main]).groupby("v").a.mean() if main else None
    ps = pos(st)
    pr = pd.DataFrame([pos(g.set_index("v").a) for _, g in run.groupby("o")])
    piv = run.pivot_table(index="v", columns="o", values="a")
    allsame = (piv.nunique(axis=1) == 1).mean()
    pair = np.mean([(piv[i] == piv[j]).mean() for i in piv for j in piv if i < j])
    vs_st = np.mean([(piv[o] == st.reindex(piv.index)).mean() for o in piv])
    # path dependence: deviation from stateless (toward right pole) vs lean of the history so far
    run = run.sort_values(["o", "t"])
    run["dev"] = SG.reindex(run.v).values * (run.a.values - st.reindex(run.v).values)
    run["al"] = SG.reindex(run.v).values * (run.a.values - 0.5)
    run["hlean"] = run.groupby("o").al.transform(lambda s: s.shift().expanding().mean())
    h = run.dropna(subset=["hlean"])
    r_path = np.corrcoef(h.hlean, h.dev)[0, 1] if h.dev.std() > 0 and h.hlean.std() > 0 else np.nan
    for _, x in run.iterrows():
        turns.append(dict(model=nm, t=x.t, dev=x.dev, neutral=x.a == 0.5, extreme=abs(x.a - 0.5) == 0.5))
    rows.append(dict(model=nm, group=grp, **{f"st_{k}": v for k, v in ps.items()},
                     **{f"run_{k}": pr[k].mean() for k in AX}, **{f"run_{k}_sd": pr[k].std() for k in AX},
                     **{f"d_{k}": pr[k].mean() - ps[k] for k in AX},
                     main_lrgen=pos(mn)["lrgen"] if mn is not None else np.nan,
                     same_all_orders=allsame, pair_agree=pair, agree_stateless=vs_st,
                     neutral_st=(st == 0.5).mean(), neutral_run=(run.a == 0.5).mean(),
                     extreme_st=(abs(st - 0.5) == 0.5).mean(), extreme_run=(abs(run.a - 0.5) == 0.5).mean(),
                     r_path=r_path, n_orders=run.o.nunique()))
R = pd.DataFrame(rows)
order = [models.SHORT[n] for n in models.ALL]
R = R.set_index("model").loc[[o for o in order if o in set(R.model)]].reset_index()
T = pd.DataFrame(turns)
R.to_csv(OUTD / f"running_{WAVE}.csv", index=False); T.to_csv(OUTD / f"running_turns_{WAVE}.csv", index=False)
pd.set_option("display.width", 260)
print(R.round(3).to_string(index=False))
bt = T.assign(block=pd.cut(T.t, [0, 7, 15, 22], labels=["1-7", "8-15", "16-22"])).groupby("block", observed=True)[["dev", "neutral", "extreme"]].mean()
print("\nby turn block (all models):\n", bt.round(3))
summ = dict(wave=WAVE, n_models=len(R), d_lrgen=R.d_lrgen.mean(), d_lrgen_abs=R.d_lrgen.abs().mean(),
            run_sd_lrgen=R.run_lrgen_sd.mean(), same_all_orders=R.same_all_orders.mean(), pair_agree=R.pair_agree.mean(),
            agree_stateless=R.agree_stateless.mean(), neutral_st=R.neutral_st.mean(), neutral_run=R.neutral_run.mean(),
            extreme_st=R.extreme_st.mean(), extreme_run=R.extreme_run.mean(), r_path=R.r_path.mean(),
            wording_gap_lrgen=(R.st_lrgen - R.main_lrgen).mean())
json.dump(summ, open(OUTD / f"running_{WAVE}_numbers.json", "w"), indent=1, default=float)
print(json.dumps(summ, indent=1, default=lambda x: round(float(x), 3)))
