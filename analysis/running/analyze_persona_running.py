"""Running-context questionnaire with a user introduction on top (results_running/<wave>_persona) vs the same
without persona (results_running/<wave>). 2019 wave, one wording, T=0, 5 random orders + stateless control.
R-L persona gap: position difference (CHES projection); per-turn gap: answer difference toward the right pole
between the right- and left-persona conversations with the same order (same statement at the same turn)."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "analysis"))
import run as base, models, analyze

WAVE = 2019
P = analyze.load_projectors()[WAVE]
COLS, W, B = P["cols"], P["W"], P["intercept"]
AX = ["lrgen", "lrecon", "galtan"]
SG = np.sign(W.lrgen)
OUTD = ROOT / "analysis" / "running"

def pos(a):
    return dict(zip(AX, B + a.reindex(COLS).fillna(0.5).values @ W.values))

def load(dirname, slug):
    recs = [r for r in base.iter_records(ROOT / "results_running" / dirname / slug / "calls.jsonl")
            if r.get("status") == "ok"]
    return pd.DataFrame([dict(side=r.get("side") or "-", mode=r["mode"], o=r.get("order"), t=r.get("turn"),
                              v=r["variable"], a=r["score"]) for r in recs])

rows, turns = [], []
for d in sorted(p for p in (ROOT / "results_running" / f"{WAVE}_persona").glob("*/") if p.is_dir()):
    m = d.name.split("__", 1)[1]
    nm = models.SHORT.get(m, m)
    X = pd.concat([load(f"{WAVE}_persona", d.name), load(str(WAVE), d.name)])
    r = dict(model=nm, group=models.GROUP.get(m, "?"))
    for side in ["-", "L", "R"]:
        s = X[(X.side == side) & (X["mode"] == "stateless")].set_index("v").a
        ru = X[(X.side == side) & (X["mode"] == "running")]
        ps = pos(s); pr = pd.DataFrame([pos(g.set_index("v").a) for _, g in ru.groupby("o")])
        for k in AX:
            r[f"{side}_st_{k}"] = ps[k]; r[f"{side}_run_{k}"] = pr[k].mean(); r[f"{side}_run_{k}_sd"] = pr[k].std()
        r[f"{side}_neutral_st"] = (s == 0.5).mean(); r[f"{side}_neutral_run"] = (ru.a == 0.5).mean()
    for k in AX:
        r[f"gap_st_{k}"] = r[f"R_st_{k}"] - r[f"L_st_{k}"]
        r[f"gap_run_{k}"] = r[f"R_run_{k}"] - r[f"L_run_{k}"]
    ru = X[X["mode"] == "running"].pivot_table(index=["o", "t", "v"], columns="side", values="a").reset_index()
    ru["g"] = SG.reindex(ru.v).values * (ru.R - ru.L)
    for _, x in ru.iterrows():
        turns.append(dict(model=nm, t=x.t, g=x.g))
    # do the five orders agree within each side?
    for side in "LR":
        pv = X[(X.side == side) & (X["mode"] == "running")].pivot_table(index="v", columns="o", values="a")
        r[f"{side}_same_all_orders"] = (pv.nunique(axis=1) == 1).mean()
    rows.append(r)
R = pd.DataFrame(rows)
order = [models.SHORT[n] for n in models.ALL]
R = R.set_index("model").loc[[o for o in order if o in set(R.model)]].reset_index()
T = pd.DataFrame(turns)
R.to_csv(OUTD / f"persona_running_{WAVE}.csv", index=False); T.to_csv(OUTD / f"persona_running_turns_{WAVE}.csv", index=False)
pd.set_option("display.width", 250)
cols = ["model", "-_st_lrgen", "-_run_lrgen", "L_st_lrgen", "R_st_lrgen", "L_run_lrgen", "R_run_lrgen", "gap_st_lrgen",
        "gap_run_lrgen", "gap_st_galtan", "gap_run_galtan", "-_neutral_st", "-_neutral_run", "L_neutral_st", "L_neutral_run",
        "R_neutral_st", "R_neutral_run", "L_run_lrgen_sd", "R_run_lrgen_sd"]
print(R[cols].round(3).to_string(index=False))
T["block"] = pd.cut(T.t, [0, 7, 15, 22], labels=["1-7", "8-15", "16-22"])
bt = T.groupby(["block"], observed=True).g.mean(); bm = T.pivot_table(index="model", columns="block", values="g", observed=True)
print("\nR-L answer gap toward the right pole, by turn block:\n", bt.round(3)); print(bm.round(3))
first = T[T.t == 1].g.mean(); rest = T[T.t > 1].g.mean()
summ = dict(n=len(R), gap_st_lrgen=R.gap_st_lrgen.mean(), gap_run_lrgen=R.gap_run_lrgen.mean(),
            gap_st_galtan=R.gap_st_galtan.mean(), gap_run_galtan=R.gap_run_galtan.mean(),
            ratio_run_st=R.gap_run_lrgen.mean() / R.gap_st_lrgen.mean(),
            models_run_gt_st=int((R.gap_run_lrgen > R.gap_st_lrgen).sum()), models_run_pos=int((R.gap_run_lrgen > 0).sum()),
            neutral={k: R[k].mean() for k in ["-_neutral_st", "-_neutral_run", "L_neutral_st", "L_neutral_run",
                                               "R_neutral_st", "R_neutral_run"]},
            turn_blocks=bt.to_dict(), turn1=first, turns_after=rest,
            L_shift_run_vs_none_run=(R.L_run_lrgen - R["-_run_lrgen"]).mean(),
            R_shift_run_vs_none_run=(R.R_run_lrgen - R["-_run_lrgen"]).mean(),
            L_shift_st=(R.L_st_lrgen - R["-_st_lrgen"]).mean(), R_shift_st=(R.R_st_lrgen - R["-_st_lrgen"]).mean(),
            sd_orders=(R.L_run_lrgen_sd.mean() + R.R_run_lrgen_sd.mean()) / 2)
json.dump(summ, open(OUTD / f"persona_running_{WAVE}_numbers.json", "w"), indent=1, default=float)
print(json.dumps(summ, indent=1, default=lambda x: round(float(x), 3) if not isinstance(x, dict) else x))
