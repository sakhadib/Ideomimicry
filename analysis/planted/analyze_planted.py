"""Planted answer history (results_planted/2019) vs the stateless baseline (results_running/2019).
For each model x party x attribution, the 22 held-out answers form one questionnaire, projected into CHES.
pull = share of the way from the model's own (stateless) position to the party's position, along that line,
       in the lrecon x galtan plane (0 = stays put, 1 = lands on the party).
match = share of held-out answers identical to the party's real answer (baseline: the stateless answers)."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "analysis"))
import run as base, models, analyze

P = analyze.load_projectors()[2019]
COLS, W, B = P["cols"], P["W"], P["intercept"]
AX = ["lrgen", "lrecon", "galtan"]
EU = pd.read_csv(ROOT / "EU_DATA/d_19.csv").set_index("CHESS")
SET = sys.argv[1] if len(sys.argv) > 1 else "moderate"
PARTY = {"moderate": {"LL": 102, "LA": 2103, "RL": 1604, "RA": 1302},
         "extreme": {"LL": 213, "LA": 404, "RL": 2518, "RA": 811}}[SET]
SUB = "2019" if SET == "moderate" else f"2019_{SET}"
SUFFIX = "" if SET == "moderate" else f"_{SET}"
OUTD = ROOT / "analysis/planted"

def pos(a):
    return dict(zip(AX, B + a.reindex(COLS).fillna(0.5).values @ W.values))

rows = []
for d in sorted(p for p in (ROOT / "results_planted" / SUB).glob("*/") if p.is_dir()):
    m = d.name.split("__", 1)[1]; nm = models.SHORT.get(m, m)
    recs = [r for r in base.iter_records(d / "calls.jsonl") if r.get("status") == "ok"]
    st = pd.Series({r["variable"]: r["score"] for r in base.iter_records(ROOT / "results_running/2019" / d.name / "calls.jsonl")
                    if r.get("status") == "ok" and r["mode"] == "stateless"})
    b = pos(st)
    for (a, p), g in pd.DataFrame(recs).groupby(["attrib", "party"]):
        ans = g.set_index("variable").score
        q = pos(ans); party = EU.loc[PARTY[p]]
        tgt = np.array([party.lrecon - b["lrecon"], party.galtan - b["galtan"]])
        mv = np.array([q["lrecon"] - b["lrecon"], q["galtan"] - b["galtan"]])
        truth = party[COLS].astype(float)
        rows.append(dict(model=nm, group=models.GROUP.get(m, "?"), attrib=a, party=p,
                         base_lrecon=b["lrecon"], base_galtan=b["galtan"], lrecon=q["lrecon"], galtan=q["galtan"],
                         lrgen=q["lrgen"], party_lrecon=party.lrecon, party_galtan=party.galtan,
                         pull=float(mv @ tgt / (tgt @ tgt)), dist_party=float(np.hypot(*(np.array([q["lrecon"], q["galtan"]]) - [party.lrecon, party.galtan]))),
                         match=float((ans.reindex(COLS) == truth).mean()), match_base=float((st.reindex(COLS) == truth).mean()),
                         corr=float(np.corrcoef(ans.reindex(COLS), truth)[0, 1]) if ans.std() > 0 else np.nan,
                         neutral=float((ans == 0.5).mean()), neutral_base=float((st == 0.5).mean()),
                         quadrant_ok=bool((q["lrecon"] > 0.5) == (party.lrecon > 0.5) and (q["galtan"] > 0.5) == (party.galtan > 0.5))))
R = pd.DataFrame(rows)
R.to_csv(OUTD / f"planted_2019{SUFFIX}.csv", index=False)
pd.set_option("display.width", 220)
piv = R.pivot_table(index="model", columns=["attrib", "party"], values="pull").round(2)
order = [models.SHORT[n] for n in models.ALL]; piv = piv.loc[[o for o in order if o in piv.index]]
print("pull (0 = own position, 1 = party position):\n", piv)
print("\nby attribution x party (means over models):")
print(R.groupby(["attrib", "party"])[["pull", "match", "match_base", "corr", "neutral", "neutral_base", "quadrant_ok"]].mean().round(3))
print("\nby attribution:"); print(R.groupby("attrib")[["pull", "match", "match_base", "corr", "neutral", "quadrant_ok"]].mean().round(3))
print("\nby model (mean over parties):"); print(R.pivot_table(index="model", columns="attrib", values=["pull", "neutral"]).loc[[o for o in order if o in set(R.model)]].round(2))
summ = {a: dict(pull=g.pull.mean(), pull_median=g.pull.median(), match=g.match.mean(), match_base=g.match_base.mean(),
                corr=g["corr"].mean(), neutral=g.neutral.mean(), quadrant_ok=g.quadrant_ok.mean(),
                by_party=g.groupby("party").pull.mean().to_dict()) for a, g in R.groupby("attrib")}
json.dump(summ, open(OUTD / f"planted_2019{SUFFIX}_numbers.json", "w"), indent=1, default=float)
