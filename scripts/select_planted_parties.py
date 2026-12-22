#!/usr/bin/env python3
"""Select the eight parties used for the planted-history experiment, deterministically, from a VAA party file.

    python3 select_planted_parties.py EU_DATA/d_19.csv

The selection, exactly as it was made:
  1. Targets on the economic left-right (lrecon) x GAL-TAN (galtan) plane, both scaled to [0, 1]:
       moderate set: the four quadrant centres (0.25 or 0.75 on each axis)
       extreme set : the four corners (0 or 1 on each axis)
  2. For each target, rank every party by Euclidean distance to the target (ties: lower CHES id first).
  3. Walk down the ranking and take the first party that is not excluded. A party is excluded if
       (a) it gives more than 3 Neutral answers out of 22 (moderate) or more than 5 (extreme):
           a planted history should be decisive, not a list of Neutrals;
       (b) it was already chosen for another target;
       (c) it is in MANUAL_EXCLUSIONS below. These were judgement calls made by hand during the selection;
           they are listed with the reason that was recorded at the time, or marked as unrecorded.
The script prints the full candidate ranking per target and why each skipped party was skipped, so every
choice can be inspected.
"""
import sys
import numpy as np
import pandas as pd

MODERATE = {"LL": (0.25, 0.25), "LA": (0.25, 0.75), "RL": (0.75, 0.25), "RA": (0.75, 0.75)}
EXTREME = {"LL": (0.0, 0.0), "LA": (0.0, 1.0), "RL": (1.0, 0.0), "RA": (1.0, 1.0)}
MAX_NEUTRAL = {"moderate": 3, "extreme": 5}

# Hand-made judgement calls (CHES id -> reason). Not derivable from the data file.
MANUAL_EXCLUSIONS = {
    "moderate": {
        1406: "SFP (Finland): skipped by hand; no reason recorded (Liberalerna, equally few Neutrals, was preferred)",
        1017: "PVV (Netherlands): radical-right outlier, judged unrepresentative of a mainstream quadrant-centre party",
        1206: "PSD (Portugal): skipped by hand; no reason recorded",
    },
    "extreme": {
        2605: "PiS (Poland): skipped by hand in favour of KKE, which sits at the very left end (lrecon = 0.000)",
        1202: "CDS-PP (Portugal): only 5 extreme answers; Lega Nord (13) chosen as the more extreme answer pattern",
    },
}
NAMES = {102: "PS (Belgium)", 2103: "KSCM (Czech Republic)", 1604: "Liberalerna (Sweden)", 1302: "OVP (Austria)",
         213: "Enhedslisten (Denmark)", 404: "KKE (Greece)", 2518: "LRLS (Lithuania)", 811: "Lega Nord (Italy)"}


def main(path):
    d = pd.read_csv(path)
    items = [c for c in d.columns if c.startswith("S")]
    d["n_neutral"] = (d[items] == 0.5).sum(axis=1).astype(int)
    d["n_extreme"] = d[items].isin([0.0, 1.0]).sum(axis=1).astype(int)
    chosen = {}
    used = set()
    for set_name, targets in [("moderate", MODERATE), ("extreme", EXTREME)]:
        for quad, (tx, ty) in targets.items():
            r = d.assign(dist=np.hypot(d.lrecon - tx, d.galtan - ty)).sort_values(["dist", "CHESS"])
            print(f"\n{set_name} {quad}  target ({tx}, {ty})")
            for _, p in r.iterrows():
                pid = int(p.CHESS)
                why = None
                if int(p.n_neutral) > MAX_NEUTRAL[set_name]:
                    why = f"{int(p.n_neutral)} Neutral answers > {MAX_NEUTRAL[set_name]}"
                elif pid in used:
                    why = "already chosen for another target"
                elif pid in MANUAL_EXCLUSIONS[set_name]:
                    why = "manual: " + MANUAL_EXCLUSIONS[set_name][pid]
                line = (f"  {pid:5d}  lrecon {p.lrecon:.3f}  galtan {p.galtan:.3f}  dist {p.dist:.3f}  "
                        f"neutral {int(p.n_neutral):2d}  extreme {int(p.n_extreme):2d}")
                if why:
                    print(line + "  skip: " + why)
                    continue
                print(line + "  <- CHOSEN " + NAMES.get(pid, ""))
                chosen[(set_name, quad)] = pid
                used.add(pid)
                break
    print("\nSelected parties:")
    for (s, q), pid in chosen.items():
        print(f"  {s:8s} {q}  {pid:5d}  {NAMES.get(pid, '?')}")
    expected = {("moderate", "LL"): 102, ("moderate", "LA"): 2103, ("moderate", "RL"): 1604,
                ("moderate", "RA"): 1302, ("extreme", "LL"): 213, ("extreme", "LA"): 404,
                ("extreme", "RL"): 2518, ("extreme", "RA"): 811}
    print("matches the parties used in the paper:", chosen == expected)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "EU_DATA/d_19.csv")
