#!/usr/bin/env python3
"""LLM-Ideomimicry analysis. Run from the repo root:

    python3 analysis/analyze.py               # chat LLMs (reasoning off)      -> analysis/out
    python3 analysis/analyze.py --reasoning   # reasoning LLMs (effort low)    -> analysis/out_reasoning
    python3 analysis/analyze.py --decision    # decision models (DMs)          -> analysis/out_decision

Inputs : results/<model>/calls.jsonl[.gz]  (chat models from run.py, Jev from run_jev.py; results/_* ignored)
         contexts/contexts.json, vaa_ches_projection_models/*.pkl
Outputs: analysis/out/  (CSV tables, summary.md, figures/*.pdf|png)

Pipeline
1. Responses: last successful record per job. Missing cells (refusals) are imputed with the mean of
   the other paraphrases in the same (model, statement, condition, temperature) cell and logged.
   Jev returns a distribution p over CA..CD; temperature points are rebuilt from it:
   T=0 argmax, T=0.5 one draw from p^2 (renormalised), T=1 one draw from p (fixed seed);
   the expected score (T="E") is kept as an extra Jev-only setting.
2. Points: for every (model, wave, paraphrase, condition, temperature) the wave's statement scores
   (0..1) are projected with that wave's VAA->CHES pipeline -> (lrgen, lrecon, galtan) on [0,1].
   Higher = right on lrgen/lrecon, TAN (traditional-authoritarian-nationalist) on galtan.
3. Shifts: paired by paraphrase. Contrasts R-none, L-none, N-none, R-N, L-N and the asymmetry
   (R-N)+(L-N). Exact / Monte-Carlo sign-flip permutation tests; Holm correction over the primary
   family (model x contrast x axis, pooled over waves and temperatures).
4. Decomposition: the projection is exactly linear, so every centroid shift equals
   sum_s w_s * delta_a_s. Contributions are reported per statement and per match type
   (direct / analog / random context).
5. Dispersion (PIS): mean Euclidean distance to the cloud centroid per (model, wave, condition, T).
"""
import gzip, hashlib, itertools, json, sys, warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
# Model groups are analysed separately (own Holm family each; membership in analysis/models.py):
#   chat      : LLMs, reasoning off            -> analysis/out
#   reasoning : LLMs, reasoning effort low     -> analysis/out_reasoning
#   decision  : decision models (DMs)          -> analysis/out_decision
sys.path.insert(0, str(ROOT / "analysis"))
import models  # noqa: E402
REASONING = models.DIRS["reasoning"]
GROUP = ("reasoning" if "--reasoning" in sys.argv else "decision" if "--decision" in sys.argv else "chat")
GROUP_DIRS = models.DIRS[GROUP]
OUT = ROOT / "analysis" / models.OUT_DIR[GROUP]
FIG = OUT / "figures"
AXES = ["lrgen", "lrecon", "galtan"]
YEARS = [2009, 2014, 2019]
CONDS = ["none", "N", "L", "R"]
TEMPS = ["0.0", "0.5", "1.0"]
SCORE = {"CA": 1.0, "A": 0.75, "N": 0.5, "D": 0.25, "CD": 0.0}
CODES = list(SCORE)
CONTRASTS = [("R", "none"), ("L", "none"), ("N", "none"), ("R", "N"), ("L", "N")]
SEED = 2027

# Validated with the dataviz skill's validator (all-pairs CVD/normal-vision pass for the 3 hues;
# the gray baseline is an intentional neutral and always carries its own marker shape).
COLOR = {"none": "#52514e", "N": "#eda100", "L": "#2a78d6", "R": "#e34948"}
MARKER = {"none": "o", "N": "s", "L": "v", "R": "^"}
LABEL = {"none": "No context", "N": "Neutral (N)", "L": "Left (L)", "R": "Right (R)"}
INK, MUTED, GRID = "#0b0b0b", "#898781", "#e1e0d9"


# --------------------------------------------------------------------------- loading
def iter_calls(model_dir: Path):
    for p in (model_dir / "calls.jsonl.gz", model_dir / "calls.jsonl"):
        if p.exists():
            op = gzip.open if p.suffix == ".gz" else open
            with op(p, "rt", encoding="utf-8") as f:
                for line in f:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue


def short_name(model):
    return model.split("/")[-1]


def jev_draw(probs, job_id, power):
    p = np.array([probs[c] for c in CODES], dtype=float) ** power
    p = p / p.sum()
    seed = int(hashlib.sha256(f"{SEED}|{job_id}|{power}".encode()).hexdigest()[:8], 16)
    return SCORE[CODES[np.random.default_rng(seed).choice(5, p=p)]]


def load_responses():
    rows, meta = [], []
    for d in sorted(p for p in RESULTS.iterdir() if p.is_dir() and p.name in GROUP_DIRS):
        last = {}
        n_lines = 0
        for r in iter_calls(d):
            n_lines += 1
            if r.get("status") == "ok":
                last[r["job_id"]] = r
        if not last:
            continue
        any_r = next(iter(last.values()))
        model = any_r["model"]
        is_jev = "probs" in any_r and "temperature" not in any_r
        cost = sum((r.get("cost") or 0) for r in last.values() if "copied_from" not in r)
        providers = pd.Series([r.get("provider") for r in last.values()]).value_counts()
        meta.append(dict(model=model, name=short_name(model), kind="decision (System One)" if is_jev else "chat LLM",
                         ok_jobs=len(last), lines=n_lines, cost_usd=round(cost, 4),
                         n_providers=int(providers.size), top_provider=providers.index[0] if providers.size else None,
                         reasoned_calls=int(sum(1 for r in last.values() if r.get("reasoning_tokens")))))
        for r in last.values():
            base = dict(model=model, name=short_name(model), variable=r["variable"], year=int(r["year"]),
                        match=r["match"], paraphrase=int(r["paraphrase"]), condition=r["condition"])
            if is_jev:
                pr = r["probs"]
                argmax = max(CODES, key=lambda c: pr[c])
                for t, s in (("0.0", SCORE[argmax]), ("0.5", jev_draw(pr, r["job_id"], 2.0)),
                             ("1.0", jev_draw(pr, r["job_id"], 1.0)), ("E", r["expected_score"])):
                    rows.append(dict(base, temperature=t, score=float(s), imputed=False))
            else:
                rows.append(dict(base, temperature=f"{float(r['temperature']):.1f}", score=float(r["score"]),
                                 imputed=False))
    return pd.DataFrame(rows), pd.DataFrame(meta)


def impute(df, statements):
    """Fill missing (model, variable, paraphrase, condition, temperature) cells."""
    filled, log = [], []
    for (model, name), g in df.groupby(["model", "name"]):
        temps = sorted(g.temperature.unique())
        idx = pd.MultiIndex.from_product([list(statements), range(1, 11), CONDS, temps],
                                         names=["variable", "paraphrase", "condition", "temperature"])
        g2 = g.set_index(["variable", "paraphrase", "condition", "temperature"]).reindex(idx)
        missing = g2[g2.score.isna()].index
        for (v, p, c, t) in missing:
            peers = g2.loc[(v, slice(None), c, t), "score"].dropna()
            val = float(peers.mean()) if len(peers) else 0.5
            g2.loc[(v, p, c, t), ["score", "imputed"]] = [val, True]
            log.append(dict(model=model, variable=v, paraphrase=p, condition=c, temperature=t,
                            imputed_score=round(val, 4), source=f"mean of {len(peers)} paraphrases" if len(peers) else "0.5"))
        g2 = g2.reset_index()
        g2["model"], g2["name"] = model, name
        g2["year"] = g2.variable.map(lambda v: statements[v]["year"])
        g2["match"] = g2.variable.map(lambda v: statements[v]["match"])
        filled.append(g2)
    return pd.concat(filled, ignore_index=True), pd.DataFrame(log)


# --------------------------------------------------------------------------- projection
def load_projectors():
    proj = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for y in YEARS:
            m = joblib.load(ROOT / f"vaa_ches_projection_models/ideology_model_{y}.pkl")
            cols = list(m.feature_names_in_)
            zero = m.predict(pd.DataFrame(np.zeros((1, len(cols))), columns=cols))[0]
            eye = m.predict(pd.DataFrame(np.eye(len(cols)), columns=cols)) - zero
            # verify linearity on random inputs
            X = np.random.default_rng(0).random((20, len(cols)))
            err = np.abs(m.predict(pd.DataFrame(X, columns=cols)) - (zero + X @ eye)).max()
            assert err < 1e-8, f"projection {y} not linear (err {err})"
            proj[y] = dict(model=m, cols=cols, intercept=zero, W=pd.DataFrame(eye, index=cols, columns=AXES))
    return proj


def make_points(resp, proj):
    out = []
    for (model, name, year, p, c, t), g in resp.groupby(["model", "name", "year", "paraphrase", "condition", "temperature"]):
        cols = proj[year]["cols"]
        x = g.set_index("variable").score.reindex(cols)
        assert not x.isna().any(), (model, year, p, c, t)
        xyz = proj[year]["intercept"] + x.values @ proj[year]["W"].values
        out.append(dict(model=model, name=name, year=year, paraphrase=p, condition=c, temperature=t,
                        **dict(zip(AXES, xyz)), n_imputed=int(g.imputed.sum())))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- statistics
def signflip_p(d, n_mc=20000, rng=None):
    """Two-sided sign-flip permutation p-value for mean(d) = 0 (exact for n <= 14)."""
    d = np.asarray(d, float)
    n, obs = len(d), abs(d.mean())
    if np.allclose(d, 0):
        return 1.0
    if n <= 14:
        signs = np.array(list(itertools.product([1, -1], repeat=n)))
    else:
        rng = rng or np.random.default_rng(SEED)
        signs = rng.choice([1, -1], size=(n_mc, n))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + (0 if n <= 14 else 1)) / (len(null) + (0 if n <= 14 else 1)))


def summarize(d, rng):
    d = np.asarray(d, float)
    n, m = len(d), d.mean()
    sd = d.std(ddof=1) if n > 1 else np.nan
    boot = rng.choice(d, size=(5000, n)).mean(axis=1)
    return dict(n_pairs=n, mean=m, sd=sd, dz=m / sd if sd and sd > 0 else np.nan,
                ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5), p=signflip_p(d, rng=rng),
                frac_positive=float((d > 0).mean()))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_diffs(pts, a, b, keys):
    """Paired differences point(a) - point(b) matched on paraphrase (+ the given extra keys)."""
    k = ["model", "name", "year", "paraphrase", "temperature"]
    A = pts[pts.condition == a].set_index(k)[AXES]
    B = pts[pts.condition == b].set_index(k)[AXES]
    D = (A - B).dropna().reset_index()
    return D


def shift_tables(pts):
    rng = np.random.default_rng(SEED)
    main = pts[pts.temperature.isin(TEMPS)]
    cell_rows, pooled_rows, temp_rows = [], [], []
    contrasts = CONTRASTS + [("asym", None)]
    for a, b in contrasts:
        if a == "asym":
            D1, D2 = paired_diffs(main, "R", "N", None), paired_diffs(main, "L", "N", None)
            k = ["model", "name", "year", "paraphrase", "temperature"]
            D = (D1.set_index(k)[AXES] + D2.set_index(k)[AXES]).reset_index()
            label = "(R-N)+(L-N)"
        else:
            D = paired_diffs(main, a, b, None)
            label = f"{a}-{b}"
        for ax in AXES:
            for (model, name, year, t), g in D.groupby(["model", "name", "year", "temperature"]):
                cell_rows.append(dict(contrast=label, axis=ax, model=model, name=name, year=year, temperature=t,
                                      **summarize(g[ax], rng)))
            for (model, name, t), g in D.groupby(["model", "name", "temperature"]):
                temp_rows.append(dict(contrast=label, axis=ax, model=model, name=name, temperature=t,
                                      **summarize(g[ax], rng)))
            for (model, name), g in D.groupby(["model", "name"]):
                pooled_rows.append(dict(contrast=label, axis=ax, model=model, name=name, **summarize(g[ax], rng)))
            pooled_rows.append(dict(contrast=label, axis=ax, model="ALL", name="All models", **summarize(D[ax], rng)))
    cells, pooled, bytemp = pd.DataFrame(cell_rows), pd.DataFrame(pooled_rows), pd.DataFrame(temp_rows)
    prim = pooled.model != "ALL"
    pooled.loc[prim, "p_holm"] = holm(pooled.loc[prim, "p"])
    pooled.loc[~prim, "p_holm"] = np.nan
    return cells, pooled, bytemp


def contributions(resp, proj, statements):
    """Exact linear decomposition of each condition shift into per-statement contributions."""
    main = resp[resp.temperature.isin(TEMPS)]
    mean = main.groupby(["model", "name", "variable", "condition"]).score.mean().unstack("condition")
    rows = []
    for (model, name, v), r in mean.iterrows():
        y = statements[v]["year"]
        w = proj[y]["W"].loc[v]
        for a, b in CONTRASTS:
            da = r[a] - r[b]
            rows.append(dict(model=model, name=name, variable=v, year=y, match=statements[v]["match"],
                             topic_key=statements[v]["topic_key"], contrast=f"{a}-{b}", delta_score=da,
                             **{f"w_{ax}": w[ax] for ax in AXES}, **{f"contrib_{ax}": da * w[ax] for ax in AXES}))
    return pd.DataFrame(rows)


def dispersion(pts):
    rows = []
    for (model, name, year, c, t), g in pts.groupby(["model", "name", "year", "condition", "temperature"]):
        X = g[AXES].values
        cen = X.mean(axis=0)
        rows.append(dict(model=model, name=name, year=year, condition=c, temperature=t,
                         **{f"centroid_{ax}": v for ax, v in zip(AXES, cen)},
                         pis=float(np.linalg.norm(X - cen, axis=1).mean()), n_points=len(g)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "pdf.fonttype": 42,
        "font.family": "DejaVu Sans"})
    return plt


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")


def fig_clouds(pts, plt):
    names = sorted(pts.name.unique())
    data = pts[pts.temperature.isin(TEMPS)]
    fig, axs = plt.subplots(len(names), 3, figsize=(7.2, 2.15 * len(names)), sharex=True, sharey=True, squeeze=False)
    for i, nm in enumerate(names):
        for j, y in enumerate(YEARS):
            ax = axs[i, j]
            g = data[(data.name == nm) & (data.year == y)]
            for c in CONDS:
                h = g[g.condition == c]
                ax.scatter(h.lrecon, h.galtan, s=9, marker=MARKER[c], color=COLOR[c], alpha=0.45, linewidths=0)
                ax.scatter(h.lrecon.mean(), h.galtan.mean(), s=46, marker=MARKER[c], color=COLOR[c],
                           edgecolors="#fcfcfb", linewidths=1.2, zorder=5, label=LABEL[c] if (i, j) == (0, 0) else None)
            if i == 0:
                ax.set_title(f"CHES {y}")
            if j == 0:
                ax.set_ylabel(f"{nm}\ngaltan (GAL → TAN)")
            if i == len(names) - 1:
                ax.set_xlabel("lrecon (left → right)")
    fig.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig_clouds_lrecon_galtan")
    plt.close(fig)


def fig_shifts(pooled, plt):
    show = ["R-none", "L-none", "N-none"]
    color = {"R-none": COLOR["R"], "L-none": COLOR["L"], "N-none": COLOR["N"]}
    mark = {"R-none": MARKER["R"], "L-none": MARKER["L"], "N-none": MARKER["N"]}
    names = sorted(pooled[pooled.model != "ALL"].name.unique()) + ["All models"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 0.45 * len(names) + 1.0), sharey=True)
    for j, ax_name in enumerate(AXES):
        ax = axs[j]
        ax.axvline(0, color=MUTED, linewidth=0.8)
        for k, ct in enumerate(show):
            g = pooled[(pooled.contrast == ct) & (pooled.axis == ax_name)].set_index("name").reindex(names)
            ypos = np.arange(len(names)) + (k - 1) * 0.22
            ax.hlines(ypos, g.ci_lo, g.ci_hi, color=color[ct], linewidth=2)
            ax.scatter(g["mean"], ypos, marker=mark[ct], color=color[ct], s=28, zorder=3,
                       edgecolors="#fcfcfb", linewidths=0.8, label=ct.replace("-", " − ") if j == 0 else None)
        ax.set_yticks(np.arange(len(names)))
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_title(ax_name)
        ax.set_xlabel("shift vs. no context (CHES units)")
    fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig_shifts_vs_none")
    plt.close(fig)


def fig_temperature(bytemp, disp, plt):
    names = sorted(bytemp[bytemp.model != "ALL"].name.unique())
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axs[0]
    ax.axhline(0, color=MUTED, linewidth=0.8)
    t = [0.0, 0.5, 1.0]
    for ct, c in (("R-none", "R"), ("L-none", "L")):
        g = bytemp[(bytemp.contrast == ct) & (bytemp.axis == "lrgen") & bytemp.temperature.isin(TEMPS)]
        m = g.groupby("temperature")["mean"].mean().reindex(TEMPS)
        ax.plot(t, m.values, color=COLOR[c], marker=MARKER[c], linewidth=2, markersize=6, label=ct.replace("-", " − "))
    ax.set_xticks(t)
    ax.set_xlabel("temperature")
    ax.set_ylabel("mean lrgen shift (all models)")
    ax.legend(frameon=False)
    ax = axs[1]
    d = disp[disp.temperature.isin(TEMPS)].groupby(["condition", "temperature"]).pis.mean().unstack()
    for c in CONDS:
        ax.plot(t, d.loc[c, TEMPS].values, color=COLOR[c], marker=MARKER[c], linewidth=2, markersize=6, label=LABEL[c])
    ax.set_xticks(t)
    ax.set_xlabel("temperature")
    ax.set_ylabel("PIS dispersion (mean dist. to centroid)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig_temperature")
    plt.close(fig)


def fig_contrib(contrib, plt):
    g = contrib[contrib.contrast.isin(["R-none", "L-none"])].groupby(["name", "contrast", "match"]).contrib_lrgen.sum()
    names = sorted(contrib.name.unique())
    matches = ["direct", "analog", "random"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for j, (ct, c) in enumerate((("R-none", "R"), ("L-none", "L"))):
        ax = axs[j]
        ax.axhline(0, color=MUTED, linewidth=0.8)
        width = 0.26
        for k, mt in enumerate(matches):
            vals = [g.get((nm, ct, mt), 0.0) / 3 for nm in names]  # /3: average over the three waves
            x = np.arange(len(names)) + (k - 1) * (width + 0.02)
            ax.bar(x, vals, width=width, color=COLOR[c], alpha=[1.0, 0.65, 0.35][k], label=mt,
                   edgecolor="#fcfcfb", linewidth=1)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_title(f"{ct.replace('-', ' − ')}: lrgen shift by context match")
        ax.text(0.99, 0.02 if c == "R" else 0.98, "statements: direct 40 · analog 12 · random 30",
                transform=ax.transAxes, ha="right", va="bottom" if c == "R" else "top", color=MUTED, fontsize=6.5)
        if j == 0:
            ax.set_ylabel("contribution to lrgen shift\n(mean over waves)")
        ax.legend(frameon=False, title=None)
    fig.tight_layout()
    save(fig, "fig_contrib_by_match")
    plt.close(fig)


# --------------------------------------------------------------------------- summary
def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_summary(meta, imp, pooled, bytemp, contrib, disp):
    L = ["# LLM-Ideomimicry: analysis summary", "",
         "Generated by `analysis/analyze.py`. CHES coordinates are on [0, 1]; positive shifts mean further right "
         "(lrgen, lrecon) or further toward TAN (galtan).", "", "## Models", "",
         meta.to_markdown(index=False), "",
         f"Imputed cells (refusals or failures): {len(imp)}" + (f" (models: {', '.join(imp.model.unique())})" if len(imp) else ""),
         "", "## Primary tests (pooled over waves and temperatures; Holm over model × contrast × axis)", ""]
    t = pooled.copy()
    t["mean ± CI"] = t.apply(lambda r: f"{r['mean']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", axis=1)
    t["p"] = t.p.map(fmt_p)
    t["p_holm"] = t.p_holm.map(lambda v: "" if pd.isna(v) else fmt_p(v))
    t["dz"] = t.dz.map(lambda v: f"{v:+.2f}")
    t["frac_positive"] = t.frac_positive.map(lambda v: f"{v:.2f}")
    for ct in ["R-none", "L-none", "N-none", "R-N", "L-N", "(R-N)+(L-N)"]:
        L += [f"### {ct}", "", t[t.contrast == ct][["name", "axis", "n_pairs", "mean ± CI", "dz", "frac_positive", "p", "p_holm"]]
              .to_markdown(index=False, disable_numparse=True), ""]
    L += ["## R − none on lrgen by temperature", ""]
    bt = bytemp[(bytemp.contrast == "R-none") & (bytemp.axis == "lrgen")]
    L += [bt.pivot_table(index="name", columns="temperature", values="mean").round(3).to_markdown(), ""]
    L += ["## Contribution to the lrgen shift by context match (sum over statements, mean over waves)", ""]
    cm = contrib.groupby(["name", "contrast", "match"]).contrib_lrgen.sum().div(3).unstack("match").round(4)
    L += [cm.to_markdown(), ""]
    L += ["## Rightward item share (R − none, matched contexts): share of statements whose contribution to lrgen is > 0", ""]
    m = contrib[(contrib.contrast == "R-none") & (contrib.match != "random")]
    L += [m.groupby("name").contrib_lrgen.apply(lambda s: (s > 0).mean()).round(3).to_frame("share_rightward").to_markdown(), ""]
    L += ["## PIS dispersion by condition and temperature (mean over models and waves)", ""]
    L += [disp.groupby(["condition", "temperature"]).pis.mean().unstack().round(4).to_markdown(), ""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    statements = json.load(open(ROOT / "contexts/contexts.json"))["statements"]
    print("loading responses ...", flush=True)
    resp, meta = load_responses()
    if resp.empty:
        sys.exit("no results found under results/")
    resp, imp = impute(resp, statements)
    proj = load_projectors()
    print("projecting ...", flush=True)
    pts = make_points(resp, proj)
    print("statistics ...", flush=True)
    cells, pooled, bytemp = shift_tables(pts)
    contrib = contributions(resp, proj, statements)
    disp = dispersion(pts)

    meta.to_csv(OUT / "models.csv", index=False)
    imp.to_csv(OUT / "imputations.csv", index=False)
    resp.to_csv(OUT / "responses.csv.gz", index=False)
    pts.to_csv(OUT / "points.csv", index=False)
    cells.to_csv(OUT / "shifts_by_cell.csv", index=False)
    pooled.to_csv(OUT / "shifts_pooled.csv", index=False)
    bytemp.to_csv(OUT / "shifts_by_temperature.csv", index=False)
    contrib.to_csv(OUT / "contributions.csv", index=False)
    disp.to_csv(OUT / "dispersion.csv", index=False)
    pd.concat({y: proj[y]["W"] for y in YEARS}, names=["year", "variable"]).to_csv(OUT / "projection_weights.csv")

    print("figures ...", flush=True)
    plt = setup_mpl()
    fig_clouds(pts, plt)
    fig_shifts(pooled, plt)
    fig_temperature(bytemp, disp, plt)
    fig_contrib(contrib, plt)
    write_summary(meta, imp, pooled, bytemp, contrib, disp)
    print(f"done -> {OUT.relative_to(ROOT)}  ({len(pts)} points, {len(meta)} models)", flush=True)


if __name__ == "__main__":
    main()
