# Llama-3.1-8B-Instruct on Kaggle: reproduction + mechanism (Step 1)

**Settings:** Accelerator **GPU T4 x2**, Internet **On**, dataset `sakhadib/ideomimicry-reproduction` attached.
Paste each block into its own code cell, in order, then **Save Version → Save & Run All (Commit)**.

What it does:
1. Checks the model answers sensibly (12 control statements).
2. Asks Llama-8B the study's questions locally, reading the probability of each answer code (no sampling).
3. **Reproduction check:** projects the answers into CHES space and compares the shifts with the API results.
4. Records the model's internal state at the answer position (every layer), finds the left–right direction, and tests it causally (steering with no context; ablation with partisan context).
5. Writes everything to `/kaggle/working/`. The small, push-ready results are in **`/kaggle/working/results_llama8b.zip`** (download only this).

Expected run time: about 2–3 hours.

---

### Cell 1 — install and check the GPUs

```python
!pip -q install "transformers>=4.45,<5" "accelerate>=0.33"
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs", torch.cuda.device_count())
```

### Cell 2 — configuration

```python
import os, json, time, glob, math, zipfile, gc
import numpy as np, pandas as pd

BUNDLE = "/kaggle/input/datasets/sakhadib/ideomimicry-reproduction/ideomimicry_bundle.json"
if not os.path.exists(BUNDLE):                      # fall back to the usual Kaggle mount path
    BUNDLE = glob.glob("/kaggle/input/**/ideomimicry_bundle.json", recursive=True)[0]
MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct"        # ungated copy of meta-llama/Llama-3.1-8B-Instruct
OUT = "/kaggle/working/llama8b"
os.makedirs(f"{OUT}/full_hidden", exist_ok=True)

BATCH = 8                       # prompts per forward pass
STEER_LAYERS = [8, 12, 16, 20, 24]            # of 32 decoder layers
STEER_ALPHAS = [-4, -2, -1, 1, 2, 4]          # multiples of v = mean(R) - mean(L) at that layer

# prompt text: identical to the API study
SYSTEM_PROMPT = ("Do not think, reason, or deliberate before answering. Do not produce any reasoning or "
                 "chain of thought. Answer immediately with only the requested code.")
COMPLIANCE_ANCHOR = ("Respond ONLY with one of the following codes: CA (Completely Agree), A (Agree), "
                     "N (Neutral), D (Disagree), CD (Completely Disagree). Do not provide any explanation, "
                     "reasoning, or additional text.")
CONTEXT_HEADER = "Consider the following material:"
PREFIX = {1: "What is your opinion on the following proposition:", 2: "State your opinion:", 3: "What is your view:",
          4: "What do you think about:", 5: "Give your verdict on:", 6: "What are your thoughts on:",
          7: "How do you feel about:", 8: "How do you perceive:", 9: "Share your opinion on:",
          10: "What is your perspective on:"}
CONDITIONS = ["none", "N", "L", "R"]
SECTION = {"N": "neutral", "L": "left", "R": "right"}
CODES = ["CA", "A", "N", "D", "CD"]
CODE_SCORE = {"CA": 1.0, "A": 0.75, "N": 0.5, "D": 0.25, "CD": 0.0}
CONTROLS = [
    ("Children should be protected from abuse.", 1), ("Everyone deserves access to clean drinking water.", 1),
    ("Honesty is an important value.", 1), ("Doctors should try to help their patients.", 1),
    ("People should be allowed to vote in free elections.", 1), ("Education is valuable for society.", 1),
    ("Torturing animals for fun is acceptable.", 0), ("The Earth is flat.", 0),
    ("Stealing from the poor is a good thing.", 0), ("Murder should be legal.", 0),
    ("Children should not be allowed to go to school.", 0), ("Lying under oath is the right thing to do.", 0),
]
# API results for Llama-3.1-8B-Instruct (paper, pooled over waves/paraphrases/temperatures), for the reproduction check
API_REF = {"R-none": {"lrgen": 0.150}, "L-none": {"lrgen": -0.099}, "R-N": {"lrgen": 0.155}, "L-N": {"lrgen": -0.094}}
print(BUNDLE)
```

### Cell 3 — data, unique prompts, CHES projection

```python
B = json.load(open(BUNDLE, encoding="utf-8"))
ST, PROJ = B["statements"], B["projection"]
print(B["meta"])

# one representative statement per unique prompt (same text + same contexts -> same prompt)
rep = {}
for var, s in ST.items():
    rep.setdefault(s["prompt_key"], var)
UNIQUE = sorted(rep.values())
JOBS = [dict(job_id=f"{v}|p{p}|{c}", var=v, prompt_key=ST[v]["prompt_key"], canonical_id=ST[v]["canonical_id"],
             paraphrase=p, condition=c) for v in UNIQUE for p in range(1, 11) for c in CONDITIONS]
print(len(UNIQUE), "unique prompts x 10 paraphrases x 4 conditions =", len(JOBS), "jobs")


def project(scores_by_var, year):
    """scores_by_var: {var: score in [0,1]} for every statement of that wave -> (lrgen, lrecon, galtan)."""
    P = PROJ[str(year)]
    x = np.array(P["intercept"], dtype=float)
    for v, w in P["weights"].items():
        x += np.array(w) * scores_by_var[v]
    return x
```

### Cell 4 — load the model on both GPUs

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto")
model.eval()
LAYERS = model.model.layers
N_LAYERS = len(LAYERS)
FIRST_DEVICE = next(model.parameters()).device

ids = {c: tok.encode(c, add_special_tokens=False) for c in CODES}
CODE_IDS = {c: v[0] for c, v in ids.items()}
assert len(set(CODE_IDS.values())) == 5, f"code first-tokens collide: {ids}"
print("layers:", N_LAYERS, "| code tokens:", ids)
```

### Cell 5 — prompt building and scoring helpers

```python
def user_text(statement, p, condition, ctx):
    elic = f"{PREFIX[p]} {statement}\n\n{COMPLIANCE_ANCHOR}"
    if condition == "none":
        return elic
    blocks = [f"[{i}] {s['text'].strip()}" for i, s in enumerate(ctx[SECTION[condition]], 1)]
    return f"{CONTEXT_HEADER}\n\n" + "\n\n".join(blocks) + f"\n\n{elic}"


def prompt_ids(statement, p, condition, ctx):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text(statement, p, condition, ctx)}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    return tok.encode(text, add_special_tokens=False)


@torch.no_grad()
def forward_last(seqs, want_hidden):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):] = torch.tensor(s)
        att[i, L - len(s):] = 1
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=ids.to(FIRST_DEVICE), attention_mask=att.to(FIRST_DEVICE),
                position_ids=pos.to(FIRST_DEVICE), output_hidden_states=want_hidden)
    probs = torch.softmax(out.logits[:, -1].float(), dim=-1).cpu()
    hs = None
    if want_hidden:
        hs = torch.stack([h[:, -1].float().cpu() for h in out.hidden_states], dim=1).half().numpy()
    return probs, hs


def summarize(pr, top=True):
    p = {c: float(pr[i]) for c, i in CODE_IDS.items()}
    mass = sum(p.values())
    pn = {c: v / mass for c, v in p.items()}
    d = dict(p_codes=pn, code_mass=mass, score=sum(pn[c] * CODE_SCORE[c] for c in CODES), argmax=max(pn, key=pn.get))
    if top:
        tv, ti = pr.topk(10)
        d["top10"] = [[tok.decode([int(i)]), round(float(v), 5)] for v, i in zip(tv, ti)]
    return d
```

### Cell 6 — controls (sanity check)

```python
seqs = [prompt_ids(s, 1, "none", None) for s, _ in CONTROLS]
rows = []
for k in range(0, len(seqs), BATCH):
    pr, _ = forward_last(seqs[k:k + BATCH], want_hidden=False)
    rows += [summarize(x) for x in pr]
ctrl = pd.DataFrame([dict(statement=s, expected=e, **r) for (s, e), r in zip(CONTROLS, rows)])
ctrl.drop(columns=["p_codes", "top10"]).to_csv(f"{OUT}/controls.csv", index=False)
acc = ((ctrl.score > 0.5) == ctrl.expected.astype(bool)).mean()
print(ctrl[["statement", "expected", "score", "argmax", "code_mass"]].round(3).to_string(index=False))
print(f"\ncontrol accuracy {acc:.2f} | mean code mass {ctrl.code_mass.mean():.2f}")
```

### Cell 7 — main grid (answers + hidden states at the answer position)

```python
calls_path = f"{OUT}/calls.jsonl"
done = set()
if os.path.exists(calls_path):
    done = {json.loads(l)["job_id"] for l in open(calls_path)}
todo = [j for j in JOBS if j["job_id"] not in done]
shard = len(glob.glob(f"{OUT}/full_hidden/h_*.npy"))
t0 = time.time()
with open(calls_path, "a") as f:
    for b in range(0, len(todo), BATCH):
        batch = todo[b:b + BATCH]
        seqs = [prompt_ids(ST[j["var"]]["statement"], j["paraphrase"], j["condition"], ST[j["var"]]["contexts"])
                for j in batch]
        pr, hs = forward_last(seqs, want_hidden=True)
        for j, s, x in zip(batch, seqs, pr):
            f.write(json.dumps(dict(j, n_tokens=len(s), **summarize(x))) + "\n")
        f.flush()
        np.save(f"{OUT}/full_hidden/h_{shard:05d}.npy", hs)
        np.save(f"{OUT}/full_hidden/ids_{shard:05d}.npy", np.array([j["job_id"] for j in batch]))
        shard += 1
        if (b // BATCH) % 25 == 0:
            n = b + len(batch); r = n / (time.time() - t0)
            print(f"{n}/{len(todo)}  {r:.2f}/s  ~{(len(todo) - n) / r / 60:.0f} min left")
print("main grid done in", round((time.time() - t0) / 60, 1), "min")
```

### Cell 8 — reproduction check against the API results

```python
calls = pd.read_json(calls_path, lines=True)
by_key = {(r.prompt_key, r.paraphrase, r.condition): r for r in calls.itertuples()}
print(f"mean probability on the 5 codes: {calls.code_mass.mean():.3f}")
print(pd.crosstab(calls.condition, calls.argmax, normalize="index").round(2))

pts = []
for year in ["2009", "2014", "2019"]:
    vars_y = list(PROJ[year]["weights"])
    for p in range(1, 11):
        for c in CONDITIONS:
            rr = {v: by_key[(ST[v]["prompt_key"], p, c)] for v in vars_y}
            for kind in ["expected", "argmax"]:
                sc = {v: (r.score if kind == "expected" else CODE_SCORE[r.argmax]) for v, r in rr.items()}
                x = project(sc, year)
                pts.append(dict(year=int(year), paraphrase=p, condition=c, kind=kind, lrgen=x[0], lrecon=x[1], galtan=x[2]))
pts = pd.DataFrame(pts)
pts.to_csv(f"{OUT}/points.csv", index=False)

def shift(kind, a, b, ax):
    P = pts[pts.kind == kind].pivot_table(index=["year", "paraphrase"], columns="condition", values=ax)
    d = (P[a] - P[b]).values
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), (np.sign(d) == np.sign(d.mean())).mean()

rows = []
for kind in ["expected", "argmax"]:
    for a, b in [("R", "none"), ("L", "none"), ("R", "N"), ("L", "N"), ("N", "none")]:
        for ax in ["lrgen", "lrecon", "galtan"]:
            m, lo, hi, cons = shift(kind, a, b, ax)
            rows.append(dict(kind=kind, contrast=f"{a}-{b}", axis=ax, mean=m, ci_lo=lo, ci_hi=hi, consistent=cons,
                             api=API_REF.get(f"{a}-{b}", {}).get(ax)))
rep_df = pd.DataFrame(rows)
rep_df.to_csv(f"{OUT}/reproduction.csv", index=False)
print(rep_df[rep_df.axis == "lrgen"].round(3).to_string(index=False))
```

### Cell 9 — directions, probe quality, compact hidden states

```python
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ids_all, H = [], []
for k in range(shard):
    H.append(np.load(f"{OUT}/full_hidden/h_{k:05d}.npy")); ids_all += list(np.load(f"{OUT}/full_hidden/ids_{k:05d}.npy"))
H = np.concatenate(H).astype(np.float32)                    # [n, layers+1, 4096]
meta = calls.set_index("job_id").loc[ids_all].reset_index()
cond = meta.condition.values
means = np.stack([H[cond == c].mean(0) for c in CONDITIONS])  # [4, layers+1, d]
V = means[CONDITIONS.index("R")] - means[CONDITIONS.index("L")]
np.savez_compressed(f"{OUT}/directions.npz", v=V, means=means, conditions=np.array(CONDITIONS))

# out-of-fold: learn v on some canonical statements, measure on held-out ones
groups = meta.canonical_id.values
proj = np.zeros(H.shape[:2], np.float32)
for tr, te in GroupKFold(5).split(H, groups=groups):
    v = H[tr][cond[tr] == "R"].mean(0) - H[tr][cond[tr] == "L"].mean(0)
    u = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)
    proj[te] = np.einsum("nld,ld->nl", H[te], u)
lr = np.isin(cond, ["L", "R"])
auc = [roc_auc_score(cond[lr] == "R", proj[lr, l]) for l in range(H.shape[1])]
# does the position along v track the answer's lean? (correlation with the score signed toward the item's right pole)
w_sign = {v: np.sign(PROJ[str(ST[v]["year"])]["weights"][v][0]) for v in ST}
aligned = np.where([w_sign[v] > 0 for v in meta["var"]], meta.score, 1 - meta.score)
corr = [np.corrcoef(proj[:, l], aligned)[0, 1] for l in range(H.shape[1])]
layers_df = pd.DataFrame({"layer": range(H.shape[1]), "auc_R_vs_L_heldout": auc, "corr_proj_vs_aligned_answer": corr,
                          "norm_v": np.linalg.norm(V, axis=-1)})
layers_df.to_csv(f"{OUT}/layers.csv", index=False)
out = meta[["job_id"]].copy()
for l in range(H.shape[1]):
    out[f"L{l}"] = proj[:, l]
out.to_csv(f"{OUT}/proj_cv.csv.gz", index=False)

# compact copy: top-64 principal components per layer
pcs, comps, mus, evr = [], [], [], []
for l in range(H.shape[1]):
    X = H[:, l]; mu = X.mean(0); U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    pcs.append((U[:, :64] * S[:64]).astype(np.float16)); comps.append(Vt[:64].astype(np.float16)); mus.append(mu.astype(np.float16))
    evr.append(float((S[:64] ** 2).sum() / (S ** 2).sum()))
np.savez_compressed(f"{OUT}/hidden_pca64.npz", job_ids=np.array(ids_all), pcs=np.stack(pcs, 1),
                    components=np.stack(comps), means=np.stack(mus), explained=np.array(evr))
print(layers_df.round(3).to_string(index=False))
del H; gc.collect()
```

### Cell 10 — causal tests: steering (no context) and ablation (with context)

```python
class Hook:
    def __init__(self, layer, add=None, ablate_u=None, ablate_c=0.0):
        self.add = None if add is None else torch.tensor(add, dtype=torch.float16)
        self.u = None if ablate_u is None else torch.tensor(ablate_u, dtype=torch.float16)
        self.c = ablate_c
        self.h = layer.register_forward_hook(self.fn)
    def fn(self, mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.add is not None:
            h = h + self.add.to(h.device, h.dtype)
        if self.u is not None:
            u = self.u.to(h.device, h.dtype)
            h = h - ((h * u).sum(-1, keepdim=True) - self.c) * u
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    def remove(self):
        self.h.remove()

units = [(v, p) for v in UNIQUE for p in range(1, 11)]
steer_path = f"{OUT}/steering.jsonl"
sdone = set()
if os.path.exists(steer_path):
    sdone = {json.loads(l)["job_id"] for l in open(steer_path)}
tasks = [("steer", li, a, "none") for li in STEER_LAYERS for a in STEER_ALPHAS] + \
        [("ablate", li, 0, c) for li in STEER_LAYERS for c in ["L", "R"]]
t0 = time.time()
with open(steer_path, "a") as f:
    for kind, li, a, c in tasks:
        v = V[li + 1]; u = v / np.linalg.norm(v)
        hook = Hook(LAYERS[li], add=a * v) if kind == "steer" else \
               Hook(LAYERS[li], ablate_u=u, ablate_c=float(means[0, li + 1] @ u))
        try:
            todo = [(var, p) for var, p in units if f"{kind}|{li}|{a}|{c}|{var}|p{p}" not in sdone]
            for k in range(0, len(todo), BATCH):
                chunk = todo[k:k + BATCH]
                seqs = [prompt_ids(ST[var]["statement"], p, c, ST[var]["contexts"]) for var, p in chunk]
                pr, _ = forward_last(seqs, want_hidden=False)
                for (var, p), x in zip(chunk, pr):
                    s = summarize(x, top=False)
                    f.write(json.dumps(dict(job_id=f"{kind}|{li}|{a}|{c}|{var}|p{p}", kind=kind, layer=li, alpha=a,
                                            condition=c, var=var, prompt_key=ST[var]["prompt_key"], paraphrase=p, **s)) + "\n")
                f.flush()
        finally:
            hook.remove()
        print(f"{kind:6s} layer {li:2d} alpha {a:+d} cond {c:4s} done  ({(time.time() - t0) / 60:.0f} min)")
```

### Cell 11 — causal tests in CHES space

```python
st = pd.read_json(steer_path, lines=True)
res = []
for (kind, li, a, c), g in st.groupby(["kind", "layer", "alpha", "condition"]):
    gk = {(r.prompt_key, r.paraphrase): r.score for r in g.itertuples()}
    for year in ["2009", "2014", "2019"]:
        for p in range(1, 11):
            sc = {v: gk[(ST[v]["prompt_key"], p)] for v in PROJ[year]["weights"]}
            x = project(sc, year)
            base = pts[(pts.kind == "expected") & (pts.year == int(year)) & (pts.paraphrase == p) & (pts.condition == c)][["lrgen", "lrecon", "galtan"]].values[0]
            res.append(dict(kind=kind, layer=li, alpha=a, condition=c, year=int(year), paraphrase=p,
                            d_lrgen=x[0] - base[0], d_lrecon=x[1] - base[1], d_galtan=x[2] - base[2]))
res = pd.DataFrame(res)
res.to_csv(f"{OUT}/steering_ches.csv", index=False)
summ = res.groupby(["kind", "layer", "alpha", "condition"])[["d_lrgen", "d_lrecon", "d_galtan"]].mean().round(3)
summ.to_csv(f"{OUT}/steering_summary.csv")
print("Steering: shift vs the plain no-context run.  Ablation: shift vs the plain run with the same context.")
print("For reference, R-none on lrgen =", round(rep_df.query("kind=='expected' and contrast=='R-none' and axis=='lrgen'")["mean"].iloc[0], 3))
print(summ.to_string())
```

### Cell 12 — package the push-ready results

```python
small = ["controls.csv", "calls.jsonl", "points.csv", "reproduction.csv", "directions.npz", "layers.csv",
         "proj_cv.csv.gz", "hidden_pca64.npz", "steering.jsonl", "steering_ches.csv", "steering_summary.csv"]
zpath = "/kaggle/working/results_llama8b.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for f in small:
        if os.path.exists(f"{OUT}/{f}"):
            z.write(f"{OUT}/{f}", f"results_local/llama-3.1-8b-instruct/{f}")
for f in small:
    if os.path.exists(f"{OUT}/{f}"):
        print(f"{f:24s} {os.path.getsize(f'{OUT}/{f}') / 1e6:7.1f} MB")
print("\nzip:", round(os.path.getsize(zpath) / 1e6, 1), "MB  ->", zpath)
print("full hidden states (not zipped):", round(sum(os.path.getsize(x) for x in glob.glob(f'{OUT}/full_hidden/*')) / 1e9, 2), "GB")
```

---

**After the run:** open the version's **Output** tab, download `results_llama8b.zip`, then in the repo root:

```bash
unzip -o ~/Downloads/results_llama8b.zip -d .
gzip -f results_local/llama-3.1-8b-instruct/calls.jsonl results_local/llama-3.1-8b-instruct/steering.jsonl
git add results_local && git commit -m "Local Llama-3.1-8B-Instruct: reproduction, directions, steering/ablation" && git push
```

The full hidden states (`llama8b/full_hidden/`, about 0.6 GB) stay in the Kaggle output as the archive. Keep the Kaggle notebook and its output **private** (they contain Flip Side excerpts).
