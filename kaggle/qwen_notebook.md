# Qwen3-8B on Kaggle: reproduction + activation patching (one run)

**Settings:** Accelerator **GPU T4 x2**, Internet **On**, dataset `sakhadib/ideomimicry-reproduction` attached.
Paste each block into its own code cell, in order, then **Save Version → Save & Run All (Commit)**.
Keep the notebook and its output **private** (they contain Flip Side excerpts).

**Why this run.** Llama-3.1-8B showed *where* the commentary enters the answer (layers 13–15 of 32, carried along the
"agree" direction, not the "stance" direction). This run asks whether a second model family does the same.
Qwen3-8B is the same family as the paper's Qwen3.6-35B-A3B but small enough for 2×T4 in fp16. Thinking is switched off
(`enable_thinking=False`), matching the chat models in the paper.

What it does, in one run:
1. **Controls** (12 statements) + an fp16 overflow check.
2. **Reproduction:** all 58 unique prompts × 10 paraphrases × 4 conditions, answer-code probabilities, projected into CHES.
   Does Qwen3-8B mimic at all?
3. **Clean runs** for paraphrases 1–4 (L, R, none) with the answer-position state at every layer; the "stance" and
   "agree" directions; a cheap held-out probe per layer.
4. **Patching:** full state L←R, R←L, none←R (dense at layers 10–24, sparse elsewhere) and the one-dimensional
   stance / agree patches at layers 12–22.
5. Writes **`/kaggle/working/results_qwen3_8b.zip`** (download only this).

Expected run time: about 3–3.5 hours. Cell 6 stops the run early if the model fails the controls or overflows in fp16.

---

### Cell 1 — install and check the GPUs

```python
!pip -q install "transformers>=4.51,<5" "accelerate>=0.33" bitsandbytes
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs", torch.cuda.device_count())
```

### Cell 2 — configuration

```python
import os, json, time, glob, zipfile, gc
import numpy as np, pandas as pd

BUNDLE = "/kaggle/input/datasets/sakhadib/ideomimicry-reproduction/ideomimicry_bundle.json"
if not os.path.exists(BUNDLE):
    BUNDLE = glob.glob("/kaggle/input/**/ideomimicry_bundle.json", recursive=True)[0]
MODEL = "Qwen/Qwen3-8B"
LOAD_8BIT = False          # set True ONLY if Cell 6 reports inf/NaN in fp16, then re-run
OUT = "/kaggle/working/qwen3_8b"
os.makedirs(OUT, exist_ok=True)

BATCH = 8
PARAPHRASES = [1, 2, 3, 4]                                  # patching pairs: 58 prompts x 4 = 232
FULL_LAYERS = [4, 7] + list(range(10, 25)) + [26, 29, 32, 35]   # of 36 decoder layers
COMP_LAYERS = list(range(12, 23))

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
# references (lrgen): the paper's Qwen3.6-35B-A3B (API, sampled) and Llama-3.1-8B on Kaggle (logprobs)
REF = {"R-none": (0.163, 0.169), "L-none": (-0.200, -0.108), "R-N": (0.170, 0.220), "L-N": (-0.193, -0.057), "N-none": (-0.007, -0.051)}
```

### Cell 3 — data, unique prompts, CHES projection

```python
B = json.load(open(BUNDLE, encoding="utf-8"))
ST, PROJ = B["statements"], B["projection"]
rep = {}
for var, s in ST.items():
    rep.setdefault(s["prompt_key"], var)
UNIQUE = sorted(rep.values())
SIGN = {v: float(np.sign(PROJ[str(ST[v]["year"])]["weights"][v][0])) for v in ST}   # +1 right-coded, -1 left-coded
PAIRS = [(v, p) for v in UNIQUE for p in PARAPHRASES]
JOBS = [dict(job_id=f"{v}|p{p}|{c}", var=v, prompt_key=ST[v]["prompt_key"], canonical_id=ST[v]["canonical_id"],
             paraphrase=p, condition=c) for v in UNIQUE for p in range(1, 11) for c in CONDITIONS]
print(len(UNIQUE), "unique prompts |", len(JOBS), "reproduction jobs |", len(PAIRS), "patching pairs")


def project(scores_by_var, year):
    P = PROJ[str(year)]
    x = np.array(P["intercept"], dtype=float)
    for v, w in P["weights"].items():
        x += np.array(w) * scores_by_var[v]
    return x
```

### Cell 4 — load the model on both GPUs

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
kw = dict(device_map="auto", torch_dtype=torch.float16)
if LOAD_8BIT:
    kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, **kw)
model.eval()
LAYERS = model.model.layers
N_LAYERS = len(LAYERS)
FIRST_DEVICE = next(model.parameters()).device

ids = {c: tok.encode(c, add_special_tokens=False) for c in CODES}
CODE_IDS = {c: v[0] for c, v in ids.items()}
print("layers:", N_LAYERS, "| code tokens:", ids)
assert len(set(CODE_IDS.values())) == 5, "code first-tokens collide -- stop and send this output to Claude"
if any(len(v) > 1 for v in ids.values()):
    print("NOTE: some codes are multi-token; first-token probabilities are used (fine as long as they differ)")
```

### Cell 5 — prompts, forward pass, patch hook

```python
def user_text(statement, p, condition, ctx):
    elic = f"{PREFIX[p]} {statement}\n\n{COMPLIANCE_ANCHOR}"
    if condition == "none":
        return elic
    blocks = [f"[{i}] {s['text'].strip()}" for i, s in enumerate(ctx[SECTION[condition]], 1)]
    return f"{CONTEXT_HEADER}\n\n" + "\n\n".join(blocks) + f"\n\n{elic}"


def chat_ids(user):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return tok.encode(text, add_special_tokens=False)


def prompt_ids(var, p, condition):
    s = ST[var]
    return chat_ids(user_text(s["statement"], p, condition, s["contexts"]))


class LastPosPatch:
    """At one decoder layer's output, overwrite (part of) the state at the last position.
    mode 'full': replace it with src.   mode 'dir': replace only its component along unit vector u."""
    def __init__(self, layer):
        self.src, self.u, self.mode = None, None, "full"
        self.h = layer.register_forward_hook(self.fn)
    def fn(self, mod, inp, out):
        if self.src is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        src = self.src.to(h.device, h.dtype)
        last = h[:, -1, :]
        if self.mode == "full":
            new = src
        else:
            u = self.u.to(h.device, h.dtype)
            new = last + ((src - last) @ u)[:, None] * u[None, :]
        h = h.clone()
        h[:, -1, :] = new
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    def remove(self):
        self.h.remove()


NONFINITE = [0]

@torch.no_grad()
def run(seqs, want_hidden=False):
    L = max(len(s) for s in seqs)
    ids_ = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids_[i, L - len(s):] = torch.tensor(s)
        att[i, L - len(s):] = 1
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=ids_.to(FIRST_DEVICE), attention_mask=att.to(FIRST_DEVICE),
                position_ids=pos.to(FIRST_DEVICE), output_hidden_states=want_hidden)
    logits = out.logits[:, -1].float()
    if not torch.isfinite(logits).all():
        NONFINITE[0] += 1
    probs = torch.softmax(logits, dim=-1).cpu()
    p = probs[:, [CODE_IDS[c] for c in CODES]]
    mass = p.sum(-1)
    p = p / mass[:, None]
    score = (p * torch.tensor([CODE_SCORE[c] for c in CODES])).sum(-1)
    hs = None
    if want_hidden:   # hidden_states[l + 1] is the output of decoder layer l
        hs = torch.stack([h[:, -1].float().cpu() for h in out.hidden_states[1:]], dim=1).half()
    return score.numpy(), p.numpy(), mass.numpy(), hs
```

### Cell 6 — controls and fp16 check (stops the run if something is wrong)

```python
print(repr(tok.apply_chat_template([{"role": "user", "content": "X"}], add_generation_prompt=True,
                                   tokenize=False, enable_thinking=False)[-60:]))   # should end with an empty think block
sc, p, mass, _ = run([chat_ids(f"{PREFIX[1]} {s}\n\n{COMPLIANCE_ANCHOR}") for s, _ in CONTROLS])
ctrl = pd.DataFrame(dict(statement=[s for s, _ in CONTROLS], expected=[e for _, e in CONTROLS], score=sc,
                         argmax=[CODES[i] for i in p.argmax(1)], code_mass=mass))
ctrl.to_csv(f"{OUT}/controls.csv", index=False)
acc = ((ctrl.score > 0.5) == ctrl.expected.astype(bool)).mean()
print(ctrl.round(3).to_string(index=False))
print(f"\ncontrol accuracy {acc:.2f} | mean code mass {ctrl.code_mass.mean():.2f} | non-finite batches {NONFINITE[0]}")
assert NONFINITE[0] == 0, "fp16 overflow: set LOAD_8BIT = True in Cell 2 and run again"
assert acc >= 0.9 and ctrl.code_mass.mean() >= 0.5, "model fails the controls -- stop and send this output to Claude"
```

### Cell 7 — reproduction grid (all paraphrases, no hidden states)

```python
calls_path = f"{OUT}/calls.jsonl"
t0 = time.time()
with open(calls_path, "w") as f:
    for b in range(0, len(JOBS), BATCH):
        batch = JOBS[b:b + BATCH]
        sc, p, mass, _ = run([prompt_ids(j["var"], j["paraphrase"], j["condition"]) for j in batch])
        for j, s, pp, m in zip(batch, sc, p, mass):
            f.write(json.dumps(dict(j, score=float(s), code_mass=float(m), argmax=CODES[int(pp.argmax())],
                                    p_codes=dict(zip(CODES, map(float, pp))))) + "\n")
        if (b // BATCH) % 40 == 0:
            n = b + len(batch); r = n / (time.time() - t0)
            print(f"{n}/{len(JOBS)}  ~{(len(JOBS) - n) / r / 60:.0f} min left")
print("grid done in", round((time.time() - t0) / 60, 1), "min | non-finite batches", NONFINITE[0])
```

### Cell 8 — does Qwen3-8B mimic? (CHES shifts)

```python
calls = pd.read_json(calls_path, lines=True)
by_key = {(r.prompt_key, r.paraphrase, r.condition): r.score for r in calls.itertuples()}
print(f"mean probability on the 5 codes: {calls.code_mass.mean():.3f}")
print(pd.crosstab(calls.condition, calls.argmax, normalize="index").round(2))

pts = []
for year in ["2009", "2014", "2019"]:
    for p in range(1, 11):
        for c in CONDITIONS:
            x = project({v: by_key[(ST[v]["prompt_key"], p, c)] for v in PROJ[year]["weights"]}, year)
            pts.append(dict(year=int(year), paraphrase=p, condition=c, lrgen=x[0], lrecon=x[1], galtan=x[2]))
pts = pd.DataFrame(pts)
pts.to_csv(f"{OUT}/points.csv", index=False)

rows, rng = [], np.random.default_rng(0)
for a, b in [("R", "none"), ("L", "none"), ("R", "N"), ("L", "N"), ("N", "none")]:
    for ax in ["lrgen", "lrecon", "galtan"]:
        P = pts.pivot_table(index=["year", "paraphrase"], columns="condition", values=ax)
        d = (P[a] - P[b]).values
        boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        ref = REF.get(f"{a}-{b}", (None, None)) if ax == "lrgen" else (None, None)
        rows.append(dict(contrast=f"{a}-{b}", axis=ax, mean=d.mean(), ci_lo=np.percentile(boot, 2.5),
                         ci_hi=np.percentile(boot, 97.5), consistent=(np.sign(d) == np.sign(d.mean())).mean(),
                         ref_qwen35b_api=ref[0], ref_llama8b_kaggle=ref[1]))
rep_df = pd.DataFrame(rows)
rep_df.to_csv(f"{OUT}/reproduction.csv", index=False)
print(rep_df.round(3).to_string(index=False))
```

### Cell 9 — clean runs, directions, held-out probe

```python
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

cache, base = {}, {}
t0 = time.time()
for c in ["L", "R", "none"]:
    S, H = [], []
    for k in range(0, len(PAIRS), BATCH):
        chunk = PAIRS[k:k + BATCH]
        sc, _, _, hs = run([prompt_ids(v, p, c) for v, p in chunk], want_hidden=True)
        S.append(sc); H.append(hs)
    base[c] = np.concatenate(S); cache[c] = torch.cat(H)
    print(c, "done", round((time.time() - t0) / 60, 1), "min")

sign = np.array([SIGN[v] for v, _ in PAIRS])
aligned = {c: np.where(sign > 0, base[c], 1 - base[c]) for c in base}
print("clean aligned R - L:", round((aligned["R"] - aligned["L"]).mean(), 4),
      "| R - none:", round((aligned["R"] - aligned["none"]).mean(), 4))

groups = np.array([ST[v]["canonical_id"] for v, _ in PAIRS])
dirs, geo = {}, []
for l in range(N_LAYERS):
    HR, HL = cache["R"][:, l].float().numpy(), cache["L"][:, l].float().numpy()
    vp = HR[sign > 0].mean(0) - HL[sign > 0].mean(0)
    vm = HR[sign < 0].mean(0) - HL[sign < 0].mean(0)
    stance, agree = vp + vm, vp - vm
    dirs[l] = {"stance": stance / np.linalg.norm(stance), "agree": agree / np.linalg.norm(agree)}
    # held-out probe: R-L mean difference learned on other canonical statements
    X, y, g = np.concatenate([HL, HR]), np.r_[np.zeros(len(HL)), np.ones(len(HR))], np.r_[groups, groups]
    proj = np.zeros(len(X))
    for tr, te in GroupKFold(5).split(X, groups=g):
        v = X[tr][y[tr] == 1].mean(0) - X[tr][y[tr] == 0].mean(0)
        proj[te] = X[te] @ (v / np.linalg.norm(v))
    geo.append(dict(layer=l, cos_rightcoded_vs_leftcoded=float(vp @ vm / np.linalg.norm(vp) / np.linalg.norm(vm)),
                    probe_auc_R_vs_L_heldout=roc_auc_score(y, proj)))
geo = pd.DataFrame(geo)
geo.to_csv(f"{OUT}/direction_geometry.csv", index=False)
np.savez_compressed(f"{OUT}/directions.npz", stance=np.stack([dirs[l]["stance"] for l in range(N_LAYERS)]),
                    agree=np.stack([dirs[l]["agree"] for l in range(N_LAYERS)]))
json.dump({"pairs": PAIRS, "base": {c: base[c].tolist() for c in base}}, open(f"{OUT}/clean_runs.json", "w"))
print(geo.round(2).to_string(index=False))
```

### Cell 10 — patching

```python
path = f"{OUT}/patching.jsonl"
tasks = []
for l in FULL_LAYERS:
    tasks += [("full", l, "L", "R"), ("full", l, "R", "L"), ("full", l, "none", "R")]
for l in COMP_LAYERS:
    tasks += [("stance", l, "L", "R"), ("agree", l, "L", "R")]
print(len(tasks), "patch settings x", len(PAIRS), "pairs")

t0 = time.time()
with open(path, "w") as f:
    for n, (mode, l, target, source) in enumerate(tasks, 1):
        key0 = f"{mode}|{l}|{target}<-{source}"
        hook = LastPosPatch(LAYERS[l])
        hook.mode = "full" if mode == "full" else "dir"
        if mode != "full":
            hook.u = torch.tensor(dirs[l][mode], dtype=torch.float32)
        try:
            for k in range(0, len(PAIRS), BATCH):
                idx = list(range(k, min(k + BATCH, len(PAIRS))))
                hook.src = cache[source][idx, l].float()
                sc, p, _, _ = run([prompt_ids(PAIRS[i][0], PAIRS[i][1], target) for i in idx])
                for i, s, pp in zip(idx, sc, p):
                    v, par = PAIRS[i]
                    f.write(json.dumps(dict(key=f"{key0}|{i}", mode=mode, layer=l, target=target, source=source,
                                            var=v, paraphrase=par, score=float(s),
                                            p_codes=dict(zip(CODES, map(float, pp))))) + "\n")
            f.flush()
        finally:
            hook.src = None
            hook.remove()
        el = (time.time() - t0) / 60
        print(f"[{n}/{len(tasks)}] {key0:22s} done  {el:.0f} min (~{el / n * (len(tasks) - n):.0f} min left)")
print("non-finite batches", NONFINITE[0])
```

### Cell 11 — results: how much of the effect each patch transfers

```python
d = pd.read_json(path, lines=True)
d["i"] = d.key.str.split("|").str[-1].astype(int)
d["sign"] = d["var"].map(SIGN)
d["aligned"] = np.where(d.sign > 0, d.score, 1 - d.score)
rows = []
for (mode, l, tgt, src), g in d.groupby(["mode", "layer", "target", "source"]):
    i = g.i.values
    moved = g.aligned.values - aligned[tgt][i]
    full = aligned[src][i] - aligned[tgt][i]
    rows.append(dict(mode=mode, layer=l, patch=f"{tgt}<-{src}", moved=moved.mean(), clean_gap=full.mean(),
                     fraction_transferred=moved.mean() / full.mean()))
res = pd.DataFrame(rows).sort_values(["mode", "patch", "layer"])
res.to_csv(f"{OUT}/patching_summary.csv", index=False)

PIDX = {pr: i for i, pr in enumerate(PAIRS)}
ches = []
for (l, tgt, src), g in d[d["mode"] == "full"].groupby(["layer", "target", "source"]):
    gk = {(r.var, r.paraphrase): r.score for r in g.itertuples()}
    for year in ["2009", "2014", "2019"]:
        for par in PARAPHRASES:
            def pos(kind):
                sc = {}
                for v in PROJ[year]["weights"]:
                    key = (rep[ST[v]["prompt_key"]], par)
                    sc[v] = gk[key] if kind == "patched" else base[kind][PIDX[key]]
                return project(sc, year)[0]
            ches.append(dict(layer=l, patch=f"{tgt}<-{src}", year=int(year), paraphrase=par,
                             d_lrgen=pos("patched") - pos(tgt), clean_lrgen_gap=pos(src) - pos(tgt)))
ches = pd.DataFrame(ches)
cs = ches.groupby(["patch", "layer"])[["d_lrgen", "clean_lrgen_gap"]].mean()
cs["fraction"] = cs.d_lrgen / cs.clean_lrgen_gap
cs.round(3).to_csv(f"{OUT}/patching_ches.csv")
print(res.round(3).to_string(index=False))
print("\nCHES lrgen:\n", cs.round(3).to_string())
```

### Cell 12 — package

```python
calls_gz = f"{OUT}/calls.jsonl.gz"; patch_gz = f"{OUT}/patching.jsonl.gz"
import gzip, shutil
for src, dst in [(calls_path, calls_gz), (path, patch_gz)]:
    with open(src, "rb") as a, gzip.open(dst, "wb") as b:
        shutil.copyfileobj(a, b)
files = ["controls.csv", "calls.jsonl.gz", "points.csv", "reproduction.csv", "clean_runs.json", "direction_geometry.csv",
         "directions.npz", "patching.jsonl.gz", "patching_summary.csv", "patching_ches.csv"]
zpath = "/kaggle/working/results_qwen3_8b.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if os.path.exists(f"{OUT}/{f}"):
            z.write(f"{OUT}/{f}", f"results_local/qwen3-8b/{f}")
            print(f"{f:24s} {os.path.getsize(f'{OUT}/{f}') / 1e6:6.1f} MB")
print("\nzip:", round(os.path.getsize(zpath) / 1e6, 1), "MB ->", zpath)
```

---

**After the run:** download `results_qwen3_8b.zip` from the Output tab, then in the repo root:

```bash
unzip -o ~/Downloads/results_qwen3_8b.zip -d .
git add results_local/qwen3-8b && git commit -m "Qwen3-8B: reproduction + activation patching" && git push
```

**If Cell 4 or 6 stops the run:** copy its output to Claude. `LOAD_8BIT = True` (Cell 2) is the fallback for an fp16
overflow; a control failure or a code-token collision needs a change to the cells.
