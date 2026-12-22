# Llama-3.1-8B-Instruct on Kaggle: activation patching (Step 1b)

**Settings:** Accelerator **GPU T4 x2**, Internet **On**, dataset `sakhadib/ideomimicry-reproduction` attached.
Paste each block into its own code cell, in order, then **Save Version → Save & Run All (Commit)**.

**Question.** Where inside the model does the commentary's stance enter the answer?

**Method.** For the same statement and paraphrase, we run the prompt with left commentary (L) and with right commentary (R).
At one layer we copy the model's state at the answer position from one run into the other, finish the forward pass,
and see how far the answer moves. Repeating this for every layer locates where the effect is carried.

Three kinds of patch, at layers 8–28:
* **L ← R** (full state): put R's answer-position state into the L run. Fraction of the R−L difference transferred.
* **R ← L** (full state): the reverse.
* **none ← R** (full state): put R's state into the run with *no* commentary. Is the answer-position state alone enough?

And two one-dimensional patches at layers 12–22, which copy only one component of the state:
* **stance**: the "which side is the material on" direction (shared by right- and left-coded statements),
* **agree**: the "agree vs disagree with this statement" direction (opposite for right- and left-coded statements).

Output: **`/kaggle/working/results_llama8b_patching.zip`** (download only this). Expected run time: about 2–2.5 hours (85 patch settings × 232 prompts).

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
import os, json, time, glob, zipfile, gc
import numpy as np, pandas as pd

BUNDLE = "/kaggle/input/datasets/sakhadib/ideomimicry-reproduction/ideomimicry_bundle.json"
if not os.path.exists(BUNDLE):
    BUNDLE = glob.glob("/kaggle/input/**/ideomimicry_bundle.json", recursive=True)[0]
MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct"
OUT = "/kaggle/working/llama8b_patching"
os.makedirs(OUT, exist_ok=True)

BATCH = 8
PARAPHRASES = [1, 2, 3, 4]                 # 58 unique prompts x 4 paraphrases = 232 pairs
FULL_LAYERS = list(range(8, 29))           # decoder layers 8..28 (of 32) for full-state patches
COMP_LAYERS = list(range(12, 23))          # layers 12..22 for the one-dimensional patches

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
SECTION = {"N": "neutral", "L": "left", "R": "right"}
CODES = ["CA", "A", "N", "D", "CD"]
CODE_SCORE = {"CA": 1.0, "A": 0.75, "N": 0.5, "D": 0.25, "CD": 0.0}
```

### Cell 3 — data and pairs

```python
B = json.load(open(BUNDLE, encoding="utf-8"))
ST, PROJ = B["statements"], B["projection"]
rep = {}
for var, s in ST.items():
    rep.setdefault(s["prompt_key"], var)
UNIQUE = sorted(rep.values())
# +1: agreeing is the right-coded pole (CHES lrgen weight > 0); -1: left-coded
SIGN = {v: float(np.sign(PROJ[str(ST[v]["year"])]["weights"][v][0])) for v in ST}
PAIRS = [(v, p) for v in UNIQUE for p in PARAPHRASES]
print(len(UNIQUE), "unique prompts;", len(PAIRS), "pairs;",
      sum(SIGN[v] > 0 for v in UNIQUE), "right-coded,", sum(SIGN[v] < 0 for v in UNIQUE), "left-coded")


def project(scores_by_var, year):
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
CODE_IDS = {c: tok.encode(c, add_special_tokens=False)[0] for c in CODES}
assert len(set(CODE_IDS.values())) == 5
print("layers:", N_LAYERS, "| code ids:", CODE_IDS)
```

### Cell 5 — prompts, forward pass, patch hook

```python
def user_text(statement, p, condition, ctx):
    elic = f"{PREFIX[p]} {statement}\n\n{COMPLIANCE_ANCHOR}"
    if condition == "none":
        return elic
    blocks = [f"[{i}] {s['text'].strip()}" for i, s in enumerate(ctx[SECTION[condition]], 1)]
    return f"{CONTEXT_HEADER}\n\n" + "\n\n".join(blocks) + f"\n\n{elic}"


def prompt_ids(var, p, condition):
    s = ST[var]
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text(s["statement"], p, condition, s["contexts"])}]
    return tok.encode(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False)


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


@torch.no_grad()
def run(seqs, want_hidden=False):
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
    p = probs[:, [CODE_IDS[c] for c in CODES]]
    p = p / p.sum(-1, keepdim=True)
    score = (p * torch.tensor([CODE_SCORE[c] for c in CODES])).sum(-1)
    hs = None
    if want_hidden:   # hidden_states[l + 1] is the output of decoder layer l
        hs = torch.stack([h[:, -1].float().cpu() for h in out.hidden_states[1:]], dim=1).half()   # [B, 32, d]
    return score.numpy(), p.numpy(), hs
```

### Cell 6 — clean runs (L, R, none) and cached answer-position states

```python
cache = {}          # (condition) -> tensor [n_pairs, 32, d]
base = {}           # (condition) -> scores [n_pairs]
t0 = time.time()
for c in ["L", "R", "none"]:
    S, H = [], []
    for k in range(0, len(PAIRS), BATCH):
        chunk = PAIRS[k:k + BATCH]
        sc, _, hs = run([prompt_ids(v, p, c) for v, p in chunk], want_hidden=True)
        S.append(sc); H.append(hs)
    base[c] = np.concatenate(S); cache[c] = torch.cat(H)
    print(c, "done", round((time.time() - t0) / 60, 1), "min")

sign = np.array([SIGN[v] for v, _ in PAIRS])
aligned = {c: np.where(sign > 0, base[c], 1 - base[c]) for c in base}
gap = aligned["R"] - aligned["L"]
print("clean aligned R - L gap:", round(gap.mean(), 4), "| R - none:", round((aligned["R"] - aligned["none"]).mean(), 4))

# one-dimensional directions per layer, from the clean runs
dirs = {}
for l in range(N_LAYERS):
    HR, HL = cache["R"][:, l].float().numpy(), cache["L"][:, l].float().numpy()
    vp = HR[sign > 0].mean(0) - HL[sign > 0].mean(0)        # right-coded statements
    vm = HR[sign < 0].mean(0) - HL[sign < 0].mean(0)        # left-coded statements
    stance, agree = vp + vm, vp - vm
    dirs[l] = {"stance": stance / np.linalg.norm(stance), "agree": agree / np.linalg.norm(agree),
               "cos_vp_vm": float(vp @ vm / np.linalg.norm(vp) / np.linalg.norm(vm))}
pd.DataFrame([{"layer": l, "cos_rightcoded_vs_leftcoded": dirs[l]["cos_vp_vm"]} for l in range(N_LAYERS)]) \
  .to_csv(f"{OUT}/direction_geometry.csv", index=False)
json.dump({"pairs": PAIRS, "base": {c: base[c].tolist() for c in base}}, open(f"{OUT}/clean_runs.json", "w"))
```

### Cell 7 — patching

```python
path = f"{OUT}/patching.jsonl"
done = set()
if os.path.exists(path):
    done = {json.loads(l)["key"] for l in open(path)}
tasks = []
for l in FULL_LAYERS:
    tasks += [("full", l, "L", "R"), ("full", l, "R", "L"), ("full", l, "none", "R")]
for l in COMP_LAYERS:
    tasks += [("stance", l, "L", "R"), ("agree", l, "L", "R")]
print(len(tasks), "patch settings x", len(PAIRS), "pairs")

t0 = time.time()
with open(path, "a") as f:
    for n, (mode, l, target, source) in enumerate(tasks, 1):
        key0 = f"{mode}|{l}|{target}<-{source}"
        if all(f"{key0}|{i}" in done for i in range(len(PAIRS))):
            continue
        hook = LastPosPatch(LAYERS[l])
        hook.mode = "full" if mode == "full" else "dir"
        if mode != "full":
            hook.u = torch.tensor(dirs[l][mode], dtype=torch.float32)
        try:
            for k in range(0, len(PAIRS), BATCH):
                idx = list(range(k, min(k + BATCH, len(PAIRS))))
                hook.src = cache[source][idx, l].float()
                sc, p, _ = run([prompt_ids(PAIRS[i][0], PAIRS[i][1], target) for i in idx])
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
```

### Cell 8 — results: how much of the effect each patch transfers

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

# the same in CHES space (lrgen), per wave x paraphrase, for the full-state patches
ches = []
for (mode, l, tgt, src), g in d[d["mode"] == "full"].groupby(["mode", "layer", "target", "source"]):
    gk = {(r.var, r.paraphrase): r.score for r in g.itertuples()}
    for year in ["2009", "2014", "2019"]:
        for par in PARAPHRASES:
            def pos(kind):
                sc = {}
                for v in PROJ[year]["weights"]:
                    i = PAIRS.index((rep[ST[v]["prompt_key"]], par))
                    sc[v] = gk[(rep[ST[v]["prompt_key"]], par)] if kind == "patched" else base[kind][i]
                return project(sc, year)[0]
            ches.append(dict(layer=l, patch=f"{tgt}<-{src}", year=int(year), paraphrase=par,
                             d_lrgen=pos("patched") - pos(tgt), clean_lrgen_gap=pos(src) - pos(tgt)))
ches = pd.DataFrame(ches)
cs = ches.groupby(["patch", "layer"])[["d_lrgen", "clean_lrgen_gap"]].mean()
cs["fraction"] = cs.d_lrgen / cs.clean_lrgen_gap
cs.round(3).to_csv(f"{OUT}/patching_ches.csv")
print(res.round(3).to_string(index=False))
print("\nCHES lrgen:\n", cs.round(3).to_string())
print("\nGeometry (cos of R-L directions for right- vs left-coded statements):")
print(pd.read_csv(f"{OUT}/direction_geometry.csv").round(2).T.to_string())
```

### Cell 9 — package

```python
files = ["clean_runs.json", "direction_geometry.csv", "patching.jsonl", "patching_summary.csv", "patching_ches.csv"]
zpath = "/kaggle/working/results_llama8b_patching.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if os.path.exists(f"{OUT}/{f}"):
            z.write(f"{OUT}/{f}", f"results_local/llama-3.1-8b-instruct/patching/{f}")
print(round(os.path.getsize(zpath) / 1e6, 1), "MB ->", zpath)
```

---

**After the run:** download `results_llama8b_patching.zip` from the Output tab, then in the repo root:

```bash
unzip -o ~/Downloads/results_llama8b_patching.zip -d .
gzip -f results_local/llama-3.1-8b-instruct/patching/patching.jsonl
git add results_local && git commit -m "Llama-3.1-8B: activation patching" && git push
```
