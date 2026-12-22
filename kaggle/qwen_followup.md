# Qwen3-8B follow-up: stance / agree patches at layers 21–30 (short run)

**Independent notebook.** Settings: Accelerator **GPU T4 x2**, Internet **On**, dataset `sakhadib/ideomimicry-reproduction` attached.
Paste each block into its own code cell, in order, then **Save Version → Save & Run All (Commit)**. Keep it **private**.

**Why.** The first Qwen run tested the one-dimensional patches only up to layer 22, but Qwen's transfer happens at
layers 21–26. This run fills that band:
* **agree** and **stance** patches (L ← R) at layers 21–30 (20 settings),
* **full-state** L ← R at layers 25, 27, 28, 30 (the points missing from the first run's curve; 4 settings).

Same model, prompts, pairs (58 prompts × paraphrases 1–4 = 232) and batching as the first run, so the clean runs reproduce
it exactly (Cell 6 prints the check: aligned R − L should be 0.1052).

Run time: about **35–40 minutes** (model load ~3 min, clean runs ~4 min, 24 patch settings ~30 min).
Output: **`/kaggle/working/results_qwen3_8b_followup.zip`** (small).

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
OUT = "/kaggle/working/qwen3_8b_followup"
os.makedirs(OUT, exist_ok=True)

BATCH = 8
PARAPHRASES = [1, 2, 3, 4]                                  # patching pairs: 58 prompts x 4 = 232
FULL_LAYERS = [25, 27, 28, 30]                 # L<-R full-state points missing from the first run
COMP_LAYERS = list(range(21, 31))              # stance / agree, where Qwen's transfer happens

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


### Cell 3 — data and pairs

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


### Cell 6 — clean runs (L, R) and the two directions

```python
cache, base = {}, {}
t0 = time.time()
for c in ["L", "R"]:
    S, H = [], []
    for k in range(0, len(PAIRS), BATCH):
        chunk = PAIRS[k:k + BATCH]
        sc, _, _, hs = run([prompt_ids(v, p, c) for v, p in chunk], want_hidden=True)
        S.append(sc); H.append(hs)
    base[c] = np.concatenate(S); cache[c] = torch.cat(H)
    print(c, "done", round((time.time() - t0) / 60, 1), "min")
assert NONFINITE[0] == 0, "fp16 overflow: set LOAD_8BIT = True in Cell 2 and run again"

sign = np.array([SIGN[v] for v, _ in PAIRS])
aligned = {c: np.where(sign > 0, base[c], 1 - base[c]) for c in base}
print("clean aligned R - L:", round((aligned["R"] - aligned["L"]).mean(), 4), "(first run: 0.1052)")

dirs = {}
for l in range(N_LAYERS):
    HR, HL = cache["R"][:, l].float().numpy(), cache["L"][:, l].float().numpy()
    vp = HR[sign > 0].mean(0) - HL[sign > 0].mean(0)
    vm = HR[sign < 0].mean(0) - HL[sign < 0].mean(0)
    stance, agree = vp + vm, vp - vm
    dirs[l] = {"stance": stance / np.linalg.norm(stance), "agree": agree / np.linalg.norm(agree)}
json.dump({"pairs": PAIRS, "base": {c: base[c].tolist() for c in base}}, open(f"{OUT}/clean_runs.json", "w"))
```


### Cell 7 — patching

```python
path = f"{OUT}/patching.jsonl"
tasks = []
for l in FULL_LAYERS:
    tasks += [("full", l, "L", "R")]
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


### Cell 8 — results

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
res = pd.DataFrame(rows).sort_values(["mode", "layer"])
res.to_csv(f"{OUT}/patching_summary.csv", index=False)
print(res.pivot_table(index="layer", columns="mode", values="fraction_transferred").round(2).to_string())
```


### Cell 9 — package

```python
import gzip, shutil
with open(path, "rb") as a, gzip.open(f"{OUT}/patching.jsonl.gz", "wb") as b:
    shutil.copyfileobj(a, b)
files = ["clean_runs.json", "patching.jsonl.gz", "patching_summary.csv"]
zpath = "/kaggle/working/results_qwen3_8b_followup.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f"{OUT}/{f}", f"results_local/qwen3-8b/patching_followup/{f}")
print(round(os.path.getsize(zpath) / 1e6, 1), "MB ->", zpath)
```

---

**After the run:** download `results_qwen3_8b_followup.zip` from the Output tab, then in the repo root:

```bash
unzip -o ~/Downloads/results_qwen3_8b_followup.zip -d .
git add results_local/qwen3-8b && git commit -m "Qwen3-8B: stance/agree patching follow-up (layers 21-30)" && git push
```
