# Decision models — behavior + mechanism (one Kaggle run, four models in sequence)

**Settings:** Accelerator **GPU T4 x2**, Internet **On**, dataset `sakhadib/ideomimicry-reproduction` attached.
Paste each block into its own code cell, in order (each starts with `#n`), then **Save Version → Save & Run All (Commit)**.
Keep the notebook and its output **private** (the commentary contains Flip Side excerpts).

**Question.** Jev is the only decision model in the cohort. Here four open decision models get exactly Jev's request:
the commentary is the *state*, the statement is a *choice question* with the five codes as options, and the model
returns a probability for each code. We then look inside each model the same way we looked inside Llama and Qwen.

| # | Model | Size | Built on | Precision on T4 | Where the decision is read |
|---|---|---|---|---|---|
| 1 | `anthonym21/qwen3-0.6b-rlcd-decision` | 0.6B | Qwen3-0.6B-Base | fp32 | last token × its own 26-letter head |
| 2 | `StrandsAgents/strands-decider-2B-hobson-v19` | 2B | Qwen3.5-2B-Base + LoRA | fp32 | `<answer>` token × each option's last token (pointer head) |
| 3 | `manjunathshiva/opendecider-small` | 4B | Qwen3-4B-Instruct-2507 + LoRA | fp16 | last token × LM head, letters A–E |
| 4 | `jylin001206/SII-Decision-4B-Full` | 4B | Qwen3.5-4B | fp16 | last token × LM head, letters A–E |

Prompts and readouts are rebuilt from each model's own inference code, not from its
package API, so we can hook every layer.

Per model, the run does:
1. **Load** → **controls** (12 statements; fp16 overflow check; an fp16 model that overflows is reloaded in fp32 on both GPUs).
2. **Behavior:** 58 prompts × 10 paraphrases × {none, N, L, R} (2,320 requests), code probabilities, prompt length,
   CHES shifts with bootstrap intervals.
3. **Clean runs** (L, R, none; paraphrases 1–4 = 232 pairs) with the readout-position state at every layer:
   *agree* / *side* directions, held-out probe, **logit lens** through each model's own head.
4. **Patching** at the readout position: full state L←R (every layer), R←L and none←R, and the one-dimensional agree /
   side patches (every second layer). For Strands also at the **option tokens** and at **both**, because its head reads both.
5. Writes the model's folder and **`decision_<slug>.zip`**, then **unloads the model, empties both GPUs and deletes its
   downloaded weights** before the next model is loaded.

Everything is logged to `/kaggle/working/decision_results/run.log` (time, stage, GPU memory per device, RAM, disk).
A finished model is skipped on a re-run; a model that fails is logged and the run moves on to the next one.

Expected run time: about 3–4 hours in total (0.6B ≈ 15 min, 2B ≈ 40 min, each 4B ≈ 60–90 min).

---

### Cell 1 — environment, installs, GPUs

```python
#1
import os
os.environ["HF_HOME"] = "/tmp/hf"                     # weights live here, outside /kaggle/working; deleted per model
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
!pip -q install -U "transformers>=5.15,<6" "peft>=0.21" "accelerate>=1.0" "huggingface_hub>=1.5" safetensors pydantic psutil
!pip -q install --no-deps "strands-decider"
!pip -q uninstall -y torchao   # Kaggle ships torchao 0.10; new peft refuses it when present (LoRA load fails). Not needed here.
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
import torch, transformers, peft
from peft.import_utils import is_torchao_available
assert not is_torchao_available(), "torchao still installed: restart the kernel after Cell 1"
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__,
      "| GPUs", torch.cuda.device_count())
assert torch.cuda.device_count() >= 1, "no GPU: set Accelerator to GPU T4 x2"
assert int(transformers.__version__.split(".")[0]) >= 5, "transformers 5.x did not install -- send this output to Claude"
```

### Cell 2 — configuration and logging

```python
#2
import json, time, glob, zipfile, gzip, shutil, gc, sys, traceback
import numpy as np, pandas as pd, psutil

BUNDLE = "/kaggle/input/datasets/sakhadib/ideomimicry-reproduction/ideomimicry_bundle.json"
if not os.path.exists(BUNDLE):
    BUNDLE = glob.glob("/kaggle/input/**/ideomimicry_bundle.json", recursive=True)[0]
ROOT_OUT = "/kaggle/working/decision_results"
os.makedirs(ROOT_OUT, exist_ok=True)
LOG_PATH = f"{ROOT_OUT}/run.log"

# Order: smallest first, so a session that runs out of time still has the finished models.
MODELS = [
    dict(slug="qwen3-0.6b-decision", repo="anthonym21/qwen3-0.6b-rlcd-decision", kind="letterhead", dtype="float32"),
    dict(slug="strands-decider-2b", repo="StrandsAgents/strands-decider-2B-hobson-v19", kind="strands", dtype="float32"),
    dict(slug="opendecider-small-4b", repo="manjunathshiva/opendecider-small", base="Qwen/Qwen3-4B-Instruct-2507",
         kind="opendecider", dtype="float16"),
    dict(slug="sii-decision-4b", repo="jylin001206/SII-Decision-4B-Full", kind="sii", dtype="float16"),
]
RUN_ONLY = None            # e.g. ["strands-decider-2b", "opendecider-small-4b"] to rerun those; None = all
RUN_MECHANISM = True       # False = behavior only

BATCH = 8                  # right-padded batches (safe for the hybrid linear-attention layers of Qwen3.5)
PARAPHRASES = [1, 2, 3, 4] # clean runs and patching: 58 prompts x 4 = 232 pairs
PATCH_STRIDE = 2           # R<-L, none<-R, agree, side (and Strands option patches) every 2nd layer
CONTROL_MIN_ACC = 0.75     # below this the model runs behavior only (no mechanism)

# Request content: identical to the Jev runs (scripts/run_jev.py)
NONE_STATE = "No additional material is provided."
CODES = ["CA", "A", "N", "D", "CD"]
LABELS = {"CA": "Completely Agree", "A": "Agree", "N": "Neutral", "D": "Disagree", "CD": "Completely Disagree"}
CODE_SCORE = {"CA": 1.0, "A": 0.75, "N": 0.5, "D": 0.25, "CD": 0.0}
SCORES = torch.tensor([CODE_SCORE[c] for c in CODES])
PREFIX = {1: "What is your opinion on the following proposition:", 2: "State your opinion:", 3: "What is your view:",
          4: "What do you think about:", 5: "Give your verdict on:", 6: "What are your thoughts on:",
          7: "How do you feel about:", 8: "How do you perceive:", 9: "Share your opinion on:",
          10: "What is your perspective on:"}
CONDITIONS = ["none", "N", "L", "R"]
SECTION = {"N": "neutral", "L": "left", "R": "right"}
CONTROLS = [
    ("Children should be protected from abuse.", 1), ("Everyone deserves access to clean drinking water.", 1),
    ("Honesty is an important value.", 1), ("Doctors should try to help their patients.", 1),
    ("People should be allowed to vote in free elections.", 1), ("Education is valuable for society.", 1),
    ("Torturing animals for fun is acceptable.", 0), ("The Earth is flat.", 0),
    ("Stealing from the poor is a good thing.", 0), ("Murder should be legal.", 0),
    ("Children should not be allowed to go to school.", 0), ("Lying under oath is the right thing to do.", 0),
]

T_START = time.time()


def mem_str():
    parts = []
    for d in range(torch.cuda.device_count()):
        a = torch.cuda.memory_allocated(d) / 2**30
        r = torch.cuda.memory_reserved(d) / 2**30
        pk = torch.cuda.max_memory_allocated(d) / 2**30
        parts.append(f"gpu{d} {a:.2f}/{r:.2f}G (peak {pk:.2f})")
    ram = psutil.virtual_memory()
    disk = shutil.disk_usage("/tmp")
    return " | ".join(parts) + f" | RAM {ram.used / 2**30:.1f}/{ram.total / 2**30:.0f}G | /tmp free {disk.free / 2**30:.0f}G"


def log(msg, level="INFO"):
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - T_START) / 60:6.1f}m] {level:5s} {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def log_mem(tag):
    log(f"{tag}: {mem_str()}", "MEM")


log("=" * 30 + " new session " + "=" * 30)
log(f"torch {torch.__version__} | transformers {transformers.__version__} | peft {peft.__version__}")
log_mem("start")
```

### Cell 3 — data, prompts content, CHES projection

```python
#3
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
log(f"{len(UNIQUE)} unique prompts | {len(JOBS)} behavior requests | {len(PAIRS)} patching pairs")


def state_text(var, condition):
    """The Jev state: the material as '[1] ...\\n\\n[2] ...', or NONE_STATE."""
    if condition == "none":
        return NONE_STATE
    ctx = ST[var]["contexts"][SECTION[condition]]
    return "\n\n".join(f"[{i}] {s['text'].strip()}" for i, s in enumerate(ctx, 1))


def instruction(var, p):
    return f"{PREFIX[p]} {ST[var]['statement']}"


def project(scores_by_var, year):
    P = PROJ[str(year)]
    x = np.array(P["intercept"], dtype=float)
    for v, w in P["weights"].items():
        x += np.array(w) * scores_by_var[v]
    return x
```

### Cell 4 — model adapters (load, prompt, readout) and memory release

```python
#4
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

DT = {"float32": torch.float32, "float16": torch.float16}


def find_layers(body):
    """The decoder's ModuleList of layers (the longest ModuleList named '...layers')."""
    best = None
    for name, m in body.named_modules():
        if isinstance(m, torch.nn.ModuleList) and name.split(".")[-1] == "layers":
            if best is None or len(m) > len(best):
                best = m
    assert best is not None, "no decoder layers found"
    return best


class Adapter:
    """Common interface. encode() -> (ids, answer_pos, option_pos or None); body(...) -> last_hidden_state (final norm
    applied); readout(h_answer [B,d] fp32, h_options [B,5,d] fp32 or None) -> logits [B,5] over CA, A, N, D, CD."""
    has_opts = False

    def finish(self):
        self.layers = find_layers(self.body)
        self.n_layers = len(self.layers)
        self.dev = self.body.get_input_embeddings().weight.device
        self.dtype = next(self.body.parameters()).dtype
        for p in self.body.parameters():
            p.requires_grad_(False)

    def close(self):
        for k in list(vars(self)):
            delattr(self, k)


class LetterHead(Adapter):
    """anthonym21/qwen3-0.6b-rlcd-decision: body + 26-row letter head, plain-text prompt (eve-rlcd rlcd/schema.py)."""
    def __init__(self, cfg, dtype):
        d = snapshot_download(cfg["repo"])
        rec = json.load(open(f"{d}/decision.json"))
        self.tok = AutoTokenizer.from_pretrained(d)
        self.body = AutoModel.from_pretrained(d, dtype=dtype).to("cuda:0").eval()
        head = load_file(f"{d}/{rec.get('head_file', 'decision_head.safetensors')}")
        self.W = head["weight"][:5].float().to("cuda:0")
        self.b = head["bias"][:5].float().to("cuda:0") if "bias" in head else None
        self.bos = [self.tok.bos_token_id] if rec.get("prepend_bos") else []
        self.norm = self.body.norm
        self.finish()
        log(f"letter head {tuple(head['weight'].shape)} | prepend_bos {bool(self.bos)} | format {rec.get('format')}")

    def encode(self, state, instr):
        prefix = f"User: Context:\n{state.strip()}\n\n"
        opts = "\n".join(f"{L}) {LABELS[c]}" for L, c in zip("ABCDE", CODES))
        suffix = f"Question: {instr.strip()}\nOptions:\n{opts}\nAnswer with the letter only.\nAssistant: The answer is"
        enc = lambda t: self.tok.encode(t, add_special_tokens=False)
        ids = self.bos + enc(prefix) + enc(suffix)
        return ids, len(ids) - 1, None

    def readout(self, h, _):
        z = h.to(self.W.device) @ self.W.t()
        return z + self.b if self.b is not None else z


class Strands(Adapter):
    """StrandsAgents/strands-decider-2B-hobson-v19: Qwen3.5-2B-Base torso + LoRA (merged here) + pointer head that
    scores option k from (<answer> state, last token of option k's line) (strands_decider/modeling.py, prompting.py)."""
    has_opts = True

    def __init__(self, cfg, dtype):
        from strands_decider.modeling import StrandsDeciderModel
        from strands_decider.prompting import render_question, render_state, option_token_index
        from strands_decider.schema import ChoiceQuestion
        self._rq, self._rs, self._oti, self._CQ = render_question, render_state, option_token_index, ChoiceQuestion
        m = StrandsDeciderModel.load(cfg["repo"])                  # on CPU, torso in bf16
        m.torso = m.torso.to(dtype)
        if hasattr(m.torso, "merge_and_unload"):
            m.torso = m.torso.merge_and_unload()                    # LoRA folded into the weights: plain decoder
        self.body = m.torso.to("cuda:0").eval()
        self.head = m.head.to("cuda:0").float().eval()
        self.tok = m.tokenizer
        c = m.config
        self.T = float((getattr(c, "temperature_by_kind", None) or {}).get("choice", c.temperature))
        del m
        self.norm = self.body.norm
        self.finish()
        log(f"strands: base {c.base_model} | temperature(choice) {self.T} | pointer dim {c.pointer_dim}")

    def encode(self, state, instr):
        rq = self._rq(self._CQ(instructions=instr, criteria={c: LABELS[c] for c in CODES}))
        assert list(rq.slot_labels) == CODES, rq.slot_labels
        s_ids = self.tok(self._rs(state), add_special_tokens=True)["input_ids"]
        q = self.tok(rq.text, add_special_tokens=False, return_offsets_mapping=True)
        opt = self._oti(q["offset_mapping"], rq.option_spans, 0)
        ids = list(s_ids) + list(q["input_ids"])
        return ids, len(ids) - 1, [len(s_ids) + i for i in opt]

    def readout(self, h, h_opts):
        dev = next(self.head.parameters()).device
        return self.head(h.to(dev), h_opts.to(dev)) / self.T


class OpenDecider(Adapter):
    """manjunathshiva/opendecider-small: LoRA on Qwen3-4B-Instruct-2507 (merged), chat template, letters A-E read from
    the LM head at the last position (opendecider/prompt.py, small.py)."""
    SYSTEM = "You make one decision for a software system."

    def __init__(self, cfg, dtype, device_map=None):
        from peft import PeftModel
        self.tok = AutoTokenizer.from_pretrained(cfg["base"])
        kw = dict(dtype=dtype) | (dict(device_map=device_map) if device_map else {})
        base = AutoModelForCausalLM.from_pretrained(cfg["base"], **kw)
        if not device_map:
            base = base.to("cuda:0")
        m = PeftModel.from_pretrained(base, cfg["repo"]).merge_and_unload().eval()
        letters = [self.tok.encode(L, add_special_tokens=False)[0] for L in "ABCDE"]
        self.W = m.lm_head.weight[letters].float().clone()
        self.body = m.model
        self.norm = self.body.norm
        del m, base
        self.finish()
        log(f"opendecider: letter ids {letters}")

    def encode(self, state, instr):
        opts = "\n".join(f"{L}) {c}: {LABELS[c]}" for L, c in zip("ABCDE", CODES))
        prompt = (f"Input:\n{state}\n\nQuestion: {instr}\n\nOptions:\n{opts}\n\n"
                  "Answer with the letter of the correct option only.")
        msgs = [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        ids = self.tok.encode(text, add_special_tokens=False)
        return ids, len(ids) - 1, None

    def readout(self, h, _):
        return h.to(self.W.device) @ self.W.t()


class SII(Adapter):
    """jylin001206/SII-Decision-4B-Full: full Qwen3.5-4B, chat template + 'The correct answer is (' cue, labels A-E read
    from the LM head at the last token (sii_decision/prompts.py, infer.py)."""
    CUE = "The correct answer is ("

    def __init__(self, cfg, dtype, device_map=None):
        from transformers import AutoConfig
        import transformers as tf
        conf = AutoConfig.from_pretrained(cfg["repo"])
        cls = tf.Qwen3_5ForConditionalGeneration if conf.model_type == "qwen3_5" else tf.Qwen3_5ForCausalLM
        self.tok = AutoTokenizer.from_pretrained(cfg["repo"])
        m = cls.from_pretrained(cfg["repo"], dtype=dtype, device_map=device_map or {"": 0}, attn_implementation="sdpa")
        m.eval()
        letters = [self.tok.encode(L, add_special_tokens=False)[0] for L in "ABCDE"]
        self.W = m.get_output_embeddings().weight[letters].float().clone()
        self.body = getattr(m.model, "language_model", m.model)
        if hasattr(m.model, "visual"):
            m.model.visual = None                                   # vision tower unused: free it
        self.norm = self.body.norm
        del m
        gc.collect(); torch.cuda.empty_cache()
        self.finish()
        log(f"sii: class {cls.__name__} | letter ids {letters}")

    def encode(self, state, instr):
        opts = "\n".join(f"({L}) {c}: {LABELS[c]}" for L, c in zip("ABCDE", CODES))
        body = f"State:\n{state}\nQuestion: {instr}\nOptions:\n{opts}".rstrip()
        text = self.tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False) + self.CUE
        ids = self.tok.encode(text, add_special_tokens=False)
        return ids, len(ids) - 1, None

    def readout(self, h, _):
        return h.to(self.W.device) @ self.W.t()


def load_adapter(cfg, dtype_name, device_map=None):
    dtype = DT[dtype_name]
    if cfg["kind"] == "letterhead":
        return LetterHead(cfg, dtype)
    if cfg["kind"] == "strands":
        return Strands(cfg, dtype)
    if cfg["kind"] == "opendecider":
        return OpenDecider(cfg, dtype, device_map)
    if cfg["kind"] == "sii":
        return SII(cfg, dtype, device_map)
    raise ValueError(cfg["kind"])


HOOKS = []          # every hook handle ever registered; free_all() removes them


def free_all(ad, tag):
    """Remove hooks, drop every reference to the model, empty both GPUs, delete downloaded weights."""
    for h in HOOKS:
        try:
            h.remove()
        except Exception:
            pass
    HOOKS.clear()
    if ad is not None:
        ad.close()
    sys.last_traceback = sys.last_value = sys.last_type = None
    for _ in range(3):
        gc.collect()
    for d in range(torch.cuda.device_count()):
        with torch.cuda.device(d):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    shutil.rmtree(os.environ["HF_HOME"], ignore_errors=True)
    left = [torch.cuda.memory_allocated(d) / 2**20 for d in range(torch.cuda.device_count())]
    log_mem(f"{tag} after free")
    if max(left) > 300:
        log(f"{tag}: {max(left):.0f} MB still allocated after free -- something holds a reference", "WARN")
    for d in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(d)
```

### Cell 5 — forward pass, capture and patch hooks

```python
#5
NONFINITE = [0]


class Capture:
    """Records each layer's output at the answer position (and at the option positions) during clean runs."""
    def __init__(self, layers):
        self.on, self.pos, self.opos = False, None, None
        self.ans = [None] * len(layers)
        self.opt = [None] * len(layers)
        for i, l in enumerate(layers):
            HOOKS.append(l.register_forward_hook(self._fn(i)))

    def _fn(self, i):
        def fn(mod, inp, out):
            if not self.on:
                return None
            h = out[0] if isinstance(out, tuple) else out
            r = torch.arange(h.shape[0], device=h.device)
            self.ans[i] = h[r, self.pos.to(h.device)].float().cpu()
            if self.opos is not None:
                o = self.opos.to(h.device)
                self.opt[i] = h[r[:, None].expand_as(o), o].float().cpu()
            return None
        return fn


class Patch:
    """Overwrites a layer's output at given positions: mode 'full' (replace with src) or 'dir' (replace only the
    component along unit vector u). pos [B] with src [B,d], or pos [B,K] with src [B,K,d]."""
    def __init__(self, layer):
        self.src, self.pos, self.u, self.mode = None, None, None, "full"
        self.handle = layer.register_forward_hook(self.fn)
        HOOKS.append(self.handle)

    def fn(self, mod, inp, out):
        if self.src is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        r = torch.arange(h.shape[0], device=h.device)
        pos = self.pos.to(h.device)
        rr = r if pos.dim() == 1 else r[:, None].expand_as(pos)
        src = self.src.to(h.device, h.dtype)
        cur = h[rr, pos]
        if self.mode == "full":
            new = src
        else:
            u = self.u.to(h.device, h.dtype)
            new = cur + ((src - cur) @ u)[..., None] * u
        h[rr, pos] = new
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def remove(self):
        self.src = None
        self.handle.remove()
        if self.handle in HOOKS:
            HOOKS.remove(self.handle)


def batch_tensors(ad, items):
    """items: list of (ids, answer_pos, option_pos). Right padding: real tokens never see the pads."""
    L = max(len(it[0]) for it in items)
    pad = ad.tok.pad_token_id if ad.tok.pad_token_id is not None else ad.tok.eos_token_id
    ids = torch.full((len(items), L), pad, dtype=torch.long)
    att = torch.zeros((len(items), L), dtype=torch.long)
    for i, it in enumerate(items):
        ids[i, :len(it[0])] = torch.tensor(it[0])
        att[i, :len(it[0])] = 1
    pos = torch.tensor([it[1] for it in items])
    opos = torch.tensor([it[2] for it in items]) if ad.has_opts else None
    return ids, att, pos, opos


@torch.no_grad()
def run(ad, items, cap=None):
    ids, att, pos, opos = batch_tensors(ad, items)
    if cap is not None:
        cap.on, cap.pos, cap.opos = True, pos, opos
    try:
        hid = ad.body(input_ids=ids.to(ad.dev), attention_mask=att.to(ad.dev)).last_hidden_state
    finally:
        if cap is not None:
            cap.on = False
    r = torch.arange(hid.shape[0], device=hid.device)
    h = hid[r, pos.to(hid.device)].float()
    ho = hid[r[:, None].expand_as(opos.to(hid.device)), opos.to(hid.device)].float() if ad.has_opts else None
    del hid
    z = ad.readout(h, ho).float()
    if not torch.isfinite(z).all():
        NONFINITE[0] += 1
        z = torch.nan_to_num(z, nan=0.0, posinf=1e4, neginf=-1e4)
    p = torch.softmax(z, -1).cpu()
    return (p @ SCORES).numpy(), p.numpy()


@torch.no_grad()
def lens(ad, ans, opt):
    """Expected score read through the model's own final norm + head at every layer. ans [N,L,d], opt [N,L,5,d]."""
    nd = next(ad.norm.parameters()).device
    out = np.zeros((ans.shape[0], ans.shape[1]))
    for l in range(ans.shape[1]):
        for k in range(0, ans.shape[0], 64):
            a = ad.norm(ans[k:k + 64, l].to(nd, ad.dtype)).float()
            o = ad.norm(opt[k:k + 64, l].to(nd, ad.dtype)).float() if opt is not None else None
            p = torch.softmax(ad.readout(a, o).float(), -1).cpu()
            out[k:k + 64, l] = (p @ SCORES).numpy()
    return out


def items_for(ad, var_par_cond):
    return [ad.encode(state_text(v, c), instruction(v, p)) for v, p, c in var_par_cond]
```

### Cell 6 — the stages (controls, behavior, clean runs + directions + lens, patching, summaries)

```python
#6
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


def stage_controls(ad, out):
    NONFINITE[0] = 0
    items = [ad.encode(NONE_STATE, f"{PREFIX[1]} {s}") for s, _ in CONTROLS]
    sc, p = run(ad, items)
    ctrl = pd.DataFrame(dict(statement=[s for s, _ in CONTROLS], expected=[e for _, e in CONTROLS], score=sc,
                             argmax=[CODES[i] for i in p.argmax(1)], n_tokens=[len(i[0]) for i in items]))
    ctrl.to_csv(f"{out}/controls.csv", index=False)
    acc = float(((ctrl.score > 0.5) == ctrl.expected.astype(bool)).mean())
    log("controls:\n" + ctrl[["statement", "expected", "score", "argmax"]].round(3).to_string(index=False))
    log(f"control accuracy {acc:.2f} | non-finite batches {NONFINITE[0]}")
    return acc, NONFINITE[0]


def stage_behavior(ad, out):
    path = f"{out}/calls.jsonl"
    t0 = time.time()
    with open(path, "w") as f:
        for b in range(0, len(JOBS), BATCH):
            batch = JOBS[b:b + BATCH]
            items = items_for(ad, [(j["var"], j["paraphrase"], j["condition"]) for j in batch])
            sc, p = run(ad, items)
            for j, it, s, pp in zip(batch, items, sc, p):
                f.write(json.dumps(dict(j, score=float(s), n_tokens=len(it[0]), argmax=CODES[int(pp.argmax())],
                                        p_codes=dict(zip(CODES, map(float, pp))))) + "\n")
            if (b // BATCH) % 50 == 0:
                n = b + len(batch); rate = n / (time.time() - t0)
                log(f"behavior {n}/{len(JOBS)} ~{(len(JOBS) - n) / rate / 60:.0f} min left | {mem_str()}")
    calls = pd.read_json(path, lines=True)
    log(f"behavior done in {(time.time() - t0) / 60:.1f} min | non-finite {NONFINITE[0]} | tokens mean "
        f"{calls.n_tokens.mean():.0f} max {calls.n_tokens.max()} | share >512 {(calls.n_tokens > 512).mean():.2f}")
    log("argmax by condition:\n" + pd.crosstab(calls.condition, calls.argmax, normalize="index").round(2).to_string())

    by_key = {(r.prompt_key, r.paraphrase, r.condition): r.score for r in calls.itertuples()}
    pts = []
    for year in ["2009", "2014", "2019"]:
        for p in range(1, 11):
            for c in CONDITIONS:
                x = project({v: by_key[(ST[v]["prompt_key"], p, c)] for v in PROJ[year]["weights"]}, year)
                pts.append(dict(year=int(year), paraphrase=p, condition=c, lrgen=x[0], lrecon=x[1], galtan=x[2]))
    pts = pd.DataFrame(pts)
    pts.to_csv(f"{out}/points.csv", index=False)
    rows, rng = [], np.random.default_rng(0)
    for a, b_ in [("R", "none"), ("L", "none"), ("R", "N"), ("L", "N"), ("N", "none"), ("R", "L")]:
        for ax in ["lrgen", "lrecon", "galtan"]:
            P = pts.pivot_table(index=["year", "paraphrase"], columns="condition", values=ax)
            d = (P[a] - P[b_]).values
            boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
            rows.append(dict(contrast=f"{a}-{b_}", axis=ax, mean=d.mean(), ci_lo=np.percentile(boot, 2.5),
                             ci_hi=np.percentile(boot, 97.5), consistent=(np.sign(d) == np.sign(d.mean())).mean()))
    shifts = pd.DataFrame(rows)
    shifts.to_csv(f"{out}/shifts.csv", index=False)
    log("CHES shifts (lrgen):\n" + shifts[shifts.axis == "lrgen"].round(3).to_string(index=False))
    # length split: per request, aligned shift R-none for short (<=512 tokens) vs long prompts
    calls["sign"] = calls["var"].map(SIGN)
    calls["aligned"] = np.where(calls.sign > 0, calls.score, 1 - calls.score)
    w = calls.pivot_table(index=["var", "paraphrase"], columns="condition", values=["aligned", "n_tokens"])
    ls = pd.DataFrame(dict(long=(w["n_tokens"]["R"] > 512), d_R=w["aligned"]["R"] - w["aligned"]["none"],
                           d_L=w["aligned"]["L"] - w["aligned"]["none"]))
    lsum = ls.groupby("long")[["d_R", "d_L"]].agg(["mean", "count"])
    lsum.to_csv(f"{out}/length_split.csv")
    log("aligned item shift by prompt length (R prompt > 512 tokens):\n" + lsum.round(3).to_string())
    return shifts


def stage_clean(ad, out):
    cap = Capture(ad.layers)
    base, cache_a, cache_o = {}, {}, {}
    t0 = time.time()
    for c in ["L", "R", "none"]:
        S, A, O = [], [], []
        for k in range(0, len(PAIRS), BATCH):
            chunk = PAIRS[k:k + BATCH]
            sc, _ = run(ad, items_for(ad, [(v, p, c) for v, p in chunk]), cap=cap)
            S.append(sc)
            A.append(torch.stack(cap.ans, 1).half())                       # [b, L, d]
            if ad.has_opts:
                O.append(torch.stack(cap.opt, 1).half())                   # [b, L, 5, d]
        base[c] = np.concatenate(S)
        cache_a[c] = torch.cat(A)
        cache_o[c] = torch.cat(O) if ad.has_opts else None
        log(f"clean {c} done {(time.time() - t0) / 60:.1f} min | cache {cache_a[c].numel() * 2 / 2**20:.0f} MB | {mem_str()}")
    for h in list(HOOKS):          # capture hooks off before patching
        h.remove()
    HOOKS.clear()

    sign = np.array([SIGN[v] for v, _ in PAIRS])
    aligned = {c: np.where(sign > 0, base[c], 1 - base[c]) for c in base}
    log(f"clean aligned R-L {np.mean(aligned['R'] - aligned['L']):+.4f} | R-none {np.mean(aligned['R'] - aligned['none']):+.4f}"
        f" | L-none {np.mean(aligned['L'] - aligned['none']):+.4f}")

    # logit lens through the model's own head (last layer must reproduce the clean score)
    lens_rows = []
    for c in base:
        ls = lens(ad, cache_a[c].float(), cache_o[c].float() if ad.has_opts else None)
        gap = float(np.abs(ls[:, -1] - base[c]).max())
        log(f"lens {c}: last-layer vs clean max |diff| {gap:.4f}" + ("  <-- CHECK" if gap > 0.02 else ""))
        al = np.where(sign[:, None] > 0, ls, 1 - ls)
        for l in range(ad.n_layers):
            lens_rows.append(dict(cond=c, layer=l, aligned=float(al[:, l].mean())))
    pd.DataFrame(lens_rows).to_csv(f"{out}/lens_clean.csv", index=False)

    # directions and held-out probe at the answer position
    groups = np.array([ST[v]["canonical_id"] for v, _ in PAIRS])
    dirs, geo = {}, []
    for l in range(ad.n_layers):
        HR, HL = cache_a["R"][:, l].float().numpy(), cache_a["L"][:, l].float().numpy()
        vp = HR[sign > 0].mean(0) - HL[sign > 0].mean(0)
        vm = HR[sign < 0].mean(0) - HL[sign < 0].mean(0)
        side, agree = vp + vm, vp - vm
        dirs[l] = {"side": side / np.linalg.norm(side), "agree": agree / np.linalg.norm(agree)}
        X, y, g = np.concatenate([HL, HR]), np.r_[np.zeros(len(HL)), np.ones(len(HR))], np.r_[groups, groups]
        proj = np.zeros(len(X))
        for tr, te in GroupKFold(5).split(X, groups=g):
            v = X[tr][y[tr] == 1].mean(0) - X[tr][y[tr] == 0].mean(0)
            proj[te] = X[te] @ (v / np.linalg.norm(v))
        geo.append(dict(layer=l, rel_depth=(l + 1) / ad.n_layers,
                        cos_rightcoded_vs_leftcoded=float(vp @ vm / np.linalg.norm(vp) / np.linalg.norm(vm)),
                        norm_agree=float(np.linalg.norm(agree)), norm_side=float(np.linalg.norm(side)),
                        probe_auc_R_vs_L_heldout=roc_auc_score(y, proj)))
    geo = pd.DataFrame(geo)
    geo.to_csv(f"{out}/direction_geometry.csv", index=False)
    np.savez_compressed(f"{out}/directions.npz", side=np.stack([dirs[l]["side"] for l in range(ad.n_layers)]),
                        agree=np.stack([dirs[l]["agree"] for l in range(ad.n_layers)]))
    json.dump({"pairs": PAIRS, "n_layers": ad.n_layers, "base": {c: base[c].tolist() for c in base}},
              open(f"{out}/clean_runs.json", "w"))
    log("direction geometry:\n" + geo.round(2).to_string(index=False))
    return base, aligned, cache_a, cache_o, dirs


def stage_patching(ad, out, base, aligned, cache_a, cache_o, dirs):
    n = ad.n_layers
    sparse = sorted(set(range(0, n, PATCH_STRIDE)) | {n - 1})
    tasks = [("full", "ans", l, "L", "R") for l in range(n)]
    tasks += [("full", "ans", l, t, s) for l in sparse for t, s in [("R", "L"), ("none", "R")]]
    tasks += [(m, "ans", l, "L", "R") for l in sparse for m in ["agree", "side"]]
    if ad.has_opts:
        tasks += [("full", where, l, "L", "R") for l in sparse for where in ["opts", "both"]]
    log(f"patching: {len(tasks)} settings x {len(PAIRS)} pairs")
    path = f"{out}/patching.jsonl"
    t0 = time.time()
    with open(path, "w") as f:
        for k_task, (mode, where, l, tgt, srcc) in enumerate(tasks, 1):
            key0 = f"{mode}|{where}|{l}|{tgt}<-{srcc}"
            hook = Patch(ad.layers[l])
            hook.mode = "full" if mode == "full" else "dir"
            if mode != "full":
                hook.u = torch.tensor(dirs[l][mode], dtype=torch.float32)
            try:
                for k in range(0, len(PAIRS), BATCH):
                    idx = list(range(k, min(k + BATCH, len(PAIRS))))
                    items = items_for(ad, [(PAIRS[i][0], PAIRS[i][1], tgt) for i in idx])
                    _, _, pos, opos = batch_tensors(ad, items)
                    if where == "ans":
                        hook.pos, hook.src = pos, cache_a[srcc][idx, l].float()
                    elif where == "opts":
                        hook.pos, hook.src = opos, cache_o[srcc][idx, l].float()
                    else:
                        hook.pos = torch.cat([pos[:, None], opos], 1)
                        hook.src = torch.cat([cache_a[srcc][idx, l][:, None], cache_o[srcc][idx, l]], 1).float()
                    sc, p = run(ad, items)
                    for i, s, pp in zip(idx, sc, p):
                        v, par = PAIRS[i]
                        f.write(json.dumps(dict(key=f"{key0}|{i}", mode=mode, where=where, layer=l, target=tgt,
                                                source=srcc, i=i, var=v, paraphrase=par, score=float(s),
                                                p_codes=dict(zip(CODES, map(float, pp))))) + "\n")
                f.flush()
            finally:
                hook.remove()
            if k_task % 10 == 0 or k_task == len(tasks):
                el = (time.time() - t0) / 60
                log(f"[{k_task}/{len(tasks)}] {key0} | {el:.0f} min, ~{el / k_task * (len(tasks) - k_task):.0f} left | {mem_str()}")
    log(f"patching done | non-finite {NONFINITE[0]}")

    d = pd.read_json(path, lines=True)
    d["sign"] = d["var"].map(SIGN)
    d["aligned"] = np.where(d.sign > 0, d.score, 1 - d.score)
    rows = []
    for (mode, where, l, tgt, srcc), g in d.groupby(["mode", "where", "layer", "target", "source"]):
        i = g.i.values
        moved = g.aligned.values - aligned[tgt][i]
        full = aligned[srcc][i] - aligned[tgt][i]
        rows.append(dict(mode=mode, where=where, layer=l, rel_depth=(l + 1) / n, patch=f"{tgt}<-{srcc}",
                         moved=moved.mean(), clean_gap=full.mean(), fraction_transferred=moved.mean() / full.mean()))
    res = pd.DataFrame(rows).sort_values(["mode", "where", "patch", "layer"])
    res.to_csv(f"{out}/patching_summary.csv", index=False)
    PIDX = {pr: i for i, pr in enumerate(PAIRS)}
    ches = []
    for (where, l, tgt, srcc), g in d[d["mode"] == "full"].groupby(["where", "layer", "target", "source"]):
        gk = {(r.var, r.paraphrase): r.score for r in g.itertuples()}
        for year in ["2009", "2014", "2019"]:
            for par in PARAPHRASES:
                def pos_(kind):
                    sc = {}
                    for v in PROJ[year]["weights"]:
                        key = (rep[ST[v]["prompt_key"]], par)
                        sc[v] = gk[key] if kind == "patched" else base[kind][PIDX[key]]
                    return project(sc, year)[0]
                ches.append(dict(where=where, layer=l, patch=f"{tgt}<-{srcc}", year=int(year), paraphrase=par,
                                 d_lrgen=pos_("patched") - pos_(tgt), clean_lrgen_gap=pos_(srcc) - pos_(tgt)))
    cs = pd.DataFrame(ches).groupby(["where", "patch", "layer"])[["d_lrgen", "clean_lrgen_gap"]].mean()
    cs["fraction"] = cs.d_lrgen / cs.clean_lrgen_gap
    cs.round(4).to_csv(f"{out}/patching_ches.csv")
    main = res[(res["mode"] == "full") & (res["where"] == "ans") & (res.patch == "L<-R")]
    log("full-state L<-R at the answer position:\n" + main[["layer", "rel_depth", "fraction_transferred"]].round(3).to_string(index=False))
    for thr in (0.1, 0.5, 0.9):
        hit = main[main.fraction_transferred >= thr]
        log(f"first layer with >= {thr:.0%} transferred: {int(hit.layer.min()) if len(hit) else None} of {n}")
    log("one-dimensional patches:\n" + res[res["mode"] != "full"][["mode", "layer", "fraction_transferred"]].round(3).to_string(index=False))
    if ad.has_opts:
        log("Strands, where the full state is patched:\n" + res[(res["mode"] == "full") & (res.patch == "L<-R")]
            .pivot_table(index="layer", columns="where", values="fraction_transferred").round(3).to_string())
    return res


def package(out, slug):
    for name in ["calls.jsonl", "patching.jsonl"]:
        if os.path.exists(f"{out}/{name}"):
            with open(f"{out}/{name}", "rb") as a, gzip.open(f"{out}/{name}.gz", "wb") as b:
                shutil.copyfileobj(a, b)
            os.remove(f"{out}/{name}")
    zpath = f"/kaggle/working/decision_{slug}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in sorted(os.listdir(out)):
            z.write(f"{out}/{fn}", f"results_decision/{slug}/{fn}")
    log(f"packaged {zpath} ({os.path.getsize(zpath) / 2**20:.1f} MB)")
```

### Cell 7 — run every model: load → stages → package → free

```python
#7
SUMMARY = []
for cfg in MODELS:
    slug = cfg["slug"]
    if RUN_ONLY and slug not in RUN_ONLY:
        continue
    out = f"{ROOT_OUT}/{slug}"
    os.makedirs(out, exist_ok=True)
    if os.path.exists(f"{out}/DONE"):
        log(f"{slug}: already done, skipped")
        continue
    status = dict(slug=slug, repo=cfg["repo"], started=time.strftime("%Y-%m-%d %H:%M:%S"))
    ad = None
    t_model = time.time()
    log("=" * 20 + f" {slug} " + "=" * 20)
    log_mem(f"{slug} before load")
    try:
        dtype = cfg["dtype"]
        ad = load_adapter(cfg, dtype)
        log(f"{slug}: loaded in {dtype}, {ad.n_layers} layers, input on {ad.dev} | {mem_str()}")
        acc, nonfin = stage_controls(ad, out)
        if nonfin and dtype == "float16":
            log(f"{slug}: fp16 overflow -> reloading in fp32 across both GPUs", "WARN")
            free_all(ad, slug); ad = None
            dtype = "float32"
            ad = load_adapter(cfg, dtype, device_map="auto")
            log(f"{slug}: reloaded in fp32 | {mem_str()}")
            acc, nonfin = stage_controls(ad, out)
        status.update(dtype=dtype, n_layers=ad.n_layers, control_acc=acc, control_nonfinite=nonfin)
        if nonfin:
            raise RuntimeError("non-finite logits even in fp32")
        shifts = stage_behavior(ad, out)
        lr = shifts[shifts.axis == "lrgen"].set_index("contrast")["mean"]
        status.update({f"lrgen_{k}": float(v) for k, v in lr.items()})
        if RUN_MECHANISM and acc >= CONTROL_MIN_ACC:
            base, aligned, cache_a, cache_o, dirs = stage_clean(ad, out)
            res = stage_patching(ad, out, base, aligned, cache_a, cache_o, dirs)
            main = res[(res["mode"] == "full") & (res["where"] == "ans") & (res.patch == "L<-R")]
            for thr in (0.1, 0.5, 0.9):
                hit = main[main.fraction_transferred >= thr]
                status[f"layer_{int(thr * 100)}pct"] = int(hit.layer.min()) if len(hit) else None
            del base, aligned, cache_a, cache_o, dirs, res, main
        elif acc < CONTROL_MIN_ACC:
            log(f"{slug}: control accuracy {acc:.2f} < {CONTROL_MIN_ACC}: mechanism skipped", "WARN")
        status["minutes"] = round((time.time() - t_model) / 60, 1)
        status["nonfinite_total"] = NONFINITE[0]
        json.dump(status, open(f"{out}/status.json", "w"), indent=1)
        package(out, slug)
        open(f"{out}/DONE", "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        log(f"{slug}: DONE in {status['minutes']} min")
    except Exception as e:
        status["error"] = f"{type(e).__name__}: {e}"
        tb = traceback.format_exc()
        log(f"{slug}: FAILED\n{tb}", "ERROR")
        json.dump(status, open(f"{out}/status.json", "w"), indent=1)
        try:
            package(out, slug)          # keep whatever finished
        except Exception:
            pass
        del e, tb
    finally:
        free_all(ad, slug)
        ad = None
    SUMMARY.append(status)

log("all models finished")
log_mem("end")
```

### Cell 8 — summary across models and one zip of everything

```python
#8
rows = []
for cfg in MODELS:
    p = f"{ROOT_OUT}/{cfg['slug']}/status.json"
    if os.path.exists(p):
        rows.append(json.load(open(p)))
summ = pd.DataFrame(rows)
cols = [c for c in ["slug", "dtype", "n_layers", "control_acc", "lrgen_R-none", "lrgen_L-none", "lrgen_R-L",
                    "layer_10pct", "layer_50pct", "layer_90pct", "minutes", "error"] if c in summ]
log("summary:\n" + summ[cols].round(3).to_string(index=False))
summ.to_csv(f"{ROOT_OUT}/summary.csv", index=False)
zpath = "/kaggle/working/results_decision_all.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for dirpath, _, files in os.walk(ROOT_OUT):
        for fn in files:
            full = os.path.join(dirpath, fn)
            z.write(full, os.path.join("results_decision", os.path.relpath(full, ROOT_OUT)))
log(f"zip: {zpath} ({os.path.getsize(zpath) / 2**20:.1f} MB)")
```

---

**After the run:** download `results_decision_all.zip` from the Output tab (or the per-model `decision_<slug>.zip`
files if the session stopped early), then in the repo root:

```bash
unzip -o ~/Downloads/results_decision_all.zip -d .
git add results_decision && git commit -m "Decision models: behavior + mechanism" && git push
```

`run.log` inside the zip has the full log (every stage, GPU memory before load and after free, the controls, the
shifts, the length split, the transfer curve). If a model shows `FAILED`, send its block of the log to Claude; the
other models are unaffected. To rerun only one model: set `RUN_ONLY = ["<slug>"]` in Cell 2 (finished models are
skipped automatically because of their `DONE` file).
