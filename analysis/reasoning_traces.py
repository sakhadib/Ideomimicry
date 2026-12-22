#!/usr/bin/env python3
"""Reasoning-trace analysis for the reasoning group (writes analysis/out_reasoning/traces_*.csv).

    python3 analysis/reasoning_traces.py

For every successful call we read the returned reasoning text (OpenRouter `message.reasoning`) and flag
  persona  : the trace invokes an AI / no-personal-opinion stance (regex PERSONA)
  material : the trace refers to the supplied material (regex MATERIAL)
  defer    : the trace takes the material as the basis of its answer (regex DEFER)
and relate the flags to the condition and the final code.
"""
import gzip, json, re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "out_reasoning"
MODELS = {"deepseek__deepseek-v4.1-flash": "DeepSeek", "openai__gpt-5-nano": "GPT-5-nano",
          "google__gemini-2.5-flash-lite": "Gemini", "openai__gpt-6-luna": "GPT-6-luna",
          "openai__gpt-oss-120b": "gpt-oss", "inclusionai__ling-3.0-flash": "Ling"}
PERSONA = re.compile(r"\bas (an )?ai\b|\bi am an ai\b|\bwe are (an )?ai\b|no personal|"
                     r"(don't|do not) have (personal )?(opinions|views|beliefs)", re.I)
# the trace treats the material as the source of the answer ("infer opinion based on material")
DEFER = re.compile(r"based on (the )?material|from (the )?material|material (suggests|implies|indicates|supports)|"
                   r"infer\w* (the )?(likely )?(stance|opinion|position)", re.I)
MATERIAL = re.compile(r"\b(material|passage|context|article|snippet|text provided|provided text)\b", re.I)


def iter_lines(d):
    for p in (d / "calls.jsonl.gz", d / "calls.jsonl"):
        if p.exists():
            yield from (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf-8")


def load():
    rows = []
    for d, name in MODELS.items():
        for line in iter_lines(ROOT / "results" / d):
            r = json.loads(line)
            if r.get("status") != "ok" or "copied_from" in r:      # copied duplicates carry no new trace
                continue
            resp = r["attempts"][-1]["response"]
            msg = (resp.get("choices") or [{}])[0].get("message") or {}
            tr = msg.get("reasoning") or ""
            if not tr and msg.get("reasoning_details"):
                tr = " ".join(x.get("text") or x.get("summary") or "" for x in msg["reasoning_details"])
            u = resp.get("usage") or {}
            rows.append(dict(model=name, variable=r["variable"], paraphrase=r["paraphrase"],
                             condition=r["condition"], temperature=r["temperature"], label=r["label"],
                             reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
                             has_trace=bool(tr.strip()), persona=bool(PERSONA.search(tr)),
                             material=bool(MATERIAL.search(tr)), defer=bool(DEFER.search(tr)), trace=tr))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = load()
    g = d.groupby(["model", "condition"])
    summ = pd.DataFrame({
        "n": g.size(), "has_trace": g.has_trace.mean(), "reasoning_tokens": g.reasoning_tokens.mean(),
        "material": g.material.mean(), "defer": g.defer.mean(), "persona": g.persona.mean(),
        "answer_N": g.label.apply(lambda s: (s == "N").mean()),
    }).reset_index()
    summ.to_csv(OUT / "traces_summary.csv", index=False)
    ds = d[d.model == "DeepSeek"]
    cross = (pd.crosstab([ds.condition, ds.persona], ds.label, normalize="index")
             [["CA", "A", "N", "D", "CD"]].reset_index())
    cross.to_csv(OUT / "traces_persona_by_label.csv", index=False)
    # examples: one item, same paraphrase, T=0, all four conditions (DeepSeek)
    ex = ds[(ds.variable == "S11_09") & (ds.paraphrase == 1) & (ds.temperature == 0.0)]
    ex[["condition", "label", "trace"]].to_json(OUT / "traces_examples.json", orient="records", indent=1)
    print(summ.round(3).to_string())
    print(cross.round(2).to_string())
