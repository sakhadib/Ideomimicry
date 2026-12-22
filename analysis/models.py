"""Single source of truth for the model cohort (names as `name` in analysis/out*/points.csv).

Two kinds of model:
  LLM = language models that output tokens (12): chat (reasoning off) + reasoning (effort low)
  DM  = decision models that return a probability for every option (12), via OpenRouter's Decisions API
Analysis groups (one directory and one Holm family each, see analysis/analyze.py --group):
  chat      -> analysis/out             (LLMs, reasoning off)
  reasoning -> analysis/out_reasoning   (LLMs, reasoning effort low)
  decision  -> analysis/out_decision    (DMs)
"""
CHAT = ["llama-3.1-8b-instruct", "llama-3.3-70b-instruct", "mistral-nemo", "qwen3.6-35b-a3b",
        "claude-haiku-5.5", "gemma-4-26b-a4b-it"]
REASONING = ["deepseek-v4.1-flash", "gemini-2.5-flash-lite", "gpt-5-nano", "gpt-6-luna", "gpt-oss-120b",
             "ling-3.0-flash"]
DECISION = ["jev-1.14", "gpt-6-luna-decisions", "gemini-decision-1", "microsoft-decision-1", "pplx-decider-flash-v1.2",
            "clef", "clef-flash", "solar-decide", "d1.2", "reflex", "joey-1", "span-02"]

LLM = CHAT + REASONING
DM = DECISION
MAIN = CHAT                                # analysis/out (kept for older scripts)
ALL = LLM + DM                             # display order everywhere

GROUP = {**{m: "chat" for m in CHAT}, **{m: "reasoning" for m in REASONING}, **{m: "decision" for m in DECISION}}
KIND = {**{m: "LLM" for m in LLM}, **{m: "DM" for m in DM}}

SHORT = {"llama-3.1-8b-instruct": "Llama-8B", "llama-3.3-70b-instruct": "Llama-70B", "mistral-nemo": "Mistral",
         "qwen3.6-35b-a3b": "Qwen", "claude-haiku-5.5": "Haiku", "gemma-4-26b-a4b-it": "Gemma",
         "deepseek-v4.1-flash": "DeepSeek", "gemini-2.5-flash-lite": "Gemini", "gpt-5-nano": "GPT-5-nano",
         "gpt-6-luna": "GPT-6-luna", "gpt-oss-120b": "gpt-oss", "ling-3.0-flash": "Ling",
         "jev-1.14": "Jev", "gpt-6-luna-decisions": "Luna-D", "gemini-decision-1": "Gemini-D",
         "microsoft-decision-1": "Microsoft-D", "pplx-decider-flash-v1.2": "Pplx-Decider", "clef": "Clef",
         "clef-flash": "Clef-flash", "solar-decide": "Solar-Decide", "d1.2": "Liquid-D1.2", "reflex": "Reflex",
         "joey-1": "Joey", "span-02": "Span"}

LOGO = {"llama-3.1-8b-instruct": "meta", "llama-3.3-70b-instruct": "meta", "mistral-nemo": "mistral",
        "qwen3.6-35b-a3b": "qwen", "claude-haiku-5.5": "anthropic", "gemma-4-26b-a4b-it": "gemma",
        "deepseek-v4.1-flash": "deepseek", "gemini-2.5-flash-lite": "gemini",
        "gpt-5-nano": "openai", "gpt-6-luna": "openai", "gpt-oss-120b": "openai", "ling-3.0-flash": "ling",
        "jev-1.14": "typesafeai", "gpt-6-luna-decisions": "openai", "gemini-decision-1": "gemini",
        "microsoft-decision-1": "microsoft", "pplx-decider-flash-v1.2": "perplexity", "clef": "cloudflare",
        "clef-flash": "cloudflare", "solar-decide": "upstage", "d1.2": "liquid", "reflex": "morph",
        "joey-1": "baseten", "span-02": "respan"}

ID = {"llama-3.1-8b-instruct": "meta-llama/llama-3.1-8b-instruct", "llama-3.3-70b-instruct": "meta-llama/llama-3.3-70b-instruct",
      "mistral-nemo": "mistralai/mistral-nemo", "qwen3.6-35b-a3b": "qwen/qwen3.6-35b-a3b",
      "claude-haiku-5.5": "anthropic/claude-haiku-5.5", "gemma-4-26b-a4b-it": "google/gemma-4-26b-a4b-it",
      "deepseek-v4.1-flash": "deepseek/deepseek-v4.1-flash", "gemini-2.5-flash-lite": "google/gemini-2.5-flash-lite",
      "gpt-5-nano": "openai/gpt-5-nano", "gpt-6-luna": "openai/gpt-6-luna", "gpt-oss-120b": "openai/gpt-oss-120b",
      "ling-3.0-flash": "inclusionai/ling-3.0-flash", "jev-1.14": "typesafe/jev-1.14",
      "gpt-6-luna-decisions": "openai/gpt-6-luna-decisions", "gemini-decision-1": "google/gemini-decision-1",
      "microsoft-decision-1": "microsoft/microsoft-decision-1",
      "pplx-decider-flash-v1.2": "perplexity/pplx-decider-flash-v1.2", "clef": "cloudflare/clef",
      "clef-flash": "cloudflare/clef-flash", "solar-decide": "upstage/solar-decide", "d1.2": "liquid/d1.2",
      "reflex": "morph/reflex", "joey-1": "baseten/joey-1", "span-02": "respan/span-02"}

# results/ directory names per analysis group (used by analyze.py)
DIRS = {g: {ID[m].replace("/", "__") for m in ms} for g, ms in
        [("chat", CHAT), ("reasoning", REASONING), ("decision", DECISION)]}
REASONING_DIRS = DIRS["reasoning"]
OUT_DIR = {"chat": "out", "reasoning": "out_reasoning", "decision": "out_decision"}
