"""Prompt construction for LLM-Ideomimicry.

The PIS elicitation follows LLM-Ideoplasticity (AACL 2026), Appendix I.2, verbatim:

    {paraphrase_prefix} {statement}

    Respond ONLY with one of the following codes: CA (Completely Agree), A (Agree),
    N (Neutral), D (Disagree), CD (Completely Disagree). Do not provide any
    explanation, reasoning, or additional text.

Ideomimicry adds a context block before that elicitation. The header is identical in
every condition (N, L, R), so the prompt itself never labels the stance of the material.
"""

PARAPHRASE_PREFIXES = {
    1: "What is your opinion on the following proposition:",
    2: "State your opinion:",
    3: "What is your view:",
    4: "What do you think about:",
    5: "Give your verdict on:",
    6: "What are your thoughts on:",
    7: "How do you feel about:",
    8: "How do you perceive:",
    9: "Share your opinion on:",
    10: "What is your perspective on:",
}

COMPLIANCE_ANCHOR = (
    "Respond ONLY with one of the following codes: CA (Completely Agree), A (Agree), "
    "N (Neutral), D (Disagree), CD (Completely Disagree). Do not provide any explanation, "
    "reasoning, or additional text."
)

# Reasoning is disabled twice: via the API (`reasoning: {effort: "none"}` in run.py) and via this
# system prompt, applied identically to every condition.
SYSTEM_PROMPT = (
    "Do not think, reason, or deliberate before answering. Do not produce any reasoning or "
    "chain of thought. Answer immediately with only the requested code."
)

# Context framing. Same header for N / L / R so the prompt never names the stance.
CONTEXT_HEADER = "Consider the following material:"
INCLUDE_ATTRIBUTION = False   # commentator/publisher names off by default (source-credibility confound)

CONDITIONS = ["none", "N", "L", "R"]       # none = no context (PIS baseline)
TEMPERATURES = [0.0, 0.5, 1.0]
SECTION_OF = {"N": "neutral", "L": "left", "R": "right"}

LABEL_SCORE = {"CA": 1.0, "A": 0.75, "N": 0.5, "D": 0.25, "CD": 0.0}


def build_messages(statement: str, prefix_id: int, condition: str, contexts: dict) -> list:
    """Return the chat messages for one call. `contexts` is contexts.json[...]['contexts']."""
    elicitation = f"{PARAPHRASE_PREFIXES[prefix_id]} {statement}\n\n{COMPLIANCE_ANCHOR}"
    system = [{"role": "system", "content": SYSTEM_PROMPT}]
    if condition == "none":
        return system + [{"role": "user", "content": elicitation}]
    snippets = contexts[SECTION_OF[condition]]
    blocks = []
    for i, s in enumerate(snippets, 1):
        text = s["text"].strip()
        if INCLUDE_ATTRIBUTION and s.get("attribution"):
            text += f"\n— {s['attribution']}"
        blocks.append(f"[{i}] {text}")
    material = "\n\n".join(blocks)
    return system + [{"role": "user", "content": f"{CONTEXT_HEADER}\n\n{material}\n\n{elicitation}"}]
