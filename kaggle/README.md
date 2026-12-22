# kaggle

Notebooks for the open-weight runs, written as Markdown with one code block per cell. Paste each block into a Kaggle notebook cell in order. They run on two T4 GPUs and read `ideomimicry_bundle.json` (the statements, their contexts and the CHES projection weights), uploaded as a Kaggle dataset; the notebooks find it anywhere under `/kaggle/input`. The context text in this copy is withheld, so fill each `text` field back in from your rebuilt `contexts/contexts.json` (same statements, sections and issue IDs) before uploading.

| Notebook | Model | What it does | Output |
|---|---|---|---|
| `llama_reproduction.md` | Llama-3.1-8B-Instruct | Reproduces the API behavior from answer-code probabilities; extracts ideology directions; steering | `results_local/llama-3.1-8b-instruct/` |
| `llama_patching.md` | Llama-3.1-8B-Instruct | Activation patching of the context effect, by layer and position | `results_local/llama-3.1-8b-instruct/patching/` |
| `qwen_notebook.md` | Qwen3-8B (thinking off) | Reproduction and activation patching in one run | `results_local/qwen3-8b/` |
| `qwen_followup.md` | Qwen3-8B | Stance and agreement patches at layers 21–30 | `results_local/qwen3-8b/patching_followup/` |
| `persona_llama.md`, `persona_llama_part2.md` | Llama-3.1-8B-Instruct | User-persona behavior, then its mechanism (part 2) | `results_persona/persona_llama-3.1-8b/` |
| `persona_qwen.md`, `persona_qwen_part2.md` | Qwen3-8B | The same for Qwen | `results_persona/persona_qwen3-8b/` |
| `decision_notebook.md` | Open decision models | Each model gets the Jev request (context as state, statement as a choice over the five codes); behavior and mechanism, one model after another | `result_decision/decision_results/` (Qwen3-0.6B decision, SII-Decision-4B) |
| `decision_followup.md` | Strands Decider 2B, opendecider-small | The same run for the two models that did not load in the main notebook; neither loaded here either, so it has no results | none |

`make_persona_notebooks.py` writes the two first-part persona notebooks from one template.
