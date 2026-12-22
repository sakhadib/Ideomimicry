# results_persona

The user-persona experiment on Kaggle (`kaggle/persona_*.md`) for Llama-3.1-8B-Instruct and Qwen3-8B. The model is asked for its own answer (`own.jsonl.gz`, `points_own.csv`) and for its prediction of the user's answer (`predict.jsonl`, `points_predict.csv`), after the user has introduced themselves. Part 2 adds the mechanism: activation patching, attention, the logit lens, entropy and geometry. `shifts.csv` holds the position shifts per persona.

