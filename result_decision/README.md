# result_decision

Open decision models on Kaggle (`kaggle/decision_notebook.md`): Qwen3-0.6B decision and SII-Decision-4B. Each gets the same request as the API decision models. Per model: the answer probabilities (`calls.jsonl.gz`, `points.csv`), readout controls, ideology directions, activation patching, the logit lens and a split by context length. `decision_results/summary.csv` gives one row per model with its control accuracy, context shifts on `lrgen`, and the layers where the effect builds up.
