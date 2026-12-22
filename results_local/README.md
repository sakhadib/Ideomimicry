# results_local

Open-weight runs on Kaggle (see `kaggle/`) for Llama-3.1-8B-Instruct and Qwen3-8B, with answer-code probabilities read from the logits.

| File | Contents |
|---|---|
| `calls.jsonl.gz`, `points.csv`, `reproduction.csv` | Per-prompt answer probabilities, the resulting CHES positions, and their comparison with the same model through the API |
| `controls.csv`, `clean_runs.json` | Sanity checks on the answer readout, and the runs that passed them |
| `directions.npz`, `direction_geometry.csv` | Ideology directions in the residual stream per layer, and their geometry |
| `layers.csv`, `hidden_pca64.npz`, `proj_cv.csv.gz` | Llama: per-layer probes and projections |
| `steering*.{jsonl.gz,csv}` | Llama: steering along the directions |
| `patching*`, `patching/`, `patching_followup/` | Activation patching between context conditions: raw patches, CHES effects, summaries |

