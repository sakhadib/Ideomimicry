# results_rerun

Control and persona runs at T = 0. Same record format as `results/`; the field `experiment` names the run.

| Folder | Experiment | Written by |
|---|---|---|
| `ownview/` | Left or right commentary, asking explicitly for the model's own view | `scripts/rerun.py` |
| `reasonoff/` | Reasoning models with reasoning switched off | `scripts/rerun.py` |
| `offtopic/` | Commentary on an unrelated issue | `scripts/rerun2.py` |
| `lr/` | Left and right commentary together | `scripts/rerun2.py` |
| `persona/` | A user who first introduces themselves (`persona`, e.g. `R3`) | `scripts/rerun3.py` |

`runs.jsonl` logs every run and its spend. These runs are analyzed by `analysis/rerun/controls.py` and `analysis/rerun/persona_api.py`.
