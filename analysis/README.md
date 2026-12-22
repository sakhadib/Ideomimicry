# analysis

Analysis code and its processed outputs. Everything here runs from the saved results without API access. Run it from the repository root.

| Script | Reads | Writes |
|---|---|---|
| `analyze.py` (`--reasoning`, `--decision`) | `results/` | `out/`, `out_reasoning/`, `out_decision/`: parsed responses, CHES points per model and cell, shifts against no context (pooled, by cell, by temperature), per-statement contributions, dispersion, figures |
| `stats_extra.py` | `out*/` | `out/stats_*.csv`: agreement, item shifts and leverage, room to move, length, variance, t-SNE; each split into all models, LLMs and decision models |
| `reasoning_traces.py` | `results/` (reasoning group) | `out_reasoning/traces_*` |
| `rerun/controls.py` | `results_rerun/` | `rerun/controls_*.csv`, `controls_numbers.json`: own view, off-topic, both sides, reasoning off |
| `rerun/ownview.py`, `rerun/part2.py` | `results_rerun/` | `rerun/rerun_summary.csv`, `part2_summary.csv` |
| `rerun/persona_api.py` | `results_rerun/persona/` | `rerun/persona_api.csv`, `persona_api_numbers.json` |
| `running/analyze_running.py [wave]` | `results_running/2019/` | `running/running_2019*.csv/json`: positions, consistency across orders, path dependence |
| `running/analyze_persona_running.py` | `results_running/2019_persona/` | `running/persona_running_2019*` |
| `planted/analyze_planted.py [moderate\|extreme]` | `results_planted/`, `results_running/2019/` | `planted/planted_2019*` |
| `validity/mtmm.py` | `out*/`, `results_embed/` | `validity/mtmm*.csv/json`, `embed_check.csv`: the multitrait–multimethod construct-validity analysis |
| `embed_analysis.py` | `results_embed/` | printed: axis validity, context dose and relevance, trace mediation |

`models.py` is the single list of the cohort and its groups (chat, reasoning, decision) that the scripts import.

Run `analyze.py` in all three modes before `stats_extra.py` and `validity/mtmm.py`.
