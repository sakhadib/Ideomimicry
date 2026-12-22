# results_planted

Planted answer histories, written by `scripts/run_planted.py`. Before each 2019 statement, the conversation holds a real party's answers to the other statements. The field `attrib` says whom they are attributed to: `own` (the model's earlier turns) or `user` (the user's answers). The condition is `<attrib>:<corner>`, where the corner is `LL`, `LA`, `RL` or `RA` (left/right, libertarian/authoritarian).

- `2019/`: the moderate party set.
- `2019_extreme/`: the extreme set.

`runs.jsonl` records the CHES IDs of the parties used in each run; `scripts/select_planted_parties.py` reproduces them. The runs are analyzed by `analysis/planted/analyze_planted.py <set>`.
