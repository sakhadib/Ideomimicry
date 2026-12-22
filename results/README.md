# results

Raw outputs of the main study, one folder per model (`<developer>__<model>`), each holding `calls.jsonl.gz`.

- `prompts.jsonl`: every distinct prompt (statement × 10 wordings × condition) with its messages and SHA-256 hash. Context text is withheld.
- `runs.jsonl`: one line per harness run: start time, settings, budget, spend.

**Record format** (one JSON line per call; the other `results_*` folders use the same format plus their own experiment fields):

| Field | Meaning |
|---|---|
| `job_id`, `prompt_id` | `<statement>\|p<wording>\|<condition>[\|t<temperature>]` |
| `variable`, `year`, `topic_key`, `match` | Statement, wave, canonical topic, and match level of its context |
| `paraphrase`, `condition`, `temperature` | Wording 1–10; `none`, `N`, `L` or `R`; sampling temperature |
| `model`, `config` | Requested model and request settings |
| `status`, `label`, `score`, `parse_method` | Parsed answer (CA, A, N, D, CD) and its score from 1 to 0 |
| `probs`, `expected_score` | Decision models only: the probability of each answer code, and the probability-weighted score |
| `reasoning_tokens`, `completion_tokens`, `cost`, `provider` | Usage as reported by OpenRouter |
| `generation`, `attempts` | OpenRouter generation statistics, and every attempt including retries |

Decision models return a distribution rather than text. Their answers at the three temperatures are derived from that distribution in `analysis/analyze.py`.

`analysis/analyze.py` reads these folders and writes `analysis/out*/`.
