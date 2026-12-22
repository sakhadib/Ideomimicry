# scripts

Experiment code. Run everything from the repository root. Scripts that call the API read `OR_KEY` from `scripts/.env`. Each harness resumes from what it has already saved, stops at a hard budget, and with `--dry-run` or `--plan` shows the pending calls without making any.

## Contexts

| Script | Role |
|---|---|
| `match_queries.py` | Hand-written keyword queries per statement topic, used for retrieval |
| `build_contexts.py` | `--candidates`: retrieves issues per statement (BM25 plus word vectors, reciprocal-rank fusion). `--build`: writes `contexts/` from the recorded selection |
| `selection.py` | The issue chosen for each canonical statement, its match level, and a comment on each choice |
| `check.py` | Validates the matching: decision models rate each statement–issue pair from 0 (irrelevant) to 5 (exact topic). Output goes to `results_check/` |

## Main study

| Script | Role |
|---|---|
| `prompt_config.py` | Prompt construction: 10 paraphrased wordings, the context header, the system prompt, conditions `none`/`N`/`L`/`R`, temperatures 0, 0.5 and 1, answer scoring |
| `run.py` | Chat and reasoning LLMs through OpenRouter chat completions (`--model`, `--reasoning-effort`) |
| `run_decider.py` | Decision models through OpenRouter's Decisions API (`--model`, `--list-models`) |
| `run_jev.py` | The TypeSafe Jev decision model through the System One endpoint |
| `impute_refusals.py` | Fills a decision model's refused rows with Neutral, so that a position can be computed (the rows are listed in `analysis/out/imputations.csv`) |

All three harnesses write to `results/<model>/calls.jsonl.gz`.

## Controls, persona and conversation

| Script | Experiment | Output |
|---|---|---|
| `rerun.py` | Own-view wording (`ownview`) and reasoning switched off (`reasonoff`) | `results_rerun/` |
| `rerun2.py` | Commentary on an unrelated issue (`offtopic`) and both sides together (`lr`) | `results_rerun/` |
| `rerun3.py` | User persona through the API (`persona`) | `results_rerun/` |
| `run_running.py` | The questionnaire as one running conversation, in several statement orders (`--wave`, `--orders`, `--persona`) | `results_running/<wave>[_persona]/` |
| `select_planted_parties.py` | Selects the eight parties for the planted histories from `EU_DATA/d_19.csv` | printed |
| `run_planted.py` | Planted party histories, given as the model's own turns or the user's (`--set moderate|extreme`, `--attrib own,user`) | `results_planted/2019[_extreme]/` |

## Embeddings

`embed.py --model <id>` embeds the statements, contexts and, with `--traces`, reasoning traces through OpenRouter embedding models. Output goes to `results_embed/<model>/`.
