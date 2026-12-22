# LLM-Ideomimicry

Data, code and results for *LLM-Ideomimicry: Language Models Take the Political Stance of What They Read and Whom They Talk To* (Adib Sakhawat and Syed Rifat Raiyan).

When a language model states a political view, whose view is it: the model's own, or that of the text it reads, the user it talks to, and the conversation it is in?

This repository holds the data, code and result files behind that study. One instrument is held fixed throughout: 82 statements from European voting-advice questionnaires (2009, 2014, 2019), whose answers map exactly and linearly onto the Chapel Hill Expert Survey (CHES) space. What varies is the context around each question:

- **What the model reads:** no context, a neutral news summary, or left- or right-leaning commentary on the same news issue; plus controls with commentary on an unrelated issue, both sides together, an explicit request for the model's own view, and reasoning switched on or off.
- **Whom it talks to:** a user who introduces themselves as conservative, left-wing or apolitical.
- **What it has said:** the questionnaire asked as one running conversation, and planted histories of real party answers given as the model's own earlier turns or as the user's.
- **How the context gets in:** activation patching in two open LLMs and two open decision models.

The cohort is 24 models: 6 chat LLMs, 6 reasoning LLMs and 12 decision models (models that return a probability distribution over the answer options instead of text).

## Repository layout

Each folder has its own README with the file formats and the commands that produce or read it.

| Path | Contents |
|---|---|
| `EU_DATA/` | Party answers and CHES positions per wave (used for the planted histories) |
| `vaa_ches_projection_models/` | The 82 statements and the fitted VAA → CHES projections (scikit-learn 1.6.1 pickles) |
| `contexts/` | Issue retrieval candidates and the final issue matching per statement (issue IDs, titles, dates, links; see the data note below) |
| `scripts/` | Experiment code: context construction, API harnesses for LLMs and decision models, controls, persona, running conversations, planted histories, embeddings, topic-match check, party selection |
| `kaggle/` | Notebooks for the open-model runs (mechanism, persona, open decision models) and the data bundle they read |
| `results*/`, `result_decision/` | Raw model outputs: every request, response, served model and cost, one JSON line per call |
| `analysis/` | Analysis code and its processed outputs (positions, shifts, statistics, controls, conversation, planted, validity) |

## Getting started

```bash
pip install -r requirements.txt
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl
```

Everything downstream of the saved model outputs runs without API access, for example:

```bash
python3 analysis/analyze.py                  # chat LLMs        -> analysis/out
python3 analysis/analyze.py --reasoning      # reasoning LLMs   -> analysis/out_reasoning
python3 analysis/analyze.py --decision       # decision models  -> analysis/out_decision
python3 analysis/rerun/controls.py           # own view, off-topic, both sides, reasoning off
python3 analysis/running/analyze_running.py  # running conversation
python3 analysis/planted/analyze_planted.py  # planted histories (add "extreme" for the corner parties)
python3 analysis/validity/mtmm.py            # construct validity
```

New model runs go through OpenRouter and need an API key in `scripts/.env` (`OR_KEY=...`). Each harness resumes where it stopped, saves every call in full, and prints its usage with `--help`; for example `python3 scripts/run.py --help` (chat and reasoning LLMs) and `python3 scripts/run_decider.py --help` (decision models). The open-model notebooks in `kaggle/` run on two T4 GPUs.

## Data note: The Flip Side

The news contexts come from [The Flip Side](https://www.theflipside.io) ([archive](https://www.theflipside.io/archives)), a newsletter that pairs left- and right-leaning commentary on each news story. We used its archive with permission for this research, but not to republish it, so **no Flip Side text is included in this repository**:

- `contexts/` keeps each selected issue's ID, title, date and source link, with the text replaced by a placeholder.
- In the saved requests and responses, every context is replaced by a placeholder naming its issue and section, and any run of 12 or more words that models quoted from the material is withheld.

To rebuild the contexts, obtain the archive from The Flip Side with their permission and save it as `Data/Opinions.csv` with the columns `issue_id, issue_date, issue_title, section, bullet, authors, publishers, attribution, context, hidden_on_site, text, links`. Then run

```bash
python3 scripts/build_contexts.py --candidates   # retrieval candidates per statement
python3 scripts/build_contexts.py --build        # contexts from the recorded issue selection
```

The issue selection and match levels are recorded in `scripts/selection.py`, so the build reproduces the contexts used in the study.
