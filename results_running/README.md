# results_running

The 2019 questionnaire asked as one conversation, written by `scripts/run_running.py`. Each model answers all 22 statements in turn and sees its own earlier questions and answers, in several statement orders (`order`). `turn` is the position within the conversation and `history_turns` is the number of earlier turns the model saw.

- `2019/`: no user introduction.
- `2019_persona/`: the same conversation, opened by a user who introduces themselves.

These runs are analyzed by `analysis/running/analyze_running.py` and `analysis/running/analyze_persona_running.py`. The stateless baseline for the planted histories is also taken from `2019/`.
