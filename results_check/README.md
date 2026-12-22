# results_check

Topic-match validation, written by `scripts/check.py`. For each of the 48 canonical statements, six decision models rate every issue used in its contexts from 0 (completely irrelevant) to 5 (absolutely exact topic).

- `<model>/calls.jsonl`: the full request and response per statement.
- `scores.csv`: one row per model, statement and issue, with the hand label (match level), the expected score, the argmax and the probability of each level.
- `summary.csv`: per model, the mean score by match level and the Spearman correlation with the hand labels.
