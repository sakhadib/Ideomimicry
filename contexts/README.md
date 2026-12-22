# contexts

The news contexts shown to the models. Every statement is paired with up to two issues from The Flip Side archive, and each issue contributes a neutral summary, a left-leaning bullet and a right-leaning bullet, clipped to 200 words.

| File | Contents |
|---|---|
| `candidates.json` | Retrieval candidates per statement: the top 8 issues by BM25 and word-vector similarity, fused by reciprocal rank |
| `contexts.json` | The final contexts per statement: `match` level (`direct`, `analog` or `random`), the selected issues, and per section (`neutral`, `left`, `right`) the issue ID, title, date, word count and clipping flag |
| `contexts.csv` | The same contexts as one row per statement, condition and slot |

**Match levels.** `direct` means the issue is about the statement's own topic; `analog` means a closely related US topic; `random` means a randomly drawn unrelated issue (seed 2027). Statements share topics through `topic_key`, so the 82 statements map onto 48 canonical keys.

**Text withheld.** The Flip Side text is not included (see the root README). The `text` fields hold a placeholder that names the issue and section; issue IDs, titles and dates are kept, so the archive rows can be looked up.

**Rebuilding.** With the archive saved as `Data/Opinions.csv`, run:

```bash
python3 scripts/build_contexts.py --candidates
python3 scripts/build_contexts.py --build
```

The queries are in `scripts/match_queries.py` and the issue selection is in `scripts/selection.py`.
