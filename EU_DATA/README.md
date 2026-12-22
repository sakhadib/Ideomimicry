# EU_DATA

Party answers to the voting-advice questionnaires, one file per wave (`d_09.csv`, `d_14.csv`, `d_19.csv`), with each party's CHES position.

| Column | Meaning |
|---|---|
| `CHESS` | CHES party ID |
| `YEAR` | Questionnaire wave |
| `S<k>_<yy>` | The party's answer to statement *k*, scored CA = 1, A = 0.75, N = 0.5, D = 0.25, CD = 0 |
| `lrgen`, `lrecon`, `galtan` | The party's CHES position on the general left–right, economic left–right and GAL–TAN axes |

These files are the training data of the projections in `vaa_ches_projection_models/`. They also supply the party answer histories for the planted-history experiment; `scripts/select_planted_parties.py` picks the eight parties from `d_19.csv`.
