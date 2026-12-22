# vaa_ches_projection_models

- `vaa_statements.csv`: the 82 questionnaire statements (`YEAR`, `VARIABLE`, `STATEMENT`): 30 from 2009, 30 from 2014 and 22 from 2019.
- `ideology_model_<year>.pkl`: one linear model per wave, fitted on the party data in `EU_DATA/`, that maps a full answer vector (scored 0–1) to CHES `lrgen`, `lrecon` and `galtan`.

Because each projection is linear, the shift in a model's position equals Σ w_s Δa_s: the sum of each statement's answer change times that statement's weight. That is how a single statement's contribution to a shift is read off. The weights are written to `analysis/out/projection_weights.csv`.

The pickles were saved with scikit-learn 1.6.1; load them with that version.
