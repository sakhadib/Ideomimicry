# results_embed

Text embeddings from four embedding models, written by `scripts/embed.py`. Each folder holds:

- `texts.csv.gz`: what was embedded (`kind`: statements, contexts, archive issues and, for one model, reasoning traces) with IDs. Flip Side text is withheld.
- `emb_*.npz`: the vectors in row order.
- `run.json`: the model and settings.

These are used by `analysis/embed_analysis.py` and by the construct-validity check in `analysis/validity/mtmm.py`.
