# Which positives did each model find?

Run from the installed project root with metrics and local test predictions from the same run.

```sh
python -m clinical_ade.disagreement --first biomedbert_frozen --second tfidf_logistic
```

Each sentence enters one of four groups according to the two saved policy thresholds. Within each group, positive and negative refer to the corpus label. In this example, **second_only → positive** counts the annotated sentences that TF-IDF flagged and BiomedBERT missed. **first_only → positive** counts the reverse. The difference between those counts is 21 in the published benchmark. The overlap cannot be recovered from the aggregate confusion matrices alone.

Add `--examples 5` for the first five positive disagreement offsets in each direction. Inspect each locally through the authenticated endpoint `GET /v1/evaluation?offset=N&limit=1` using the same run. Offsets are zero-based and can change across runs. Keep example offsets local. The default output contains only aggregate results and model settings.

Counts are descriptive. The command checks both confusion matrices and duplicate IDs, but these checks cannot prove artifact provenance. Use fresh data to validate a policy inspired by these errors.
