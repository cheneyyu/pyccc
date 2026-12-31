# Model scope and evaluation

The bundled v1 models predict protein localization and rank candidate
ligand–receptor pairs in animals. Use the [sequence guide](sequence.md)
to choose a workflow. For the evidence behind a rank, check the held-out
species, resources and protein families in the model card.

Each model directory contains a `model_card.json` and tables of evaluation
metrics. Both v1 models passed their specified thresholds. At runtime,
pyCCC also checks the animal domain, ESM C weights and density prior.
The v0 models remain available for historical comparisons and do not
meet the current thresholds.

## Bundled animal v1 snapshot

The package ships `animal_esmc300m_localization_v1` and
`animal_esmc300m_pair_ranker_v1`. Both use ESMC snapshot
`7f10b20ae75017b2dbc884070e03434515709a8d` with weight SHA256
`323dff9fbf3fef297a74f4f18b6528e6f2e599b0bcf72b6927516804015becea`.
The localization card passes 4 task/split gates. The pair card passes 5
protocol gates plus 36 split/baseline gates; macro PR-AUC is 0.647
(leave-species), 0.595 (leave-resource), and 0.339 (leave-family), with a
minimum foldwise PR-AUC gain of 0.060 over all required baselines. Its animal
density prior is 0.0045623. These are ranking diagnostics under sampled
pseudo-negatives, not biochemical interaction probabilities.

## Common required fields

A model card must identify:

- model name, schema/model version, classifier, feature encoder, and parameters;
- ESMC model name, requested/resolved revision, backend, pooling, embedding
  dimension, and truncation policy;
- species-scoped entity key `(species, gene_id)` and, for LR models,
  `(species, ligand_gene, receptor_gene)`;
- training resource versions, input checksums, species, clades, and dates;
- label provenance, unknown-label policy, and prohibited label sources;
- external validation splits and every fold's train/test counts;
- baseline definitions, thresholds, fold metrics, and failed/skipped reasons;
- intended use, out-of-scope use, known failure modes, and score semantics;
- `artifact_status` and `quality_gate_passed` as machine-readable release
  decisions.

Missing or skipped required folds are failures, not neutral evidence.

## Localization v1 card

Localization v1 predicts sequence-derived secreted and
cell-surface/plasma-membrane scores. Its labels must come from explicit external
localization evidence. LR endpoint membership, CellChatDB membership,
`ligand_like`, and `receptor_like` are forbidden supervision sources. Absence of
an annotation is unknown, never a negative.

The card must report:

- `role_label_source = independent_localization_evidence`;
- `localization_labels_independent = true`;
- `lr_endpoint_labels_used = false`;
- `unknown_labels_are_negatives = false`;
- usable leave-species and MMseqs leave-family folds for each task;
- macro and worst-fold PR-AUC deltas against class-prevalence,
  nearest-centroid, embedding-norm, and random baselines;
- explicit task definitions distinguishing plasma/cell-surface membrane from
  generic organelle membranes.

A passing run writes `protein_localization_v1.joblib` and the runtime-compatible
`role_model.joblib`. A rejected run retains the card and audit tables but does
not emit a runtime model.

```bash
uv run --extra predict python scripts/train_protein_localization_v1.py \
  --annotations data/lr_training_v1/localization_labels.tsv \
  --embeddings data/lr_training_v1/animal_v1_localization_embeddings_esmc300m.tsv \
  --families data/lr_training_v1/animal_v1_homology_families_mmseqs.tsv \
  --output-dir models/animal_esmc300m_localization_v1
```

`attach_localization_scores_to_lr_v1.py` accepts only a validated localization
card/model, scores every species-scoped LR endpoint, and records independent
label attestation plus model/card/input fingerprints. It defines
`ligand_role_score` as the maximum secreted/surface ligand score and
`receptor_role_score` as the receptor surface score; pair preflight verifies
these semantics and provenance.

MMseqs families are operational leakage groups with versioned clustering
parameters. They are not asserted orthology or functional equivalence.

## Pair-ranker v1 card

Pair-ranker v1 requires species-scoped identities and complete operational
homology families. It creates positive folds before pseudo-negative sampling.
Pseudo-negatives are regenerated within each fold without replacement; all
known species-scoped positives and all known positive family pairs are used as
rejection-only blacklists.

The card and audit tables must record:

- leave-species, leave-resource, and endpoint-family-partition folds;
- exclusion of cross-partition positive edges from both family-fold train and
  test, with their count retained in the full-positive denominator;
- fold-local negative counts, degree matching, collision checks, and train/test
  identity disjointness;
- usable resource-exclusive positives and a same-clade resource comparator;
- family-fold size/balance gates and all protocol failures;
- comparisons against degree prior, embedding cosine, expression-only,
  independently supervised role-only, density-matched random, and random
  baselines;
- PR-AUC and top-K ranking summaries plus family-specific failure cases;
- leave-species out-of-fold calibration method and diagnostics;
- `density_prior.tsv` provenance and a capped nearest-reference index used only
  for interpretation.

A validated pair card identifies the runtime stack as
`esmc300m_independent_localization_lgbm_pair_ranker_clade_density_v1`; runtime
metadata propagates the card value rather than assigning v1 semantics to legacy
or fixture artifacts.

```bash
uv run --extra predict python scripts/train_lr_pair_ranker_v1.py \
  --training-lr data/lr_training_v1/animal_v1_training_interactions_with_localization.tsv \
  --embeddings data/lr_training_v1/animal_v1_embeddings_esmc300m.tsv \
  --families data/lr_training_v1/animal_v1_homology_families_mmseqs.tsv \
  --output-dir models/animal_esmc300m_pair_ranker_v1
```

Preflight distinguishes `engineering_protocol_ready` from
`scientific_release_ready` (also exposed as the compatibility key
`strict_v1_ready`). The former means code can instantiate the requested folds;
only the latter permits a release-directed training run. Resource/clade
confounding, inadequate resource-exclusive positives, endpoint-derived role
scores, or unusable family folds fail the scientific gate.

## Score semantics

`model_score` is the raw pair-ranker output. `calibrated_rank_score` is an
out-of-fold calibration against the sampled pseudo-negative distribution.
`calibrated_probability` is a deprecated compatibility alias. None of these is
an estimate of biochemical binding probability or target-species interaction
prevalence.

Predicted LR-table selection defaults to `calibrated_rank_score` and falls back
to `model_score` only when necessary. The selected table exposes
`selection_score`, and `prediction_summary.selection_score_column` records the
resolved source. Thresholding and sorting use this ranking scale; the name does
not turn it into a probability.

DB-free CCC then combines the fixed LR prior with expression:

```text
communication_score = expression_score * lr_prior_score ** lr_score_power
```

The compatibility `prob` column equals this combined score when an LR prior is
used. It remains a score. Permutation p/q-values test group-label expression
structure conditional on the fixed prior, not biochemical LR truth.

## Programmatic and artifact acceptance

`pc.evaluate_lr_model_quality_gates(...)` expands each requested
split/baseline pair into a pass/fail table. Density selection should also be
checked with `pc.evaluate_predicted_lr_density_prior(...)`.

The repository-level acceptance checker additionally requires validated role
and pair artifact status, an explicit pair `quality_gate_passed = true`, and
matching current checksums for:

- `role_model.joblib`;
- the role `model_card.json`;
- `lr_link_model.joblib`;
- the pair `model_card.json`;
- `density_prior.tsv`.

It recomputes the SHA-256 prefixes instead of accepting nonempty checksum
fields. Use `--report-out` to audit current artifacts without overwriting a
historical report.

See {doc}`dbfree_v1_training` for the end-to-end data, family, localization,
training, and release workflow.
