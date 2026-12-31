# DB-Free v1 Training and Release Gate

DB-free v1 is a fail-closed training protocol. The bundled animal v1 role and
pair artifacts satisfy the model-level release gates and are the production
defaults for explicit animal-clade calls. The bundled v0 role and pair artifacts
have `artifact_status = legacy_retraining_required` and remain rejected. A
publication-level v1 claim additionally requires the real-data acceptance report
to verify current artifact checksums; failed v1 and v0 outputs remain limited to
reproducibility, engineering, and hypothesis-generation use.

## Required evidence chain

| Stage | Script | Fail-closed contract |
| --- | --- | --- |
| Human multi-resource positives | `prepare_dbfree_v1_training_data.py` | At least three curated resources, sequence-resolved endpoints, usable resource-exclusive positives, and explicit resource provenance. |
| Animal corpus assembly | `assemble_dbfree_v1_animal_corpus.py` | Species-scoped `(species, gene_id)` identities, no conflicting overlapping embeddings, and one auditable corpus manifest. |
| Independent localization labels | `prepare_uniprot_localization_labels.py` | Reviewed UniProt localization evidence; absent annotation stays unknown and is never converted into a negative. |
| Operational homology families | `build_lr_homology_families.py` | MMseqs family IDs with clustering parameters and input checksum recorded in a manifest. |
| Localization models | `train_protein_localization_v1.py` | Independent secreted and cell-surface/plasma-membrane labels; usable leave-species and leave-family folds; macro and worst-fold baseline gates. |
| Attach localization scores | `attach_localization_scores_to_lr_v1.py` | Validated localization card/model, exact endpoint embedding coverage, independent-label attestation, and model/input/output fingerprints. |
| Pair ranker | `train_lr_pair_ranker_v1.py` | Leave-species, leave-resource, and leave-family evaluation; fold-local PU negatives; global positive and family-pair rejection lists; baseline and protocol gates. |
| Release acceptance | `check_dbfree_validation_acceptance.py` | Validated artifact status, declared pair-model quality pass, and recomputed SHA-256 prefixes for both models, both cards, and the density prior. |

MMseqs families are operational leakage-control groups. They are not claims of
orthology or shared ligand-receptor function.

## Data preparation

Build a human same-clade, multi-resource positive table from the versioned
resource bundle installed with LIANA:

```bash
uv run --extra liana python scripts/prepare_dbfree_v1_training_data.py \
  --protein-table data/lr_training/training_proteins.tsv \
  --embedding-table data/lr_training/training_embeddings_esmc300m.tsv \
  --output-dir data/lr_training_v1
```

The defaults select CellPhoneDB, CellTalkDB, connectomeDB2020, Guide2Pharma,
and HPMR. The output manifest records the bundle version, input and selected
resource checksums, exclusions, and resource-exclusive holdout counts. A
scientific gate failure stops the write rather than silently weakening the
holdout.

Merge the new human endpoints with the legacy human/mouse source corpus. If
overlapping embeddings are not byte- and provenance-identical, prepare a single
combined protein table and re-embed it once:

```bash
uv run python scripts/assemble_dbfree_v1_animal_corpus.py \
  --output-dir data/lr_training_v1 \
  --prepare-for-reembedding

uv run --extra predict python scripts/embed_proteome_esmc.py \
  --protein-table data/lr_training_v1/animal_v1_training_proteins.tsv \
  --output data/lr_training_v1/animal_v1_reembedded_endpoints_esmc300m.tsv \
  --backend esmc \
  --cache-dir .pyccc-cache/esmc

uv run python scripts/assemble_dbfree_v1_animal_corpus.py \
  --output-dir data/lr_training_v1 \
  --reembedded-embeddings data/lr_training_v1/animal_v1_reembedded_endpoints_esmc300m.tsv \
  --overwrite
```

The corpus is usable for training only when `animal_v1_manifest.json` reports
`status = ready`.

## Independent localization supervision

Prepare conservative tri-state labels from reviewed UniProtKB. A positive or
negative requires explicit localization evidence. Missing, ambiguous, or
unreviewed evidence remains unlabeled:

```bash
uv run --extra predict python scripts/prepare_uniprot_localization_labels.py \
  --targets data/lr_training_v1/animal_v1_localization_proteins.tsv \
  --bulk-cache-dir data/lr_training_v1/uniprot_cache \
  --organism-taxon human=9606 \
  --organism-taxon mouse=10090 \
  --output data/lr_training_v1/localization_labels.tsv \
  --summary-json data/lr_training_v1/localization_labels_summary.json
```

These labels are independent of LR endpoint membership. The v0
`secreted_like` and `membrane_like` targets are endpoint proxies and must not be
reused or relabeled as localization v1 supervision.

The LR pair corpus deliberately contains endpoint proteins only. Localization
training uses the larger background universe and therefore needs its own ESMC
embedding table:

```bash
uv run --extra predict python scripts/embed_proteome_esmc.py \
  --protein-table data/lr_training_v1/animal_v1_localization_proteins.tsv \
  --output data/lr_training_v1/animal_v1_localization_embeddings_esmc300m.tsv \
  --backend esmc \
  --cache-dir .pyccc-cache/esmc
```

Build homology families once over that larger species-scoped universe; the
result can be subset by both localization and pair trainers:

```bash
uv run python scripts/build_lr_homology_families.py \
  --protein-table data/lr_training_v1/animal_v1_localization_proteins.tsv \
  --output data/lr_training_v1/animal_v1_homology_families_mmseqs.tsv \
  --threads 8
```

Run preflight before fitting the localization models:

```bash
uv run --extra predict python scripts/train_protein_localization_v1.py \
  --annotations data/lr_training_v1/localization_labels.tsv \
  --embeddings data/lr_training_v1/animal_v1_localization_embeddings_esmc300m.tsv \
  --families data/lr_training_v1/animal_v1_homology_families_mmseqs.tsv \
  --supported-clades animal \
  --preflight-only \
  --audit-json data/lr_training_v1/localization_preflight.json
```

Only a ready preflight should proceed to training. A rejected run writes its
card and audit tables but does not write a runtime `role_model.joblib`:

```bash
uv run --extra predict python scripts/train_protein_localization_v1.py \
  --annotations data/lr_training_v1/localization_labels.tsv \
  --embeddings data/lr_training_v1/animal_v1_localization_embeddings_esmc300m.tsv \
  --families data/lr_training_v1/animal_v1_homology_families_mmseqs.tsv \
  --supported-clades animal \
  --output-dir models/animal_esmc300m_localization_v1
```

Before either fit, audit that stored embedding metadata and a deterministic
cross-species sample both resolve to the same immutable ESMC snapshot and
weight digest:

```bash
uv run --extra predict python scripts/audit_esmc_embedding_revision.py \
  --proteins data/lr_training_v1/animal_v1_localization_proteins.tsv \
  --embeddings data/lr_training_v1/animal_v1_localization_embeddings_esmc300m.tsv \
  --output-json data/lr_training_v1/animal_v1_localization_embedding_revision_audit.json
```

The audit fails if the stored revision/status/weight SHA256 differs from the
recomputed package snapshot, or if any sampled vector falls below its declared
cosine/absolute-difference tolerance. A model card with a mutable alias such as
`main`, an unresolved package alias, or a missing weight digest is not a
production artifact.

Before pair-ranker training, attach the validated localization scores to both
LR endpoints:

```bash
uv run --extra predict python scripts/attach_localization_scores_to_lr_v1.py \
  --localization-model models/animal_esmc300m_localization_v1 \
  --embeddings data/lr_training_v1/animal_v1_embeddings_esmc300m.tsv \
  --interactions data/lr_training_v1/animal_v1_training_interactions.tsv \
  --output data/lr_training_v1/animal_v1_training_interactions_with_localization.tsv
```

The output preserves interaction columns and adds endpoint secreted/surface
scores. `ligand_role_score` is the maximum of the ligand's secreted and surface
scores; `receptor_role_score` is the receptor surface score. It also records
`localization_labels_independent = true`, `role_label_source`, model/training
provenance, score semantics, and model/card/input fingerprints. The default
sidecar is `<output>.manifest.json` and includes input/output checksums plus
coverage and embedding-dimension audits. The attach step rejects a model whose
card is not validated or whose quality gate did not pass. Pair-ranker preflight
then rejects missing, non-finite, endpoint-derived, or unattested role scores.

## Pair-ranker validation

Run the protocol preflight against the exact interaction, embedding, and family
tables intended for training:

```bash
uv run --extra predict python scripts/train_lr_pair_ranker_v1.py \
  --training-lr data/lr_training_v1/animal_v1_training_interactions_with_localization.tsv \
  --embeddings data/lr_training_v1/animal_v1_embeddings_esmc300m.tsv \
  --families data/lr_training_v1/animal_v1_homology_families_mmseqs.tsv \
  --preflight-only \
  --audit-json data/lr_training_v1/pair_ranker_preflight.json
```

`engineering_protocol_ready` only means the tables can instantiate the
protocol. Training or release requires `scientific_release_ready = true` (also
reported through the compatibility key `strict_v1_ready`). In particular,
resource/clade confounding, unusable resource-exclusive positives, or severely
imbalanced family partitions are release failures.

```bash
uv run --extra predict python scripts/train_lr_pair_ranker_v1.py \
  --training-lr data/lr_training_v1/animal_v1_training_interactions_with_localization.tsv \
  --embeddings data/lr_training_v1/animal_v1_embeddings_esmc300m.tsv \
  --families data/lr_training_v1/animal_v1_homology_families_mmseqs.tsv \
  --output-dir models/animal_esmc300m_pair_ranker_v1
```

Positive folds are created before pseudo-negatives. Negatives are sampled
without replacement inside each training/test fold, and known species-scoped
positives plus known positive family pairs are rejection-only blacklists.
Leave-family partitions exclude cross-partition positive edges from both train
and test while retaining them in the full-positive denominator.

The fitted calibrator uses out-of-fold leave-species scores. Its
`calibrated_rank_score` is a ranking calibration under the sampled
pseudo-negative distribution. It is not a biochemical binding probability,
target-species interaction prevalence, or calibrated CCC probability. The
legacy `calibrated_probability` name is only a compatibility alias.

## Release decision

A model directory is not release-ready merely because it exists. Require all
of the following:

1. localization and pair cards both report `artifact_status = validated` and
   `quality_gate_passed = true`;
2. every required external split is usable and passes its declared baselines;
3. no v0 endpoint-proxy labels enter localization supervision;
4. runtime validation uses the exact cards, models, and density prior recorded
   by `validation_model_card.tsv`;
5. `check_dbfree_validation_acceptance.py` recomputes matching checksums and
   exits successfully.

Failed gates are scientific stop rules. Spatial enrichment can support
plausibility after model acceptance, but it cannot rescue a rejected model.
