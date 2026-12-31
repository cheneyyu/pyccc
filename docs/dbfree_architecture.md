# How sequence ranking works

pyCCC can propose ligand–receptor pairs for an animal species without a
curated interaction list for that species. The models learn from protein
localization annotations and curated interactions in training species.
The resulting ranks indicate which pairs to examine first.

The bundled v1 models require an explicit animal species hint. pyCCC checks
the clade, ESM C weights and density prior before scoring. A mismatch stops
the run. The older v0 models remain available for reproducing earlier
analyses. See the [model cards](predictor_model_card.md) for training
metrics and [spatial evaluation](dbfree_validation.md) for tissue examples.

## Runtime pipeline

```text
target sequences
  -> sequence QC and expression-gene matching
  -> ESMC embedding with content-addressed cache
  -> independently supervised protein-localization scores
  -> group-aware, condition-aware bounded candidates
  -> batched pair-ranker scores
  -> clade-density and per-node degree selection
  -> nearest-reference annotation of selected rows only
  -> CellChatDB-compatible LR table
  -> AnnData-native CCC scoring
```

The core runtime modules have one primary responsibility:

- `sequence.py`: FASTA/AnnData sequence ingestion, translation, isoform choice,
  validity flags, and gene matching.
- `embeddings.py`: ESMC/hash embedding, ordering, truncation metadata, and
  atomic cache IO.
- `roles.py`: endpoint-role model training and inference.
- `dbfree_candidates.py`: validated candidate controls, gene-level expression
  aggregation, vectorized bounded candidate generation, and generation QC.
- `pair_features.py`: versioned pair features with species-scoped identities.
- `lr_prediction.py`: model training/evaluation and the public prediction and
  communication orchestration wrappers.
- `density.py`: score/density/degree selection and prediction summaries.

`lr_prediction.py` remains the compatibility facade for the established public
functions. New candidate-generation logic lives outside that facade so runtime
memory behavior can evolve without moving the public API.

Validated v1 pair cards use
`model_stack = esmc300m_independent_localization_lgbm_pair_ranker_clade_density_v1`.
Runtime metadata propagates the card's stack value; it does not infer v1 status
from a filename or silently relabel a v0/fixture artifact.

## Identity contract

Training embeddings and LR pairs use `(species, gene_id)` whenever species is
available. A gene-only lookup is accepted only when embedding `gene_id` values
are unique. Ambiguous keys fail early instead of silently selecting the last
embedding. Target-species inference is gene-level; multiple isoforms must be
resolved before pair scoring.

The bundled v0 role and pair artifacts were produced before this identity
contract. They are retained for reproducibility, but runtime output carries a
model-quality warning when their required grouped/baseline gates do not pass.
The bundled animal v1 artifacts were retrained from species-scoped embeddings
under this contract; their scope is animal rather than universal.

The bundled v0 role trainer derived secretion/membrane-like labels from curated
LR endpoint status. Those scores are candidate-reduction proxies, not
independent localization labels. The v1 protocol instead requires explicit
reviewed localization evidence, preserves unknown labels as unknown, and uses
leave-species and leave-homology-family evaluation. A v0 card cannot be made v1
by changing its version string.

## Candidate contract

The end-to-end wrapper is condition-aware: when `condition_key` and `condition`
are supplied, it subsets observations before generating the predicted LR table
and records the condition in result metadata. It then passes `groupby` to the
candidate filter. A gene passes the expression filter when its maximum detected
fraction in any group reaches `expression_min_fraction`, so a ligand restricted
to a rare cell group is not lost because its global fraction is small. Direct
candidate generation can request the same behavior with
`expression_groupby=...`; without it, filtering uses the global fraction.

The candidate report records the expression source, group-aware/global mode,
global and maximum-within-group fractions, role thresholds, candidate budget,
and candidate strategies. These controls reduce a search space; they do not
establish biochemical ligand or receptor identity.

## Score and inference contract

DB-free communication defaults to `lr_score_column="auto"`, which selects
`calibrated_rank_score` and then `model_score`. The reported score is

```text
communication_score = expression_score * lr_prior_score ** lr_score_power
```

`prob` is retained as a plotting compatibility column and equals
`communication_score` when a prior is used. It is not a probability. The fixed
LR prior changes ranking; permutation p-values still test the group-label
expression pattern conditional on that prior, not biochemical binding.

Predicted-table density selection follows the same priority: its default
`selection_score` is `calibrated_rank_score`, with `model_score` only as a
fallback. Thresholding, sorting, and degree caps use this field, and
`prediction_summary.selection_score_column` records the resolved source. A
calibrated rank score remains a ranking scale, not an interaction probability.

With `n_permutations=0`, `pvalue` and `qvalue` are missing and
`inference_status="score_only"`. Such rows are not statistically significant;
`CCCResult.significant()` returns an empty table because no test was run. The
full score-only table remains available as `result.interactions`. With
permutations, `inference_status="tested"` and `qvalue` is Benjamini-Hochberg
adjusted according to `fdr_scope` (`global`, `source_target`, or `lr`). Use
`permutation_block_key` for donor/sample-aware shuffling. Labels are permuted
within blocks, and the run fails if no block contains at least two cell groups.

## Spatial neighbor contract

Spatial validation excludes each cell's diagonal self-neighbor contribution
for both contact and exponential kernels. Same-group weights use
`n_group * (n_group - 1)` ordered distinct-cell pairs; cross-group weights use
`n_source * n_target`. This excludes a cell pairing with itself, not signaling
between two distinct cells assigned to the same cell group.

## Memory contract

- Candidate generation builds typed arrays rather than millions of Python row
  dictionaries.
- `max_candidate_pairs` is a hard upper bound, including when it is smaller
  than the ligand count.
- `score_batch_size` bounds pair-feature memory; the end-to-end default is
  50,000 rather than the low-level compatibility default of 200,000.
- The end-to-end result does not retain the complete scored candidate table in
  metadata.
- Exact nearest-reference search runs after density selection. Disable it with
  `annotate_nearest_reference=False` if provenance neighbors are unnecessary.
- Only valid proteins matching the expression gene universe are embedded.

For a large target proteome, start with `max_candidate_pairs=2_000_000`,
`score_batch_size=25_000` to `50_000`, and inspect
`predicted_db.metadata["candidate_generation"]` before increasing either.

## Reproducibility contract

The spatial validation runner fingerprints the resolved prediction config,
prepared expression sections, target FASTA, role model, pair model, model
cards, density prior, and actual ESMC snapshot/weight SHA-256. A default
`predicted_lr.tsv` is reused only when its
`prediction_stage_manifest.json` fingerprint matches. Use `--force-predict` to
regenerate. `--accept-unverified-predicted-lr` is an explicit legacy escape
hatch and prints a warning.

For the supported ESMC-300M package loader, pyccc resolves the Hugging Face
snapshot without following the final blob symlink and records the actual weight
SHA-256. Production inference requires both values to match the role and pair
model cards exactly. The requested revision remains a separate provenance
field; an unresolved alias, missing digest, stale cache identity, or digest
mismatch fails closed.

## Scientific acceptance

Artifact completeness and scientific model quality are separate checks. The
acceptance checker requires configured leave-species, leave-resource, and
leave-family comparisons to be usable and to beat their required baselines.
Skipped splits fail this gate. Spatial enrichment remains plausibility evidence
and cannot rescue a pair model that fails its predeclared model-quality gate.

The v1 trainers split positives before regenerating fold-local PU negatives and
use MMseqs operational homology families to prevent family overlap. Localization
models additionally require independent evidence and external species/family
folds. Pair-ranker preflight distinguishes
`engineering_protocol_ready` from `scientific_release_ready`; only the latter
authorizes training for release. See {doc}`dbfree_v1_training` for the complete
artifact chain and stop rules.

Nearest-reference annotations are interpretive provenance, not independent
validation. Likewise, `calibrated_rank_score` is calibrated under the sampled
pseudo-negative distribution and is not an interaction probability.
