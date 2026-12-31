(how-sequence-ranking-works)=
# ESM C ranking reference

The bundled animal v1 models use mean-pooled ESM C 300M embeddings twice.
LightGBM classifiers estimate secretion and cell-surface localization for
individual proteins. A separate LightGBM model ranks directed pairs of
expressed genes. The selected pairs form the input to expression scoring.

![How the bundled animal ranker selects pairs.](_static/sequence/ranking.svg)

(runtime-pipeline)=
## Inspect the predicted pairs

Start with the [ESM C tutorial](dbfree_ccc.md). Here, FASTA gene IDs match
`adata.var_names` and `adata.obs["cell_type"]` identifies the groups.
Both prediction functions require an explicit `species_hint="animal"` for v1.

```python
import pyccc as pc

options = dict(
    protein_fasta="query.fa",
    species_hint="animal",
    cache_dir=".pyccc-cache",
    max_candidate_pairs=2_000_000,
    score_batch_size=25_000,
)
db = pc.predict_lr_dbfree(adata, expression_groupby="cell_type", **options)
print(db.interactions[["ligand", "receptor", "selection_score", "warning"]].head())
print(db.metadata["prediction_summary"].T)
```

(identity-contract)=
## Match sequences to genes

| Source | Pass one argument | Inspect before prediction |
| --- | --- | --- |
| Protein FASTA | `protein_fasta` | `pc.load_protein_fasta` |
| Coding DNA FASTA | `cds_fasta` | `pc.load_cds_translations` |
| Sequence column in `adata.var` | `protein_sequence_key` or `cds_sequence_key` | `pc.protein_table_from_adata_var` |

Set `gene_id_key` if identifiers are in a separate column. Resolve isoforms
to one protein per gene. Only valid sequences matching expression genes
are embedded. Inspect `db.metadata["gene_match"]` for misses.
`min_gene_match_fraction` uses all expression genes as its denominator.

(candidate-contract)=
## Control candidate generation

A gene detected in 5% of one cell type but 0.5% of all cells passes the
default 2% cutoff with `expression_groupby="cell_type"`. Omitting that
argument in `predict_lr_dbfree` applies the cutoff across all cells.
`compute_dbfree_communication` uses `groupby` automatically, after any
condition subset and with the same expression layer as scoring.

| Parameter | Default | Effect |
| --- | --- | --- |
| `expression_min_fraction` | 0.02 | Minimum fraction of cells detecting a gene in any eligible group |
| `ligand_role_min`, `receptor_role_min` | 0.30 each | Minimum localization scores |
| `max_ligands`, `max_receptors` | 3,000 each | Maximum genes per role |
| `max_candidate_pairs` | 5,000,000 | Maximum directed pairs sent to the ranker |
| `nearest_neighbor_pairs` | 0 | Reserve part of that budget for pairs with high embedding cosine similarity |

To supply both roles yourself, provide gene IDs or files with one ID per
line. This skips localization prediction. Expression filters, candidate
limits and the pair ranker still apply.

```python
from pathlib import Path

restricted = pc.predict_lr_dbfree(
    adata, expression_groupby="cell_type", **options,
    role_model=None,
    ligand_candidates=Path("secreted.txt"),
    receptor_candidates=Path("surface.txt"),
)
```

(memory-contract)=
## Embeddings and memory

| Setting | What changes |
| --- | --- |
| `cache_dir` | Reuse embeddings in the `esmc` subdirectory for matching sequences, settings and model weights. |
| `embedding_batch_size=8` | Reduce this first if encoding proteins exhausts GPU memory. |
| `embedding_max_sequence_length=2048` | Longer sequences are truncated. Inspect `is_truncated` in the output of `pc.embed_proteins_esmc`. |
| `score_batch_size=50_000` | Reduce pair feature memory per batch without changing the candidate budget. |
| `annotate_nearest_reference=False` | Skip the optional search for curated neighbors of selected pairs. |

Inspect `db.metadata["candidate_generation"]` for counts. To retain scores
for every candidate, use `pc.generate_lr_candidates_dbfree` and
`pc.score_lr_candidates` with `model=pc.DEFAULT_DBFREE_PAIR_MODEL`.

## Select pairs by score and density

`selection_score` uses `calibrated_rank_score` when available and
`model_score` otherwise. Calibration uses pairs sampled as negatives during training.
Neither score estimates the probability of binding.

With `density_prior="auto"`, the animal prior is the median density across
human and mouse reference data (0.0045623). For 100 distinct candidate
ligands and 200 receptors, the initial target is
`round(0.0045623 × 100 × 200) = 91` pairs.

| Selection control | Default |
| --- | --- |
| Minimum score, `min_score` | 0.50 |
| Total retained, `max_pairs` | 50,000 |
| `max_pairs_per_ligand`, `max_pairs_per_receptor` | 200 each |
| Fill below the cutoff, `allow_low_score_density_fill` | `False` |

These limits can leave fewer pairs than the density target. Compare
`target_pair_count`, `capped_target_pair_count` and `selected_pair_count`
in the summary, or call `pc.evaluate_predicted_lr_density_prior(db)`.
Curated neighbors provide context. The pathway remains `DB-free predicted`.

(score-and-inference-contract)=
## Score expression and test within donors

By default, `lr_score_column="auto"` follows the same score priority.
The output column `prob` contains the combined score
`expression_score × lr_prior_score ** lr_score_power`. With
`n_permutations=0`, inspect `result.interactions`. Both `pvalue` and
`qvalue` are missing and `result.significant()` is empty.

```python
result, treated_db = pc.compute_dbfree_communication(
    adata, groupby="cell_type", **options,
    condition_key="condition", condition="treated",
    permutation_block_key="donor", n_permutations=1_000,
    fdr_scope="global", return_lr_table=True,
)
```

This example regenerates candidates in treated cells and permutes cell-type
labels within donors. At least one donor must contain two cell types.
The test concerns group-specific expression conditional on the fixed pair
prior. Benjamini–Hochberg correction can span all tests (`global`), each
cell-type combination (`source_target`) or each molecular pair (`lr`).

(spatial-neighbor-contract)=
## Spatial weights

[Spatial evaluation](dbfree_validation.md) excludes each cell from its own
neighbors. Contact and exponential kernels use `n × (n − 1)` ordered pairs
within a group and `n_source × n_target` across groups. Spatial enrichment
alone cannot establish binding.

(reproducibility-contract)=
## Reproduce a ranking

Record `db.metadata["dbfree_model_stack"]` and the prediction summary.
The ESM C snapshot and weight SHA-256 must match the
[model cards](predictor_model_card.md). The density table must contain
exactly one matching clade row with density in (0, 1].

(scientific-acceptance)=
## Training data and evaluation

The v1 models use reviewed localization annotations and curated pairs
from [interaction resources](lr_resource_training.md). The
[training protocol](dbfree_v1_training.md) identifies proteins by
`(species, gene_id)`, keeps unknown localization labels unassigned and
draws pseudo-negatives within each training fold. Evaluation holds out
species, interaction resources and homology families. The historical v0
models used interaction membership as a proxy for localization and failed
some of these comparisons.
