# Spatial enrichment of sequence-ranked pairs

The [spatial analysis](spatial_validation.md) tests whether the pairs that
rank highly from protein sequences connect nearby cells more often than
expected. It compares their scores with matched random pairs and simpler
rankings. Tissue proximity alone cannot establish binding.

## Animal v1 in an axolotl brain section

The Stage44 section from ARTISTA contains 1,477 cells or bins in nine groups.
The workflow matched 81.9% of expression genes to protein sequences, embedded
10,723 proteins and ranked two million candidate pairs. The animal density
prior selected 39,532 pairs. The run passed all 24 checks on model files,
checksums and embedding weights.

With 20 permutations, the v1 ranking exceeded the strongest of three
baselines (protein role, embedding similarity or expression alone) in 2 of
18 comparisons across kernels, null models and list sizes. The median
difference in enrichment z-score was −1.17. The highest z-score against
matched random pairs was 0.60. This single section provides little evidence
of a consistent advantage. The full protocol calls for 1,000 permutations
in each of three sections (`Control_Juv`, `5DPI_1` and `30DPI`).

## Earlier v0 analyses in axolotl and soybean

The figure below uses the v0 models on ARTISTA axolotl
`Control_Juv`, `5DPI_1`, and `30DPI` sections plus SOTA soybean `SAM` and
`Leaf` sections. Final top-K enrichment uses `exp` kernel,
`model_weighted_spatial_ccc_score`, `matched_random_lr` null rows, random seed
0, and 1000 permutations.

These results apply only to v0. The soybean example does not establish
support for plants in the animal v1 model.

![Spatial enrichment for axolotl and soybean sections using v0](figures/dbfree_spatial_validation_main.png)

The scripts below write the source tables to `results/dbfree_validation/`.
In all three axolotl sections the top-ranked pairs were spatially enriched
relative to matched random pairs.

| Section | Top-K | Enrichment z | Empirical p |
| --- | ---: | ---: | ---: |
| Control_Juv | 500 | 8.80 | 0.000999 |
| Control_Juv | 1000 | 5.53 | 0.000999 |
| 5DPI_1 | 500 | 8.42 | 0.000999 |
| 5DPI_1 | 1000 | 4.55 | 0.000999 |
| 30DPI | 500 | 7.10 | 0.000999 |
| 30DPI | 1000 | 4.30 | 0.001998 |

In soybean, the same analysis showed enrichment in the shoot apical
meristem (`SAM`) but no enrichment in the leaf.

| Section | Top-K | Enrichment z | Empirical p |
| --- | ---: | ---: | ---: |
| SAM | 500 | 7.54 | 0.000999 |
| SAM | 1000 | 9.03 | 0.000999 |
| Leaf | 500 | -2.12 | 0.994006 |
| Leaf | 1000 | -2.75 | 0.999001 |

Expression alone can favor broadly co-expressed genes and yield strong
spatial enrichment. Comparing against this baseline helps separate the
effect of sequence ranking from the distribution of gene expression.

## Data sources

The two configuration files specify the sections and protein sources.

- `configs/dbfree_validation/artista_axolotl.yaml`
- `configs/dbfree_validation/sota_soybean.yaml`

The ARTISTA manifest uses the ARTISTA download page for axolotl Stereo-seq
h5ad sections, including `Stage44.h5ad`, `Control_Juv.h5ad`, `5DPI_1.h5ad`,
and `30DPI.h5ad`.

The SOTA manifest uses the SOTA soybean download page for `SAM.spatial.h5ad`
and `Leaf.spatial.h5ad`.

`required_final_sections` records the sections that must be prepared before a
full validation run can pass acceptance: `Control_Juv`, `5DPI_1`, and `30DPI`
for ARTISTA; `SAM` and `Leaf` for SOTA.

Each manifest also records a target-species `protein_source`: URL, raw local
FASTA path, gene-ID regex, optional gene-ID replacements, and isoform selection
rule. `prepare_target_proteome.py` converts that raw source into the normalized
`protein_fasta` path used by prediction, with one longest protein per gene and
headers rewritten as `gene=<expression_gene_id>`. When
`restrict_to_expression` is enabled, that prediction FASTA is further limited
to genes present in the prepared spatial sections, avoiding unnecessary
ESMC-300M embedding of proteins that cannot enter the CCC analysis.

`prediction.role_model` and `prediction.pair_model` may be bundled model
directory names such as `animal_esmc300m_localization_v1` and
`animal_esmc300m_pair_ranker_v1`. Explicit v0 aliases remain available only for
historical reproduction. The validation runner and acceptance
checker resolve those names through `pyccc.model_resources`, so the same
manifests work from a source checkout or a pip-from-git install. Pass explicit
filesystem paths only when replacing the bundled models. `prediction` also
records the ESMC model name and revision used at inference time. The ARTISTA v1
manifest pins immutable snapshot
`7f10b20ae75017b2dbc884070e03434515709a8d`; the SOTA manifest retains `main`
only as part of its historical v0, non-release workflow.

## Reproduce

Install the prediction-capable environment first:

```bash
git clone https://github.com/cheneyyu/pyccc.git
cd pyccc
uv sync --extra dev --extra docs --extra predict
```

Run the data and proteome preparation scripts for each manifest:

```bash
uv run python scripts/download_dbfree_validation_data.py \
  --manifest configs/dbfree_validation/artista_axolotl.yaml \
  --include-proteome

uv run python scripts/prepare_dbfree_validation_data.py \
  --manifest configs/dbfree_validation/artista_axolotl.yaml

uv run python scripts/prepare_target_proteome.py \
  --manifest configs/dbfree_validation/artista_axolotl.yaml

uv run python scripts/download_dbfree_validation_data.py \
  --manifest configs/dbfree_validation/sota_soybean.yaml \
  --include-proteome

uv run python scripts/prepare_dbfree_validation_data.py \
  --manifest configs/dbfree_validation/sota_soybean.yaml

uv run python scripts/prepare_target_proteome.py \
  --manifest configs/dbfree_validation/sota_soybean.yaml
```

Run final top-K spatial validation with the memory-light top-K path:

```bash
uv run python scripts/run_dbfree_spatial_validation.py \
  --manifest configs/dbfree_validation/artista_axolotl.yaml \
  --section Control_Juv \
  --section 5DPI_1 \
  --section 30DPI \
  --n-permutations 1000 \
  --top-k-only

uv run python scripts/run_dbfree_spatial_validation.py \
  --manifest configs/dbfree_validation/sota_soybean.yaml \
  --section SAM \
  --section Leaf \
  --n-permutations 1000 \
  --top-k-only

uv run python scripts/make_dbfree_spatial_validation_figure.py \
  --results-dir results/dbfree_validation

uv run python scripts/check_dbfree_validation_acceptance.py \
  --manifest configs/dbfree_validation/artista_axolotl.yaml \
  --manifest configs/dbfree_validation/sota_soybean.yaml \
  --results-dir results/dbfree_validation
```

The runner records a `prediction_stage_manifest.json` fingerprint. It refuses
to reuse a stale or unverified default `predicted_lr.tsv`; use
`--force-predict` after changing any prepared section, target FASTA, model, or
prediction parameter. Passing `--predicted-lr` is an explicit external-table
override. The legacy `--accept-unverified-predicted-lr` escape hatch must not
be used for a final acceptance run.

For CI or local smoke tests, add `--smoke-only` and use a small
`--n-permutations` value. The `--top-k-only` mode computes observed LR
summaries and top-K enrichment without writing a per-pair null distribution;
targeted tests verify that it matches the full null-distribution path on
small data. Set `compute_distance_decay: true` or
`compute_section_reproducibility: true` in `spatial_validation` when those
diagnostic source tables are needed. Set
`write_celltype_pair_summary: true` or `write_null_distribution: true` only
when those large intermediate tables are explicitly needed for audit.
`spatial_weight_max_cells` controls the stratified cell/bin sample used for
the repeated spatial kernel reductions in final top-K validation.
Distance-decay output always includes DB-free rows plus matched-random and
score-permutation control rows when those null models are configured, so the
Panel C source table does not depend on notebook-only resampling.

## Outputs

The pipeline writes:

- `results/dbfree_validation/download_manifest.tsv`
- `results/dbfree_validation/*/section_qc.tsv`
- `results/dbfree_validation/*/gene_protein_match.tsv`
- `results/dbfree_validation/*/predicted_lr.tsv`
- `results/dbfree_validation/*/prediction_summary.tsv`
- `results/dbfree_validation/*/spatial_validation_summary.tsv`
- `results/dbfree_validation/*/spatial_validation_celltype_pair_summary.tsv`
- `results/dbfree_validation/*/spatial_validation_null_distribution.tsv`
- `results/dbfree_validation/*/spatial_validation_top_k_enrichment.tsv`
- `results/dbfree_validation/*/spatial_validation_role_kernel_enrichment.tsv`
- `results/dbfree_validation/*/spatial_validation_distance_decay.tsv`
- `results/dbfree_validation/*/spatial_validation_section_reproducibility.tsv`
- `results/dbfree_validation/baseline_comparison.tsv`
- `results/dbfree_validation/baseline_topk_enrichment.tsv`
- `results/dbfree_validation/baseline_section_delta.tsv`
- `results/dbfree_validation/baseline_section_delta_summary.tsv`
- `figures/dbfree_spatial_validation_main.png`
- `figures/dbfree_spatial_validation_main.svg`
- `figures/dbfree_spatial_validation_main.pdf`
- `figures/dbfree_spatial_validation_main_legend.md`
- `figures/dbfree_spatial_validation_main_source_tables.tar.gz`
- `figures/dbfree_spatial_validation_source_tables.tar.gz`
- `results/dbfree_validation/acceptance_report.tsv`

In `--top-k-only` runs, very large diagnostic tables such as per-pair null
distributions may be header-only when their corresponding write option is
disabled. The files are still written so the source-table bundle and acceptance
report have a stable schema.

`spatial_validation_top_k_enrichment.tsv` includes a `null_model` column.
Rows are written for each individual null model plus a `pooled` summary. The
main figure and acceptance gates use `matched_random_lr` rows when available.
For compatibility with the main statistical endpoint, the table keeps legacy
columns such as `k`, `observed_mean`, `top_k_enrichment_z`, and
`top_k_empirical_pvalue`, and also writes the goal-level aliases `top_k`,
`observed_score`, `enrichment_z`, and `empirical_p`.

`baseline_section_delta.tsv` reports paired section-level effect sizes:
`delta_z = z(DB-free) - z(best non-model baseline)`, where the non-model
baseline is the best available row among role-only, ESMC-cosine, and
expression-only rankings for the same dataset, section, kernel, score type,
null model, and top-K threshold. `baseline_section_delta_summary.tsv` reports
the median delta z-score, mean delta z-score, fraction of positive sections,
and a bootstrap confidence interval across sections.

Final figure tables must not contain fixture warnings such as
`hash_embedding_backend`, `heuristic_role_model`, `heuristic_pair_ranker`, or
`default_unknown_density`.

## Acceptance Gates

`prediction.quality_gates` declares required grouped splits, baselines, and the
minimum PR-AUC delta. `pair_model_quality_gates_pass` is false if any required
split is missing/skipped or the model fails to beat any required baseline.
This gate is evaluated separately from file/checksum completeness and from the
downstream spatial endpoints.

For ARTISTA, a full validation run requires at least two of three selected main
sections to have top-500 or top-1000 DB-free enrichment z-score at least 2,
empirical p-value at most 0.05 against matched random LR, and improvement over
role-only or materially better top-K stability.

For SOTA, a feasibility run requires at least one of two organs to have
positive DB-free enrichment over matched random LR.

Gene/protein mapping gates are recorded in
`gene_protein_match_summary.tsv`: ARTISTA requires at least 60 percent of
expressed genes to map to target proteins, and SOTA requires at least
70 percent. The predicted LR table also has a separate expression-coverage
gate: at least 70 percent of unique ligand/receptor genes in `predicted_lr.tsv`
must be present in the prepared expression gene universe.

The checker also verifies that the final top-K table contains both configured
distance kernels, all configured null models, top-K thresholds, and the four
main ranking strategies: DB-free, role-only, embedding-cosine, and
expression-only. For the committed ARTISTA/SOTA manifests, final rows must use
at least 1000 permutations.

The checker requires top-K rows to carry the full plotted-result reporting
schema: dataset, species, section, technology, cell/bin count, group count,
LR-pair count, top-K, kernel, score type, observed score, null summary,
enrichment z-score, empirical p-value, seed, and permutation count. It also
requires distance-decay rows for DB-free, matched-random, and score-shuffled
controls, plus paired section-level delta summaries with bootstrap intervals.

`validation_model_card.tsv` must include non-empty embedding model name,
revision, and actual weight SHA-256, resolved role and pair model paths, model and density-prior
checksums, training resources, species/clades included in training, validation
split summary, and negative sampling strategy.

`check_dbfree_validation_acceptance.py` exits non-zero until all required
data, sequence, model, spatial, figure, and reproducibility gates pass. This is
expected during smoke tests before real target proteomes and trained models are
available. Download manifests must record source URLs, local paths, byte sizes,
SHA-256 checksums, status, and timestamps for required h5ad files and target
proteomes. The figure legend is checked for the minimum caveat content, and
every required member of the source-table tarball must be byte-identical to the
current result table. A historical archive with the same member names cannot
satisfy a newer model/result release.
