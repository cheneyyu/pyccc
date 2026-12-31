# Rank candidate pairs with ESM C

For animal species without a curated interaction catalogue, pyCCC can use protein sequences to prioritize expressed pairs. Models learn from annotated interactions in other species. The resulting candidates require experimental follow-up.

Set `species_hint="animal"` for the bundled animal v1 models. See the [model card](predictor_model_card.md) for their training scope and the [sequence guide](sequence.md) to compare these rankings with local BLASTP matches.

The bundled workflow combines four steps.

```text
ESMC-300M mean-pooled protein embedding
  -> independently supervised LightGBM localization classifiers
  -> LightGBM pair ranker
  -> clade-aware LR-density prior
  -> CellChatDB-compatible predicted LR table
```

Install prediction dependencies only when needed:

```bash
python -m pip install "pyccc[ggplot,interactive,omnipath,predict] @ git+https://github.com/cheneyyu/pyccc.git@v1.0.0"
```

## Inputs

Required inputs:

- AnnData expression matrix,
- gene identifiers matching `adata.var_names` or `adata.var[gene_id_key]`,
- CDS/protein sequences in FASTA or in `adata.var`,
- trained LightGBM role-classifier and pair-ranker models, or explicit
  candidate lists.

## Sequence Preparation

The shortest path is to store sequences in `adata.var` and point
`compute_dbfree_communication(...)` at that column:

```python
adata.var["cds"] = cds_by_gene.reindex(adata.var["gene_id"]).to_numpy()

res, predicted_db = pc.compute_dbfree_communication(
    adata,
    groupby="cell_type",
    cds_sequence_key="cds",
    gene_id_key="gene_id",
    species_name="target_species",
    density_prior="auto",
    score_method="cellchat",
    return_lr_table=True,
)
```

Use `protein_sequence_key="protein_sequence"` if `adata.var` already contains
amino-acid sequences. Optional `protein_id_key` and `transcript_id_key` columns
are preserved in the generated protein table. Empty sequence cells are skipped
and reported as expression-only genes in the gene-match summary.

You can inspect the generated protein table directly:

```python
proteins = pc.protein_table_from_adata_var(
    adata,
    cds_sequence_key="cds",
    gene_id_key="gene_id",
)
```

FASTA inputs are still supported when sequence metadata lives outside AnnData:

```python
proteins = pc.load_cds_translations(
    "species.longest_cds.fa",
    gene_id_regex=r"gene=([^\s]+)",
    transcript_id_regex=r"transcript=([^\s]+)",
    select="longest",
)

match = pc.match_expression_genes(adata, proteins, gene_id_key="gene_id")
```

Protein FASTA is also supported:

```python
proteins = pc.load_protein_fasta(
    "species.protein.fa.gz",
    gene_id_regex=r"gene=([^\s]+)",
    gene_id_replacements=[(r"^SoyZH13_", "SoyZH13-")],
)
```

`match_expression_genes(...)` reports both expression-only genes and
protein-only genes without mutating `adata.var_names`. The prediction step
stores the same match table in `predicted_db.metadata["gene_match"]` and adds
match counts to `predicted_db.metadata["prediction_summary"]`. The one-step
`compute_dbfree_communication(...)` wrapper also attaches the predicted LR table
and DB-free summary under `res.metadata`.

## Embeddings and Roles

```python
emb = pc.embed_proteins_esmc(
    proteins,
    model_name=pc.ESMC_300M_MODEL_NAME,
    pooling="mean",
    cache_dir=".pyccc-cache/esmc",
)

roles = pc.predict_protein_roles(
    proteins=proteins,
    embeddings=emb,
    model=pc.DEFAULT_DBFREE_ROLE_MODEL,
)
```

The cache path includes sequence hash, model name, requested revision, pooling,
backend, truncation length, and fixture dimension. Cached ESMC metadata also
binds the vector to the resolved snapshot, weight file, and full weight SHA-256;
a weight change invalidates the cached vector instead of silently restamping it.
Hash dry-run embeddings therefore cannot overwrite real ESMC embeddings.

## Candidate Generation and Scoring

```python
candidates = pc.generate_lr_candidates_dbfree(
    adata=adata,
    proteins=proteins,
    roles=roles,
    embeddings=emb,
    gene_id_key="gene_id",
    expression_groupby="cell_type",
    expression_min_fraction=0.02,
    ligand_role_min=0.30,
    receptor_role_min=0.30,
    max_ligands=3000,
    max_receptors=3000,
    max_candidate_pairs=5_000_000,
    nearest_neighbor_pairs=0,
)

scores = pc.score_lr_candidates(
    candidate_pairs=candidates,
    embeddings=emb,
    model=pc.DEFAULT_DBFREE_PAIR_MODEL,
)
```

`model_score` is the raw pair-ranker score. `calibrated_rank_score` is the
preferred calibrated selection field and falls back to `model_score` only when
it is unavailable. The legacy
`calibrated_probability` alias is retained for compatibility, but neither field
is a biochemical interaction probability: calibration is relative to the
training run's sampled pseudo-negative distribution.

By default, candidate generation uses a role/expression cross product. Set
`nearest_neighbor_pairs` above zero to reserve part of the candidate budget for
high-cosine ligand/receptor neighbors in ESMC embedding space. These rows keep
`candidate_strategy="embedding_nearest_neighbor"` or a semicolon-separated
combined strategy after deduplication, so downstream tables preserve where each
candidate came from.

Candidate generation is vectorized and bounded; it does not create one Python
dictionary per pair. The returned frame includes a compact generation report
at `candidates.attrs["candidate_generation"]`. If the requested neighbor
reserve cannot be filled, unused capacity is filled with deterministic
cross-product rows.

With `expression_groupby="cell_type"`, expression filtering uses the maximum
detected fraction in any cell group while also retaining global and
maximum-within-group fractions in candidate provenance. This preserves a
ligand restricted to a rare group that would fail a global-frequency filter.
Without `expression_groupby`, the global fraction is used. The end-to-end
wrapper sets `expression_groupby=groupby` automatically. It is also
condition-aware: when `condition_key` and `condition` are given, candidate
generation sees only observations from that condition rather than the pooled
experiment.

Users can bypass role prediction with explicit candidates:

```python
candidates = pc.generate_lr_candidates_dbfree(
    adata,
    proteins,
    roles,
    gene_id_key="gene_id",
    ligand_candidates="known_secreted_genes.txt",
    receptor_candidates="known_surface_genes.txt",
)
```

In the end-to-end wrapper, explicit candidate lists can also bypass the role
classifier by setting `role_model=None`. This requires both ligand and
receptor candidate lists and records `explicit_candidate_role_bypass` in the
warning column:

```python
predicted_db = pc.predict_lr_dbfree(
    adata,
    protein_fasta="target.longest_protein.fa",
    gene_id_key="gene_id",
    role_model=None,
    ligand_candidates="known_secreted_genes.txt",
    receptor_candidates="known_surface_genes.txt",
    model="/path/to/validated_pair_ranker_v1",
    density_prior="auto",
)
```

## Density Thresholding

```python
density = pc.estimate_lr_density_prior(train.interactions, groupby="clade")

predicted_db = pc.build_predicted_lr_table(
    scored_pairs=scores,
    roles=roles,
    density_prior=density,
    species_hint="plant",
    min_score=0.50,
    max_pairs=50000,
)
```

The output is a normal `CellChatDB` object. It includes `model_score`,
`calibrated_rank_score`, the compatibility alias `calibrated_probability`,
`selection_score`, `density_prior`, `density_rank`, confidence,
provenance columns, ligand/receptor role scores, secreted/membrane role scores,
nearest-reference annotations, warnings, and prediction summary metadata. The
summary also records the target pair count, capped target count, achieved
density, density delta, density ratio, and `selection_score_column`.

Selection defaults to `calibrated_rank_score`; it falls back to `model_score`
only when the calibrated field is absent. `min_score`, density filling, and
sorting therefore operate on the emitted `selection_score`. This is an explicit
ranking scale under the sampled pseudo-negative distribution, not an
interaction probability.

When called directly with its compatibility defaults,
`score_lr_candidates(...)` annotates each
candidate with the nearest curated positive LR pair in the ranker feature
space: `nearest_reference_ligand`, `nearest_reference_receptor`,
`nearest_reference_lr`, `nearest_reference_species`,
`nearest_reference_resource`, `nearest_reference_pathway`, and
`nearest_reference_distance`. The primary pathway remains
`DB-free predicted`; nearest-reference pathway is interpretive provenance only.
The end-to-end predictor instead annotates only the final density-selected LR
rows, avoiding an exact nearest-reference search across millions of discarded
candidates. Set `annotate_nearest_reference=False` when this provenance is not
needed.
The `warning` column records fallback choices such as heuristic rankers,
heuristic role models, hash embeddings, or default density priors.

Check whether the selected table remains close to the prior:

```python
density_gates = pc.evaluate_predicted_lr_density_prior(
    predicted_db,
    max_fold_error=2.0,
)
print(density_gates)
print(density_gates.attrs["passed"])
```

## Communication Score and Inference

`compute_dbfree_communication(...)` defaults to `lr_score_column="auto"`.
It uses `calibrated_rank_score` when present, otherwise `model_score`, and
combines that fixed LR prior with expression evidence:

```text
communication_score = expression_score * lr_prior_score ** lr_score_power
```

The interaction table exposes `expression_score`, `lr_prior_score`, and
`communication_score`. For plotting compatibility, `prob` is set to the same
combined score. Neither `prob` nor `calibrated_rank_score` is a biochemical
interaction probability. `calibrated_rank_score` is calibrated only against
the training run's sampled pseudo-negative distribution.

The default `n_permutations=0` is score-only inference. In that mode `pvalue`
and `qvalue` are missing and `inference_status="score_only"`; do not describe
the rows as significant. `CCCResult.significant()` returns an empty table when
no finite p-values exist; inspect `res.interactions` for the untested ranking.

For tested inference, request permutations and choose an FDR family:

```python
res, predicted_db = pc.compute_dbfree_communication(
    adata,
    groupby="cell_type",
    protein_sequence_key="protein_sequence",
    condition_key="condition",
    condition="treated",
    permutation_block_key="donor",
    n_permutations=1000,
    fdr_scope="global",  # or "source_target" / "lr"
    return_lr_table=True,
)
```

`permutation_block_key` shuffles cell-group labels within each donor/sample
block. It fails when no block contains at least two cell groups, because a
within-block label-permutation null cannot then be formed. Tested rows carry
`inference_status="tested"` and Benjamini-Hochberg `qvalue`. These p/q-values
test the group-specific expression pattern conditional on the fixed LR prior;
they do not validate ligand-receptor binding.

## End-to-End Wrapper

```python
res, predicted_db = pc.compute_dbfree_communication(
    adata,
    groupby="cell_type",
    protein_sequence_key="protein_sequence",  # or cds_sequence_key="cds"
    gene_id_key="gene_id",
    species_name="target_species",
    species_hint="animal",
    density_prior="auto",
    embedding_model_name=pc.ESMC_300M_MODEL_NAME,
    embedding_batch_size=8,
    score_batch_size=50000,
    min_gene_match_fraction=0.60,
    min_score=0.50,
    max_pairs=50000,
    max_pairs_per_ligand=200,
    max_pairs_per_receptor=200,
    cache_dir=".pyccc-cache",
    score_method="cellchat",
    lr_score_column="auto",
    n_permutations=0,  # score-only; no p-value or q-value
    return_lr_table=True,
)
```

For file-based input, replace the sequence-key argument with exactly one of
`protein_fasta="target.longest_protein.fa"` or
`cds_fasta="target.longest_cds.fa"`. The four sequence sources are mutually
exclusive so the provenance stored in
`predicted_db.metadata["dbfree_model_stack"]["sequence_source"]` remains
unambiguous.

If you want to inspect or export the LR table before communication, call
`predict_lr_dbfree(...)` directly and pass the returned table to
`compute_communication(...)`. Communication itself remains deterministic; it
does not infer LR pairs silently.

`predict_lr_dbfree(...)` forwards density-threshold parameters to
`build_predicted_lr_table(...)`, including `min_score`, `max_pairs`,
`max_pairs_per_ligand`, `max_pairs_per_receptor`, and
`allow_low_score_density_fill`.

The wrapper also records expression/protein ID coverage in metadata:
`n_expression_genes`, `n_protein_genes`, `n_matched_genes`,
`n_expression_only_genes`, and `n_protein_only_genes`. If either unmatched
set is non-empty, the predicted LR table warning column records
`unmatched_expression_genes` or `unmatched_protein_genes`.
Invalid translations and proteins with internal stops are excluded before the
embedding step and reported with `invalid_protein_sequences_excluded`. Only
proteins matching the selected expression gene universe are embedded.

Candidate expression filtering uses the same `layer` or `raw.X` selected for
communication and the maximum expression fraction within any `groupby` group.
Repeated `gene_id_key` values are collapsed using expression in any matching
feature, so duplicate identifiers cannot multiply candidate rows. When one
condition is requested, the wrapper subsets to that condition before candidate
generation and records `dbfree_candidate_condition`.

By default the wrapper assumes the intended execution stack: ESMC-300M
mean-pooled embeddings, independently supervised LightGBM localization
classifiers, a trained LightGBM pair ranker, and a clade-aware density prior.
The validated v1 stack name is
`esmc300m_independent_localization_lgbm_pair_ranker_clade_density_v1` and is
propagated from the pair card. The universal role and pair models are
retained in `pyccc.models` as explicit v0 reproducibility aliases. The
`pc.DEFAULT_DBFREE_ROLE_MODEL` and `pc.DEFAULT_DBFREE_PAIR_MODEL` constants now
resolve to the validated animal v1 artifacts. That default does not infer a
domain: callers must still pass `species_hint="animal"`.
Fixture-only hash embeddings, heuristic role/ranker models, or scalar density
priors require `allow_fixture_models=True`; use that only for tests or dry runs.

The bundled v0 artifacts predate species-scoped training identities and do not
clear every required leave-species/resource/family baseline gate. They remain
explicit historical aliases, and the spatial acceptance checker treats any
attempted skipped or failed split as a failed model gate.
The v0 `secreted_like` and `membrane_like` training labels are LR endpoint
proxies rather than independent localization assays; output records
`role_localization_labels_are_endpoint_proxies` so those columns are not
mistaken for SignalP or transmembrane-domain evidence.
The v1 localization protocol instead requires reviewed external localization
evidence, treats absent evidence as unknown, and validates by species and
MMseqs operational homology family before it can emit a runtime model.

With `density_prior="auto"`, `predict_lr_dbfree(...)` first looks for
`density_prior.tsv` in the LR ranker model directory and uses the row matching
`species_hint` by `clade`. Production mode requires an explicit, non-`unknown`
hint supported by both model cards and exactly one finite `(0, 1]` density row;
missing or out-of-domain hints fail before embedding. Median/default fallback
is limited to direct low-level or `allow_fixture_models=True` use and is not a
production prediction path.

## Spatial Validation Semantics

Contact and exponential spatial kernels exclude the diagonal contribution from
each cell to itself. Same-group weights therefore use
`n_group * (n_group - 1)` ordered distinct-cell pairs; a singleton group has
zero same-group spatial weight. Communication between two distinct cells in
the same annotated group remains allowed. Spatial enrichment is plausibility
evidence after model acceptance, not biochemical LR validation and not a way to
override a failed model gate.

## Limitations

- "DB-free" means no curated LR database is needed for the target species; the
  predictor itself is trained from curated resources in other species.
- Do not interpret candidate rows as validated LR biology.
- Do not invent curated pathway labels; predicted rows use
  `pathway = "DB-free predicted"`.
- Require all configured leave-species/resource/family quality gates to pass
  before a model-performance claim; a skipped split is not a pass.
- Use spatial validation as plausibility evidence only.
