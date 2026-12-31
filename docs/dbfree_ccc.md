# Rank ligand–receptor pairs with ESM C

For an animal species without a curated interaction table, pyCCC uses
ESM C 300M to represent each protein as a vector. It first estimates
which proteins could be secreted or located at the cell surface. It
then scores **pairs** of expressed proteins using both vectors and their
predicted roles.

![Protein localization and expression identify candidates. The pair model ranks them, then cutoffs and density limits select the list.](_static/sequence/ranking.svg)

The animal v1 models learned from human and mouse data. The target
species needs matching sequences and expression data. You can inspect
the [held-out evaluations](predictor_model_card.md) before applying
these models to a new species.

## Prepare the inputs

Install the prediction dependencies. The first embedding run also
requires access to the ESM C weights.

```bash
python -m pip install "pyccc[predict] @ git+https://github.com/cheneyyu/pyccc.git@v1.0.0"
```

Use an AnnData object with nonnegative expression values and cell labels
in `adata.obs["cell_type"]`. Choose **one** sequence source.

| Location | Argument |
| --- | --- |
| Protein FASTA | `protein_fasta="query.fa"` |
| Coding DNA FASTA | `cds_fasta="query_cds.fa"` |
| Protein column in `adata.var` | `protein_sequence_key="protein_sequence"` |
| Coding DNA column in `adata.var` | `cds_sequence_key="cds"` |

## Rank pairs and score cell populations

This example assumes that the FASTA gene IDs match `adata.var_names`.
For IDs stored in another column, set `gene_id_key`. The bundled
models require an explicit animal species hint.

```python
import pyccc as pc

result, selected = pc.compute_dbfree_communication(
    adata,
    groupby="cell_type",
    protein_fasta="query.fa",
    species_name="axolotl",
    species_hint="animal",
    cache_dir=".pyccc-cache",
    return_lr_table=True,
)
print(selected.metadata["gene_match_summary"])
print(selected.interactions[["ligand", "receptor", "selection_score"]].head())
```

Check how many expression genes matched a protein before interpreting
an absent pair. A gene can pass the detection filter in a single cell
population, even if it is rare in the sample as a whole.

## Inspect the two scores

```python
columns = ["source", "target", "ligand", "receptor",
           "expression_score", "lr_prior_score", "communication_score"]
print(result.interactions[columns].head())
```

`selected.interactions` has one row per retained pair.
`result.interactions` distinguishes the sender and receiver populations.
By default, the pair prior weights the [expression score](sequence.md#weight-a-communication-score).
The plotting column `prob` holds this product. A high value prioritizes
a candidate for follow-up without establishing binding or signaling.

## Further analysis

- [Inspect the pair table before scoring](dbfree_architecture.md), change selection thresholds or request within-donor permutations. The default run does not test significance.
- [Attach BLASTP matches](sequence.md#combine-ranking-and-reference-matching) to check for a shared reference interaction.
- [Evaluate spatial enrichment](dbfree_validation.md) to compare nearby cells with matched controls.
