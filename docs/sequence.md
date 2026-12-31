(choose-a-protein-sequence-workflow)=
# From protein sequences to communication scores

When a species lacks a curated ligand–receptor catalogue, pyCCC can
propose pairs from its protein sequences. A sequence score belongs to
a molecular pair. The expression score for that pair can differ between
cell populations.

![Protein sequences feed the ESM C ranker. A separate BLASTP search can annotate the pairs. Cell populations contribute expression.](_static/sequence/overview.svg)

| Available inputs | Analysis | Output |
| --- | --- | --- |
| Animal proteins or coding sequences and AnnData | [ESM C ranking](dbfree_ccc.md) | Selected pairs and cell population scores |
| Query proteins and sequences of both partners in known pairs | [BLASTP matching](sequence_alignment.md) | Matching reference records |
| A fixed list of pairs, embeddings and a fitted ranker | [Score a fixed list](#score-a-fixed-list) | Compatibility scores for those pairs |

If you already have a curated table, [score it directly](analysis.md).
Neither sequence analysis is required.

## Weight a communication score

For a given sender and receiver, pyCCC multiplies the expression score
by the pair prior once at the default exponent. In this synthetic example,
L1–R1 has stronger expression support. L1–R2 has a larger prior, so its
weighted score is higher.

![Expression 0.667 times prior 0.4 gives 0.267 for L1–R1. Expression 0.500 times 0.8 gives 0.400 for L1–R2.](_static/sequence/weighting.svg)

{download}`Run the four-cell example <_static/sequence/weighting.py>` with
the base package. The two priors are assigned by hand to isolate the
effect of weighting. The script computes the expression and communication
scores without downloading model weights.

## Combine ranking and reference matching

For an animal dataset, match the gene IDs in `query.fa` to
`adata.var_names`. Prepare a [directed reference table](sequence_alignment.md#prepare-the-inputs)
and install the [prediction dependencies and BLAST+](installation.md).
Use the same query species in both calls.

```python
import pandas as pd
import pyccc as pc

proteins = pc.load_protein_fasta("query.fa")
reference = pd.read_csv("reference.tsv", sep="\t", dtype=str, keep_default_na=False)
matches = pc.align_lr_sequences(
    proteins.loc[proteins.selected_isoform], reference, species="axolotl"
)
result, selected = pc.compute_dbfree_communication(
    adata, groupby="cell_type", protein_fasta="query.fa",
    species_name="axolotl", species_hint="animal",
    sequence_alignment=matches, return_lr_table=True,
)
print(selected.interactions["lr_sequence_status"].value_counts())
```

`matches.templates` lists the supporting records. Passing
`sequence_alignment` annotates the selected pairs without changing
their scores. A reference database may overlap with the training data,
so the two sources of support can be related.

## Score a fixed list

Use a fitted `ProteinPairRanker` if you already have a candidate list.
The symmetric residual ensemble (`sym_ensemble`) combines four networks
by averaging their compatibility logits. A sigmoid converts the mean
to a ranking score. Optional calibration uses held-out logits.

![The mean logit from four residual networks gives a pair score. An independent logistic model can score direction.](_static/sequence/ensemble.svg)

Swapping the proteins leaves symmetric compatibility unchanged.
With `independent_direction=True`, a separate logistic model uses the
difference between standardized protein vectors to estimate which
partner is annotated as the ligand.

This route requires your own fitted model or a trusted checkpoint.
The [bundled animal v1 models](predictor_model_card.md) use LightGBM
and have separate evaluation results.

| Input | Required columns |
| --- | --- |
| `pairs` | `species`, `ligand_gene`, `receptor_gene` |
| `embeddings` | `species`, `gene_id`, `embedding` with one vector per protein identifier |

```python
import pyccc as pc

ranked = pc.score_metric_candidates(pairs, embeddings, model=ranker)
print(ranked[["ligand", "receptor", "model_score", "direction_score"]].head())
result = pc.compute_metric_communication(
    adata, "cell_type", ranked, max_pairs=500
)
```

Here `model_score` supplies the prior. The optional direction and
localization scores remain separate. Neither direction nor binding
can be established from a compatibility score alone.
