# Choose a protein sequence workflow

For a species with few annotated ligand–receptor pairs, a candidate can have
two distinct sources of support. Its protein sequences may resemble those of
a known pair, or a model trained on annotated pairs may rank it highly. Keep
these observations separate when interpreting an expression score.

| Starting material | Question | Entry point |
| --- | --- | --- |
| A curated interaction table | Which sender and receiver populations express these partners? | [Score known pairs](quickstart.md) |
| Query proteins and a directed reference table with sequences | Do both proteins match the partners of a single reference pair? | [Local BLASTP search](sequence_alignment.md) |
| An animal expression atlas with matching protein or coding sequences | Which expressed pairs does the bundled model prioritize? | [ESM C ranking](dbfree_ccc.md) |
| A candidate table, cached embeddings and a fitted pair ranker | How does a separately trained model rank this particular set? | [Score a fixed list](#score-a-fixed-list) |

## Combine ranking and reference matching

The following example assumes that the gene identifiers in `query.fa`
match `adata.var_names`. The [reference table](sequence_alignment.md)
contains full protein sequences for each partner. Install the
[prediction dependencies](installation.md) and NCBI BLAST+ first.
The model requires access to the ESM C 300M weights on first use.

```python
import pandas as pd
import pyccc as pc

proteins = pc.load_protein_fasta("query.fa")
reference = pd.read_csv("reference.tsv", sep="\t", keep_default_na=False)
matches = pc.align_lr_sequences(
    proteins.loc[proteins.selected_isoform], reference, species="axolotl"
)

scores, candidates = pc.compute_dbfree_communication(
    adata,
    groupby="cell_type",
    protein_fasta="query.fa",
    species_name="axolotl",
    species_hint="animal",
    sequence_alignment=matches,
    return_lr_table=True,
)
```

`matches.templates` retains the supporting reference records.
`matches.summary` also includes matches outside the model shortlist.
Passing `sequence_alignment` adds annotations to the selected pairs and
leaves their numerical scores unchanged. The two methods can share source
annotations, so agreement does not constitute independent validation.

## Score a fixed list

Use the following route if you already have a fitted `ProteinPairRanker`.
Its checkpoint is separate from the [bundled animal models](predictor_model_card.md).
Use only trusted model files. The pair table identifies species, ligand and
receptor genes. Embedding keys must match those identifiers.

```python
ranked = pc.score_metric_candidates(pairs, embeddings, model=ranker)
result = pc.compute_metric_communication(
    adata, "cell_type", ranked, max_pairs=500
)
```

The wrapper multiplies the expression score by the sequence prior once.
The number of retained pairs limits the search and can change the network.
Report the ranking model, the eligible proteins, the selection threshold
and the expression settings. A high model score alone does not establish
binding, molecular direction or signaling activity.
