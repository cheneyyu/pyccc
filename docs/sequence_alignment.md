(match-candidate-pairs-to-reference-interactions)=
# Match both partners with BLASTP

A pair has reference support when its ligand and receptor match
the corresponding proteins in the **same directed record**. In the
example below L1 always matches the ligand in record A. Only R1 also
matches the receptor in A.

![Three BLASTP outcomes. L1 and R1 match record A. R2 matches a different record. R3 has no receptor hit.](_static/sequence/alignment.svg)

## Run the example

{download}`Download the synthetic proteins, reference table and script <_static/sequence-example/example.zip>`.
Extract the archive and run these commands in that directory with
pyCCC and NCBI BLAST+ installed. The example runs offline.

```bash
blastp -version
makeblastdb -version
python run_example.py
```

The script adds alignment annotations to three pairs and checks that
the original scores and row order are unchanged.

## Prepare the inputs

Use one query species per run. In `query.fa`, `load_protein_fasta` reads
the gene ID from `gene=` or falls back to the first identifier in the header.
By default it prefers a valid translation and then the longest protein per
gene. If you already selected isoforms, supply a DataFrame with `gene_id`
and `protein_sequence` instead. Gene IDs are case-sensitive.

The tab-separated file `reference.tsv` needs these columns.

| Columns | Required content |
| --- | --- |
| `pair_id`, `species` | Unique record ID and reference species |
| `ligand_gene`, `receptor_gene` | Ordered gene IDs in that species |
| `ligand_sequence`, `receptor_sequence` | Ungapped amino acid sequences, one consistent sequence per species and gene |
| `support_resources` | One or more source names separated by semicolons |
| `directed`, `interaction_entity_class` | `true` and `protein_pair`, respectively |

Use full-length proteins when possible. Keep multisubunit complexes separate.
Matching one subunit cannot establish support for an entire complex.

## Retrieve candidate pairs

Set `species` to the name of your query species. For the downloaded
example, use `"synthetic_query"` in place of `"axolotl"`.

```python
import pandas as pd
import pyccc as pc

proteins = pc.load_protein_fasta("query.fa")
reference = pd.read_csv("reference.tsv", sep="\t", dtype=str, keep_default_na=False)
evidence = pc.align_lr_sequences(proteins, reference, species="axolotl")
print(evidence.summary[["ligand_gene", "receptor_gene", "lr_n_templates"]].head())
evidence.summary.to_csv("candidates.tsv", sep="\t", index=False)
evidence.templates.to_csv("templates.tsv", sep="\t", index=False)
```

Each row of `summary` is an ordered query pair. The `templates` table keeps
every supporting reference record. Use `evidence.hits` to inspect individual
protein alignments and `evidence.metadata` for the BLAST version and cutoffs.

## Annotate a ranking

For a TSV with columns `ligand` and `receptor` in the query gene ID namespace,
run the following block after the retrieval step. If a `species` column is
present, it must match the query species.

```python
pairs = pd.read_csv("ranked.tsv", sep="\t", dtype={"ligand": str, "receptor": str},
                    keep_default_na=False)
annotated = evidence.annotate(pairs, ligand_col="ligand", receptor_col="receptor")
print(annotated["lr_sequence_status"].value_counts())
annotated.to_csv("annotated.tsv", sep="\t", index=False)
```

Annotation preserves row order, duplicate pairs and numerical scores. With
`predict_lr_dbfree` or `compute_dbfree_communication`, pass
`sequence_alignment=evidence` and the matching `species_name` to annotate
selected pairs. For `score_metric_candidates`, call `evidence.annotate` on
the resulting table. Adding columns changes the row content hashes. The
biological keys remain the same.

| `lr_sequence_status` | Interpretation |
| --- | --- |
| `aligned_pair` | Both query proteins match the same directed reference record. |
| `both_unlinked` | Both proteins have hits in their assigned roles but no shared record. |
| `one_role` | Only one protein has a hit in the requested role. |
| `neither_role` | Neither protein has a hit in the requested role. |
| `missing_sequence` | At least one gene is absent from the query sequence set. |

`lr_in_catalog` checks exact ordered gene IDs and species, independently of
alignment. `lr_reverse_match` reports support for the opposite orientation
separately. An alignment alone cannot establish orthology, binding or the
direction of signaling.

## How matching works

By default, each endpoint must pass all three cutoffs on a single local
alignment. Identity must be at least 30% of aligned columns, including gaps.
Coverage must reach 70% of both query and subject lengths. The E-value must
be at most 1e-5. Set `min_identity` and `min_coverage` as percentages and
`max_evalue` as a number. One query gene cannot fill both positions of a
reference record with two distinct genes.

The endpoint score is identity times the smaller coverage, expressed as
fractions. The lower endpoint score gives the pair’s `lr_alignment_score`.
Within a query pair, the representative record is chosen by exact same-species
IDs first, then by unique highest bit scores at both endpoints, then by
alignment score and finally by reference pair ID.

- `lr_ref_resources` lists sources for the representative record.
  `lr_all_resources` pools sources across records. Sources may share observations.
- `lr_both_best` indicates that at least one record has unique highest bit
  scores at both endpoints among passing proteins in its species. This is
  a one-way query-to-reference comparison.
- If the reference includes a boolean `fit_overlap` column, `lr_best_unseen`
  indicates at least one such record outside the supplied fit set. That
  record can differ from the representative. Without overlap information,
  training status remains unknown.
