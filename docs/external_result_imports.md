# Importing external row-level results

pyccc can wrap an interaction-level result produced by another CCC method
without claiming that its metrics share a common statistical scale.
`ScoreSpec` declares one metric for a particular visual aggregation, while all
original upstream columns remain available with an `upstream__` prefix.

## Metric and provenance records

```python
import pyccc as pc

spec = pc.ScoreSpec(
    value_column="lr_means",
    name="lr_means",
    semantics=(
        "LIANA ligand-receptor mean-expression magnitude returned by "
        "rank_aggregate"
    ),
    higher_is_better=True,
    scale="nonnegative log-normalized-expression summary",
    auxiliary_statistics={
        "cellphone_pvals": (
            "CellPhoneDB component p-value; not a p-value for lr_means or "
            "the LIANA consensus aggregate"
        ),
        "specificity_rank": "LIANA consensus specificity rank",
        "magnitude_rank": "LIANA consensus magnitude rank",
    },
)
provenance = pc.ImportProvenance(
    upstream_method="LIANA+",
    method_version="1.7.1",
    upstream_resource="consensus",
    resource_version="bundled with LIANA 1.7.1",
    result_type="AnnData.uns['liana_res'] from rank_aggregate",
    source_artifact="liana_res.tsv.gz",
    source_sha256="...",
    parameters={
        "groupby": "cell_type",
        "expr_prop": 0.1,
        "n_perms": 100,
        "seed": 1337,
    },
    inputs={
        "anndata": {"sha256": "..."},
        "lr_table": {"sha256": "..."},
    },
)
result = pc.import_liana_results(
    adata.uns["liana_res"],
    groupby="cell_type",
    condition="LS",
    score_spec=spec,
    provenance=provenance,
)
```

The canonical `score` is an identity copy of `lr_means`; it is not converted
to `prob`. The original `lr_means`, `magnitude_rank`, `specificity_rank`,
`cellphone_pvals`, and other LIANA columns remain in
`result.interactions` as `upstream__lr_means`,
`upstream__magnitude_rank`, and so on. The selected metric's name, semantics,
orientation, scale and statistical columns are stored both in the interaction
table and under `result.metadata["external_import"]`.

When the upstream table does not expose an immutable row identifier, pyccc
creates `upstream_row_id` from the method namespace, semantic endpoint fields
and a duplicate-occurrence suffix. The column
`upstream_row_id_origin="generated_semantic_key_with_occurrence"` makes this
distinction explicit; it is not presented as an upstream-native ID.

## CellChat R interaction tables

`import_cellchat_results` accepts a long table exported from
`object@net$prob` or `subsetCommunication` and the corresponding LR metadata:

```python
prob = pd.read_csv("cellchat_r_prob.tsv", sep="\t")
lr = pd.read_csv("cellchat_lr_use.tsv", sep="\t")

spec = pc.ScoreSpec(
    value_column="prob",
    name="prob",
    semantics=(
        "CellChat computeCommunProb communication probability on its native "
        "scale; not cross-method calibrated"
    ),
    higher_is_better=True,
    scale="nonnegative",
    pvalue_column="pvalue",
)
result = pc.import_cellchat_results(
    prob,
    lr_metadata=lr,
    groupby="cell_type",
    condition="LS",
    score_spec=spec,
    provenance=cellchat_provenance,
)
```

The join retains ligand, receptor, pathway, complex/cofactor metadata and all
original CellChat columns. A missing or duplicated LR metadata key fails
closed rather than silently dropping or multiplying rows.

## Trace and archive round trip

Imported metrics use their explicit canonical name:

```python
view = result.prepare_network_edges(value="score")
mark_id = view.marks.iloc[0]["mark_id"]
selection = result.trace(mark_id)

assert selection.formula == (
    "value = sum(score) over contributing interaction rows"
)
assert selection.rows["score_name"].nunique() == 1

result.to_file("external_result.pyccc")
restored = pc.CCCResult.from_file("external_result.pyccc")
restored_selection = restored.trace(mark_id)
```

The result archive retains the upstream method/resource/version,
artifact digest, inference parameters, score definition, raw metric columns,
generated upstream row IDs, trace mapping, filters and aggregation formula.
The archive-level provenance also fingerprints the imported result artifact
and records supplied AnnData-source and LR-resource fingerprints.
The digest is an integrity check against the recorded artifact; it is not a
digital signature or an authenticity guarantee.
