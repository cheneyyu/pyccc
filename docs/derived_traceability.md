# Trace a difference between conditions

A condition contrast records the contributions from both input results.
A signaling-role point records each interaction in which a cell group
acts as sender or receiver. In both cases, `selection.rows` contains the
source records and `selection.contributions` describes how they enter
the calculation.

## Two-parent condition contrast

### 1. Define the two input results

The following synthetic example uses two interactions in the same pathway.
Fibroblasts send one signal to myeloid cells and another to fibroblasts.
For experimental data, first check that the scores in both results use
a [common expression scale](comparisons_v3.md).

```python
import pandas as pd
import pyccc as pc

def make_result(condition, scores):
    rows = pd.DataFrame({
        "source": ["fibroblast", "fibroblast"],
        "target": ["myeloid", "fibroblast"],
        "ligand": ["L1", "L2"],
        "receptor": ["R1", "R2"],
        "pathway": ["P1", "P1"],
        "prob": scores,
    })
    return pc.CCCResult(
        interactions=rows, groupby="cell_type",
        groups=["fibroblast", "myeloid"], condition=condition,
    )

treated = make_result("treated", [2.0, 1.0])
control = make_result("control", [1.0, 0.25])
```

### 2. Inspect a difference by sender and receiver

`prepare_condition_contrast()` sums the selected score within each group
of rows defined by `by`. It subtracts the second result's sum from the
first. A group present in only one input contributes zero on the missing
side. Check group coverage before interpreting a difference.

```python
contrast = pc.prepare_condition_contrast(
    treated, control, label_a="treated", label_b="control",
    value="prob", by=("source", "target"),
)
edge = contrast.marks.query("source == 'fibroblast' and target == 'myeloid'").iloc[0]
selection = contrast.trace(edge["mark_id"])
print(edge[["value_a", "value_b", "delta"]].to_dict())
print(selection.contributions[["role", "coefficient"]].to_string(index=False))
```

For the fibroblast to myeloid edge, the treated score is 2.0 and the
control score is 1.0. The difference is +1.0. The fibroblast to fibroblast
interaction belongs to a separate group and does not enter this difference.

| Field in `selection.contributions` | Meaning |
| --- | --- |
| `parent_id` | Identifies the input result and its role in the comparison. |
| `upstream_row_instance_id` | Identifies the original interaction row within that result. |
| `role` | `condition_a` for treated and `condition_b` for control. |
| `coefficient` | +1 for a treated row and −1 for a control row. |

`selection.transformation` records selection and aggregation separately
for each input, followed by subtraction. The `DerivedTraceResult` stores
copies of the selected rows and the fingerprints of both input results.
Save it to repeat the lookup without reopening the two original analyses.

```python
axis = pc.plot_condition_contrast(contrast)
contrast.to_file("contrast.pyccc")
restored = pc.DerivedTraceResult.from_file("contrast.pyccc")
recovered = restored.trace(edge["mark_id"])
assert recovered.rows.equals(selection.rows)
```

## Signaling-role points

Use the treated result to examine outgoing and incoming scores for the
same pathway. `prepare_signaling_roles()` creates one point for each
cell group and pathway represented in the selected rows.

```python
view = pc.prepare_signaling_roles(treated)
axis = pc.plot_signaling_roles(treated, view)
point = view.marks.query("group == 'fibroblast' and pathway == 'P1'").iloc[0]
selection = treated.trace(point["mark_id"])
print(point[["outgoing", "incoming", "total"]].to_dict())
assert len(selection.rows) == 2
assert len(selection.contributions) == 3
```

Fibroblasts send both interactions, so their outgoing score is 2.0 + 1.0 = 3.0.
They also receive the autocrine interaction, giving an incoming score of 1.0.
The total of 4.0 includes that interaction in both roles.
Use `selection.rows` to count distinct row instances and
`selection.contributions` to reproduce the role totals.

Both plotting functions associate the mark ID with the corresponding
Matplotlib bar or point. For PDF or SVG export, see
[static figure lookup](traceability.md#static-svg-pdf-and-report-locators).

(explicit-visual-surface-boundary)=
## Supported plots and limitations

`pc.traceability_coverage_matrix()` lists the available mappings.
Network edges, pathway bars, ligand–receptor bubbles, condition contrasts
and signaling-role points support lookup of the contributing interaction rows.

| Plot or output | Limit of the recorded information |
| --- | --- |
| Heatmap | Prepared values are available. Normalization denominators are omitted. |
| Spatial plot | The mapping does not record how coordinates, graph edges or distances were derived. |
| Report | Registered marks can be located by page and panel. Transformations applied to the full report are omitted. |
| Signaling pattern or river plot | The mapping does not cover matrix factorization or flow calculations. |

The [complete example](https://github.com/cheneyyu/pyccc/blob/v1.0.0/examples/derived_trace_views.py)
saves both plots and their associated result archives.
