# Trace a MIF score to its receptor complexes

Two receiver populations can have the same pathway score for different reasons.
In this six-cell example, T cells express MIF, and monocytes and B cells express
CD74 with different amounts of CD44 and CXCR4. The values are synthetic.
After [installing pyCCC](installation.md), run the three blocks in order.
They work offline with the base package.

{download}`Download the Jupyter notebook <_static/mif-quickstart.ipynb>` to plot
the two edges and compare the receptor contributions side by side.

## Score two receptor complexes

Each row is a cell. The underscore joins required receptor subunits.
The two rows of `lr` represent alternative complexes for the same ligand.

```python
import numpy as np
import pandas as pd
from anndata import AnnData
import pyccc as pc

adata = AnnData(np.array([[4, 0, 0, 0], [0, 4, 4, 1], [0, 4, 1, 4]] * 2, dtype=float))
adata.var_names = ["MIF", "CD74", "CD44", "CXCR4"]
adata.obs["cell_type"] = ["T", "Monocyte", "B"] * 2
lr = pd.DataFrame({
    "ligand": "MIF",
    "receptor": ["CD74_CD44", "CD74_CXCR4"],
    "pathway": "MIF",
})

result = pc.compute_communication(adata, "cell_type", lr, score_method="cellchat")
edges = result.prepare_network_edges(pathway="MIF").marks
print(edges[["source", "target", "value"]].round(3).to_string(index=False))
```

```text
source   target  value
     T        B  1.167
     T Monocyte  1.167
```

## Inspect the T cell to B cell edge

Select the edge by its cell labels. Its `mark_id` links the total to the
interaction rows used to calculate it.

```python
edge = edges.query("source == 'T' and target == 'B'").iloc[0]
rows = result.trace(edge.mark_id).rows
print(rows[["ligand", "receptor", "prob"]].round(3).to_string(index=False))
assert np.isclose(rows["prob"].sum(), edge.value)
```

```text
ligand   receptor  prob
   MIF CD74_CXCR4 0.667
   MIF  CD74_CD44 0.500
```

CD74–CXCR4 contributes the larger score in B cells. Change the target to
`'Monocyte'` to see the contributions switch. The `prob` column holds
expression scores. Their sum can exceed one. This example runs no
permutations and makes no claim about receptor binding or activation.

## Save and reopen the analysis

```python
rows.to_csv("mif_pairs.csv", index=False)
result.to_file("mif.pyccc")
saved = pc.CCCResult.from_file("mif.pyccc")
assert saved.trace(edge.mark_id).rows.equals(rows)
```

The CSV contains the selected edge’s rows. The archive preserves the full
result and its registered network view. With your own data, use nonnegative
expression values and match the gene symbols in the interaction table to
`adata.var_names` or set `gene_symbols_key` to a column of `adata.var`.
See [comparing conditions](comparisons_v3.md) for a common expression scale.
