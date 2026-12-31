# Score your own AnnData object

Start with one sample and a small [ligand–receptor table](lr_resources.md).
The three inputs that determine which pairs pyCCC can score are the
expression matrix, the cell labels and the gene identifiers.

## Check the expression matrix

Choose a nonnegative expression matrix with comparable units across cells.
For raw UMI counts, normalize each cell using its full library size before
subsetting genes. Skip this transformation if the input already contains
log-normalized expression.

```python
import scanpy as sc
import pyccc as pc

adata = sc.read_h5ad("sample.h5ad")
print(adata.obs["cell_type"].value_counts())
print(adata.var_names[:5])
```

The following block assumes that `adata.X` contains raw counts. It
writes the transformed values to a separate layer.

```python
normalized = sc.pp.normalize_total(adata, target_sum=10_000, inplace=False)
adata.layers["logcounts"] = sc.pp.log1p(normalized["X"], copy=True)
```

## Match the genes and score the pairs

For a human sample with gene symbols in `adata.var_names`, load the
secreted signaling records from CellChatDB. The loader needs network
access on first use. You can also supply a local table, as in the
[offline example](quickstart.md).

```python
db = pc.load_cellchatdb("human", category="Secreted Signaling")
result = pc.compute_communication(
    adata,
    groupby="cell_type",
    lr_table=db,
    layer="logcounts",
    score_method="cellchat",
    aggregate="tri_mean",
)
print(result.interactions[["source", "target", "ligand", "receptor", "prob"]].head())
```

If `var_names` contains Ensembl IDs, supply a matching column such as
`gene_symbols_key="gene_symbols"`. Check the species, capitalization and
subunit identifiers if expected interactions are absent. For a receptor
complex, a missing subunit can exclude the entire interaction.

## Inspect and save the result

```python
import pyccc.plotting as cp

ax = cp.net_circle(result)
ax.figure.savefig("network.svg", bbox_inches="tight")
result.to_file("sample.pyccc")
```

The SVG is a static view. Use the [trace guide](traceability.md) for
interactive selections and figure sidecars. The [plot gallery](plotting_gallery.md)
shows other views of the same interaction table.

## Choose settings for the comparison

- **Expression summary.** The trimean gives little weight to rare expression.
  Examine detection rates if several groups tie at zero.
- **Permutation tests.** The default `n_permutations=0` gives scores only.
  Set `n_permutations` and `random_state` explicitly when estimating
  permutation p-values. Specify blocks if the design requires them.
- **Cell populations.** Match the populations included in a comparison
  and record any that are absent. Follow the [comparison guide](comparisons_v3.md)
  to distinguish expression scaling from a change in receiver composition.
