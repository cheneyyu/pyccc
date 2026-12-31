[![pyCCC 1.0. A T cell sends two equal MIF scores to a monocyte and a B cell. Different receptor complexes account for the larger share.](docs/_static/cover.svg)](https://pyccc.readthedocs.io/en/latest/)

[Documentation](https://pyccc.readthedocs.io/en/latest/) · [Quickstart](docs/quickstart.md) · [Plot gallery](https://pyccc.readthedocs.io/en/latest/plotting_gallery.html) · [Python API](https://pyccc.readthedocs.io/en/latest/api.html) · [What changed in 1.0](CHANGELOG.md)

**pyCCC** estimates cell–cell communication from single-cell expression data.
Use an AnnData object and a ligand–receptor table, or bring in results from
CellChat or LIANA. You can select a network edge, pathway bar or bubble and
recover the individual interactions behind it.

## Install

With Python 3.10 or newer, run

```bash
python -m pip install "https://github.com/cheneyyu/pyccc/releases/download/v1.0.0/pyccc-1.0.0-py3-none-any.whl"
```

The example below runs offline after installation. See the [installation guide](docs/installation.md) for optional plotting backends, sequence models and BLAST+.

## Same score, different receptors

In the illustration above, the MIF score from T cells is **1.167** for
both monocytes and B cells. The bands show the contributions of two
receptor complexes. Reproduce the scores with six synthetic cells below or open the [Jupyter notebook](docs/_static/mif-quickstart.ipynb) to plot the contributions.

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
edge = edges.query("source == 'T' and target == 'B'").iloc[0]
rows = result.trace(edge.mark_id).rows
print(rows[["ligand", "receptor", "prob"]].round(3).to_string(index=False))
```

```text
ligand   receptor  prob
   MIF CD74_CXCR4 0.667
   MIF  CD74_CD44 0.500
```

Change the target to `'Monocyte'` and the contributions switch. The
`prob` column contains expression-based scores. Summed scores can exceed
one. See the [walkthrough](docs/quickstart.md) to save and reopen the
result with the same row identifiers.

## Choose a plot

| Ligand and receptor partners | Interactions by cell population | Spatial neighborhoods |
|:---:|:---:|:---:|
| [![Chord diagram](docs/_static/plotting/plotting_net_chord_gene.png)](https://pyccc.readthedocs.io/en/latest/plotting_gallery.html#gallery-chord) | [![Bubble plot](docs/_static/plotting/plotting_bubble.png)](https://pyccc.readthedocs.io/en/latest/plotting_gallery.html#gallery-bubble) | [![Spatial network](docs/_static/plotting/plotting_spatial_network.png)](https://pyccc.readthedocs.io/en/latest/plotting_gallery.html#gallery-spatial) |

The [gallery](https://pyccc.readthedocs.io/en/latest/plotting_gallery.html) includes the calls that generated these examples. The [trace guide](docs/traceability.md) explains how to retrieve the source rows for supported Matplotlib, plotnine and Plotly marks.

## Work with your own data

| Task | Guide |
| --- | --- |
| Score a single-cell dataset | [Prepare AnnData](docs/analysis.md) · [Choose a ligand–receptor resource](docs/lr_resources.md) |
| Inspect an existing network | [Import CellChat or LIANA results](docs/external_result_imports.md) |
| Compare samples | [Expression scales, donors and receiver ranks](docs/comparisons_v3.md) |
| Explore understudied species | [Rank pairs with ESM C](docs/dbfree_ccc.md) · [Match pairs with BLASTP](docs/sequence_alignment.md) |
| Examine spatial evidence | [Spatial enrichment and controls](docs/spatial_validation.md) |
| Analyze large datasets | [Million-cell benchmark and input preparation](docs/million_cell_scaling.md) |

Sequence ranking and alignment identify candidate pairs. Neither establishes binding or signaling activity. The [workflow guide](docs/sequence.md) explains the inputs and interpretation of each route.

## Development

```bash
git clone https://github.com/cheneyyu/pyccc.git
cd pyccc
uv sync --locked --extra dev --extra docs --extra ggplot --extra interactive
uv run --no-sync pytest -q
uv run --no-sync sphinx-build -W -b html docs docs/_build/html
```

[MIT license](LICENSE) · [Citation](CITATION.cff) · [Report an issue](https://github.com/cheneyyu/pyccc/issues)
