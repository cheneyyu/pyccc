# pyCCC

[Documentation](https://pyccc.readthedocs.io/en/latest/) · [Protein sequences](https://pyccc.readthedocs.io/en/latest/sequence.html) · [Quickstart](https://pyccc.readthedocs.io/en/latest/quickstart.html) · [Gallery](https://pyccc.readthedocs.io/en/latest/plotting_gallery.html) · [API reference](https://pyccc.readthedocs.io/en/latest/api.html) · [Release 1.0](https://github.com/cheneyyu/pyccc/releases/tag/v1.0.0)

pyCCC estimates cell–cell communication from single-cell expression data in
AnnData. It can score curated ligand–receptor pairs or **rank candidate pairs
from protein sequences** when a species lacks an interaction catalogue.
Each network edge can be traced to its molecular pairs and the cell populations
that express them.

![ESM C embeddings inform pair ranking. BLASTP can annotate the selected pairs. AnnData provides expression for cell population scores.](docs/_static/sequence/overview.svg)

## Installation

Use Python 3.10 or later. The [installation guide](https://pyccc.readthedocs.io/en/latest/installation.html) lists optional dependencies.

```bash
python -m pip install "https://github.com/cheneyyu/pyccc/releases/download/v1.0.0/pyccc-1.0.0-py3-none-any.whl"
```

## Predict ligand–receptor pairs from protein sequences

For an animal species, start with expression data and a protein FASTA file
or coding sequences. The bundled models use frozen ESM C 300M embeddings
to estimate protein localization and rank expressed ligand–receptor pairs.
The ranker learns from curated human and mouse interactions. It does not
require an interaction catalogue for the target species.

The example requires the [prediction dependencies](https://pyccc.readthedocs.io/en/latest/dbfree_ccc.html#prepare-the-inputs), access to the ESM C weights and matching gene identifiers in `query.fa` and `adata.var_names`.

```python
import pyccc as pc

result, selected = pc.compute_dbfree_communication(
    adata, groupby="cell_type", protein_fasta="query.fa",
    species_name="axolotl", species_hint="animal", return_lr_table=True,
)
print(selected.metadata["gene_match_summary"])
print(selected.interactions[["ligand", "receptor", "selection_score"]].head())
```

The predicted pair score serves as a prior. For each sender and receiver,
pyCCC retains the expression score, the prior and their product. In the
[four-cell example](docs/_static/sequence/weighting.py) below, L1–R1 has
higher expression support, but L1–R2 has the higher weighted score.
The priors are assigned for illustration. This example runs with the base package.

![Two synthetic pairs. The prior changes which receptor contributes more to the communication score.](docs/_static/sequence/weighting.svg)

| Analysis | What it tells you |
| --- | --- |
| [ESM C ranking](https://pyccc.readthedocs.io/en/latest/dbfree_ccc.html) | Which expressed pairs pass the localization, score and density filters of the bundled LightGBM models. |
| [Residual ensemble](https://pyccc.readthedocs.io/en/latest/sequence.html#score-a-fixed-list) | How to score a fixed list with a separately fitted model and keep compatibility separate from annotation direction. |
| [BLASTP matching](https://pyccc.readthedocs.io/en/latest/sequence_alignment.html) | Whether both proteins match the corresponding partners of one reference interaction. Alignment annotations leave scores unchanged. |
| [Model evaluation](https://pyccc.readthedocs.io/en/latest/predictor_model_card.html) | How the bundled ranker compares with embedding cosine similarity on held-out species, resources and protein families. |

The [BLASTP example](https://raw.githubusercontent.com/cheneyyu/pyccc/main/docs/_static/sequence-example/example.zip) includes
synthetic proteins and two reference interactions. It runs offline with
NCBI BLAST+ installed. Sequence compatibility and alignment support
prioritize candidates for follow-up. Neither establishes binding or
signaling activity.

## Trace scores for known interactions

In the [six-cell notebook](docs/_static/mif-quickstart.ipynb), T cells
have the same MIF score towards B cells and monocytes. The receptor
complex contributing most to the score differs between receivers.

<details>
<summary>Run the example with the base package</summary>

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

</details>

## Plotting

| Ligand and receptor partners | Interactions by cell population | Spatial neighborhoods |
|:---:|:---:|:---:|
| [![Chord diagram](docs/_static/plotting/plotting_net_chord_gene.png)](https://pyccc.readthedocs.io/en/latest/plotting_gallery.html#gallery-chord) | [![Bubble plot](docs/_static/plotting/plotting_bubble.png)](https://pyccc.readthedocs.io/en/latest/plotting_gallery.html#gallery-bubble) | [![Spatial network](docs/_static/plotting/plotting_spatial_network.png)](https://pyccc.readthedocs.io/en/latest/plotting_gallery.html#gallery-spatial) |

The [gallery](https://pyccc.readthedocs.io/en/latest/plotting_gallery.html) includes the calls that generated these examples. The [trace guide](docs/traceability.md) explains how to retrieve the source rows for supported Matplotlib, plotnine and Plotly marks.

## Analysis guides

| Task | Guide |
| --- | --- |
| Score a single-cell dataset | [Prepare AnnData](docs/analysis.md) · [Choose a ligand–receptor resource](docs/lr_resources.md) |
| Inspect an existing network | [Import CellChat or LIANA results](docs/external_result_imports.md) |
| Compare samples | [Expression scales, donors and receiver ranks](docs/comparisons_v3.md) |
| Explore understudied species | [Rank pairs with ESM C](docs/dbfree_ccc.md) · [Match pairs with BLASTP](docs/sequence_alignment.md) |
| Examine spatial evidence | [Spatial enrichment and controls](docs/spatial_validation.md) |
| Analyze large datasets | [Million-cell benchmark and input preparation](docs/million_cell_scaling.md) |

## Development

```bash
git clone https://github.com/cheneyyu/pyccc.git
cd pyccc
uv sync --locked --extra dev --extra docs --extra ggplot --extra interactive
uv run --no-sync pytest -q
uv run --no-sync sphinx-build -W -b html docs docs/_build/html
```

[MIT license](LICENSE) · [Citation](CITATION.cff) · [Report an issue](https://github.com/cheneyyu/pyccc/issues)
