# Cell–cell communication with pyCCC

pyCCC estimates communication between cell populations in an AnnData
object. It accepts curated ligand–receptor pairs or ranks candidate pairs
from protein sequences with ESM C. Each network edge can be traced to the interactions
that contribute to its score.

![ESM C ranks candidate pairs from protein sequences. Cell population scores combine these ranks with expression. BLASTP adds reference annotations.](_static/sequence/overview.svg)

## Getting started

Install the [Python 3.10+ package](installation.md) and run the
[six-cell example](quickstart.md) without downloading a dataset.
For an annotated expression matrix and an interaction table, the basic
analysis takes three steps.

```python
import pyccc as pc

pairs = pc.load_lr_table("pairs.tsv")
result = pc.compute_communication(adata, "cell_type", pairs)
edges = result.prepare_network_edges().marks
```

## Protein sequence analysis

With few curated pairs for a species, the first decision is which
proteins to include in the network. The [sequence workflow](sequence.md)
separates three steps.

- [Rank pairs with ESM C](dbfree_ccc.md) using protein sequences and expression in the sampled cell populations.
- [Inspect the effect of a pair score](sequence.md#weight-a-communication-score) on the relative contributions of two receptors.
- [Match both partners with BLASTP](sequence_alignment.md) to identify support from a shared reference interaction.

## Working with results

[Import CellChat or LIANA tables](external_result_imports.md),
[compare conditions](comparisons_v3.md) or
[examine spatial enrichment](spatial_validation.md).
The [plot gallery](plotting_gallery.md) includes the code for each figure.
For a selected network edge, use the [tracing tutorial](traceability.md)
to recover the original rows.

```{toctree}
:hidden:
:maxdepth: 1
:caption: Getting started

Installation <installation>
First analysis <quickstart>
AnnData input <analysis>
Interaction resources <lr_resources>
CellChat and LIANA import <external_result_imports>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Protein sequences

Workflow overview <sequence>
ESM C pair ranking <dbfree_ccc>
BLASTP matching <sequence_alignment>
Ranking parameters <dbfree_architecture>
Model evaluation <predictor_model_card>
Spatial evaluation <dbfree_validation>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Analysis and visualization

Plot gallery <plotting_gallery>
Trace a network <traceability>
Trace a comparison <derived_traceability>
Compare conditions <comparisons_v3>
Spatial analysis <spatial_validation>
Million-cell benchmark <million_cell_scaling>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Reference

Python API <api>
CellChat plot equivalents <cellchat_visual_coverage>
Reproduce examples <reproducibility>
Training resources <lr_resource_training>
Animal model training <dbfree_v1_training>
```
