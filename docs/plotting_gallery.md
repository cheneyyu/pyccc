# Plotting gallery

Follow a signal from a cell population to a ligand–receptor pair. These plots use the same 100 simulated cells across two conditions. Select a plot to open the full-size image.

:::{container} pyccc-gallery-jump
[Networks](#gallery-network) · [Pathways](#gallery-chord) · [Interactions](#gallery-bubble) · [Conditions](#gallery-compare) · [Spatial scores](#gallery-spatial)

[Run the examples](#gallery-setup) · [Interactive plots and exports](#gallery-export) · [Function index](#gallery-index)
:::

(gallery-network)=
## Map senders and receivers

::::{container} pyccc-gallery-grid

:::{container} pyccc-gallery-item

```{image} _static/plotting/plotting_net_circle.png
:width: 100%
:alt: Directed network linking five cell populations in the treated sample.
```

**Network overview**

Follow the arrows from each sender. Thicker arrows indicate higher total scores across all ligand–receptor pairs.

```python
cp.net_circle(result)
```

:::

:::{container} pyccc-gallery-item

```{image} _static/plotting/plotting_net_heatmap.png
:width: 100%
:alt: Heatmap with a peak in the fibroblast row and the endothelial column.
```

**Scores by cell pair**

Read senders by row and receivers by column. The strongest link runs from fibroblasts to endothelial cells.

```python
cp.net_heatmap(
    result, cluster_rows=True,
    cluster_cols=True
)
```

:::

::::

(gallery-chord)=
## Trace a pathway to individual pairs

::::{container} pyccc-gallery-grid

:::{container} pyccc-gallery-item

```{image} _static/plotting/plotting_net_chord_gene.png
:width: 100%
:alt: Arrows link five cell types to the four CXCL and two MIF pairs.
```

**Cell types and molecular pairs**

Arrows connect each sender to a molecular pair and the pair to its receivers. A cell type can play both roles.

```python
cp.net_chord_gene(
    result,
    pathways=["CXCL", "MIF"],
    top_n=20,
    title="CXCL and MIF"
)
```

:::

:::{container} pyccc-gallery-item

```{image} _static/plotting/plotting_lr_contribution.png
:width: 100%
:alt: Four horizontal bars showing the share of CXCL activity for each pair.
```

**Relative contribution to CXCL**

CXCL12–CXCR4 contributes the largest share of the CXCL score. This view pools all senders and receivers.

```python
cp.lr_contribution(
    result, "CXCL", top_n=8
)
```

:::

::::

(gallery-bubble)=
## Compare interactions across cell pairs

::::{container} pyccc-gallery-focus

:::{container} pyccc-gallery-item

```{image} _static/plotting/plotting_bubble.png
:width: 100%
:alt: Ten ligand–receptor pairs by six sender–receiver combinations, with large bubbles for CXCL12–ACKR3 and CXCL10–CXCR3.
```

**Ligand–receptor scores**

Each column is a directed cell pair. Read down the first column to see which interactions contribute to the fibroblast-to-endothelial score. CXCL12–ACKR3 stands out. Bubble size and color both encode the score.

```python
cp.bubble(
    result, top_n=10,
    top_pairs=6,
    compact_pairs=True,
    show_size_legend=False
)
```

:::

::::

(gallery-compare)=
## Compare treatment and control

::::{container} pyccc-gallery-grid

:::{container} pyccc-gallery-item

```{image} _static/plotting/plotting_rank_signaling_compare.png
:width: 100%
:alt: Paired bars compare pathway scores in the control and treated samples.
```

**Pathway totals**

Compare the two bars for each pathway. CXCL ranks first in the treated sample, followed by MIF.

```python
cp.rank_signaling_compare(
    diff, top_n=12
)
```

:::

:::{container} pyccc-gallery-item

```{image} _static/plotting/plotting_diff_heatmap.png
:width: 100%
:alt: Matrix of changes in communication scores for the five cell populations.
```

**Changes by sender and receiver**

Each entry is the treated score minus the control score. The matrix shows which cell pairs account for the change across pathways.

```python
cp.diff_heatmap(
    diff, cluster_rows=True,
    cluster_cols=True
)
```

:::

::::

(gallery-spatial)=
## Place scores in tissue

::::{container} pyccc-gallery-grid

:::{container} pyccc-gallery-item

```{image} _static/plotting/plotting_spatial_network.png
:width: 100%
:alt: CXCL network drawn over the simulated coordinates of treated cells.
```

**Positions of cell populations**

Small points mark cells and arrows connect population centers. The arrows represent group scores, so they cannot establish cell contact.

```python
cp.spatial_network(
    tissue, result,
    pathway="CXCL"
)
```

:::

:::{container} pyccc-gallery-item

```{image} _static/plotting/plotting_spatial_validation_distance_decay.png
:width: 100%
:alt: Four lines show mean spatial scores in successive distance bins.
```

**Scores across distances**

Follow one molecular pair across distance bins. MIF–CD74 peaks in the shortest bin, while CXCL12–ACKR3 peaks farther away.

```python
cp.spatial_validation_distance_decay(
    validation, top_n=4
)
```

:::

::::

(gallery-setup)=
## Run the examples

{download}`Download generate_plotting_gallery.py <../scripts/generate_plotting_gallery.py>` and save it beside your notebook. The script generates the expression matrix, cell coordinates and 16 ligand–receptor pairs locally. The [base installation](installation.md) includes Matplotlib. The interactive and plotnine examples use the optional `interactive` and `ggplot` extras.

```python
import pyccc as pc
import pyccc.plotting as cp
from generate_plotting_gallery import demo_inputs

data = demo_inputs()
result, diff = data["result"], data["diff"]
tissue, validation = data["tissue"], data["validation"]
adata, patterns, selection = data["adata"], data["patterns"], data["selection"]

cp.set_theme(font_scale=0.9)
ax = cp.net_circle(result)
```

`result` contains scores for the 50 treated cells. `diff` compares them with the 50 controls. `tissue` contains only treated cells and their coordinates. The [spatial validation](spatial_validation.md) example uses ten coordinate permutations for a quick demonstration.

(gallery-export)=
## Interactive plots and exports

Open the <a href="_static/interactive/interactive_pathway_river.html">pathway river</a> or the <a href="_static/interactive/interactive_pattern_river.html">pattern river</a> and hover over a flow to inspect its weight. These examples load Plotly from a CDN. To share a file that works offline, embed Plotly when saving it.

```python
import pyccc.interactive as ci

fig = ci.interactive_pathway_river(result, top_n=12)
ci.save_interactive_html(fig, "flow.html", include_plotlyjs=True)
```

For a manuscript, save the network as a PNG with an SVG companion. For a multi-page summary, <a href="_static/reports/cellchat_report.pdf">preview the PDF report</a>.

```python
cp.save_figure(ax.figure, "network.png")
pc.save_cellchat_report(result, "cellchat_report.pdf", diff=diff)
```

To add plotnine layers before export, start with a <a href="_static/plotting/ggplot_network_edges.png">sender–receiver heatmap</a>.

```python
import pyccc.ggplot as cg

plot = cg.network_edges(result)
cg.save_ggplot(plot, "edges.svg")
```

Plots with a trace mapping also save a `.trace.json` file. See [how to trace a plotted mark to its input rows](traceability.md).

(gallery-index)=
## Function index

Expand a backend for runnable calls and links to the [API reference](api.md). The examples use the objects defined above.

<details class="pyccc-gallery-index">
<summary>Matplotlib (38)</summary>

| Example | View | API |
| --- | --- | --- |
| `cp.annotation_bar(result)` | <a href="_static/plotting/plotting_annotation_bar.png">PNG</a> | {py:func}`Details <pyccc.plotting.annotation_bar>` |
| `cp.bubble(result, top_n=10, top_pairs=6, compact_pairs=True, show_size_legend=False)` | <a href="_static/plotting/plotting_bubble.png">PNG</a> | {py:func}`Details <pyccc.plotting.bubble>` |
| `cp.centrality_network(result)` | — | {py:func}`Details <pyccc.plotting.centrality_network>` |
| `cp.compare_interactions(diff)` | <a href="_static/plotting/plotting_compare_interactions.png">PNG</a> | {py:func}`Details <pyccc.plotting.compare_interactions>` |
| `cp.diff_bubble(diff, top_n=16, compact_pairs=True)` | <a href="_static/plotting/plotting_diff_bubble.png">PNG</a> | {py:func}`Details <pyccc.plotting.diff_bubble>` |
| `cp.diff_heatmap(diff, cluster_rows=True, cluster_cols=True)` | <a href="_static/plotting/plotting_diff_heatmap.png">PNG</a> | {py:func}`Details <pyccc.plotting.diff_heatmap>` |
| `cp.diff_network_circle(diff)` | <a href="_static/plotting/plotting_diff_network_circle.png">PNG</a> | {py:func}`Details <pyccc.plotting.diff_network_circle>` |
| `cp.diff_pathway_rank(diff, top_n=12)` | <a href="_static/plotting/plotting_diff_pathway_rank.png">PNG</a> | {py:func}`Details <pyccc.plotting.diff_pathway_rank>` |
| `cp.diff_source_target_rank(diff, top_n=12)` | <a href="_static/plotting/plotting_diff_source_target_rank.png">PNG</a> | {py:func}`Details <pyccc.plotting.diff_source_target_rank>` |
| `cp.dotplot(result, top_n=16)` | <a href="_static/plotting/plotting_dotplot.png">PNG</a> | {py:func}`Details <pyccc.plotting.dotplot>` |
| `cp.key_plot_gallery(result, diff)` | <a href="_static/plotting/plotting_key_plot_gallery.png">PNG</a> | {py:func}`Details <pyccc.plotting.key_plot_gallery>` |
| `cp.lr_contribution(result, "CXCL", top_n=8)` | <a href="_static/plotting/plotting_lr_contribution.png">PNG</a> | {py:func}`Details <pyccc.plotting.lr_contribution>` |
| `cp.lr_contribution_multi(result, pathways=["CXCL", "MIF", "TGFb", "VEGF"], top_n=4, ncols=2)` | <a href="_static/plotting/plotting_lr_contribution_multi.png">PNG</a> | {py:func}`Details <pyccc.plotting.lr_contribution_multi>` |
| `cp.masterpiece_gallery(result, diff, title="pyccc gallery", subtitle="compact synthetic tissue atlas")` | <a href="_static/plotting/plotting_masterpiece_gallery.png">PNG</a> | {py:func}`Details <pyccc.plotting.masterpiece_gallery>` |
| `cp.net_chord(result, top_n=30)` | <a href="_static/plotting/plotting_net_chord.png">PNG</a> | {py:func}`Details <pyccc.plotting.net_chord>` |
| `cp.net_chord_gene(result, pathways=["CXCL", "MIF"], top_n=20, title="CXCL and MIF")` | <a href="_static/plotting/plotting_net_chord_gene.png">PNG</a> | {py:func}`Details <pyccc.plotting.net_chord_gene>` |
| `cp.net_circle(result)` | <a href="_static/plotting/plotting_net_circle.png">PNG</a> | {py:func}`Details <pyccc.plotting.net_circle>` |
| `cp.net_heatmap(result, cluster_rows=True, cluster_cols=True)` | <a href="_static/plotting/plotting_net_heatmap.png">PNG</a> | {py:func}`Details <pyccc.plotting.net_heatmap>` |
| `cp.net_hierarchy(result, pathway="CXCL", targets=["Tumor", "Myeloid"])` | <a href="_static/plotting/plotting_net_hierarchy.png">PNG</a> | {py:func}`Details <pyccc.plotting.net_hierarchy>` |
| `cp.net_individual(result, pathway="CXCL", layout="circle")` | <a href="_static/plotting/plotting_net_individual.png">PNG</a> | {py:func}`Details <pyccc.plotting.net_individual>` |
| `cp.pathway_embedding(result, cluster=True, n_clusters=3, method="mds", top_label=5)` | <a href="_static/plotting/plotting_pathway_embedding.png">PNG</a> | {py:func}`Details <pyccc.plotting.pathway_embedding>` |
| `cp.pathway_embedding_pairwise(diff, method="mds", top_label=4)` | <a href="_static/plotting/plotting_pathway_embedding_pairwise.png">PNG</a> | {py:func}`Details <pyccc.plotting.pathway_embedding_pairwise>` |
| `cp.pathway_heatmap(result, top_pairs=14, compact_pairs=True)` | <a href="_static/plotting/plotting_pathway_heatmap.png">PNG</a> | {py:func}`Details <pyccc.plotting.pathway_heatmap>` |
| `cp.pathway_river(result, top_n=12)` | <a href="_static/plotting/plotting_pathway_river.png">PNG</a> | {py:func}`Details <pyccc.plotting.pathway_river>` |
| `cp.pathway_similarity_rank(diff, top_n=12, method="mds")` | <a href="_static/plotting/plotting_pathway_similarity_rank.png">PNG</a> | {py:func}`Details <pyccc.plotting.pathway_similarity_rank>` |
| `cp.rank_signaling(result, top_n=12)` | <a href="_static/plotting/plotting_rank_signaling.png">PNG</a> | {py:func}`Details <pyccc.plotting.rank_signaling>` |
| `cp.rank_signaling_compare(diff, top_n=12)` | <a href="_static/plotting/plotting_rank_signaling_compare.png">PNG</a> | {py:func}`Details <pyccc.plotting.rank_signaling_compare>` |
| `cp.save_figure(ax.figure, "network.png")` | — | {py:func}`Details <pyccc.plotting.save_figure>` |
| `cp.set_theme(font_scale=0.9)` | — | {py:func}`Details <pyccc.plotting.set_theme>` |
| `cp.signaling_changes_scatter(diff, "Tumor")` | <a href="_static/plotting/plotting_signaling_changes_scatter.png">PNG</a> | {py:func}`Details <pyccc.plotting.signaling_changes_scatter>` |
| `cp.signaling_gene_expression(adata, result=result, signaling="CXCL")` | <a href="_static/plotting/plotting_signaling_gene_expression.png">PNG</a> | {py:func}`Details <pyccc.plotting.signaling_gene_expression>` |
| `cp.signaling_role_heatmap(result, mode="outgoing", cluster_rows=True)` | <a href="_static/plotting/plotting_signaling_role_heatmap.png">PNG</a> | {py:func}`Details <pyccc.plotting.signaling_role_heatmap>` |
| `cp.signaling_role_heatmap_compare(diff, mode="outgoing")` | <a href="_static/plotting/plotting_signaling_role_heatmap_compare.png">PNG</a> | {py:func}`Details <pyccc.plotting.signaling_role_heatmap_compare>` |
| `cp.signaling_role_network(result, annot=True)` | <a href="_static/plotting/plotting_signaling_role_network.png">PNG</a> | {py:func}`Details <pyccc.plotting.signaling_role_network>` |
| `cp.signaling_role_scatter(result)` | <a href="_static/plotting/plotting_signaling_role_scatter.png">PNG</a> | {py:func}`Details <pyccc.plotting.signaling_role_scatter>` |
| `cp.spatial_network(tissue, result, pathway="CXCL")` | <a href="_static/plotting/plotting_spatial_network.png">PNG</a> | {py:func}`Details <pyccc.plotting.spatial_network>` |
| `cp.spatial_validation_distance_decay(validation, top_n=4)` | <a href="_static/plotting/plotting_spatial_validation_distance_decay.png">PNG</a> | {py:func}`Details <pyccc.plotting.spatial_validation_distance_decay>` |
| `cp.spatial_validation_enrichment(validation, score_type="spatial_ccc_score")` | <a href="_static/plotting/plotting_spatial_validation_enrichment.png">PNG</a> | {py:func}`Details <pyccc.plotting.spatial_validation_enrichment>` |

</details>

<details class="pyccc-gallery-index">
<summary>plotnine (25)</summary>

| Example | View | API |
| --- | --- | --- |
| `cg.annotation_bar(result)` | <a href="_static/plotting/ggplot_annotation_bar.png">PNG</a> | {py:func}`Details <pyccc.ggplot.annotation_bar>` |
| `cg.bubble(result, top_n=16)` | <a href="_static/plotting/ggplot_bubble.png">PNG</a> | {py:func}`Details <pyccc.ggplot.bubble>` |
| `cg.compare_interactions(diff)` | <a href="_static/plotting/ggplot_compare_interactions.png">PNG</a> | {py:func}`Details <pyccc.ggplot.compare_interactions>` |
| `cg.diff_bubble(diff, top_n=16)` | <a href="_static/plotting/ggplot_diff_bubble.png">PNG</a> | {py:func}`Details <pyccc.ggplot.diff_bubble>` |
| `cg.diff_pathway_rank(diff, top_n=12)` | <a href="_static/plotting/ggplot_diff_pathway_rank.png">PNG</a> | {py:func}`Details <pyccc.ggplot.diff_pathway_rank>` |
| `cg.diff_source_target_rank(diff, top_n=12)` | <a href="_static/plotting/ggplot_diff_source_target_rank.png">PNG</a> | {py:func}`Details <pyccc.ggplot.diff_source_target_rank>` |
| `cg.dotplot(result, top_n=16)` | <a href="_static/plotting/ggplot_dotplot.png">PNG</a> | {py:func}`Details <pyccc.ggplot.dotplot>` |
| `cg.lr_contribution(result, "CXCL", top_n=8)` | <a href="_static/plotting/ggplot_lr_contribution.png">PNG</a> | {py:func}`Details <pyccc.ggplot.lr_contribution>` |
| `cg.lr_contribution_multi(result, pathways=["CXCL", "MIF", "TGFb", "VEGF"], top_n=4)` | <a href="_static/plotting/ggplot_lr_contribution_multi.png">PNG</a> | {py:func}`Details <pyccc.ggplot.lr_contribution_multi>` |
| `cg.network_edges(result)` | <a href="_static/plotting/ggplot_network_edges.png">PNG</a> | {py:func}`Details <pyccc.ggplot.network_edges>` |
| `cg.pathway_embedding(result, cluster=True, n_clusters=3, method="mds", top_label=5)` | <a href="_static/plotting/ggplot_pathway_embedding.png">PNG</a> | {py:func}`Details <pyccc.ggplot.pathway_embedding>` |
| `cg.pathway_embedding_pairwise(diff, method="mds", top_label=4)` | <a href="_static/plotting/ggplot_pathway_embedding_pairwise.png">PNG</a> | {py:func}`Details <pyccc.ggplot.pathway_embedding_pairwise>` |
| `cg.pathway_heatmap(result, top_pairs=14, compact_pairs=True)` | <a href="_static/plotting/ggplot_pathway_heatmap.png">PNG</a> | {py:func}`Details <pyccc.ggplot.pathway_heatmap>` |
| `cg.pathway_river(result, top_n=12)` | <a href="_static/plotting/ggplot_pathway_river.png">PNG</a> | {py:func}`Details <pyccc.ggplot.pathway_river>` |
| `cg.pathway_similarity_rank(diff, top_n=12, method="mds")` | <a href="_static/plotting/ggplot_pathway_similarity_rank.png">PNG</a> | {py:func}`Details <pyccc.ggplot.pathway_similarity_rank>` |
| `cg.pattern_dot(patterns)` | <a href="_static/plotting/ggplot_pattern_dot.png">PNG</a> | {py:func}`Details <pyccc.ggplot.pattern_dot>` |
| `cg.pattern_number_plot(selection)` | <a href="_static/plotting/ggplot_pattern_number_plot.png">PNG</a> | {py:func}`Details <pyccc.ggplot.pattern_number_plot>` |
| `cg.pattern_river(patterns)` | <a href="_static/plotting/ggplot_pattern_river.png">PNG</a> | {py:func}`Details <pyccc.ggplot.pattern_river>` |
| `cg.rank_signaling(result, top_n=12)` | <a href="_static/plotting/ggplot_rank_signaling.png">PNG</a> | {py:func}`Details <pyccc.ggplot.rank_signaling>` |
| `cg.rank_signaling_compare(diff, top_n=12)` | <a href="_static/plotting/ggplot_rank_signaling_compare.png">PNG</a> | {py:func}`Details <pyccc.ggplot.rank_signaling_compare>` |
| `cg.save_ggplot(plot, "edges.svg")` | — | {py:func}`Details <pyccc.ggplot.save_ggplot>` |
| `cg.signaling_changes_scatter(diff, "Tumor")` | <a href="_static/plotting/ggplot_signaling_changes_scatter.png">PNG</a> | {py:func}`Details <pyccc.ggplot.signaling_changes_scatter>` |
| `cg.signaling_gene_expression(adata, result=result, signaling="CXCL")` | <a href="_static/plotting/ggplot_signaling_gene_expression.png">PNG</a> | {py:func}`Details <pyccc.ggplot.signaling_gene_expression>` |
| `cg.signaling_role_heatmap_compare(diff, mode="outgoing")` | <a href="_static/plotting/ggplot_signaling_role_heatmap_compare.png">PNG</a> | {py:func}`Details <pyccc.ggplot.signaling_role_heatmap_compare>` |
| `cg.signaling_role_scatter(result)` | <a href="_static/plotting/ggplot_signaling_role_scatter.png">PNG</a> | {py:func}`Details <pyccc.ggplot.signaling_role_scatter>` |

</details>

<details class="pyccc-gallery-index">
<summary>Plotly (6)</summary>

| Example | View | API |
| --- | --- | --- |
| `ci.interactive_bubble(result, top_n=10, top_pairs=6)` | — | {py:func}`Details <pyccc.interactive.interactive_bubble>` |
| `ci.interactive_network_edges(result)` | — | {py:func}`Details <pyccc.interactive.interactive_network_edges>` |
| `ci.interactive_pathway_bar(result, top_n=12)` | — | {py:func}`Details <pyccc.interactive.interactive_pathway_bar>` |
| `ci.interactive_pathway_river(result, top_n=12)` | <a href="_static/interactive/interactive_pathway_river.html">HTML</a> | {py:func}`Details <pyccc.interactive.interactive_pathway_river>` |
| `ci.interactive_pattern_river(patterns)` | <a href="_static/interactive/interactive_pattern_river.html">HTML</a> | {py:func}`Details <pyccc.interactive.interactive_pattern_river>` |
| `ci.save_interactive_html(fig, "flow.html", include_plotlyjs=True)` | — | {py:func}`Details <pyccc.interactive.save_interactive_html>` |

</details>

<details class="pyccc-gallery-index">
<summary>PDF report (1)</summary>

| Example | View | API |
| --- | --- | --- |
| `pc.save_cellchat_report(result, "cellchat_report.pdf", diff=diff)` | <a href="_static/reports/cellchat_report.pdf">PDF</a> | {py:func}`Details <pyccc.report.save_cellchat_report>` |

</details>
