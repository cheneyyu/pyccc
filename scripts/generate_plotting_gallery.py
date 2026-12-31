"""Generate the gallery page from a single catalog of runnable plotting calls.

Run without arguments to reuse checked-in images. Pass --render to refresh
the figures, interactive examples and report in a checkout with plot extras.
"""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from anndata import AnnData

import pyccc as pc
import pyccc.ggplot as cg
import pyccc.interactive as ci
import pyccc.plotting as cp

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def make_demo_adata(seed: int = 7) -> AnnData:
    rng = np.random.default_rng(seed)
    cell_types = ["T cell", "Myeloid", "Fibroblast", "Endothelial", "Tumor"]
    conditions = ["control", "treated"]
    genes = [
        "CXCL9",
        "CXCL10",
        "CXCL12",
        "CCL2",
        "TGFB1",
        "VEGFA",
        "MIF",
        "CD74",
        "COL1A1",
        "LAMA1",
        "TNF",
        "IL6",
        "IFNG",
        "PDGFA",
        "JAG1",
        "CXCR3",
        "CXCR4",
        "ACKR3",
        "CCR2",
        "TGFBR1",
        "TGFBR2",
        "KDR",
        "ITGA6",
        "ITGB1",
        "TNFRSF1A",
        "IL6R",
        "IFNGR1",
        "PDGFRA",
        "NOTCH1",
    ]
    rows = []
    obs = []
    for condition in conditions:
        for cell_type in cell_types:
            for _ in range(10):
                rows.append(rng.gamma(0.9, 0.25, len(genes)))
                obs.append({"cell_type": cell_type, "condition": condition})
    x = np.vstack(rows)
    obs_df = pd.DataFrame(obs)
    gene_idx = {gene: i for i, gene in enumerate(genes)}

    def boost(mask: np.ndarray, names: list[str], amount: float) -> None:
        for name in names:
            x[mask, gene_idx[name]] += rng.gamma(amount, 0.55, int(mask.sum()))

    cell_type_values = obs_df["cell_type"].to_numpy()
    for condition in conditions:
        cond = obs_df["condition"].to_numpy() == condition
        treated = condition == "treated"
        boost(cond & (cell_type_values == "T cell"), ["IFNG", "CXCL10", "TNF", "CXCR3"], 4.6 if treated else 2.4)
        boost(cond & (cell_type_values == "Myeloid"), ["CCL2", "MIF", "IL6", "TGFB1", "CCR2", "CD74"], 4.0 if treated else 2.7)
        boost(cond & (cell_type_values == "Fibroblast"), ["CXCL12", "COL1A1", "LAMA1", "TGFB1", "PDGFA", "JAG1"], 4.6 if treated else 3.1)
        boost(cond & (cell_type_values == "Endothelial"), ["VEGFA", "KDR", "ACKR3", "ITGA6", "ITGB1"], 3.6 if treated else 2.5)
        boost(cond & (cell_type_values == "Tumor"), ["CXCL9", "VEGFA", "MIF", "CD74", "CXCR4", "TGFBR1", "TGFBR2"], 4.3 if treated else 3.0)
        boost(cond & (cell_type_values == "Fibroblast"), ["TGFBR1", "TGFBR2", "PDGFRA", "NOTCH1"], 3.2)
        boost(cond & (cell_type_values == "Endothelial"), ["CXCR4", "ACKR3"], 2.8)

    obs_df.index = [f"cell{i}" for i in range(len(obs_df))]
    adata = AnnData(x, obs=obs_df, var=pd.DataFrame(index=genes))
    coords = []
    centers = {
        "T cell": (0.0, 0.0),
        "Myeloid": (1.2, 0.2),
        "Fibroblast": (0.6, 1.0),
        "Endothelial": (1.8, 1.0),
        "Tumor": (1.0, 1.8),
    }
    for cell_type in obs_df["cell_type"]:
        cx, cy = centers[cell_type]
        coords.append([cx + rng.normal(0, 0.08), cy + rng.normal(0, 0.08)])
    adata.obsm["spatial"] = np.asarray(coords)
    return adata


def make_lr_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ligand": [
                "CXCL9",
                "CXCL10",
                "CXCL12",
                "CXCL12",
                "CCL2",
                "TGFB1",
                "VEGFA",
                "MIF",
                "MIF",
                "COL1A1",
                "LAMA1",
                "TNF",
                "IL6",
                "IFNG",
                "PDGFA",
                "JAG1",
            ],
            "receptor": [
                "CXCR3",
                "CXCR3",
                "CXCR4",
                "ACKR3",
                "CCR2",
                "TGFBR1_TGFBR2",
                "KDR",
                "CD74_CXCR4",
                "CD74",
                "ITGA6_ITGB1",
                "ITGA6_ITGB1",
                "TNFRSF1A",
                "IL6R",
                "IFNGR1",
                "PDGFRA",
                "NOTCH1",
            ],
            "pathway": [
                "CXCL",
                "CXCL",
                "CXCL",
                "CXCL",
                "CCL",
                "TGFb",
                "VEGF",
                "MIF",
                "MIF",
                "COLLAGEN",
                "LAMININ",
                "TNF",
                "IL6",
                "IFN-II",
                "PDGF",
                "NOTCH",
            ],
        }
    )


def public_functions(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name for node in tree.body if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")}


def demo_inputs():
    """Return the objects used in the snippets and in the rendered figures."""
    adata = make_demo_adata()
    lr = make_lr_table()
    options = dict(condition_key="condition", min_pct=0.05, aggregate="tri_mean", score_method="cellchat")
    result = pc.compute_communication(adata, "cell_type", lr, condition="treated", **options)
    control = pc.compute_communication(adata, "cell_type", lr, condition="control", **options)
    diff = pc.compare_communication(result, control, label_a="treated", label_b="control")
    tissue = adata[adata.obs["condition"] == "treated"].copy()
    validation = pc.validate_spatial_lr_table(
        tissue, lr, groupby="cell_type", top_k=(3, 6, 12),
        n_permutations=10, null_models=("coordinate_permutation",), random_state=7,
    )
    patterns = pc.compute_communication_patterns(result, n_patterns=3, random_state=3)
    selection = pc.select_communication_pattern_number(
        result, k_range=range(2, 5), n_runs=3, random_state=2,
    )
    return dict(adata=adata, result=result, diff=diff, tissue=tissue,
                validation=validation, patterns=patterns, selection=selection)


@dataclass(frozen=True)
class Ref:
    """A named input from demo_inputs, printed unquoted in example code."""

    name: str


class Example:
    """Use the same arguments for the documentation and the actual API call."""

    def __init__(self, function, *args, _size=(6.4, 4.8), **kwargs):
        self.function = function
        self.args = args
        self.kwargs = kwargs
        self.size = _size
        self.module = function.__module__.split(".")[-1]
        prefix = "" if self.module == "interactive" else f"{self.module}_"
        self.name = prefix + function.__name__

    def call(self, inputs):
        def resolve(value):
            return inputs[value.name] if isinstance(value, Ref) else value

        return self.function(*(resolve(a) for a in self.args), **{k: resolve(v) for k, v in self.kwargs.items()})

    def code(self, width=None):
        def show(value):
            if isinstance(value, Ref):
                return value.name
            if isinstance(value, (str, list)):
                return json.dumps(value)
            return repr(value)

        alias = {"plotting": "cp", "ggplot": "cg", "interactive": "ci", "report": "pc"}[self.module]
        head = f"{alias}.{self.function.__name__}("
        args = [show(arg) for arg in self.args] + [f"{key}={show(val)}" for key, val in self.kwargs.items()]
        line = head + ", ".join(args) + ")"
        if width is None or len(line) <= width:
            return line
        lines = [head, "    " + args[0]]
        for arg in args[1:]:
            if len(lines[-1]) + len(arg) + 2 > width:
                lines[-1] += ","
                lines.append("    " + arg)
            else:
                lines[-1] += ", " + arg
        return "\n".join([*lines, ")"])


def build_examples():
    result, diff, adata = Ref("result"), Ref("diff"), Ref("adata")
    patterns, selection = Ref("patterns"), Ref("selection")
    tissue, validation = Ref("tissue"), Ref("validation")
    mpl = [
        Example(cp.set_theme, font_scale=0.9),
        Example(cp.save_figure, Ref("ax.figure"), "network.png"),
        Example(cp.net_circle, result),
        Example(cp.net_chord, result, top_n=30),
        Example(cp.net_chord_gene, result, pathways=["CXCL", "MIF"], top_n=20, title="CXCL and MIF"),
        Example(cp.net_individual, result, pathway="CXCL", layout="circle"),
        Example(cp.net_hierarchy, result, pathway="CXCL", targets=["Tumor", "Myeloid"]),
        Example(cp.net_heatmap, result, cluster_rows=True, cluster_cols=True),
        Example(cp.pathway_heatmap, result, top_pairs=14, compact_pairs=True),
        Example(cp.bubble, result, top_n=10, top_pairs=6, compact_pairs=True, show_size_legend=False),
        Example(cp.dotplot, result, top_n=16),
        Example(cp.signaling_role_scatter, result),
        Example(cp.rank_signaling, result, top_n=12),
        Example(cp.annotation_bar, result),
        Example(cp.lr_contribution, result, "CXCL", top_n=8),
        Example(cp.lr_contribution_multi, result, pathways=["CXCL", "MIF", "TGFb", "VEGF"], top_n=4, ncols=2),
        Example(cp.signaling_role_heatmap, result, mode="outgoing", cluster_rows=True),
        Example(cp.signaling_role_heatmap_compare, diff, mode="outgoing"),
        Example(cp.pathway_river, result, top_n=12),
        Example(cp.rank_signaling_compare, diff, top_n=12),
        Example(cp.compare_interactions, diff),
        Example(cp.diff_network_circle, diff),
        Example(cp.diff_heatmap, diff, cluster_rows=True, cluster_cols=True),
        Example(cp.diff_bubble, diff, top_n=16, compact_pairs=True),
        Example(cp.diff_pathway_rank, diff, top_n=12),
        Example(cp.diff_source_target_rank, diff, top_n=12),
        Example(cp.signaling_changes_scatter, diff, "Tumor"),
        Example(cp.pathway_similarity_rank, diff, top_n=12, method="mds"),
        Example(cp.pathway_embedding_pairwise, diff, method="mds", top_label=4),
        Example(cp.centrality_network, result),
        Example(cp.signaling_role_network, result, annot=True),
        Example(cp.pathway_embedding, result, cluster=True, n_clusters=3, method="mds", top_label=5),
        Example(cp.signaling_gene_expression, adata, result=result, signaling="CXCL"),
        Example(cp.spatial_network, tissue, result, pathway="CXCL"),
        Example(cp.key_plot_gallery, result, diff),
        Example(cp.masterpiece_gallery, result, diff, title="pyccc gallery", subtitle="compact synthetic tissue atlas"),
        Example(cp.spatial_validation_distance_decay, validation, top_n=4),
        Example(cp.spatial_validation_enrichment, validation, score_type="spatial_ccc_score"),
    ]
    gg = [
        Example(cg.bubble, result, top_n=16, _size=(7.0, 4.8)),
        Example(cg.diff_bubble, diff, top_n=16, _size=(7.0, 4.8)),
        Example(cg.diff_pathway_rank, diff, top_n=12, _size=(6.8, 4.4)),
        Example(cg.diff_source_target_rank, diff, top_n=12, _size=(6.8, 4.4)),
        Example(cg.signaling_changes_scatter, diff, "Tumor", _size=(6.2, 4.8)),
        Example(cg.pathway_similarity_rank, diff, top_n=12, method="mds", _size=(6.2, 4.2)),
        Example(cg.pathway_embedding_pairwise, diff, method="mds", top_label=4, _size=(6.2, 4.8)),
        Example(cg.dotplot, result, top_n=16, _size=(7.0, 4.8)),
        Example(cg.signaling_role_scatter, result, _size=(6.2, 4.8)),
        Example(cg.lr_contribution, result, "CXCL", top_n=8, _size=(6.4, 4.2)),
        Example(cg.lr_contribution_multi, result, pathways=["CXCL", "MIF", "TGFb", "VEGF"], top_n=4, _size=(7.5, 3.2)),
        Example(cg.pathway_embedding, result, cluster=True, n_clusters=3, method="mds", top_label=5, _size=(6.2, 4.8)),
        Example(cg.signaling_gene_expression, adata, result=result, signaling="CXCL", _size=(6.8, 4.8)),
        Example(cg.signaling_role_heatmap_compare, diff, mode="outgoing", _size=(7.5, 4.8)),
        Example(cg.pathway_heatmap, result, top_pairs=14, compact_pairs=True, _size=(7.0, 4.8)),
        Example(cg.rank_signaling, result, top_n=12, _size=(6.2, 4.4)),
        Example(cg.rank_signaling_compare, diff, top_n=12, _size=(6.8, 4.4)),
        Example(cg.annotation_bar, result, _size=(6.2, 4.2)),
        Example(cg.compare_interactions, diff, _size=(5.5, 4.0)),
        Example(cg.pathway_river, result, top_n=12, _size=(7.0, 4.8)),
        Example(cg.pattern_dot, patterns, _size=(7.0, 4.8)),
        Example(cg.pattern_river, patterns, _size=(7.0, 4.8)),
        Example(cg.pattern_number_plot, selection, _size=(5.8, 6.4)),
        Example(cg.network_edges, result),
        Example(cg.save_ggplot, Ref("plot"), "edges.svg"),
    ]
    interactive = [
        Example(ci.interactive_network_edges, result),
        Example(ci.interactive_bubble, result, top_n=10, top_pairs=6),
        Example(ci.interactive_pathway_bar, result, top_n=12),
        Example(ci.interactive_pathway_river, result, top_n=12),
        Example(ci.interactive_pattern_river, patterns),
        Example(ci.save_interactive_html, Ref("fig"), "flow.html", include_plotlyjs=True),
    ]
    report = Example(pc.save_cellchat_report, result, "cellchat_report.pdf", diff=diff)
    return mpl, gg, interactive, report


def check_coverage(mpl: list[Example], gg: list[Example], interactive: list[Example], report: Example) -> None:
    plotting_defined = public_functions(ROOT / "src" / "pyccc" / "plotting.py")
    ggplot_defined = public_functions(ROOT / "src" / "pyccc" / "ggplot.py")
    interactive_defined = public_functions(ROOT / "src" / "pyccc" / "interactive.py")
    report_defined = public_functions(ROOT / "src" / "pyccc" / "report.py")
    covered_plotting = {example.name.removeprefix("plotting_") for example in mpl}
    covered_ggplot = {example.name.removeprefix("ggplot_") for example in gg}
    covered_interactive = {example.name for example in interactive}
    covered_report = {report.name.removeprefix("report_")}
    missing = {
        "plotting": sorted(plotting_defined - covered_plotting),
        "ggplot": sorted(ggplot_defined - covered_ggplot),
        "interactive": sorted(interactive_defined - covered_interactive),
        "report": sorted(report_defined - covered_report),
    }
    missing = {module: funcs for module, funcs in missing.items() if funcs}
    if missing:
        raise RuntimeError(f"Gallery examples missing public functions: {missing}")


# Helpers without a plotted result have a recipe and an API link, no preview.
NO_IMAGE = {"plotting_set_theme", "plotting_save_figure", "plotting_centrality_network", "ggplot_save_ggplot"}
RIVERS = {"interactive_pathway_river", "interactive_pattern_river"}


def artifact(example):
    if example.name in NO_IMAGE:
        return None
    if example.module == "interactive":
        return f"_static/interactive/{example.name}.html" if example.name in RIVERS else None
    if example.module == "report":
        return "_static/reports/cellchat_report.pdf"
    return f"_static/plotting/{example.name}.png"


def render(examples, docs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    inputs = demo_inputs()
    examples["plotting_set_theme"].call(inputs)
    for example in examples.values():
        name = artifact(example)
        if not name:
            continue
        out = docs / name
        out.parent.mkdir(parents=True, exist_ok=True)
        if example.module == "report":
            pc.save_cellchat_report(inputs["result"], out, diff=inputs["diff"], trace_sidecar=False)
        else:
            view = example.call(inputs)
            if example.module == "interactive":
                ci.save_interactive_html(view, out, trace_sidecar=False)
            elif example.module == "ggplot":
                width, height = example.size
                view.save(out, width=width, height=height, dpi=150, verbose=False)
            else:
                if isinstance(view, tuple):
                    view = view[0]
                figure = getattr(view, "figure", view)
                figure.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close("all")


# A short reading path through the same synthetic example, with images linked
# at their original size. The catalog below it covers the full plotting API.
FEATURES = [
    ("network", "Map senders and receivers", [
        ("net_circle", "Network overview",
         "Directed network linking five cell populations in the treated sample.",
         "Follow the arrows from each sender. Thicker arrows indicate higher total scores across all ligand–receptor pairs."),
        ("net_heatmap", "Scores by cell pair",
         "Heatmap with a peak in the fibroblast row and the endothelial column.",
         "Read senders by row and receivers by column. The strongest link runs from fibroblasts to endothelial cells."),
    ]),
    ("chord", "Trace a pathway to individual pairs", [
        ("net_chord_gene", "Cell types and molecular pairs",
         "Arrows link five cell types to the four CXCL and two MIF pairs.",
         "Arrows connect each sender to a molecular pair and the pair to its receivers. A cell type can play both roles."),
        ("lr_contribution", "Relative contribution to CXCL",
         "Four horizontal bars showing the share of CXCL activity for each pair.",
         "CXCL12–CXCR4 contributes the largest share of the CXCL score. This view pools all senders and receivers."),
    ]),
    ("bubble", "Compare interactions across cell pairs", [
        ("bubble", "Ligand–receptor scores",
         "Ten ligand–receptor pairs by six sender–receiver combinations, with large bubbles for CXCL12–ACKR3 and CXCL10–CXCR3.",
         "Each column is a directed cell pair. Read down the first column to see which interactions contribute to the fibroblast-to-endothelial score. "
         "CXCL12–ACKR3 stands out. Bubble size and color both encode the score."),
    ]),
    ("compare", "Compare treatment and control", [
        ("rank_signaling_compare", "Pathway totals",
         "Paired bars compare pathway scores in the control and treated samples.",
         "Compare the two bars for each pathway. CXCL ranks first in the treated sample, followed by MIF."),
        ("diff_heatmap", "Changes by sender and receiver",
         "Matrix of changes in communication scores for the five cell populations.",
         "Each entry is the treated score minus the control score. The matrix shows which cell pairs account for the change across pathways."),
    ]),
    ("spatial", "Place scores in tissue", [
        ("spatial_network", "Positions of cell populations",
         "CXCL network drawn over the simulated coordinates of treated cells.",
         "Small points mark cells and arrows connect population centers. The arrows represent group scores, so they cannot establish cell contact."),
        ("spatial_validation_distance_decay", "Scores across distances",
         "Four lines show mean spatial scores in successive distance bins.",
         "Follow one molecular pair across distance bins. MIF–CD74 peaks in the shortest bin, while CXCL12–ACKR3 peaks farther away."),
    ]),
]


INTRO = """# Plotting gallery

Follow a signal from a cell population to a ligand–receptor pair. These plots use the same 100 simulated cells across two conditions. Select a plot to open the full-size image.

:::{container} pyccc-gallery-jump
[Networks](#gallery-network) · [Pathways](#gallery-chord) · [Interactions](#gallery-bubble) · [Conditions](#gallery-compare) · [Spatial scores](#gallery-spatial)

[Run the examples](#gallery-setup) · [Interactive plots and exports](#gallery-export) · [Function index](#gallery-index)
:::"""


SETUP = """(gallery-setup)=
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

Expand a backend for runnable calls and links to the [API reference](api.md). The examples use the objects defined above."""


def feature_section(examples, anchor, title, features):
    style = "focus" if len(features) == 1 else "grid"
    lines = [f"(gallery-{anchor})=", f"## {title}", "", f"::::{{container}} pyccc-gallery-{style}"]
    for name, heading, alt, caption in features:
        example = examples[f"plotting_{name}"]
        lines += [
            "", ":::{container} pyccc-gallery-item", "",
            f"```{{image}} {artifact(example)}", ":width: 100%", f":alt: {alt}", "```",
            "", f"**{heading}**", "", caption,
            "", "```python", example.code(width=31), "```", "", ":::",
        ]
    lines.extend(["", "::::"])
    return "\n".join(lines)


def function_index(label, examples):
    lines = [
        '<details class="pyccc-gallery-index">',
        f"<summary>{label} ({len(examples)})</summary>", "",
        "| Example | View | API |", "| --- | --- | --- |",
    ]
    for example in sorted(examples, key=lambda e: e.function.__name__):
        path = artifact(example)
        # Plain links open static files in place. MyST download links would
        # duplicate every asset in the built site and force a download.
        output = f'<a href="{path}">{Path(path).suffix[1:].upper()}</a>' if path else "—"
        target = f"pyccc.{example.module}.{example.function.__name__}"
        lines.append(f"| `{example.code()}` | {output} | {{py:func}}`Details <{target}>` |")
    lines.extend(["", "</details>"])
    return "\n".join(lines)


def write_markdown(examples, docs):
    parts = [INTRO, *(feature_section(examples, *group) for group in FEATURES), SETUP]
    for module, label in [
        ("plotting", "Matplotlib"), ("ggplot", "plotnine"),
        ("interactive", "Plotly"), ("report", "PDF report"),
    ]:
        parts.append(function_index(label, [e for e in examples.values() if e.module == module]))
    gallery = docs / "plotting_gallery.md"
    gallery.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"Wrote {gallery} with {len(examples)} public functions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="Regenerate linked figures, HTML examples and report")
    parser.add_argument("--docs-dir", type=Path, default=DOCS, help="Documentation output directory")
    args = parser.parse_args()
    mpl, gg, interactive, report = build_examples()
    check_coverage(mpl, gg, interactive, report)
    examples = {e.name: e for e in [*mpl, *gg, *interactive, report]}
    if args.render:
        render(examples, args.docs_dir)
    for example in examples.values():
        filename = artifact(example)
        if filename and not (args.docs_dir / filename).is_file():
            raise FileNotFoundError(f"Missing {filename}. Run this script with --render to create the gallery assets.")
    write_markdown(examples, args.docs_dir)


if __name__ == "__main__":
    main()
