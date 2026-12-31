"""End-to-end rendered-mark selection for the three traceable view types."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

import pyccc as pc
import pyccc.ggplot as cg
import pyccc.interactive as ci
import pyccc.plotting as cp


result = pc.CCCResult(
    interactions=pd.DataFrame(
        {
            "source": ["fibroblast", "fibroblast", "myeloid"],
            "target": ["myeloid", "myeloid", "fibroblast"],
            "ligand": ["MIF", "CXCL12", "SPP1"],
            "receptor": ["CD74_CD44", "CXCR4", "ITGAV_ITGB1"],
            "pathway": ["MIF", "CXCL", "SPP1"],
            "prob": [0.40, 0.25, 0.15],
            "pvalue": [0.01, 0.02, 0.03],
        }
    ),
    groupby="cell_type",
    groups=["fibroblast", "myeloid"],
    condition="example",
)


# Matplotlib: artists carry gid/mark identity and are pickable.  In an
# interactive backend, clicking an edge invokes this callback.
axis = cp.net_circle(result)


def show_selection(selection, event):
    print(selection.mark_id)
    print(selection.rows)
    print(selection.filters)
    print(selection.formula)


pc.enable_matplotlib_trace(axis, result, callback=show_selection)

# A deterministic equivalent for scripts/tests starts from the actual artist.
edge_artist = next(
    artist
    for artist in axis.get_children()
    if getattr(artist, "_pyccc_mark_id", None)
)
pick_event = SimpleNamespace(artist=edge_artist, ind=[])
edge_rows = pc.trace_matplotlib_pick(result, pick_event).rows


# Plotly: customdata[0] is mark_id for every populated cell/point.  A Dash,
# Jupyter or browser click payload can be passed to trace_plotly_event.
plotly_figure = ci.interactive_pathway_bar(result)
click_payload = {
    "points": [
        {"customdata": plotly_figure.data[0].customdata[0]}
    ]
}
pathway_rows = pc.trace_plotly_event(result, click_payload).rows


# plotnine: mark_id survives the grammar build as the layer-data `label`.
plotnine_plot = cg.bubble(result)
rendered_bubbles = pc.plotnine_built_primitives(plotnine_plot)
bubble = rendered_bubbles[0]
bubble_mark_id = pc.plotnine_mark_id(
    plotnine_plot,
    layer_index=int(bubble.geometry["layer_index"]),
    row_index=int(bubble.geometry["row_index"]),
)
bubble_rows = result.trace(bubble_mark_id).rows


# Static artifacts: SVG elements receive data-pyccc-mark-id.  PDF/SVG
# sidecars retain page, panel, label and page-fraction bounding boxes.
pdf = cp.save_figure(axis.figure, "rendered-network.pdf")
result.to_file("rendered-network.pyccc")

# A new process can restore both files and start from a visible label or page
# coordinate without reconstructing view.marks.
restored = pc.CCCResult.from_file("rendered-network.pyccc")
archive = pc.load_render_trace_sidecar(
    f"{pdf}.trace.json",
    result=restored,
)
edge = archive.select(
    renderer="matplotlib",
    page=1,
    mark_label="fibroblast → myeloid",
)
restored_rows = edge.trace(restored).rows
