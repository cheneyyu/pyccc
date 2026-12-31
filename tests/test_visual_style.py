from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pyccc.ggplot as cg
import pyccc.interactive as ci
import pyccc.plotting as cp
import pyccc.report as cr
from pyccc.analysis import CCCResult
from pyccc._visual_style import CELL_COLORS, categorical_palette


def test_categorical_palette_is_ordered_and_deduplicated():
    palette = categorical_palette(["B cell", "T cell", "B cell", "Myeloid"])

    assert list(palette) == ["B cell", "T cell", "Myeloid"]
    assert list(palette.values()) == list(CELL_COLORS[:3])


def test_categorical_palette_supports_offsets():
    first = categorical_palette(["A", "B"])
    second = categorical_palette(["Pattern 1", "Pattern 2"], offset=len(first))

    assert set(first.values()).isdisjoint(second.values())
    assert list(second.values()) == list(CELL_COLORS[2:4])


def test_visual_backends_share_dense_categorical_palette():
    labels = [f"Cell type {index}" for index in range(len(CELL_COLORS))]
    expected = categorical_palette(labels)

    assert cp._palette(labels, "pyccc_cells") == expected
    assert cg._categorical_palette(labels) == expected
    assert ci._palette(labels) == expected
    assert len(set(expected.values())) == len(labels)


def test_visual_backends_share_pathway_flow_filter_and_order_contract():
    assert cp._pathway_flow_table is cg._pathway_flow_table
    assert cp._pathway_flow_table is ci._pathway_flow_table
    result = CCCResult(
        interactions=pd.DataFrame(
            {
                "source": ["A", "A", "B", "B"],
                "target": ["B", "B", "A", "A"],
                "pathway": ["P1", "P2", "P1", "P2"],
                "prob": [2.0, 1.0, 0.5, 0.0],
            }
        ),
        groupby="cell_type",
        groups=["A", "B"],
    )

    flows = cp._pathway_flow_table(
        result,
        mode="outgoing",
        pathways=None,
        groups=None,
        top_n=None,
        min_prob=1.0,
        significant_only=False,
    )

    assert flows[["group", "pathway", "prob"]].to_dict("records") == [
        {"group": "A", "pathway": "P1", "prob": 2.0}
    ]


def test_save_figure_creates_parent_and_returns_primary_path(tmp_path):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])

    output = cp.save_figure(fig, tmp_path / "nested" / "visual")

    assert output == (tmp_path / "nested" / "visual.png").resolve()
    assert output.exists()
    assert output.with_suffix(".svg").exists()


def test_pathway_river_packs_long_dense_labels_inside_export_bounds():
    n_labels = 18
    groups = [
        f"Long stromal cell population with activation state subtype {index}"
        for index in range(n_labels)
    ]
    pathways = [
        f"Very long signaling pathway family and downstream cascade {index}"
        for index in range(n_labels)
    ]
    result = CCCResult(
        interactions=pd.DataFrame(
            {
                "source": groups,
                "target": ["receiver"] * n_labels,
                "pathway": pathways,
                "prob": np.geomspace(100.0, 0.1, n_labels),
            }
        ),
        groupby="cell_type",
        groups=[*groups, "receiver"],
    )
    fig, ax = plt.subplots(figsize=(7, 5))

    cp.pathway_river(result, top_n=None, ax=ax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_bbox = ax.get_window_extent(renderer)
    figure_tight_bbox = fig.get_tightbbox(renderer)

    for side, expected in (("left", groups), ("right", pathways)):
        artists = [
            artist
            for artist in ax.texts
            if artist.get_gid() == f"pyccc-pathway-river-label-{side}"
        ]
        assert [artist._pyccc_full_label for artist in artists] == expected
        assert len({artist.get_text() for artist in artists}) == n_labels
        boxes = sorted(
            [artist.get_window_extent(renderer) for artist in artists],
            key=lambda box: box.y0,
        )
        assert all(
            axes_bbox.x0 - 0.5 <= box.x0 <= box.x1 <= axes_bbox.x1 + 0.5
            and axes_bbox.y0 - 0.5 <= box.y0 <= box.y1 <= axes_bbox.y1 + 0.5
            for box in boxes
        )
        assert all(
            lower.y1 <= upper.y0 + 0.5
            for lower, upper in zip(boxes, boxes[1:])
        )
        boxes_in_inches = [
            box.transformed(fig.dpi_scale_trans.inverted()) for box in boxes
        ]
        assert all(
            figure_tight_bbox.x0 <= box.x0 <= box.x1 <= figure_tight_bbox.x1
            and figure_tight_bbox.y0 <= box.y0 <= box.y1 <= figure_tight_bbox.y1
            for box in boxes_in_inches
        )


def test_report_overview_title_clears_first_row_panel_titles():
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    for index, ax in enumerate(axes.flat):
        ax.set_title(f"Overview panel {index + 1}")

    report_title = cr._add_overview_title(
        fig,
        "pyccc visual report: official CellChat human skin",
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    report_box = report_title.get_window_extent(renderer)
    first_row_title_boxes = [
        ax.title.get_window_extent(renderer) for ax in axes[0]
    ]
    figure_box = fig.get_window_extent(renderer)

    assert report_box.y0 > max(box.y1 for box in first_row_title_boxes)
    assert (
        figure_box.x0 <= report_box.x0 <= report_box.x1 <= figure_box.x1
        and figure_box.y0 <= report_box.y0 <= report_box.y1 <= figure_box.y1
    )
    plt.close(fig)
