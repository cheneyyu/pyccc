from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import sys
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import pyccc as pc
import pyccc.ggplot as cg
import pyccc.interactive as ci
import pyccc.plotting as cp


def _result() -> pc.CCCResult:
    return pc.CCCResult(
        interactions=pd.DataFrame(
            {
                "source": ["A", "A", "A", "B"],
                "target": ["B", "B", "B", "A"],
                "ligand": ["L1", "L2", "L3", "L1"],
                "receptor": ["R1", "R2", "R3", "R1"],
                "pathway": ["P1", "P1", "P2", "P2"],
                "prob": [2.0, 1.0, 0.5, 0.25],
                "pvalue": [0.01, 0.03, 0.2, 0.04],
                "qvalue": [0.02, 0.04, 0.3, 0.04],
                "interaction_name_2": [
                    "L1 - R1",
                    "L2 - R2",
                    "L3 - R3",
                    "L1 - R1",
                ],
            }
        ),
        groupby="cell_type",
        groups=["A", "B"],
        condition="toy",
        metadata={"inference_parameters": {"score": {"method": "sqrt"}}},
    )


def _artist_with_mark(figure, mark_id: str):
    for axes in figure.axes:
        for artist in axes.get_children():
            if getattr(artist, "_pyccc_mark_id", None) == mark_id:
                return artist, None
            mark_ids = tuple(getattr(artist, "_pyccc_mark_ids", ()))
            if mark_id in mark_ids:
                return artist, mark_ids.index(mark_id)
    raise AssertionError(f"No artist carries {mark_id}.")


@pytest.mark.parametrize(
    ("make_plot", "label", "expected_ligands"),
    [
        (
            lambda result: cp.net_circle(result, pathway=["P1"]),
            "A → B",
            ["L1", "L2"],
        ),
        (
            lambda result: cp.rank_signaling(result, top_n=2),
            "P1",
            ["L1", "L2"],
        ),
        (
            lambda result: cp.bubble(result, top_n=4),
            "A → B | L2–R2",
            ["L2"],
        ),
    ],
)
def test_matplotlib_rendered_primitive_pick_traces_rows(
    make_plot,
    label,
    expected_ligands,
):
    result = _result()
    axes = make_plot(result)
    primitives = pc.matplotlib_primitives(axes.figure)
    primitive = next(item for item in primitives if item.mark_label == label)
    artist, point_index = _artist_with_mark(
        axes.figure,
        primitive.mark_id,
    )
    event = SimpleNamespace(
        artist=artist,
        ind=[] if point_index is None else [point_index],
    )

    traced = pc.trace_matplotlib_pick(result, event)

    assert traced.mark_id == primitive.mark_id
    assert traced.rows["ligand"].tolist() == expected_ligands
    assert artist.get_picker() is not None
    plt.close(axes.figure)


def test_matplotlib_pick_connection_invokes_trace_callback():
    result = _result()
    axes = cp.net_circle(result, pathway=["P1"])
    primitive = next(
        item
        for item in pc.matplotlib_primitives(axes.figure)
        if item.mark_label == "A → B"
    )
    artist, point_index = _artist_with_mark(
        axes.figure,
        primitive.mark_id,
    )
    observed = []
    connection_id = pc.enable_matplotlib_trace(
        axes,
        result,
        callback=lambda selection, event: observed.append(selection),
    )
    event = SimpleNamespace(
        artist=artist,
        ind=[] if point_index is None else [point_index],
    )

    axes.figure.canvas.callbacks.process("pick_event", event)

    assert observed[0].mark_id == primitive.mark_id
    assert axes.figure._pyccc_last_trace_selection.mark_id == (
        primitive.mark_id
    )
    axes.figure.canvas.mpl_disconnect(connection_id)
    plt.close(axes.figure)


@pytest.mark.parametrize(
    ("make_plot", "label", "expected_ligands"),
    [
        (
            lambda result: ci.interactive_network_edges(
                result,
                pathways=["P1"],
            ),
            "A → B",
            ["L1", "L2"],
        ),
        (
            lambda result: ci.interactive_pathway_bar(result, top_n=2),
            "P1",
            ["L1", "L2"],
        ),
        (
            lambda result: ci.interactive_bubble(result, top_n=4),
            "A → B | L2–R2",
            ["L2"],
        ),
    ],
)
def test_plotly_click_customdata_traces_rows(
    make_plot,
    label,
    expected_ligands,
):
    pytest.importorskip("plotly")
    result = _result()
    figure = make_plot(result)
    primitive = next(
        item
        for item in pc.plotly_primitives(figure)
        if item.mark_label == label
    )
    path = primitive.object_path
    curve_index = int(path.split("figure.data[", 1)[1].split("]", 1)[0])
    trace = figure.data[curve_index]
    if "][" in path:
        indexes = [
            int(value)
            for value in path.split(".customdata[", 1)[1]
            .replace("]", "")
            .split("[")
        ]
        customdata = trace.customdata[indexes[0]][indexes[1]]
    else:
        point_index = int(path.rsplit("[", 1)[1].rstrip("]"))
        customdata = trace.customdata[point_index]
    event = {"points": [{"customdata": customdata}]}

    traced = pc.trace_plotly_event(result, event)

    assert traced.mark_id == primitive.mark_id
    assert traced.rows["ligand"].tolist() == expected_ligands
    assert "mark_id=%{customdata[0]}" in trace.hovertemplate


@pytest.mark.parametrize(
    ("make_plot", "label", "expected_ligands"),
    [
        (
            lambda result: cg.network_edges(
                result,
                pathways=["P1"],
            ),
            "A → B",
            ["L1", "L2"],
        ),
        (
            lambda result: cg.rank_signaling(result, top_n=2),
            "P1",
            ["L1", "L2"],
        ),
        (
            lambda result: cg.bubble(result, top_n=4),
            "A → B | L2–R2",
            ["L2"],
        ),
    ],
)
def test_plotnine_built_layer_row_traces_rows(
    make_plot,
    label,
    expected_ligands,
):
    pytest.importorskip("plotnine")
    result = _result()
    plot = make_plot(result)
    primitive = next(
        item
        for item in pc.plotnine_built_primitives(plot)
        if item.mark_label == label
    )

    mark_id = pc.plotnine_mark_id(
        plot,
        layer_index=int(primitive.geometry["layer_index"]),
        row_index=int(primitive.geometry["row_index"]),
    )
    traced = result.trace(mark_id)

    assert mark_id == primitive.mark_id
    assert traced.rows["ligand"].tolist() == expected_ligands


@pytest.mark.parametrize(
    ("make_plot", "label"),
    [
        (
            lambda result: cp.net_circle(result, pathway=["P1"]),
            "A → B",
        ),
        (
            lambda result: cp.rank_signaling(result, top_n=2),
            "P1",
        ),
        (
            lambda result: cp.bubble(result, top_n=4),
            "A → B | L2–R2",
        ),
    ],
)
def test_svg_elements_and_static_sidecar_address_rendered_marks(
    tmp_path,
    make_plot,
    label,
):
    result = _result()
    axes = make_plot(result)
    output = cp.save_figure(
        axes.figure,
        tmp_path / f"{label[:2]}.pdf",
        also_svg=True,
    )
    svg = output.with_suffix(".svg")
    sidecar = svg.with_name(f"{svg.name}.trace.json")
    archive = pc.load_render_trace_sidecar(sidecar, result=result)
    primitive = archive.select(
        renderer="matplotlib",
        page=1,
        mark_label=label,
    )
    svg_text = svg.read_text(encoding="utf-8")
    svg_root = ET.parse(svg).getroot()
    element = next(
        item
        for item in svg_root.iter()
        if item.get("data-pyccc-mark-id") == primitive.mark_id
    )

    assert f'data-pyccc-mark-id="{primitive.mark_id}"' in svg_text
    assert primitive.geometry["page_fraction_bbox"]
    assert primitive.trace(result).mark_id == primitive.mark_id
    assert pc.trace_svg_element(result, element).mark_id == primitive.mark_id
    plt.close(axes.figure)


def test_pdf_geometry_and_result_archive_round_trip_in_fresh_process(tmp_path):
    result = _result()
    axes = cp.rank_signaling(result, top_n=2)
    output = cp.save_figure(
        axes.figure,
        tmp_path / "pathways.pdf",
        also_svg=False,
    )
    sidecar = output.with_name(f"{output.name}.trace.json")
    render_archive = pc.load_render_trace_sidecar(sidecar, result=result)
    primitive = render_archive.select(
        renderer="matplotlib",
        page=1,
        mark_label="P1",
    )
    x0, y0, x1, y1 = primitive.geometry["page_fraction_bbox"]
    assert render_archive.select_at(
        page=1,
        x=(x0 + x1) / 2.0,
        y=(y0 + y1) / 2.0,
    ).mark_id == primitive.mark_id
    result_archive = result.to_file(tmp_path / "analysis.pyccc")

    script = """
import json
import sys
import pyccc

result = pyccc.CCCResult.from_file(sys.argv[1])
archive = pyccc.load_render_trace_sidecar(sys.argv[2], result=result)
primitive = archive.select(
    renderer="matplotlib", page=1, mark_label="P1"
)
selection = primitive.trace(result)
print(json.dumps({
    "mark_id": primitive.mark_id,
    "ligands": selection.rows["ligand"].tolist(),
    "formula": selection.formula,
}, sort_keys=True))
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(result_archive),
            str(sidecar),
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    )
    observed = json.loads(completed.stdout)

    assert observed["mark_id"] == primitive.mark_id
    assert observed["ligands"] == ["L1", "L2"]
    assert "sum(prob)" in observed["formula"]
    plt.close(axes.figure)


def test_plotnine_export_persists_renderer_mapping(tmp_path):
    pytest.importorskip("plotnine")
    result = _result()
    plot = cg.bubble(result, top_n=4)
    svg = cg.save_ggplot(
        plot,
        tmp_path / "plotnine.svg",
        width=5,
        height=4,
        verbose=False,
    )
    plotnine_archive = pc.load_render_trace_sidecar(svg.with_name(
        f"{svg.name}.trace.json"
    ))
    assert {
        primitive.renderer for primitive in plotnine_archive.primitives
    } == {"plotnine"}
    assert "data-pyccc-mark-id" in svg.read_text(encoding="utf-8")


def test_plotly_export_persists_renderer_mapping(tmp_path):
    pytest.importorskip("plotly")
    result = _result()
    figure = ci.interactive_bubble(result, top_n=4)
    html = ci.save_interactive_html(
        figure,
        tmp_path / "plotly.html",
        include_plotlyjs=False,
    )
    plotly_archive = pc.load_render_trace_sidecar(
        html.with_name(f"{html.name}.trace.json")
    )
    assert {
        primitive.renderer for primitive in plotly_archive.primitives
    } == {"plotly"}
    assert all(
        primitive.object_path.startswith("figure.data[")
        for primitive in plotly_archive.primitives
    )


def test_report_sidecar_locates_marks_by_pdf_page_and_panel(tmp_path):
    result = _result()
    report = pc.save_cellchat_report(result, tmp_path / "report.pdf")
    archive = pc.load_render_trace_sidecar(
        report.with_name(f"{report.name}.trace.json"),
        result=result,
    )

    assert {
        (primitive.page, primitive.panel, primitive.view_type)
        for primitive in archive.primitives
    }.issuperset(
        {
            (2, "global-network", "network_edge"),
            (3, "ranked-pathways", "pathway_bar"),
            (3, "top-lr-programs", "lr_bubble"),
        }
    )
    pathway = archive.select(
        renderer="matplotlib",
        page=3,
        panel="ranked-pathways",
        mark_label="P1",
    )
    assert pathway.trace(result).rows["ligand"].tolist() == [
        "L1",
        "L2",
    ]
