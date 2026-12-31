from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import pyccc as pc
import pyccc.plotting as cp


def _result(condition: str, probabilities: list[float]) -> pc.CCCResult:
    return pc.CCCResult(
        interactions=pd.DataFrame(
            {
                "source": ["A", "A", "B", "B"],
                "target": ["B", "A", "A", "B"],
                "ligand": ["L1", "L2", "L3", "L4"],
                "receptor": ["R1", "R2", "R3", "R4"],
                "pathway": ["P1", "P1", "P2", "P2"],
                "prob": probabilities,
                "pvalue": [0.01, 0.02, 0.03, 0.04],
            }
        ),
        groupby="cell_type",
        groups=["A", "B"],
        condition=condition,
        lr_name="toy",
        metadata={"inference_parameters": {"method": "toy-score"}},
    )


def test_two_parent_condition_contrast_has_signed_contributions():
    a = _result("treated", [2.0, 1.0, 0.5, 0.2])
    b = _result("control", [1.0, 0.25, 0.75, 0.1])

    contrast = pc.prepare_condition_contrast(a, b)
    mark = contrast.marks.query("source == 'A' and target == 'B'").iloc[0]
    selection = contrast.trace(mark["mark_id"])

    assert mark["value_a"] == pytest.approx(2.0)
    assert mark["value_b"] == pytest.approx(1.0)
    assert mark["delta"] == pytest.approx(1.0)
    assert len(selection.parent_results) == 2
    assert {
        parent["result_fingerprint"]
        for parent in selection.parent_results
    } == {
        a.prepare_network_edges().result_fingerprint,
        b.prepare_network_edges().result_fingerprint,
    }
    assert selection.contributions["coefficient"].tolist() == [1.0, -1.0]
    assert set(selection.contributions["role"]) == {
        "condition_a",
        "condition_b",
    }
    assert set(selection.rows["_trace_parent_role"]) == {
        "condition_a",
        "condition_b",
    }
    assert (
        selection.contributions["upstream_row_instance_id"].astype(str)
        .str.startswith("row-sha256-")
        .all()
    )
    operations = [
        step["operation"] for step in selection.transformation["steps"]
    ]
    assert operations == [
        "parent_select",
        "parent_select",
        "groupby_aggregate",
        "groupby_aggregate",
        "signed_contrast",
    ]


def test_condition_contrast_keeps_empty_parent_and_categorical_condition():
    a = _result("treated", [2.0, 1.0, 0.5, 0.2])
    b = _result("control", [1.0, 0.25, 0.75, 0.1])
    a.interactions["condition"] = pd.Categorical(["old"] * len(a.interactions))
    b.interactions["condition"] = pd.Categorical(["old"] * len(b.interactions))
    b.interactions["pvalue"] = 1.0

    contrast = pc.prepare_condition_contrast(
        a,
        b,
        significant_only=True,
        pvalue_cutoff=0.05,
    )
    selection = contrast.trace(contrast.marks.iloc[0]["mark_id"])

    assert len(selection.parent_results) == 2
    assert set(contrast.result.interactions["condition"]) == {"old"}
    assert set(contrast.result.interactions["_trace_parent_label"]) == {
        "treated"
    }
    assert selection.contributions["coefficient"].eq(1.0).all()


def test_condition_contrast_separates_semantic_and_state_identity():
    first = pc.prepare_condition_contrast(
        _result("treated", [2.0, 1.0, 0.5, 0.2]),
        _result("control", [1.0, 0.25, 0.75, 0.1]),
    )
    second = pc.prepare_condition_contrast(
        _result("treated", [2.5, 1.0, 0.5, 0.2]),
        _result("control", [1.0, 0.25, 0.75, 0.1]),
    )
    first_mark = first.marks.query(
        "source == 'A' and target == 'B'"
    ).iloc[0]
    second_mark = second.marks.query(
        "source == 'A' and target == 'B'"
    ).iloc[0]

    assert first_mark["semantic_mark_id"] == second_mark["semantic_mark_id"]
    assert first_mark["mark_version_id"] != second_mark["mark_version_id"]
    assert first.view.semantic_view_id == second.view.semantic_view_id
    assert first.view.view_version_id != second.view.view_version_id
    assert {
        parent["parent_id"] for parent in first.view.parent_results
    } == {
        parent["parent_id"] for parent in second.view.parent_results
    }
    assert {
        parent["result_fingerprint"]
        for parent in first.view.parent_results
    } != {
        parent["result_fingerprint"]
        for parent in second.view.parent_results
    }


def test_condition_contrast_archive_and_static_sidecar_round_trip(
    tmp_path: Path,
):
    contrast = pc.prepare_condition_contrast(
        _result("treated", [2.0, 1.0, 0.5, 0.2]),
        _result("control", [1.0, 0.25, 0.75, 0.1]),
    )
    archive = contrast.to_file(tmp_path / "contrast.pyccc")
    axis = pc.plot_condition_contrast(contrast)
    primitive = next(
        item
        for item in pc.matplotlib_primitives(axis.figure)
        if item.mark_label == "A → B"
    )
    artist = next(
        artist
        for artist in axis.get_children()
        if getattr(artist, "_pyccc_mark_id", None) == primitive.mark_id
    )
    picked = pc.trace_matplotlib_pick(
        contrast.result,
        SimpleNamespace(artist=artist, ind=[]),
    )
    assert picked.mark_id == primitive.mark_id
    artifact = cp.save_figure(
        axis.figure,
        tmp_path / "contrast.pdf",
        also_svg=False,
    )
    plt.close(axis.figure)

    restored = pc.DerivedTraceResult.from_file(archive)
    visual = pc.load_render_trace_sidecar(
        str(artifact) + ".trace.json",
        result=restored.result,
    )
    primitive = visual.select(
        renderer="matplotlib",
        mark_label="A → B",
    )
    selection = primitive.trace(restored.result)

    assert selection.mark["delta"] == pytest.approx(1.0)
    assert selection.contributions["coefficient"].tolist() == [1.0, -1.0]
    assert primitive.geometry["page_fraction_bbox"]

    code = """
import json
import pyccc as pc
restored = pc.DerivedTraceResult.from_file(r'{archive}')
mark_id = restored.marks.query("source == 'A' and target == 'B'").iloc[0].mark_id
selection = restored.trace(mark_id)
print(json.dumps({{
    "rows": len(selection.rows),
    "parents": len(selection.parent_results),
    "coefficients": selection.contributions["coefficient"].tolist(),
}}))
""".format(archive=archive)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload == {
        "rows": 2,
        "parents": 2,
        "coefficients": [1.0, -1.0],
    }


def test_signaling_role_preserves_same_row_in_two_roles():
    result = _result("treated", [2.0, 1.0, 0.5, 0.2])
    view = pc.prepare_signaling_roles(result)
    mark = view.marks.query("group == 'A' and pathway == 'P1'").iloc[0]
    selection = result.trace(mark["mark_id"])

    assert mark["outgoing"] == pytest.approx(3.0)
    assert mark["incoming"] == pytest.approx(1.0)
    assert mark["total"] == pytest.approx(4.0)
    autocrine = selection.contributions[
        selection.contributions["row_instance_id"].duplicated(False)
    ]
    assert len(autocrine) == 2
    assert set(autocrine["role"]) == {"outgoing", "incoming"}
    assert len(selection.rows) == 2
    assert selection.contributions["coefficient"].eq(1.0).all()
    assert any(
        step["operation"] == "role_fanout"
        for step in selection.transformation["steps"]
    )


def test_signaling_role_rendered_primitive_and_archive_round_trip(
    tmp_path: Path,
):
    result = _result("treated", [2.0, 1.0, 0.5, 0.2])
    view = pc.prepare_signaling_roles(result)
    axis = pc.plot_signaling_roles(result, view)
    primitive = next(
        item
        for item in pc.matplotlib_primitives(axis.figure)
        if item.mark_label == "A | P1"
    )
    artist = next(
        artist
        for artist in axis.get_children()
        if primitive.mark_id
        in tuple(getattr(artist, "_pyccc_mark_ids", ()))
    )
    point_index = tuple(artist._pyccc_mark_ids).index(primitive.mark_id)
    event = SimpleNamespace(artist=artist, ind=[point_index])
    selection = pc.trace_matplotlib_pick(result, event)
    assert selection.mark_id == primitive.mark_id

    artifact = cp.save_figure(
        axis.figure,
        tmp_path / "roles.svg",
        also_svg=False,
    )
    archive = result.to_file(tmp_path / "roles.pyccc")
    plt.close(axis.figure)
    restored = pc.CCCResult.from_file(archive)
    visual = pc.load_render_trace_sidecar(
        str(artifact) + ".trace.json",
        result=restored,
    )
    recovered = visual.select(mark_label="A | P1").trace(restored)

    assert recovered.mark["total"] == pytest.approx(4.0)
    assert len(recovered.contributions) == 3
    assert set(recovered.contributions["role"]) == {
        "outgoing",
        "incoming",
    }


def test_traceability_coverage_matrix_is_explicit_about_scope():
    coverage = pc.traceability_coverage_matrix().set_index("view")

    assert coverage.loc["condition contrast", "multi_parent_result"] == "yes"
    assert (
        coverage.loc[
            "interactive Plotly network/bar/bubble",
            "renderer_level_selection",
        ]
        == "Plotly hover/click/select"
    )
    assert (
        coverage.loc[
            "signaling-role point",
            "signed_or_weighted_contribution",
        ]
        == "role-specific fan-out"
    )
    assert coverage.loc["heatmap", "implementation_status"] == "partial"
    assert coverage.loc["spatial", "implementation_status"] == "no"
    assert coverage.loc["report", "implementation_status"] == "partial"
