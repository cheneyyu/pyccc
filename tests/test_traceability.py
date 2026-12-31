from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import pyccc as pc
import pyccc.ggplot as cg
import pyccc.interactive as ci
import pyccc.plotting as cp
from pyccc._plot_data import get_trace_views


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
        metadata={
            "inference_parameters": {
                "schema_version": 1,
                "score": {"method": "sqrt"},
                "permutation_and_fdr": {"n_permutations": 0},
            }
        },
    )


def _attached_view(target, view_type: str):
    return next(
        view
        for view in get_trace_views(target)
        if view.view_type == view_type
    )


def test_result_prepare_and_trace_cover_three_scientific_views():
    result = _result()
    network = result.prepare_network_edges(value="prob", pathway=["P1"])
    pathways = result.prepare_pathway_bars(
        top_n=1,
        significant_only=True,
        pvalue_cutoff=0.05,
    )
    bubbles = result.prepare_lr_bubbles(
        sources=["A"],
        targets=["B"],
        top_n=2,
        size_by="pvalue",
    )

    assert {view.view_type for view in result.trace_views} == {
        "network_edge",
        "pathway_bar",
        "lr_bubble",
    }
    edge = network.marks.query("source == 'A' and target == 'B'").iloc[0]
    traced = result.trace(edge["mark_id"])
    assert traced.rows["ligand"].tolist() == ["L1", "L2"]
    assert traced.rows["row_id"].tolist() == network.mapping.loc[
        network.mapping["mark_id"] == edge["mark_id"],
        "row_id",
    ].tolist()
    assert traced.filters["pathways"] == ["P1"]
    assert traced.formula == (
        "value = sum(prob) over contributing interaction rows"
    )
    assert traced.inference_parameters["score"]["method"] == "sqrt"
    assert pathways.filters["significance_column"] == "qvalue"
    assert set(bubbles.marks["interaction"]) == {"L1 - R1", "L2 - R2"}


def test_row_and_mark_ids_are_stable_for_independent_results():
    first = _result()
    second = _result()
    first_view = first.prepare_network_edges()
    second_view = second.prepare_network_edges()

    assert first.interactions["row_id"].is_unique
    assert first.interactions["row_id"].tolist() == second.interactions[
        "row_id"
    ].tolist()
    pd.testing.assert_frame_equal(first_view.marks, second_view.marks)
    pd.testing.assert_frame_equal(first_view.mapping, second_view.mapping)


def test_supplied_row_ids_are_recomputed_from_full_row_content():
    reference = _result()
    interactions = reference.interactions.copy()
    interactions["row_id"] = [
        f"externally-supplied-{index}"
        for index in range(len(interactions))
    ]
    reconstructed = pc.CCCResult(
        interactions=interactions,
        groupby=reference.groupby,
        groups=reference.groups,
        condition=reference.condition,
        lr_name=reference.lr_name,
        pvalue_cutoff=reference.pvalue_cutoff,
        metadata=reference.metadata,
    )

    assert reconstructed.interactions["row_id"].tolist() == reference.interactions[
        "row_id"
    ].tolist()
    assert not reconstructed.interactions["row_id"].str.startswith(
        "externally-supplied"
    ).any()


def test_row_mark_and_result_identity_change_after_content_mutation():
    result = _result()
    prepared = result.prepare_network_edges()
    old_row_ids = result.interactions["row_id"].tolist()
    old_fingerprint = prepared.result_fingerprint
    old_mark_id = prepared.marks.query(
        "source == 'A' and target == 'B'"
    ).iloc[0]["mark_id"]

    result.interactions.loc[0, "prob"] = 9.0

    with pytest.raises(ValueError, match="stale prepared view"):
        prepared.trace(result, old_mark_id)

    current = result.prepare_network_edges()
    current_mark_id = current.marks.query(
        "source == 'A' and target == 'B'"
    ).iloc[0]["mark_id"]
    current_row_ids = result.interactions["row_id"].tolist()

    assert current_row_ids[0] != old_row_ids[0]
    assert current_row_ids[1:] == old_row_ids[1:]
    assert current.result_fingerprint != old_fingerprint
    assert current_mark_id != old_mark_id


def test_trace_rejects_a_view_after_result_context_mutation():
    result = _result()
    prepared = result.prepare_pathway_bars()
    mark_id = prepared.marks.iloc[0]["mark_id"]

    result.condition = "changed-condition"

    with pytest.raises(ValueError, match="analysis context has changed"):
        result.trace(mark_id)


def test_row_mark_and_fingerprint_identity_ignore_dataframe_column_order():
    first = _result()
    content = first.interactions.drop(columns="row_id")
    reordered = content.loc[:, list(reversed(content.columns))]
    second = pc.CCCResult(
        interactions=reordered,
        groupby=first.groupby,
        groups=first.groups,
        condition=first.condition,
        lr_name=first.lr_name,
        pvalue_cutoff=first.pvalue_cutoff,
        metadata=first.metadata,
    )
    first_view = first.prepare_network_edges()
    second_view = second.prepare_network_edges()

    assert first.interactions["row_id"].tolist() == second.interactions[
        "row_id"
    ].tolist()
    assert first_view.result_fingerprint == second_view.result_fingerprint
    pd.testing.assert_frame_equal(first_view.marks, second_view.marks)
    pd.testing.assert_frame_equal(first_view.mapping, second_view.mapping)


def test_three_backends_use_identical_prepared_mappings():
    pytest.importorskip("plotnine")
    pytest.importorskip("plotly")
    result = _result()

    matplotlib_network = _attached_view(
        cp.net_circle(result).figure,
        "network_edge",
    )
    plotnine_network = _attached_view(
        cg.network_edges(result),
        "network_edge",
    )
    plotly_network = _attached_view(
        ci.interactive_network_edges(result),
        "network_edge",
    )

    matplotlib_pathway = _attached_view(
        cp.rank_signaling(result).figure,
        "pathway_bar",
    )
    plotnine_pathway = _attached_view(
        cg.rank_signaling(result),
        "pathway_bar",
    )
    plotly_pathway = _attached_view(
        ci.interactive_pathway_bar(result),
        "pathway_bar",
    )

    matplotlib_bubble = _attached_view(
        cp.bubble(result).figure,
        "lr_bubble",
    )
    plotnine_bubble = _attached_view(cg.bubble(result), "lr_bubble")
    plotly_bubble = _attached_view(
        ci.interactive_bubble(result),
        "lr_bubble",
    )

    for views in (
        (matplotlib_network, plotnine_network, plotly_network),
        (matplotlib_pathway, plotnine_pathway, plotly_pathway),
        (matplotlib_bubble, plotnine_bubble, plotly_bubble),
    ):
        reference = views[0]
        for observed in views[1:]:
            assert observed.view_id == reference.view_id
            pd.testing.assert_frame_equal(observed.marks, reference.marks)
            pd.testing.assert_frame_equal(
                observed.mapping,
                reference.mapping,
            )
    plt.close("all")


def test_static_sidecar_can_be_loaded_and_traced(tmp_path):
    result = _result()
    ax = cp.net_circle(result, pathway=["P1"])
    mark_id = _attached_view(ax.figure, "network_edge").marks.iloc[0][
        "mark_id"
    ]
    artifact = cp.save_figure(
        ax.figure,
        tmp_path / "network.pdf",
        also_svg=True,
    )
    pdf_sidecar = artifact.with_name(f"{artifact.name}.trace.json")
    svg = artifact.with_suffix(".svg")
    svg_sidecar = svg.with_name(f"{svg.name}.trace.json")

    assert pdf_sidecar.exists()
    assert svg_sidecar.exists()
    assert mark_id in svg.read_text(encoding="utf-8")
    fresh_result = _result()
    loaded = fresh_result.load_trace_sidecar(pdf_sidecar)
    assert loaded[0].view_type == "network_edge"
    assert fresh_result.trace(mark_id).rows["ligand"].tolist() == [
        "L1",
        "L2",
    ]

    changed_result = _result()
    changed_result.interactions.loc[0, "prob"] = 9.0
    with pytest.raises(ValueError, match="stale or was produced"):
        changed_result.load_trace_sidecar(pdf_sidecar)


def test_archive_write_fails_closed_for_stale_registered_views(tmp_path):
    result = _result()
    result.prepare_network_edges()
    result.interactions.loc[0, "prob"] = 9.0
    archive = tmp_path / "stale.pyccc"

    with pytest.raises(ValueError, match="stale registered trace views"):
        result.to_file(archive)
    assert not archive.exists()

    current = result.prepare_network_edges()
    assert result.trace_views == (current,)
    written = result.to_file(tmp_path / "current.pyccc")
    restored = pc.CCCResult.from_file(written)
    assert restored.trace_views[0].result_fingerprint == (
        current.result_fingerprint
    )


def test_registered_views_round_trip_in_a_fresh_python_process(tmp_path):
    result = _result()
    network = result.prepare_network_edges(pathway=["P1"])
    result.prepare_pathway_bars(top_n=2)
    result.prepare_lr_bubbles(top_n=3, top_pairs=2)
    mark_id = network.marks.iloc[0]["mark_id"]
    expected = result.trace(mark_id)
    archive = result.to_file(tmp_path / "result.pyccc")

    script = """
import json
import sys
from pyccc import CCCResult

result = CCCResult.from_file(sys.argv[1])
traced = result.trace(sys.argv[2])
print(json.dumps({
    "view_count": len(result.trace_views),
    "row_ids": traced.rows["row_id"].tolist(),
    "filters": traced.filters,
    "formula": traced.formula,
    "inference_parameters": traced.inference_parameters,
}, sort_keys=True))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(archive), str(mark_id)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    )
    observed = json.loads(completed.stdout)

    assert observed["view_count"] == 3
    assert observed["row_ids"] == expected.rows["row_id"].tolist()
    assert observed["filters"] == expected.filters
    assert observed["formula"] == expected.formula
    assert (
        observed["inference_parameters"]
        == expected.inference_parameters
    )
    restored = pc.CCCResult.from_file(archive)
    pd.testing.assert_frame_equal(
        restored.interactions,
        result.interactions,
        check_exact=True,
    )


def test_compute_communication_records_reproducible_inference_parameters():
    adata = AnnData(
        np.array(
            [
                [4.0, 0.0],
                [3.0, 0.0],
                [0.0, 5.0],
                [0.0, 4.0],
            ]
        ),
        obs=pd.DataFrame(
            {
                "cell_type": ["A", "A", "B", "B"],
                "donor": ["d1", "d2", "d1", "d2"],
            }
        ),
        var=pd.DataFrame(index=["L1", "R1"]),
    )
    lr = pd.DataFrame(
        {
            "ligand": ["L1"],
            "receptor": ["R1"],
            "pathway": ["P1"],
            "prior": [0.8],
        }
    )
    result = pc.compute_communication(
        adata,
        "cell_type",
        lr,
        min_pct=0.0,
        min_expr=0.0,
        aggregate="mean",
        trim=0.2,
        clip_quantile=0.95,
        population_size=True,
        score_method="sqrt",
        complex_aggregate="geometric_mean",
        n_permutations=2,
        permutation_block_key="donor",
        random_state=7,
        pvalue_cutoff=0.1,
        downsample_per_group=1,
        downsample_repeats=2,
        de_gate=False,
        lr_score_column="prior",
        lr_score_power=2.0,
        fdr_scope="source_target",
        array_backend="cpu",
    )
    parameters = result.metadata["inference_parameters"]

    assert parameters["schema_version"] == 1
    assert parameters["expression"] == {
        "min_pct": 0.0,
        "min_expr": 0.0,
        "aggregate": "mean",
        "trim": 0.2,
        "clip_quantile": 0.95,
        "population_size": True,
    }
    assert parameters["permutation_and_fdr"] == {
        "n_permutations": 2,
        "permutation_block_key": "donor",
        "random_state": 7,
        "pvalue_cutoff": 0.1,
        "fdr_scope": "source_target",
    }
    assert parameters["score"]["lr_score_column_resolved"] == "prior"
    assert parameters["score"]["lr_score_power"] == 2.0
    assert parameters["downsampling"] == {
        "per_group": 1,
        "repeats": 2,
    }
    traced_view = result.prepare_pathway_bars()
    traced = result.trace(traced_view.marks.iloc[0]["mark_id"])
    assert traced.inference_parameters == parameters
