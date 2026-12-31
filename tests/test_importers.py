from __future__ import annotations

import pandas as pd
import pytest

import pyccc as pc
from pyccc.importers import (
    ImportProvenance,
    ScoreSpec,
    import_cellchat_results,
    import_liana_results,
)
from pyccc.liana_bridge import from_liana_results


def _provenance(method: str) -> ImportProvenance:
    return ImportProvenance(
        upstream_method=method,
        method_version="test-version",
        upstream_resource="test-resource",
        resource_version="test-resource-version",
        result_type="row_table",
        source_artifact="input.tsv",
        source_sha256="a" * 64,
        parameters={"seed": 1},
        inputs={
            "anndata_source": {"sha256": "b" * 64},
            "lr_table": {"sha256": "c" * 64},
        },
    )


def test_structured_import_api_is_public():
    assert pc.ScoreSpec is ScoreSpec
    assert pc.ImportProvenance is ImportProvenance
    assert pc.import_cellchat_results is import_cellchat_results
    assert pc.import_liana_results is import_liana_results


def test_cellchat_import_preserves_metrics_and_roundtrips(tmp_path):
    raw = pd.DataFrame(
        {
            "source": ["A", "A", "B"],
            "target": ["B", "B", "A"],
            "interaction_name": ["L1_R1", "L2_R2", "L1_R1"],
            "prob": [0.2, 0.3, 0.4],
            "pvalue": [0.01, 0.02, 0.03],
            "custom_stat": [7.0, 8.0, 9.0],
        }
    )
    lr = pd.DataFrame(
        {
            "interaction_name": ["L1_R1", "L2_R2"],
            "ligand": ["L1", "L2"],
            "receptor": ["R1", "R2_R3"],
            "pathway_name": ["P1", "P2"],
            "annotation": ["Secreted Signaling", "Secreted Signaling"],
        }
    )
    result = import_cellchat_results(
        raw,
        lr_metadata=lr,
        groupby="cell_type",
        condition="case",
        provenance=_provenance("CellChat"),
    )

    assert result.interactions["score"].tolist() == [0.2, 0.3, 0.4]
    assert "upstream__custom_stat" in result.interactions
    assert result.interactions["upstream__custom_stat"].tolist() == [7.0, 8.0, 9.0]
    assert result.interactions["score_name"].eq("prob").all()
    assert result.interactions["receptor_is_complex"].tolist() == [False, True, False]
    assert result.interactions["upstream_row_id"].is_unique
    assert result.metadata["external_import"]["score_transform"] == "identity"
    assert result.provenance["inputs"]["anndata_source"]["sha256"] == "b" * 64
    assert result.provenance["inputs"]["lr_table"]["sha256"] == "c" * 64

    view = result.prepare_network_edges(value="score")
    mark = view.marks.query("source == 'A' and target == 'B'").iloc[0]
    trace = result.trace(mark["mark_id"])
    assert trace.rows["score"].sum() == pytest.approx(0.5)
    assert trace.formula == "value = sum(score) over contributing interaction rows"

    archive = result.to_file(tmp_path / "cellchat.pyccc")
    restored = type(result).from_file(archive)
    restored_trace = restored.trace(mark["mark_id"])
    assert trace.rows.columns.tolist() == restored_trace.rows.columns.tolist()
    assert trace.rows["row_id"].tolist() == restored_trace.rows["row_id"].tolist()
    assert trace.rows["upstream_row_id"].tolist() == restored_trace.rows[
        "upstream_row_id"
    ].tolist()
    assert trace.rows["score"].tolist() == restored_trace.rows["score"].tolist()
    assert (
        restored.metadata["external_import"]["provenance"]["upstream_method"]
        == "CellChat"
    )
    assert (
        restored.provenance["inputs"]["upstream_result"]["sha256"] == "a" * 64
    )


def test_liana_import_keeps_rank_orientation_and_every_source_column(tmp_path):
    raw = pd.DataFrame(
        {
            "source": ["A", "A", "B"],
            "target": ["B", "B", "A"],
            "ligand_complex": ["L1", "L2_L3", "L1"],
            "receptor_complex": ["R1", "R2", "R1"],
            "lr_means": [1.2, 2.3, 1.4],
            "cellphone_pvals": [0.01, 0.20, 0.03],
            "specificity_rank": [0.2, 0.5, 0.3],
            "magnitude_rank": [0.1, 0.4, 0.2],
        }
    )
    spec = ScoreSpec(
        value_column="magnitude_rank",
        name="magnitude_rank",
        semantics="LIANA magnitude rank; lower is stronger",
        higher_is_better=False,
        scale="rank_[0,1]",
        pvalue_column="cellphone_pvals",
        pvalue_semantics="component-specific p-value",
        auxiliary_statistics={"specificity_rank": "auxiliary rank"},
    )
    result = import_liana_results(
        raw,
        groupby="cell_type",
        condition="case",
        score_spec=spec,
        provenance=_provenance("LIANA+"),
    )

    assert result.interactions["score"].tolist() == [0.1, 0.4, 0.2]
    assert not result.interactions["higher_is_better"].any()
    assert result.interactions["pathway"].eq("unannotated").all()
    assert result.interactions["pvalue_semantics"].eq(
        "component-specific p-value"
    ).all()
    assert (
        result.metadata["external_import"]["score_spec"][
            "auxiliary_statistics"
        ]["specificity_rank"]
        == "auxiliary rank"
    )
    for column in raw.columns:
        assert f"upstream__{column}" in result.interactions
    assert "prob" not in result.interactions
    assert result.interactions["ligand_is_complex"].tolist() == [False, True, False]

    view = result.prepare_network_edges(value="score")
    selected = view.marks.iloc[0]["mark_id"]
    before = result.trace(selected)
    archive = result.to_file(tmp_path / "liana.pyccc")
    restored = type(result).from_file(archive)
    after = restored.trace(selected)
    assert before.mark == after.mark
    assert before.filters == after.filters
    assert before.formula == after.formula
    assert before.rows["upstream_row_id"].tolist() == after.rows[
        "upstream_row_id"
    ].tolist()


def test_importers_reject_missing_metric_and_ambiguous_cellchat_metadata():
    raw = pd.DataFrame(
        {
            "source": ["A"],
            "target": ["B"],
            "interaction_name": ["L_R"],
            "prob": [0.1],
        }
    )
    duplicated_lr = pd.DataFrame(
        {
            "interaction_name": ["L_R", "L_R"],
            "ligand": ["L", "L"],
            "receptor": ["R", "R"],
        }
    )
    with pytest.raises(ValueError, match="duplicate interaction keys"):
        import_cellchat_results(
            raw,
            lr_metadata=duplicated_lr,
            groupby="cell_type",
        )

    liana = pd.DataFrame(
        {
            "source": ["A"],
            "target": ["B"],
            "ligand_complex": ["L"],
            "receptor_complex": ["R"],
            "magnitude_rank": [0.1],
        }
    )
    bad_spec = ScoreSpec(
        value_column="missing",
        name="missing",
        semantics="missing",
        higher_is_better=True,
        scale="arbitrary",
    )
    with pytest.raises(ValueError, match="missing required columns"):
        import_liana_results(
            liana,
            groupby="cell_type",
            score_spec=bad_spec,
        )


def test_duplicate_upstream_semantic_rows_keep_multiplicity():
    raw = pd.DataFrame(
        {
            "source": ["A", "A"],
            "target": ["B", "B"],
            "ligand_complex": ["L", "L"],
            "receptor_complex": ["R", "R"],
            "magnitude_rank": [0.1, 0.1],
        }
    )
    result = import_liana_results(raw, groupby="cell_type")
    assert result.interactions["upstream_row_id"].is_unique
    assert result.interactions["row_id"].is_unique
    view = result.prepare_network_edges(value="score")
    trace = result.trace(view.marks.iloc[0]["mark_id"])
    assert len(trace.rows) == 2
    assert trace.mark["row_count"] == 2


def test_legacy_liana_wrapper_no_longer_calls_rank_a_probability():
    raw = pd.DataFrame(
        {
            "source": ["A"],
            "target": ["B"],
            "ligand_complex": ["L"],
            "receptor_complex": ["R"],
            "magnitude_rank": [0.01],
            "specificity_rank": [0.20],
        }
    )
    result = from_liana_results(raw, groupby="cell_type")
    assert result.interactions["score"].tolist() == [0.01]
    assert result.interactions["score_name"].tolist() == ["magnitude_rank"]
    assert result.interactions["higher_is_better"].tolist() == [False]
    assert "prob" not in result.interactions
