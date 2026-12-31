from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from pyccc import CCCResult, compute_communication
import pyccc._plot_data as plot_data
from pyccc._plot_data import (
    TRACE_SCHEMA_VERSION,
    _legacy_v1_result_fingerprint,
    load_trace_sidecar,
)
from pyccc.analysis import (
    CANONICALIZATION_VERSION,
    CCC_RESULT_FORMAT_VERSION,
    IDENTITY_SCHEMA_VERSION,
    _dataframe_to_payload,
    _legacy_v1_row_ids,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source": ["α-cell", "α-cell", "β-cell"],
            "target": ["β-cell", "β-cell", "α-cell"],
            "ligand": ["Lé", "Lé", "L2"],
            "receptor": ["R1", "R1", "R2"],
            "pathway": ["信号", "信号", "P2"],
            "condition": ["treated", "treated", "treated"],
            "prob": [0.5, 0.5, 0.25],
            "pvalue": [0.01, 0.01, np.nan],
        }
    )


def _result(frame: pd.DataFrame | None = None) -> CCCResult:
    return CCCResult(
        interactions=_frame() if frame is None else frame,
        groupby="cell_type",
        groups=["α-cell", "β-cell"],
        condition="treated",
        lr_name="toy",
        metadata={"inference_parameters": {"schema_version": 1}},
    )


def _without_identity(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop(
        columns=[
            "biological_row_key",
            "row_content_hash",
            "row_instance_id",
            "row_id",
        ],
        errors="ignore",
    )


def test_three_level_row_identity_preserves_duplicate_multiplicity():
    result = _result()
    rows = result.interactions

    assert rows["biological_row_key"].nunique() == 2
    assert rows["row_content_hash"].nunique() == 2
    assert rows["row_instance_id"].is_unique
    assert rows["row_id"].equals(rows["row_instance_id"])
    assert rows.loc[0, "biological_row_key"] == rows.loc[
        1, "biological_row_key"
    ]
    assert rows.loc[0, "row_content_hash"] == rows.loc[
        1, "row_content_hash"
    ]
    assert rows.loc[0, "row_instance_id"] != rows.loc[
        1, "row_instance_id"
    ]

    view = result.prepare_network_edges()
    mark = view.marks.query(
        "source == 'α-cell' and target == 'β-cell'"
    ).iloc[0]
    traced = result.trace(mark["mark_id"])
    assert len(traced.rows) == 2
    assert len(traced.contributions) == 2
    assert traced.contributions["row_instance_id"].is_unique


def test_reordering_is_identity_invariant_but_metadata_is_stateful():
    original = _result()
    content = _without_identity(original.interactions)
    reordered = content.iloc[::-1].loc[:, list(reversed(content.columns))]
    reconstructed = _result(reordered)

    for column in (
        "biological_row_key",
        "row_content_hash",
        "row_instance_id",
        "row_id",
    ):
        assert sorted(original.interactions[column]) == sorted(
            reconstructed.interactions[column]
        )
    assert (
        original.prepare_pathway_bars().result_fingerprint
        == reconstructed.prepare_pathway_bars().result_fingerprint
    )

    annotated = content.assign(display_note=["x", "x", "y"])
    with_metadata = _result(annotated)
    assert sorted(original.interactions["biological_row_key"]) == sorted(
        with_metadata.interactions["biological_row_key"]
    )
    assert sorted(original.interactions["row_content_hash"]) != sorted(
        with_metadata.interactions["row_content_hash"]
    )
    assert (
        original.prepare_network_edges().result_fingerprint
        != with_metadata.prepare_network_edges().result_fingerprint
    )


def test_semantic_mark_is_stable_while_mark_version_tracks_result_state():
    result = _result()
    first = result.prepare_network_edges()
    first_mark = first.marks.query(
        "source == 'α-cell' and target == 'β-cell'"
    ).iloc[0]
    biological_key = result.interactions.loc[0, "biological_row_key"]
    row_instance_id = result.interactions.loc[0, "row_instance_id"]

    result.interactions.loc[0, "prob"] = 0.75
    second = result.prepare_network_edges()
    second_mark = second.marks.query(
        "source == 'α-cell' and target == 'β-cell'"
    ).iloc[0]

    assert (
        first_mark["semantic_mark_id"]
        == second_mark["semantic_mark_id"]
    )
    assert first_mark["mark_version_id"] != second_mark["mark_version_id"]
    assert second_mark["mark_id"] == second_mark["mark_version_id"]
    assert result.interactions.loc[0, "biological_row_key"] == biological_key
    assert result.interactions.loc[0, "row_instance_id"] != row_instance_id


def test_canonical_scalars_and_v2_archive_round_trip(tmp_path: Path):
    frame = pd.DataFrame(
        {
            "source": ["A", "A", "A", "A"],
            "target": ["B", "B", "B", "B"],
            "ligand": ["e\u0301", "é", "L∞", "缺失"],
            "receptor": ["R1", "R2", "R3", "R4"],
            "pathway": pd.Categorical(
                ["P1", "P1", "P2", "P2"],
                categories=["P2", "P1"],
                ordered=True,
            ),
            "prob": [0.0, -0.0, np.inf, -np.inf],
            "pvalue": [np.nan, pd.NA, 0.2, 0.3],
            "when": pd.to_datetime(
                [
                    "2026-01-01T00:00:00Z",
                    "2026-01-02T00:00:00Z",
                    None,
                    "2026-01-04T00:00:00Z",
                ],
                utc=True,
            ),
        }
    )
    result = _result(frame)
    # Canonically equivalent NFC/NFD strings hash identically when the other
    # biological fields are made equal.
    equivalent = frame.iloc[[0, 1]].copy()
    equivalent["receptor"] = "R"
    equivalent["prob"] = 1.0
    equivalent["when"] = pd.Timestamp("2026-01-01T00:00:00Z")
    equivalent_result = _result(equivalent)
    assert equivalent_result.interactions["biological_row_key"].nunique() == 1
    assert equivalent_result.interactions["row_content_hash"].nunique() == 1

    result.prepare_lr_bubbles()
    archive = result.to_file(tmp_path / "canonical.pyccc")
    restored = CCCResult.from_file(archive)

    with zipfile.ZipFile(archive) as handle:
        manifest = json.loads(handle.read("manifest.json"))
        assert manifest["format_version"] == CCC_RESULT_FORMAT_VERSION == 2
        assert manifest["identity_contract"]["schema_version"] == (
            IDENTITY_SCHEMA_VERSION
        )
        assert (
            manifest["identity_contract"]["canonicalization_version"]
            == CANONICALIZATION_VERSION
        )
        assert "interactions.jsonl" in handle.namelist()
        assert "interaction_schema.json" in handle.namelist()
        assert "trace_views.jsonl" in handle.namelist()
        assert "trace_marks.jsonl" in handle.namelist()
        assert "trace_mapping.jsonl" in handle.namelist()
        assert "trace_views" not in manifest

    for column in (
        "biological_row_key",
        "row_content_hash",
        "row_instance_id",
        "row_id",
    ):
        assert restored.interactions[column].tolist() == (
            result.interactions[column].tolist()
        )
    assert isinstance(restored.interactions["pathway"].dtype, pd.CategoricalDtype)
    assert restored.interactions["pathway"].cat.ordered
    assert np.isposinf(restored.interactions.loc[2, "prob"])
    assert np.isneginf(restored.interactions.loc[3, "prob"])
    assert pd.isna(restored.interactions.loc[0, "pvalue"])
    assert str(restored.interactions["when"].dtype) == "datetime64[ns, UTC]"


def _write_v1_archive(result: CCCResult, path: Path, mark_id: str) -> None:
    content = _without_identity(result.interactions)
    legacy_ids = _legacy_v1_row_ids(content)
    legacy_frame = content.copy()
    legacy_frame["row_id"] = legacy_ids
    interactions_json = json.dumps(
        _dataframe_to_payload(legacy_frame),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    legacy_fingerprint = _legacy_v1_result_fingerprint(result)
    manifest = {
        "format": "pyccc-result",
        "format_version": 1,
        "interactions_sha256": hashlib.sha256(interactions_json).hexdigest(),
        "result": {
            "groupby": result.groupby,
            "groups": result.groups,
            "condition": result.condition,
            "lr_name": result.lr_name,
            "pvalue_cutoff": result.pvalue_cutoff,
            "metadata": result.metadata,
        },
        "trace_views": [
            {
                "schema_version": 1,
                "view_type": "network_edge",
                "result_fingerprint": legacy_fingerprint,
                "filters": {},
                "formula": "value = sum(prob)",
                "inference_parameters": {},
                "marks": [
                    {
                        "mark_id": mark_id,
                        "source": "α-cell",
                        "target": "β-cell",
                        "value": 1.0,
                        "row_ids": legacy_ids[:2],
                    }
                ],
            }
        ],
    }
    with zipfile.ZipFile(path, "w") as handle:
        handle.writestr("manifest.json", json.dumps(manifest))
        handle.writestr("interactions.json", interactions_json)


def test_v1_archive_migrates_rows_and_preserves_legacy_mark_lookup(
    tmp_path: Path,
):
    result = _result()
    archive = tmp_path / "legacy.pyccc"
    mark_id = "mark-network-edge-legacy"
    _write_v1_archive(result, archive, mark_id)

    restored = CCCResult.from_file(archive)
    traced = restored.trace(mark_id)

    assert TRACE_SCHEMA_VERSION == 2
    assert len(traced.rows) == 2
    assert traced.rows["row_instance_id"].is_unique
    assert traced.mark["semantic_mark_id"].startswith(
        "semantic-mark-legacy-"
    )
    assert traced.transformation["migrated_from_trace_schema"] == 1


def test_v1_sidecar_migration_and_exact_result_compatibility(tmp_path: Path):
    result = _result()
    artifact = tmp_path / "legacy.svg"
    artifact.write_text("<svg/>", encoding="utf-8")
    legacy_ids = _legacy_v1_row_ids(result.interactions)
    mark_id = "mark-pathway-bar-legacy"
    payload = {
        "schema": "pyccc-visual-trace",
        "schema_version": 1,
        "artifact": artifact.name,
        "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "views": [
            {
                "schema_version": 1,
                "view_type": "pathway_bar",
                "result_fingerprint": _legacy_v1_result_fingerprint(result),
                "filters": {},
                "formula": "prob = sum(prob)",
                "inference_parameters": {},
                "marks": [
                    {
                        "mark_id": mark_id,
                        "pathway": "信号",
                        "row_ids": legacy_ids[:2],
                    }
                ],
            }
        ],
    }
    sidecar = tmp_path / "legacy.svg.trace.json"
    sidecar.write_text(json.dumps(payload), encoding="utf-8")

    result.load_trace_sidecar(sidecar)
    assert len(result.trace(mark_id).rows) == 2

    changed = _result()
    changed.interactions.loc[0, "prob"] = 9.0
    with pytest.raises(ValueError, match="stale or was produced"):
        changed.load_trace_sidecar(sidecar)


def test_sidecar_artifact_move_and_missing_rules(tmp_path: Path):
    result = _result()
    view = result.prepare_pathway_bars()
    artifact = tmp_path / "plot.svg"
    artifact.write_text("<svg/>", encoding="utf-8")
    from pyccc._plot_data import write_trace_sidecar

    sidecar = write_trace_sidecar(artifact, view)
    moved = tmp_path / "moved"
    moved.mkdir()
    moved_artifact = moved / artifact.name
    moved_sidecar = moved / sidecar.name
    artifact.replace(moved_artifact)
    sidecar.replace(moved_sidecar)
    assert load_trace_sidecar(moved_sidecar)

    moved_artifact.rename(moved / "renamed.svg")
    with pytest.raises(ValueError, match="cannot verify"):
        load_trace_sidecar(moved_sidecar)
    assert load_trace_sidecar(moved_sidecar, verify_artifact=False)


def test_v2_sidecar_rejects_identity_contract_drift(tmp_path: Path):
    result = _result()
    view = result.prepare_network_edges()
    artifact = tmp_path / "network.svg"
    artifact.write_text("<svg/>", encoding="utf-8")
    from pyccc._plot_data import write_trace_sidecar

    sidecar = write_trace_sidecar(artifact, view)
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    payload["identity_contract"]["canonicalization_version"] = "unknown"
    broken = tmp_path / "broken.trace.json"
    broken.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="identity contract"):
        load_trace_sidecar(broken, verify_artifact=False)


def test_large_sidecar_uses_checked_external_mapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(plot_data, "TRACE_EXTERNAL_MAPPING_THRESHOLD", 1)
    result = _result()
    view = result.prepare_network_edges()
    artifact = tmp_path / "network.svg"
    artifact.write_text("<svg/>", encoding="utf-8")
    sidecar = plot_data.write_trace_sidecar(artifact, view)
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    companion = sidecar.parent / payload["mapping_storage"]["path"]

    assert companion.is_file()
    assert payload["mapping_storage"]["entry_count"] == len(view.mapping)
    assert all("row_ids" not in mark for mark in payload["views"][0]["marks"])
    restored = _result()
    restored.load_trace_sidecar(sidecar)
    mark_id = str(view.marks.iloc[0]["mark_id"])
    assert len(restored.trace(mark_id).rows) == len(
        result.trace(mark_id).rows
    )

    companion.write_bytes(companion.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="failed checksum"):
        plot_data.load_trace_sidecar(sidecar)


def test_trace_returns_unique_rows_but_preserves_repeated_roles():
    result = _result()
    view = result.prepare_network_edges()
    mark_id = str(view.marks.iloc[0]["mark_id"])
    contribution = view.mapping.loc[
        view.mapping["mark_id"].eq(mark_id)
    ].iloc[[0]].copy()
    contribution["role"] = "incoming"
    contribution["coefficient"] = -1.0
    original = contribution.copy()
    original["role"] = "outgoing"
    original["coefficient"] = 1.0
    remaining = view.mapping.loc[
        ~view.mapping["mark_id"].eq(mark_id)
    ]
    view.mapping = pd.concat(
        [remaining, original, contribution],
        ignore_index=True,
    )

    traced = result.trace(mark_id)

    assert len(traced.rows) == 1
    assert len(traced.contributions) == 2
    assert set(traced.contributions["role"]) == {"outgoing", "incoming"}
    assert set(traced.contributions["coefficient"]) == {1.0, -1.0}


def test_provenance_records_inputs_and_environment():
    result = _result()
    provenance = result.provenance

    assert provenance["identity_contract"]["schema_version"] == 2
    assert provenance["inputs"]["interaction_table"]["sha256"]
    assert provenance["inputs"]["anndata"]["status"] == "not-recorded"
    assert provenance["inputs"]["lr_table"]["status"] == "not-recorded"
    assert provenance["software"]["environment_sha256"]
    assert "pandas" in provenance["software"]["packages"]


def test_compute_mode_fingerprints_anndata_and_lr_inputs():
    adata = AnnData(
        X=np.array(
            [
                [3.0, 0.0],
                [2.0, 0.0],
                [0.0, 4.0],
                [0.0, 5.0],
            ]
        ),
        obs=pd.DataFrame(
            {"cell_type": ["A", "A", "B", "B"]},
            index=["c1", "c2", "c3", "c4"],
        ),
        var=pd.DataFrame(index=["L1", "R1"]),
    )
    lr = pd.DataFrame(
        {"ligand": ["L1"], "receptor": ["R1"], "pathway": ["P1"]}
    )

    result = compute_communication(
        adata,
        "cell_type",
        lr,
        aggregate="mean",
        min_pct=0.0,
        min_expr=0.0,
    )

    assert result.provenance["inputs"]["anndata"]["matrix_sha256"]
    assert result.provenance["inputs"]["anndata"]["obs_sha256"]
    assert result.provenance["inputs"]["lr_table"]["sha256"]
    assert result.provenance["inputs"]["lr_table"]["n_rows"] == 1


def test_unchanged_trace_uses_fast_state_cache_at_10k_rows():
    n_rows = 10_000
    ordinal = np.arange(n_rows)
    frame = pd.DataFrame(
        {
            "source": np.where(ordinal % 2, "A", "B"),
            "target": np.where(ordinal % 3, "C", "D"),
            "ligand": [f"L{index % 100}" for index in ordinal],
            "receptor": [f"R{index % 120}" for index in ordinal],
            "pathway": [f"P{index % 10}" for index in ordinal],
            "prob": ordinal / n_rows,
        }
    )
    result = CCCResult(frame, groupby="cell_type", groups=["A", "B", "C", "D"])
    view = result.prepare_network_edges()
    mark_id = str(view.marks.iloc[0]["mark_id"])

    result.trace(mark_id)  # warm caches and pandas hashing machinery
    timings: list[float] = []
    for _ in range(3):
        started = time.perf_counter()
        result.trace(mark_id)
        timings.append(time.perf_counter() - started)

    # This is deliberately generous for shared CI while preventing a return
    # to full typed canonicalization (~1.5 s for the same fixture).
    assert float(np.median(timings)) < 0.15
