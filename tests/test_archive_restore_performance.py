from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd
import pytest

from pyccc import CCCResult
import pyccc.analysis as analysis


def _result(n_rows: int = 2_000) -> CCCResult:
    index = np.arange(n_rows, dtype=np.int64)
    frame = pd.DataFrame(
        {
            "dataset": "archive-restore-smoke",
            "condition": "synthetic",
            "source": np.char.add("S", (index % 10).astype(str)),
            "target": np.char.add("T", ((index // 10) % 10).astype(str)),
            "ligand": np.char.add("L", (index % 100).astype(str)),
            "receptor": np.char.add("R", ((index * 7) % 100).astype(str)),
            "pathway": np.char.add("P", (index % 5).astype(str)),
            "prob": ((index % 97) + 1) / 97.0,
            "pvalue": ((index % 19) + 1) / 20.0,
        }
    )
    return CCCResult(
        interactions=frame,
        groupby="cell_type",
        groups=[*(f"S{i}" for i in range(10)), *(f"T{i}" for i in range(10))],
        condition="synthetic",
        lr_name="archive-restore-smoke",
        metadata={"score_spec": {"score_name": "synthetic_weight"}},
    )


def _payloads(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path, mode="r") as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _write_payloads(path: Path, payloads: dict[str, bytes]) -> None:
    with zipfile.ZipFile(
        path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for name, payload in payloads.items():
            archive.writestr(name, payload)


def _encode_manifest(
    payloads: dict[str, bytes],
    manifest: dict[str, object],
    *,
    refresh_state: bool,
) -> None:
    if refresh_state:
        manifest["manifest_state"]["sha256"] = (
            analysis._manifest_state_sha256(manifest)
        )
    payloads["manifest.json"] = (
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _table_records(
    payloads: dict[str, bytes],
) -> tuple[list[str], list[list[object]]]:
    schema = json.loads(payloads["interaction_schema.json"])
    names = [str(item["name"]) for item in schema["columns"]]
    records = [
        json.loads(line)
        for line in payloads["interactions.jsonl"].decode("utf-8").splitlines()
        if line
    ]
    return names, records


def _encode_table(
    payloads: dict[str, bytes],
    manifest: dict[str, object],
    records: list[list[object]],
) -> None:
    encoded = (
        "\n".join(
            json.dumps(
                record,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            for record in records
        )
        + "\n"
    ).encode("utf-8")
    payloads["interactions.jsonl"] = encoded
    manifest["interaction_storage"]["table_sha256"] = hashlib.sha256(
        encoded
    ).hexdigest()


def test_verified_v2_restore_does_not_rebuild_canonical_row_identities(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    result = _result(5_000)
    view = result.prepare_pathway_bars(top_n=None)
    archive = result.to_file(tmp_path / "fast.pyccc")

    def unexpected_rebuild(*args, **kwargs):
        raise AssertionError("verified v2 restore rebuilt row identities")

    monkeypatch.setattr(analysis, "ensure_row_ids", unexpected_rebuild)
    monkeypatch.setattr(
        analysis,
        "_canonical_interaction_rows",
        unexpected_rebuild,
    )
    started = time.perf_counter()
    restored = CCCResult.from_file(archive)
    elapsed = time.perf_counter() - started

    mark_id = str(view.marks.iloc[0]["mark_id"])
    assert len(restored.trace(mark_id).rows) == 1_000
    # A generous guard catches accidental return to per-cell canonical JSON
    # while remaining insensitive to normal shared-CI variation.
    assert elapsed < 5.0


def test_identity_column_tampering_fails_after_table_checksum_is_updated(
    tmp_path: Path,
):
    archive = _result(20).to_file(tmp_path / "source.pyccc")
    payloads = _payloads(archive)
    manifest = json.loads(payloads["manifest.json"])
    names, records = _table_records(payloads)
    biological_index = names.index("biological_row_key")
    records[0][biological_index] = "bio-sha256-" + ("0" * 64)
    _encode_table(payloads, manifest, records)
    _encode_manifest(payloads, manifest, refresh_state=True)
    tampered = tmp_path / "tampered-identity.pyccc"
    _write_payloads(tampered, payloads)

    with pytest.raises(ValueError, match="identity-column validation"):
        CCCResult.from_file(tampered)


def test_malformed_identity_relation_fails_even_with_refreshed_digest(
    tmp_path: Path,
):
    archive = _result(20).to_file(tmp_path / "source.pyccc")
    payloads = _payloads(archive)
    manifest = json.loads(payloads["manifest.json"])
    names, records = _table_records(payloads)
    content_index = names.index("row_content_hash")
    records[0][content_index] = "content-sha256-" + ("0" * 64)
    _encode_table(payloads, manifest, records)
    changed = pd.DataFrame(records, columns=names)
    hydration = manifest["interaction_storage"]["trusted_hydration"]
    hydration["identity_columns_sha256"] = (
        analysis._archive_identity_columns_sha256(
            changed,
            validate=False,
        )
    )
    _encode_manifest(payloads, manifest, refresh_state=True)
    tampered = tmp_path / "malformed-identity.pyccc"
    _write_payloads(tampered, payloads)

    with pytest.raises(ValueError, match="do not match their row-content"):
        CCCResult.from_file(tampered)


def test_manifest_tampering_fails_closed(tmp_path: Path):
    archive = _result(20).to_file(tmp_path / "source.pyccc")
    payloads = _payloads(archive)
    manifest = json.loads(payloads["manifest.json"])
    manifest["result"]["groups"].append("tampered")
    _encode_manifest(payloads, manifest, refresh_state=False)
    tampered = tmp_path / "tampered-manifest.pyccc"
    _write_payloads(tampered, payloads)

    with pytest.raises(ValueError, match="manifest-state validation"):
        CCCResult.from_file(tampered)


def test_result_fingerprint_tampering_fails_with_consistent_manifest_state(
    tmp_path: Path,
):
    archive = _result(20).to_file(tmp_path / "source.pyccc")
    payloads = _payloads(archive)
    manifest = json.loads(payloads["manifest.json"])
    manifest["result_fingerprint"] = "0" * 64
    _encode_manifest(payloads, manifest, refresh_state=True)
    tampered = tmp_path / "tampered-fingerprint.pyccc"
    _write_payloads(tampered, payloads)

    with pytest.raises(ValueError, match="result-fingerprint validation"):
        CCCResult.from_file(tampered)


def test_wrong_trace_view_fails_with_consistent_entry_checksums(
    tmp_path: Path,
):
    result = _result(20)
    result.prepare_pathway_bars(top_n=None)
    archive = result.to_file(tmp_path / "source.pyccc")
    payloads = _payloads(archive)
    manifest = json.loads(payloads["manifest.json"])
    records = [
        json.loads(line)
        for line in payloads["trace_views.jsonl"].decode("utf-8").splitlines()
        if line
    ]
    records[0]["result_fingerprint"] = "0" * 64
    encoded = (
        "\n".join(
            json.dumps(
                record,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            for record in records
        )
        + "\n"
    ).encode("utf-8")
    payloads["trace_views.jsonl"] = encoded
    manifest["trace_storage"]["view_metadata"]["sha256"] = hashlib.sha256(
        encoded
    ).hexdigest()
    _encode_manifest(payloads, manifest, refresh_state=True)
    tampered = tmp_path / "wrong-view.pyccc"
    _write_payloads(tampered, payloads)

    with pytest.raises(
        ValueError,
        match="identifier does not match|another result",
    ):
        CCCResult.from_file(tampered)


def test_early_v2_archive_without_hydration_cache_uses_safe_fallback(
    tmp_path: Path,
):
    archive = _result(20).to_file(tmp_path / "source.pyccc")
    payloads = _payloads(archive)
    manifest = json.loads(payloads["manifest.json"])
    manifest.pop("manifest_state")
    manifest["interaction_storage"].pop("trusted_hydration")
    _encode_manifest(payloads, manifest, refresh_state=False)
    early_v2 = tmp_path / "early-v2.pyccc"
    _write_payloads(early_v2, payloads)

    restored = CCCResult.from_file(early_v2)
    assert len(restored.interactions) == 20
    assert restored.interactions["row_instance_id"].is_unique
