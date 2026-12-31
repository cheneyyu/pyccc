from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASELINES = (
    "degree_prior",
    "embedding_cosine",
    "expression_only",
    "role_only",
    "density_matched_random",
    "random",
)


def test_acceptance_recomputes_every_recorded_model_artifact_checksum(tmp_path):
    checker = _load_checker()
    role_dir, pair_dir = _write_validated_artifacts(tmp_path)
    summary = _model_summary(role_dir, pair_dir)

    assert checker._summary_checksums_present(summary)
    passed, evidence = checker._summary_checksums_match(summary, role_dir=role_dir, pair_dir=pair_dir)
    assert passed, evidence
    assert evidence.count("=ok") == 5

    # A non-empty but stale checksum must not satisfy acceptance.
    (pair_dir / "model_card.json").write_text('{"artifact_status":"legacy_retraining_required"}\n', encoding="utf-8")
    passed, evidence = checker._summary_checksums_match(summary, role_dir=role_dir, pair_dir=pair_dir)
    assert not passed
    assert "pair_model_card_checksum16=recorded:" in evidence

    # The old three-column presence check is intentionally no longer sufficient.
    old_summary = summary.drop(columns=["role_model_card_checksum16", "pair_model_card_checksum16"])
    assert not checker._summary_checksums_present(old_summary)


def test_legacy_or_declared_failed_pair_artifacts_are_rejected_even_when_metrics_pass():
    checker = _load_checker()
    card = _validated_pair_card()

    passed, evidence = checker._pair_model_quality_gate({}, card)
    assert passed, evidence

    card["artifact_status"] = "legacy_retraining_required"
    passed, evidence = checker._pair_model_quality_gate({}, card)
    assert not passed
    assert "legacy_retraining_required" in evidence

    card["artifact_status"] = "validated"
    card["quality_gate_passed"] = False
    passed, evidence = checker._pair_model_quality_gate({}, card)
    assert not passed
    assert "quality_gate_passed=False" in evidence

    del card["quality_gate_passed"]
    passed, evidence = checker._pair_model_quality_gate({}, card)
    assert not passed
    assert "quality_gate_passed=missing" in evidence


def test_model_artifact_rows_expose_status_and_stale_checksum_gates(tmp_path):
    checker = _load_checker()
    role_dir, pair_dir = _write_validated_artifacts(tmp_path)
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    summary = _model_summary(role_dir, pair_dir)
    summary.to_csv(results_dir / "validation_model_card.tsv", sep="\t", index=False)
    manifest = {
        "name": "toy",
        "clade": "animal",
        "prediction": {"role_model": str(role_dir), "pair_model": str(pair_dir)},
    }

    gates = {row["gate"]: row for row in checker._model_artifact_gates(manifest, results_dir)}
    assert gates["role_model_artifact_status_validated"]["passed"]
    assert gates["role_model_type_is_localization_v1"]["passed"]
    assert gates["role_model_quality_gate_passed"]["passed"]
    assert gates["role_model_uses_independent_localization_labels"]["passed"]
    assert gates["role_model_does_not_use_lr_endpoint_labels"]["passed"]
    assert gates["pair_model_artifact_status_validated"]["passed"]
    assert gates["pair_model_quality_gates_pass"]["passed"]
    assert gates["validation_model_card_checksums_match"]["passed"]
    assert gates["validation_model_card_summary_complete"]["passed"]
    assert gates["validation_embedding_weight_matches_model_cards"]["passed"]

    role_card = json.loads((role_dir / "model_card.json").read_text(encoding="utf-8"))
    role_card["localization_labels_independent"] = False
    role_card["role_label_source"] = "lr_endpoint_proxy"
    role_card["lr_endpoint_labels_used"] = True
    (role_dir / "model_card.json").write_text(json.dumps(role_card), encoding="utf-8")
    _model_summary(role_dir, pair_dir).to_csv(
        results_dir / "validation_model_card.tsv", sep="\t", index=False
    )
    gates = {row["gate"]: row for row in checker._model_artifact_gates(manifest, results_dir)}
    assert not gates["role_model_uses_independent_localization_labels"]["passed"]
    assert not gates["role_model_does_not_use_lr_endpoint_labels"]["passed"]
    assert gates["validation_model_card_checksums_match"]["passed"]

    role_card["localization_labels_independent"] = True
    role_card["role_label_source"] = "independent_localization_evidence"
    role_card["lr_endpoint_labels_used"] = False
    (role_dir / "model_card.json").write_text(json.dumps(role_card), encoding="utf-8")

    pair_card = json.loads((pair_dir / "model_card.json").read_text(encoding="utf-8"))
    pair_card["artifact_status"] = "legacy_retraining_required"
    pair_card["quality_gate_passed"] = False
    (pair_dir / "model_card.json").write_text(json.dumps(pair_card), encoding="utf-8")
    # Keep provenance current so this specifically tests the release-status gates.
    summary = _model_summary(role_dir, pair_dir)
    summary.to_csv(results_dir / "validation_model_card.tsv", sep="\t", index=False)

    gates = {row["gate"]: row for row in checker._model_artifact_gates(manifest, results_dir)}
    assert not gates["pair_model_artifact_status_validated"]["passed"]
    assert not gates["pair_model_quality_gates_pass"]["passed"]
    assert gates["validation_model_card_checksums_match"]["passed"]

    (results_dir / "validation_model_card.tsv").write_text("", encoding="utf-8")
    gates = {row["gate"]: row for row in checker._model_artifact_gates(manifest, results_dir)}
    assert not gates["validation_model_card_has_checksums"]["passed"]
    assert not gates["validation_model_card_checksums_match"]["passed"]
    assert not gates["validation_model_card_summary_complete"]["passed"]
    assert "unreadable=EmptyDataError" in gates["validation_model_card_checksums_match"]["evidence"]


def test_report_out_does_not_replace_results_acceptance_report(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"name": "toy", "sections": [{"name": "s1"}]}), encoding="utf-8")
    results = tmp_path / "results"
    report = tmp_path / "isolated" / "acceptance.tsv"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "check_dbfree_validation_acceptance.py"),
            "--manifest",
            str(manifest),
            "--results-dir",
            str(results),
            "--figures-dir",
            str(tmp_path / "figures"),
            "--report-out",
            str(report),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert report.exists()
    assert not (results / "acceptance_report.tsv").exists()


def _load_checker():
    path = ROOT / "scripts" / "check_dbfree_validation_acceptance.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("check_dbfree_validation_acceptance_integrity", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _validated_pair_card() -> dict[str, object]:
    split = {
        "status": "ok",
        "summary": {
            "mean_pr_auc": 0.9,
            "mean_baseline_pr_auc": {baseline: 0.1 for baseline in BASELINES},
        },
    }
    return {
        "artifact_status": "validated",
        "quality_gate_passed": True,
        "model_type": "lightgbm",
        "model_stack": "fixture",
        "embedding_model": {
            "model_name": "biohub/esmc-300m-2024-12",
            "embedding_backend": "esmc",
            "model_weight_sha256": ["a" * 64],
        },
        "training_resources": ["resource_a", "resource_b"],
        "species_included": ["species_a", "species_b"],
        "clades_included": ["animal"],
        "negative_strategy": "fold_local_pu",
        "negative_sampling": {"strategy": "fold_local_pu"},
        "density_prior_groupby": "clade",
        "validation_report": {
            name: dict(split)
            for name in ("leave_species_out", "leave_resource_out", "leave_family_out")
        },
    }


def _write_validated_artifacts(root: Path) -> tuple[Path, Path]:
    role_dir = root / "role"
    pair_dir = root / "pair"
    role_dir.mkdir()
    pair_dir.mkdir()
    (role_dir / "role_model.joblib").write_bytes(b"role-model")
    (role_dir / "model_card.json").write_text(
        json.dumps(
            {
                "artifact_status": "validated",
                "quality_gate_passed": True,
                "model_type": "protein_localization_classifier",
                "classifier": "lightgbm",
                "model_stack": "fixture",
                "localization_labels_independent": True,
                "role_label_source": "independent_localization_evidence",
                "lr_endpoint_labels_used": False,
                "embedding_model": {
                    "model_name": "biohub/esmc-300m-2024-12",
                    "embedding_backend": "esmc",
                    "model_weight_sha256": ["a" * 64],
                },
            }
        ),
        encoding="utf-8",
    )
    (pair_dir / "lr_link_model.joblib").write_bytes(b"pair-model")
    (pair_dir / "model_card.json").write_text(json.dumps(_validated_pair_card()), encoding="utf-8")
    pd.DataFrame({"clade": ["animal"], "density": [0.01]}).to_csv(
        pair_dir / "density_prior.tsv", sep="\t", index=False
    )
    return role_dir, pair_dir


def _model_summary(role_dir: Path, pair_dir: Path) -> pd.DataFrame:
    def checksum(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]

    return pd.DataFrame(
        [
            {
                "dataset": "toy",
                "embedding_model_name": "biohub/esmc-300m-2024-12",
                "embedding_model_revision": "main",
                "embedding_model_weight_sha256": "a" * 64,
                "role_model_path": str(role_dir),
                "role_model_checksum16": checksum(role_dir / "role_model.joblib"),
                "role_model_card_checksum16": checksum(role_dir / "model_card.json"),
                "pair_model_path": str(pair_dir),
                "pair_model_checksum16": checksum(pair_dir / "lr_link_model.joblib"),
                "pair_model_card_checksum16": checksum(pair_dir / "model_card.json"),
                "density_prior_path": str(pair_dir / "density_prior.tsv"),
                "density_prior_checksum16": checksum(pair_dir / "density_prior.tsv"),
                "training_resources": "resource_a;resource_b",
                "species_included": "species_a;species_b",
                "clades_included": "animal",
                "validation_split_summary": "leave_species_out:ok;leave_resource_out:ok;leave_family_out:ok",
                "negative_sampling_strategy": "fold_local_pu",
            }
        ]
    )
