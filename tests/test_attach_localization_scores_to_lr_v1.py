from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import sys

from joblib import dump
import numpy as np
import pandas as pd
import pytest


class _ColumnScoreModel:
    def __init__(self, column: int):
        self.column = int(column)

    def predict_proba(self, X):
        score = np.asarray(X, dtype=float)[:, self.column]
        return np.column_stack([1.0 - score, score])


def _module():
    path = Path(__file__).parents[1] / "scripts" / "attach_localization_scores_to_lr_v1.py"
    spec = importlib.util.spec_from_file_location("attach_localization_scores_to_lr_v1", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _pair_trainer_module():
    path = Path(__file__).parents[1] / "scripts" / "train_lr_pair_ranker_v1.py"
    spec = importlib.util.spec_from_file_location("train_lr_pair_ranker_v1_for_attach_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _artifact(tmp_path: Path, *, card_updates=None, payload_updates=None, explicit_copy=False):
    directory = tmp_path / "localization_v1"
    directory.mkdir()
    card = {
        "model_name": "fixture_localization_v1",
        "artifact_status": "validated",
        "quality_gate_passed": True,
        "model_type": "protein_localization_classifier",
        "classifier": "fixture",
        "entity_key": ["species", "gene_id"],
        "tasks": ["secreted", "membrane"],
        "task_definitions": {
            "secreted": "explicit extracellular/secreted localization",
            "membrane": "explicit cell-surface/plasma-membrane localization",
        },
        "role_label_source": "independent_localization_evidence",
        "localization_labels_independent": True,
        "lr_endpoint_labels_used": False,
        "input_audit": {"embedding_dimension": 2},
    }
    payload = {
        "models": {
            "secreted": _ColumnScoreModel(0),
            "membrane": _ColumnScoreModel(1),
        },
        "tasks": ["secreted", "membrane"],
        "task_definitions": {
            "secreted": "explicit extracellular/secreted localization",
            "membrane": "explicit cell-surface/plasma-membrane localization",
        },
        "classifier": "fixture",
        "entity_key": ["species", "gene_id"],
        "embedding_dimension": 2,
        "training_protocol": "localization_v1_independent_evidence_species_family_external_validation",
        "localization_labels_independent": True,
        "lr_endpoint_labels_used": False,
    }
    card.update(card_updates or {})
    payload.update(payload_updates or {})
    (directory / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    dump(payload, directory / "role_model.joblib")
    if explicit_copy:
        shutil.copyfile(directory / "role_model.joblib", directory / "protein_localization_v1.joblib")
    return directory


def _embeddings():
    rows = [
        ("s1", "A", [0.8, 0.2]),
        ("s1", "B", [0.4, 0.7]),
        ("s1", "C", [0.1, 0.9]),
        ("s2", "A", [0.2, 0.3]),
        ("s2", "B", [0.6, 0.4]),
    ]
    return pd.DataFrame(
        {
            "species": [row[0] for row in rows],
            "gene_id": [row[1] for row in rows],
            "embedding": [np.asarray(row[2], dtype=np.float32) for row in rows],
        }
    )


def _interactions():
    return pd.DataFrame(
        [
            {"species": "s1", "ligand_gene": "A", "receptor_gene": "B", "resource": "r1"},
            {"species": "s1", "ligand_gene": "C", "receptor_gene": "A", "resource": "r2"},
            {"species": "s2", "ligand_gene": "A", "receptor_gene": "B", "resource": "r1"},
        ]
    )


def test_attach_scores_uses_localization_v1_task_contract_and_provenance(tmp_path):
    module = _module()
    artifact = module.load_localization_artifact(_artifact(tmp_path, explicit_copy=True))
    scored, audit = module.attach_localization_scores(
        _interactions(),
        _embeddings(),
        artifact=artifact,
    )
    indexed = scored.set_index(["species", "ligand_gene", "receptor_gene"])

    assert indexed.loc[("s1", "A", "B"), "ligand_secreted_localization_score"] == pytest.approx(0.8)
    assert indexed.loc[("s1", "A", "B"), "ligand_surface_localization_score"] == pytest.approx(0.2)
    assert indexed.loc[("s1", "A", "B"), "ligand_role_score"] == pytest.approx(0.8)
    assert indexed.loc[("s1", "A", "B"), "receptor_surface_localization_score"] == pytest.approx(0.7)
    assert indexed.loc[("s1", "A", "B"), "receptor_role_score"] == pytest.approx(0.7)
    assert indexed.loc[("s1", "C", "A"), "ligand_role_score"] == pytest.approx(0.9)
    assert indexed.loc[("s2", "A", "B"), "ligand_role_score"] == pytest.approx(0.3)
    assert indexed.loc[("s2", "A", "B"), "receptor_role_score"] == pytest.approx(0.4)

    assert scored["localization_labels_independent"].eq(True).all()  # noqa: E712
    assert set(scored["role_label_source"]) == {"independent_localization_evidence"}
    assert set(scored["localization_model_name"]) == {"fixture_localization_v1"}
    assert scored["localization_model_fingerprint"].str.fullmatch(r"[0-9a-f]{64}").all()
    assert scored["localization_input_fingerprint"].str.fullmatch(r"[0-9a-f]{64}").all()
    assert scored["role_score_semantics"].str.contains("not a calibrated probability").all()
    assert audit["score_contract"]["ligand_role_score"] == (
        "max(secreted_localization_score, surface_localization_score)"
    )
    assert audit["score_contract"]["receptor_role_score"] == "surface_localization_score"
    assert audit["n_endpoints_missing_embedding"] == 0


def test_cli_runner_writes_reproducible_manifest_and_file_fingerprints(tmp_path):
    module = _module()
    artifact_dir = _artifact(tmp_path)
    embeddings_path = tmp_path / "embeddings.tsv"
    interactions_path = tmp_path / "interactions.tsv"
    output_path = tmp_path / "scored.tsv"
    _embeddings().assign(
        embedding=lambda frame: frame["embedding"].map(lambda value: ",".join(map(str, value)))
    ).to_csv(embeddings_path, sep="\t", index=False)
    _interactions().to_csv(interactions_path, sep="\t", index=False)

    report = module.run_attachment(
        localization_model=artifact_dir,
        embeddings_path=embeddings_path,
        interactions_path=interactions_path,
        output_path=output_path,
    )
    manifest_path = Path(f"{output_path}.manifest.json")
    assert output_path.is_file()
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest == report
    assert report["output"]["file_sha256"] == module.sha256_file(output_path)
    assert report["inputs"]["embeddings"]["file_sha256"] == module.sha256_file(embeddings_path)
    assert report["fingerprints"]["model_composite_sha256"]
    with pytest.raises(FileExistsError, match="Output already exists"):
        module.run_attachment(
            localization_model=artifact_dir,
            embeddings_path=embeddings_path,
            interactions_path=interactions_path,
            output_path=output_path,
        )


@pytest.mark.parametrize(
    ("card_updates", "match"),
    [
        ({"artifact_status": "legacy_retraining_required"}, "artifact_status='validated'"),
        ({"quality_gate_passed": False}, "quality_gate_passed=true"),
        ({"localization_labels_independent": False}, "independent localization labels"),
        ({"lr_endpoint_labels_used": True}, "lr_endpoint_labels_used=false"),
    ],
)
def test_model_card_checks_fail_closed(tmp_path, card_updates, match):
    module = _module()
    with pytest.raises(ValueError, match=match):
        module.load_localization_artifact(_artifact(tmp_path, card_updates=card_updates))


def test_legacy_or_generic_membrane_payload_is_rejected(tmp_path):
    module = _module()
    with pytest.raises(ValueError, match="both secreted and membrane tasks"):
        module.load_localization_artifact(
            _artifact(
                tmp_path,
                payload_updates={"tasks": [], "models": {"ligand_like": {"constant": 0.5}}},
            )
        )

    second = tmp_path / "second"
    second.mkdir()
    with pytest.raises(ValueError, match="cell-surface/plasma-membrane"):
        module.load_localization_artifact(
            _artifact(
                second,
                payload_updates={
                    "task_definitions": {
                        "secreted": "secreted localization",
                        "membrane": "generic transmembrane localization",
                    }
                },
                card_updates={
                    "task_definitions": {
                        "secreted": "secreted localization",
                        "membrane": "generic transmembrane localization",
                    }
                },
            )
        )


def test_missing_endpoint_dimension_and_duplicates_fail_closed(tmp_path):
    module = _module()
    artifact = module.load_localization_artifact(_artifact(tmp_path))
    missing = _embeddings().loc[lambda frame: ~((frame["species"] == "s1") & (frame["gene_id"] == "B"))]
    with pytest.raises(ValueError, match="Missing embeddings"):
        module.attach_localization_scores(_interactions(), missing, artifact=artifact)

    wrong_dimension = _embeddings().copy()
    wrong_dimension["embedding"] = wrong_dimension["embedding"].map(lambda value: np.append(value, 0.0))
    with pytest.raises(ValueError, match="expects 2 embedding features, got 3"):
        module.attach_localization_scores(_interactions(), wrong_dimension, artifact=artifact)

    duplicate_embeddings = pd.concat([_embeddings(), _embeddings().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate species-scoped identities"):
        module.attach_localization_scores(_interactions(), duplicate_embeddings, artifact=artifact)

    duplicate_pairs = pd.concat([_interactions(), _interactions().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate species-scoped LR pairs"):
        module.attach_localization_scores(duplicate_pairs, _embeddings(), artifact=artifact)


def test_model_and_card_fingerprints_are_order_invariant_for_inputs(tmp_path):
    module = _module()
    artifact = module.load_localization_artifact(_artifact(tmp_path))
    scored_a, audit_a = module.attach_localization_scores(_interactions(), _embeddings(), artifact=artifact)
    scored_b, audit_b = module.attach_localization_scores(
        _interactions().iloc[::-1].reset_index(drop=True),
        _embeddings().iloc[::-1].reset_index(drop=True),
        artifact=artifact,
    )
    assert audit_a["fingerprints"]["input_composite_sha256"] == audit_b["fingerprints"][
        "input_composite_sha256"
    ]
    assert set(scored_a["localization_input_fingerprint"]) == set(
        scored_b["localization_input_fingerprint"]
    )


def test_disagreeing_compatibility_artifacts_are_rejected(tmp_path):
    module = _module()
    directory = _artifact(tmp_path, explicit_copy=True)
    (directory / "protein_localization_v1.joblib").write_bytes(b"not-the-same-model")
    with pytest.raises(ValueError, match="checksums are different"):
        module.load_localization_artifact(directory)


def test_attached_table_satisfies_pair_trainer_independent_role_audit(tmp_path):
    module = _module()
    pair_trainer = _pair_trainer_module()
    artifact = module.load_localization_artifact(_artifact(tmp_path))
    scored, _ = module.attach_localization_scores(_interactions(), _embeddings(), artifact=artifact)
    families = _embeddings()[["species", "gene_id"]].copy()
    families["family_id"] = [f"family_{index}" for index in range(len(families))]
    _, _, audit = pair_trainer.prepare_v1_inputs(
        scored,
        _embeddings(),
        family_table=families,
    )
    assert audit["role_scores_present"] is True
    assert audit["role_scores_finite_unit_interval"] is True
    assert audit["independent_localization_role_scores"] is True
    assert audit["role_label_sources"] == ["independent_localization_evidence"]
