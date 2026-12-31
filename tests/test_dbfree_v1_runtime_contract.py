from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import sys

from anndata import AnnData
from joblib import dump
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.isotonic import IsotonicRegression

import pyccc as pc
from pyccc.embeddings import embed_proteins_esmc
from pyccc.pair_features import make_lr_pair_features


STACK_NAME = "runtime_contract_independent_localization_pair_ranker_v1"


def _load_attachment_module():
    path = Path(__file__).parents[1] / "scripts" / "attach_localization_scores_to_lr_v1.py"
    spec = importlib.util.spec_from_file_location("attach_localization_scores_runtime_contract", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_localization_artifact(root: Path) -> Path:
    output = root / "localization_v1"
    output.mkdir()
    card = {
        "model_name": "runtime_contract_localization_v1",
        "model_version": "1",
        "model_type": "protein_localization_classifier",
        "classifier": "fixture",
        "artifact_status": "validated",
        "quality_gate_passed": True,
        "entity_key": ["species", "gene_id"],
        "tasks": ["secreted", "membrane"],
        "task_definitions": {
            "secreted": "explicit extracellular/secreted localization",
            "membrane": "explicit cell-surface/plasma-membrane localization",
        },
        "score_columns": {
            "secreted": "secreted_localization_score",
            "membrane": "membrane_localization_score",
        },
        "role_label_source": "independent_localization_evidence",
        "localization_labels_independent": True,
        "lr_endpoint_labels_used": False,
        "input_audit": {"embedding_dimension": 32},
    }
    payload = {
        "models": {
            "secreted": {"constant": 0.85},
            "membrane": {"constant": 0.75},
        },
        "classifier": "fixture",
        "tasks": ["secreted", "membrane"],
        "task_definitions": {
            "secreted": "explicit extracellular/secreted localization",
            "membrane": "explicit cell-surface/plasma-membrane localization",
        },
        "score_columns": {
            "secreted": "secreted_localization_score",
            "membrane": "membrane_localization_score",
        },
        "entity_key": ["species", "gene_id"],
        "training_protocol": (
            "localization_v1_independent_evidence_species_family_external_validation"
        ),
        "localization_labels_independent": True,
        "lr_endpoint_labels_used": False,
        "embedding_dimension": 32,
    }
    (output / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    dump(payload, output / "protein_localization_v1.joblib")
    shutil.copyfile(output / "protein_localization_v1.joblib", output / "role_model.joblib")
    return output


def _write_pair_artifact(root: Path) -> Path:
    output = root / "pair_ranker_v1"
    output.mkdir()
    # Hash embeddings are 32-dimensional. With no PCA, the production feature
    # encoder emits 4 * 32 embedding blocks plus six scalar features.
    n_features = 4 * 32 + 6
    model = DummyClassifier(strategy="prior")
    model.fit(np.zeros((2, n_features), dtype=np.float32), np.asarray([0, 1]))
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(np.asarray([0.0, 1.0]), np.asarray([0, 1]))
    payload = {
        "model": model,
        "pca_model": None,
        "feature_encoder": "pca128_absdiff_hadamard_v1",
        "feature_names": [],
        "calibrator": calibrator,
        "reference_pairs": pd.DataFrame(),
        "reference_features": np.empty((0, n_features), dtype=np.float32),
        "entity_key": ["species", "gene_id"],
        "training_protocol": "pair_ranker_v1_fold_local_negatives_oof_calibration",
    }
    dump(payload, output / "lr_link_model.joblib")
    baselines = {
        name: 0.25
        for name in (
            "degree_prior",
            "embedding_cosine",
            "expression_only",
            "role_only",
            "density_matched_random",
            "random",
        )
    }
    validation_report = {
        split: {
            "status": "ok",
            "summary": {
                "mean_pr_auc": 0.75,
                "mean_baseline_pr_auc": baselines,
            },
        }
        for split in ("leave_species_out", "leave_resource_out", "leave_family_out")
    }
    card = {
        "model_name": "runtime_contract_pair_ranker_v1",
        "model_version": "1",
        "model_stack": STACK_NAME,
        "artifact_status": "validated",
        "quality_gate_passed": True,
        "model_type": "sklearn",
        "feature_encoder": "pca128_absdiff_hadamard_v1",
        "entity_key": ["species", "gene_id"],
        "calibration_target": "rank score under sampled pseudo-negative distribution",
        "validation_report": validation_report,
        "embedding_model": {
            "model_name": ["hash"],
            "model_revision": [],
            "embedding_backend": ["hash"],
        },
    }
    (output / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    pd.DataFrame(
        [
            {
                "clade": "animal",
                "density_prior": 0.5,
                "density_stat": "fixture",
                "density_source_species": "fixture_species",
                "density_source_resources": "fixture_resource",
            }
        ]
    ).to_csv(output / "density_prior.tsv", sep="\t", index=False)
    return output


def _adata() -> AnnData:
    return AnnData(
        np.asarray(
            [
                [5.0, 0.0, 1.0],
                [4.0, 0.0, 1.0],
                [0.0, 5.0, 1.0],
                [0.0, 4.0, 1.0],
            ]
        ),
        obs=pd.DataFrame(
            {"cell_type": ["sender", "sender", "receiver", "receiver"]},
            index=["c1", "c2", "c3", "c4"],
        ),
        var=pd.DataFrame(
            {
                "gene_id": ["L1", "R1", "X1"],
                "protein_id": ["pL1", "pR1", "pX1"],
                "aa": ["MCCCCCC", "MAVVVVVVVVVVV", "MAAAAAA"],
            },
            index=["L1", "R1", "X1"],
        ),
    )


def test_validated_v1_artifacts_match_attachment_and_dbfree_runtime_contract(tmp_path):
    role_dir = _write_localization_artifact(tmp_path)
    pair_dir = _write_pair_artifact(tmp_path)

    # First exercise the offline localization attachment consumed by the pair
    # trainer and prove its two dynamic features reach the runtime encoder.
    proteins = pd.DataFrame(
        {
            "species": ["fixture_species"] * 3,
            "gene_id": ["L1", "R1", "X1"],
            "protein_id": ["pL1", "pR1", "pX1"],
            "protein_sequence": ["MCCCCCC", "MAVVVVVVVVVVV", "MAAAAAA"],
        }
    )
    embeddings = embed_proteins_esmc(proteins, backend="hash", model_name="hash")
    attachment = _load_attachment_module()
    artifact = attachment.load_localization_artifact(role_dir)
    scored, _ = attachment.attach_localization_scores(
        pd.DataFrame(
            [
                {
                    "species": "fixture_species",
                    "ligand_gene": "L1",
                    "receptor_gene": "R1",
                    "resource": "fixture_resource",
                }
            ]
        ),
        embeddings,
        artifact=artifact,
    )
    features = make_lr_pair_features(scored, embeddings)
    ligand_role_index = features.feature_names.index("ligand_role_score")
    receptor_role_index = features.feature_names.index("receptor_role_score")
    assert scored.loc[0, "ligand_role_score"] == pytest.approx(0.85)
    assert scored.loc[0, "receptor_role_score"] == pytest.approx(0.75)
    assert features.X[0, ligand_role_index] == pytest.approx(0.85)
    assert features.X[0, receptor_role_index] == pytest.approx(0.75)

    kwargs = {
        "protein_sequence_key": "aa",
        "protein_id_key": "protein_id",
        "gene_id_key": "gene_id",
        "species_name": "fixture_species",
        "species_hint": "animal",
        "model": pair_dir,
        "role_model": role_dir,
        "embedding_backend": "hash",
        "embedding_model_name": "hash",
        "allow_fixture_models": True,
        "density_prior": "auto",
        "min_score": 0.0,
        "max_pairs": 4,
        "allow_low_score_density_fill": True,
        "expression_min_fraction": 0.0,
        "ligand_role_min": 0.0,
        "receptor_role_min": 0.0,
        "annotate_nearest_reference": False,
    }
    predicted = pc.predict_lr_dbfree(_adata(), **kwargs)
    assert not predicted.interactions.empty
    assert predicted.metadata["dbfree_model_stack"]["stack_name"] == STACK_NAME
    assert predicted.metadata["dbfree_model_stack"]["role_label_source"] == (
        "independent_localization_evidence"
    )
    assert predicted.metadata["dbfree_model_stack"]["role_localization_labels_independent"] is True
    assert predicted.metadata["dbfree_model_stack"]["pair_model_artifact_status"] == "validated"
    assert predicted.metadata["dbfree_model_stack"]["pair_model_quality_passed"] is True
    assert predicted.interactions["selection_score"].equals(
        predicted.interactions["calibrated_rank_score"]
    )
    summary = predicted.metadata["prediction_summary"].iloc[0]
    assert summary["model_stack"] == STACK_NAME
    assert summary["selection_score_column"] == "calibrated_rank_score"
    assert summary["density_mode"] == "table"

    result, predicted_from_compute = pc.compute_dbfree_communication(
        _adata(),
        groupby="cell_type",
        min_pct=0.0,
        n_permutations=0,
        return_lr_table=True,
        **kwargs,
    )
    assert not result.interactions.empty
    assert result.metadata["dbfree_model_stack"]["stack_name"] == STACK_NAME
    assert result.metadata["dbfree_lr_table"] is predicted_from_compute
    assert result.metadata["lr_score_column"] == "calibrated_rank_score"
    assert set(result.interactions["inference_status"]) == {"score_only"}
