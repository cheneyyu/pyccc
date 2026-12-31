from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


def _module():
    path = Path(__file__).parents[1] / "scripts" / "train_protein_localization_v1.py"
    spec = importlib.util.spec_from_file_location("train_protein_localization_v1", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _independent_inputs(n_species: int = 4, n_families: int = 12):
    annotations = []
    embeddings = []
    families = []
    rng = np.random.default_rng(17)
    for species_index in range(n_species):
        species = f"species_{species_index + 1}"
        for family_index in range(n_families):
            gene = f"protein_{family_index + 1}"
            secreted = int(family_index % 2 == 0)
            membrane = int(family_index % 3 == 0)
            annotations.append(
                {
                    "species": species,
                    "gene_id": gene,
                    "secreted_label": secreted,
                    "membrane_label": membrane,
                    "evidence_source": "UniProtKB_reviewed",
                    "evidence_code": "ECO:0000269",
                    "localization_evidence_independent": True,
                }
            )
            embeddings.append(
                {
                    "species": species,
                    "gene_id": gene,
                    "embedding": np.asarray(
                        [
                            5.0 * secreted + rng.normal(0, 0.04),
                            5.0 * membrane + rng.normal(0, 0.04),
                            float(family_index) / n_families,
                            rng.normal(0, 0.04),
                        ],
                        dtype=np.float32,
                    ),
                    "model_name": "fixture_embedding",
                }
            )
            families.append(
                {
                    "species": species,
                    "gene_id": gene,
                    "family_id": f"homology_{family_index + 1}",
                }
            )
    return pd.DataFrame(annotations), pd.DataFrame(embeddings), pd.DataFrame(families)


def _permissive_config(module, **updates):
    values = {
        "model": "sklearn",
        "family_folds": 3,
        "min_fold_per_class": 1,
        "min_external_folds": 2,
        "min_macro_pr_auc_delta": -1.0,
        "min_worst_pr_auc_delta": -1.0,
        "random_state": 9,
        "supported_clades": ("animal",),
    }
    values.update(updates)
    return module.LocalizationV1Config(**values)


def test_unknown_localization_labels_are_excluded_not_negatives():
    module = _module()
    annotations, embeddings, families = _independent_inputs()
    annotations["secreted_label"] = annotations["secreted_label"].astype(object)
    annotations.loc[0, "secreted_label"] = "unknown"
    annotations.loc[1, "secreted_label"] = np.nan
    prepared, audit = module.prepare_localization_inputs(
        annotations,
        embeddings,
        family_table=families,
    )

    assert prepared["secreted_label"].isna().sum() == 2
    assert audit["unknown_labels_are_negatives"] is False
    assert audit["labels"]["secreted"]["n_unknown_excluded"] == 2
    labeled = prepared.loc[prepared["secreted_label"].notna(), "secreted_label"].astype(int)
    original_explicit_negatives = pd.to_numeric(
        annotations.loc[~annotations.index.isin([0, 1]), "secreted_label"]
    ).eq(0).sum()
    assert int(labeled.eq(0).sum()) == int(original_explicit_negatives)


def test_combined_annotation_embedding_table_is_supported():
    module = _module()
    annotations, embeddings, families = _independent_inputs()
    combined = annotations.merge(embeddings, on=["species", "gene_id"], validate="one_to_one")
    prepared, audit = module.prepare_localization_inputs(
        combined,
        family_table=families,
    )
    assert len(prepared) == len(annotations)
    assert audit["entity_key"] == ["species", "gene_id"]
    assert audit["embedding_dimension"] == 4


def test_lr_endpoint_provenance_is_a_hard_error():
    module = _module()
    annotations, embeddings, families = _independent_inputs()
    annotations.loc[0, "evidence_source"] = "training_lr:ligand_like"
    with pytest.raises(ValueError, match="LR-endpoint-derived evidence"):
        module.prepare_localization_inputs(
            annotations,
            embeddings,
            family_table=families,
        )


def test_labeled_rows_require_external_evidence_fields():
    module = _module()
    annotations, embeddings, families = _independent_inputs()
    annotations.loc[0, "evidence_code"] = ""
    with pytest.raises(ValueError, match="without `evidence_code` evidence"):
        module.prepare_localization_inputs(
            annotations,
            embeddings,
            family_table=families,
        )


def test_species_and_family_folds_have_no_identity_or_family_leakage():
    module = _module()
    annotations, embeddings, families = _independent_inputs()
    prepared, _ = module.prepare_localization_inputs(
        annotations,
        embeddings,
        family_table=families,
    )
    labeled = prepared.copy()
    labeled["label"] = labeled["secreted_label"].astype(int)

    species_folds, species_audit = module.build_external_folds(
        labeled,
        split="leave_species_out",
        family_folds=3,
        min_fold_per_class=1,
    )
    family_folds, family_audit = module.build_external_folds(
        labeled,
        split="leave_family_out",
        family_folds=3,
        min_fold_per_class=1,
    )
    assert len(species_folds) == 4
    assert len(family_folds) == 3
    assert species_audit["train_test_entity_overlap"].eq(0).all()
    assert family_audit["train_test_entity_overlap"].eq(0).all()
    assert family_audit["train_test_family_overlap"].eq(0).all()
    for fold in family_folds:
        train_families = set(labeled.iloc[fold.train_index]["family_id"])
        test_families = set(labeled.iloc[fold.test_index]["family_id"])
        assert train_families.isdisjoint(test_families)


def test_passing_gates_write_localization_payload_and_strict_reports(tmp_path):
    module = _module()
    annotations, embeddings, families = _independent_inputs()
    output = tmp_path / "localization_v1"
    card = module.train_protein_localization_v1(
        annotations,
        embeddings,
        family_table=families,
        output_dir=output,
        config=_permissive_config(module),
    )

    assert card["quality_gate_passed"] is True
    assert card["artifact_status"] == "validated"
    assert card["classifier"] == "sklearn"
    assert card["embedding_model"]["model_name"] == ["fixture_embedding"]
    assert card["localization_labels_independent"] is True
    assert card["lr_endpoint_labels_used"] is False
    assert card["supported_clades"] == ["animal"]
    assert card["out_of_domain_policy"] == "fail_closed"
    assert "not a ligand/receptor endpoint score" in card["score_interpretation"]
    assert (output / "protein_localization_v1.joblib").is_file()
    assert (output / "role_model.joblib").is_file()
    assert (output / "role_model.joblib").read_bytes() == (
        output / "protein_localization_v1.joblib"
    ).read_bytes()
    assert (output / "model_card.json").is_file()
    assert (output / "fold_metrics.tsv").is_file()
    assert (output / "fold_audit.tsv").is_file()
    assert (output / "quality_gates.tsv").is_file()

    metrics = pd.read_csv(output / "fold_metrics.tsv", sep="\t")
    gates = pd.read_csv(output / "quality_gates.tsv", sep="\t")
    assert set(metrics["split"]) == {"leave_species_out", "leave_family_out"}
    assert set(module.BASELINES).issubset(set(metrics["scorer"]))
    assert {
        "macro_pr_auc",
        "worst_fold_pr_auc",
        "macro_pr_auc_delta_vs_best_baseline",
        "worst_fold_pr_auc_delta_vs_best_baseline",
    }.issubset(gates.columns)
    assert gates["passed"].all()

    from joblib import load

    payload = load(output / "protein_localization_v1.joblib")
    assert payload["entity_key"] == ["species", "gene_id"]
    assert payload["classifier"] == "sklearn"
    assert payload["score_columns"] == {
        "secreted": "secreted_localization_score",
        "membrane": "membrane_localization_score",
    }
    assert payload["localization_labels_independent"] is True
    assert payload["lr_endpoint_labels_used"] is False


def test_failing_gate_writes_audit_but_no_deployment_model(tmp_path):
    module = _module()
    annotations, embeddings, families = _independent_inputs()
    output = tmp_path / "rejected_localization_v1"
    card = module.train_protein_localization_v1(
        annotations,
        embeddings,
        family_table=families,
        output_dir=output,
        config=_permissive_config(
            module,
            min_macro_pr_auc_delta=2.0,
            min_worst_pr_auc_delta=2.0,
        ),
    )

    assert card["quality_gate_passed"] is False
    assert card["artifact_status"] == "rejected_quality_gate"
    assert not (output / "protein_localization_v1.joblib").exists()
    assert not (output / "role_model.joblib").exists()
    assert (output / "model_card.json").is_file()
    gates = pd.read_csv(output / "quality_gates.tsv", sep="\t")
    assert not gates["passed"].any()
    on_disk = json.loads((output / "model_card.json").read_text(encoding="utf-8"))
    assert on_disk["quality_gate_passed"] is False


def test_preflight_fails_closed_when_species_folds_lack_both_classes():
    module = _module()
    annotations, embeddings, families = _independent_inputs(n_species=2)
    annotations.loc[annotations["species"].eq("species_1"), "secreted_label"] = 1
    annotations.loc[annotations["species"].eq("species_2"), "secreted_label"] = 0
    report = module.preflight_localization_v1(
        annotations,
        embeddings,
        family_table=families,
        config=_permissive_config(module),
    )
    assert report["scientific_release_preflight_ready"] is False
    species = report["tasks"]["secreted"]["leave_species_out"]
    assert species["n_usable_folds"] == 0
    assert all(item["status"] == "skipped" for item in species["folds"])
