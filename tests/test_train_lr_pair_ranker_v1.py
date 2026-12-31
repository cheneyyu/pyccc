from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


def _module():
    path = Path(__file__).parents[1] / "scripts" / "train_lr_pair_ranker_v1.py"
    spec = importlib.util.spec_from_file_location("train_lr_pair_ranker_v1", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _embedding_table(entities: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for index, (species, gene) in enumerate(entities):
        rows.append(
            {
                "species": species,
                "gene_id": gene,
                "embedding": np.asarray([index + 1.0, (index % 3) + 0.25, 1.0], dtype=np.float32),
                "sequence_length": 100 + index,
            }
        )
    return pd.DataFrame(rows)


def _diagonal_inputs(n_species: int = 2, n_pairs: int = 4):
    interactions = []
    family = []
    entities = []
    for species_index in range(n_species):
        species = f"s{species_index + 1}"
        for pair_index in range(n_pairs):
            resource = f"r{(pair_index % 2) + 1}"
            ligand = f"L{pair_index + 1}"
            receptor = f"R{pair_index + 1}"
            interactions.append(
                {
                    "species": species,
                    "ligand_gene": ligand,
                    "receptor_gene": receptor,
                    "resource": resource,
                    "clade": f"c{species_index + 1}",
                    "ligand_role_score": 0.8,
                    "receptor_role_score": 0.9,
                    "localization_labels_independent": True,
                    "role_label_source": "UniProtKB_reviewed_localization_v1",
                    "is_positive_label": True,
                }
            )
            family.extend(
                [
                    {"species": species, "gene_id": ligand, "family_id": f"LF{pair_index + 1}"},
                    {"species": species, "gene_id": receptor, "family_id": f"RF{pair_index + 1}"},
                ]
            )
            entities.extend([(species, ligand), (species, receptor)])
    return pd.DataFrame(interactions), _embedding_table(entities), pd.DataFrame(family)


def test_prepare_v1_inputs_requires_species_scoped_embeddings():
    module = _module()
    interactions, embeddings, family = _diagonal_inputs()
    with pytest.raises(ValueError, match="no gene-only embedding fallback"):
        module.prepare_v1_inputs(interactions, embeddings.drop(columns="species"), family_table=family)

    positives, checked_embeddings, audit = module.prepare_v1_inputs(
        interactions,
        embeddings,
        family_table=family,
    )
    assert len(positives) == len(interactions)
    assert checked_embeddings.duplicated(["species", "gene_id"]).sum() == 0
    assert audit["embedding_entity_key"] == ["species", "gene_id"]
    assert audit["cross_species_reused_gene_ids"] == ["L1", "L2", "L3", "L4", "R1", "R2", "R3", "R4"]


def test_prepare_v1_inputs_collapses_exact_pair_resources():
    module = _module()
    interactions, embeddings, family = _diagonal_inputs()
    duplicate = interactions.iloc[[0]].copy()
    duplicate["resource"] = "r_extra"
    interactions = pd.concat([interactions, duplicate], ignore_index=True)
    positives, _, audit = module.prepare_v1_inputs(interactions, embeddings, family_table=family)
    row = positives.loc[
        positives["species"].eq("s1")
        & positives["ligand_gene"].eq("L1")
        & positives["receptor_gene"].eq("R1")
    ].iloc[0]
    assert row["resource"] == "r1;r_extra"
    assert audit["n_collapsed_duplicate_rows"] == 1


def test_endpoint_family_partition_excludes_cross_edges_and_has_zero_leakage():
    module = _module()
    interactions, embeddings, family = _diagonal_inputs(n_species=2, n_pairs=4)
    cross_edges = interactions.iloc[[0, 1]].copy()
    cross_edges.loc[cross_edges.index[0], ["ligand_gene", "receptor_gene"]] = ["L1", "R2"]
    cross_edges.loc[cross_edges.index[1], ["ligand_gene", "receptor_gene"]] = ["L2", "R1"]
    interactions = pd.concat([interactions, cross_edges], ignore_index=True)
    positives, _, _ = module.prepare_v1_inputs(interactions, embeddings, family_table=family)
    folds = module.build_positive_folds(positives, family_folds=2, min_fold_positives=1)
    family_folds = folds["leave_family_out"]
    assert len(family_folds) == 2
    for fold in family_folds:
        train = positives.iloc[fold.train_index]
        test = positives.iloc[fold.test_index]
        excluded_index = set(range(len(positives))) - set(fold.train_index) - set(fold.test_index)
        excluded = positives.iloc[sorted(excluded_index)]
        train_families = set(train["ligand_family"]) | set(train["receptor_family"])
        test_families = set(test["ligand_family"]) | set(test["receptor_family"])
        assert train_families.isdisjoint(test_families)
        assert fold.audit["train_test_family_overlap"] == 0
        assert len(excluded) == 2
        assert fold.audit["n_total_positive_before_partition"] == len(positives) == 10
        assert fold.audit["n_cross_partition_positive_excluded"] == len(excluded)
        assert fold.audit["n_positive_excluded_from_train_and_test"] == len(excluded)
        assert fold.audit["train_positive_fraction"] == pytest.approx(len(train) / len(positives))
        assert fold.audit["test_positive_fraction"] == pytest.approx(len(test) / len(positives))
        assert fold.audit["cross_partition_positive_fraction"] == pytest.approx(
            len(excluded) / len(positives)
        )
        assert fold.audit["cross_partition_positive_policy"].startswith(
            "excluded_from_both_train_and_test"
        )

        sampled_train, sampled_test, sampling_audit = module.build_fold_pair_tables(
            positives,
            fold,
            negative_ratio=1,
            random_state=31,
        )
        known_positive = module._pair_key_set(positives)
        sampled_negative = module._pair_key_set(
            sampled_train.loc[sampled_train["label"].eq(0)]
        ) | module._pair_key_set(sampled_test.loc[sampled_test["label"].eq(0)])
        sampled_train_families = set(sampled_train["ligand_family"]) | set(
            sampled_train["receptor_family"]
        )
        sampled_test_families = set(sampled_test["ligand_family"]) | set(
            sampled_test["receptor_family"]
        )
        assert sampled_negative.isdisjoint(known_positive)
        assert sampled_train_families.isdisjoint(sampled_test_families)
        assert module._pair_key_set(sampled_train).isdisjoint(module._pair_key_set(sampled_test))
        assert sampling_audit["train_test_pair_identity_overlap"] == 0


def test_family_fold_defaults_are_three_partitions():
    module = _module()
    assert module.DEFAULT_FAMILY_FOLDS == 3
    assert module.V1Config().family_folds == 3


def test_fold_local_negatives_do_not_cross_partitions_or_known_positives():
    module = _module()
    interactions, embeddings, family = _diagonal_inputs(n_species=2, n_pairs=4)
    positives, _, _ = module.prepare_v1_inputs(interactions, embeddings, family_table=family)
    fold = module.build_positive_folds(positives, family_folds=2, min_fold_positives=1)[
        "leave_species_out"
    ][0]
    train, test, audit = module.build_fold_pair_tables(
        positives,
        fold,
        negative_ratio=1,
        random_state=17,
    )
    train_keys = module._pair_key_set(train)
    test_keys = module._pair_key_set(test)
    known_positive = module._pair_key_set(positives)
    sampled_negative = module._pair_key_set(train.loc[train["label"].eq(0)]) | module._pair_key_set(
        test.loc[test["label"].eq(0)]
    )
    assert train_keys.isdisjoint(test_keys)
    assert sampled_negative.isdisjoint(known_positive)
    assert set(train.loc[train["label"].eq(0), "sampling_partition"]) == {"train"}
    assert set(test.loc[test["label"].eq(0), "sampling_partition"]) == {"test"}
    assert audit["negative_sampling_scope"] == "after_positive_split_fold_local"
    assert audit["known_positive_sampled_as_negative"] == 0


def test_oof_calibration_metrics_are_crossfit_by_group():
    module = _module()
    rows = []
    for group_index, group in enumerate(("s1", "s2", "s3")):
        for index in range(12):
            label = int(index % 3 == 0)
            rows.append(
                {
                    "held_out": group,
                    "label": label,
                    "raw_score": 0.15 + 0.65 * label + 0.01 * group_index + 0.001 * index,
                }
            )
    oof = pd.DataFrame(rows)
    calibrator, metrics, evaluated = module.fit_oof_calibrator(
        oof,
        method="sigmoid",
        random_state=3,
    )
    assert hasattr(calibrator, "predict_proba")
    assert metrics["ranker_prediction_scope"] == "leave_species_out_oof"
    assert metrics["calibrator_evaluation_scope"] == "leave_one_species_score_group_out_crossfit"
    assert metrics["n_oof"] == len(oof)
    assert np.isfinite(evaluated["crossfit_calibrated_rank_score"]).all()
    for fold in metrics["folds"]:
        assert fold["held_out"] not in fold["fit_groups"]


def test_missing_family_table_is_a_hard_v1_error():
    module = _module()
    interactions, embeddings, _ = _diagonal_inputs()
    with pytest.raises(ValueError, match="homology family table"):
        module.prepare_v1_inputs(interactions, embeddings, family_table=None)


def test_tiny_v1_training_writes_release_compatible_payload(tmp_path):
    module = _module()
    interactions, embeddings, family = _diagonal_inputs(n_species=3, n_pairs=4)
    output = tmp_path / "pair_ranker_v1"
    card = module.train_pair_ranker_v1(
        interactions,
        embeddings,
        family_table=family,
        output_dir=output,
        config=module.V1Config(
            model="sklearn",
            negative_ratio=1,
            family_folds=2,
            min_fold_positives=1,
            min_pr_auc_delta=-1.0,
            min_resource_exclusive_positives=1,
            max_reference_pairs=20,
            random_state=11,
        ),
    )
    assert card["quality_gate_passed"] is True
    assert card["artifact_status"] == "validated"
    assert len(card["model_revision"]) == 64
    assert card["entity_key"] == ["species", "gene_id"]
    assert card["leave_family_split_method"] == "endpoint_family_partition_cross_edges_excluded"
    assert card["leave_family_requested_partitions"] == 2
    assert card["leave_family_evaluated_partitions"] == 2
    assert card["leave_family_cross_partition_positive_policy"].startswith(
        "excluded_from_both_train_and_test"
    )
    assert card["negative_sampling"]["replacement"] is False
    assert card["negative_sampling"]["scope"] == "after_positive_split_fold_local_without_replacement"
    assert card["supported_clades"] == ["c1", "c2", "c3"]
    assert card["out_of_domain_policy"] == "fail_closed"
    assert (output / "lr_link_model.joblib").is_file()
    assert (output / "model_card.json").is_file()
    assert (output / "quality_gates.tsv").is_file()
    assert (output / "oof_calibration.tsv").is_file()

    from joblib import load

    payload = load(output / "lr_link_model.joblib")
    assert payload["entity_key"] == ["species", "gene_id"]
    assert payload["training_protocol"] == "pair_ranker_v1_fold_local_negatives_oof_calibration"
    assert payload["supported_clades"] == ["c1", "c2", "c3"]
    assert payload["out_of_domain_policy"] == "fail_closed"
    assert payload["model_stack"] == card["model_stack"]
    assert payload["model_revision"] == card["model_revision"]
    assert hasattr(payload["calibrator"], "predict_proba")


def test_preflight_distinguishes_runnable_from_scientifically_release_ready():
    module = _module()
    interactions, embeddings, family = _diagonal_inputs(n_species=2, n_pairs=4)
    interactions["resource"] = interactions["species"].map({"s1": "animal_db", "s2": "plant_db"})
    report = module.preflight_v1_protocol(
        interactions,
        embeddings,
        family_table=family,
        family_folds=2,
        min_fold_positives=1,
        min_resource_exclusive_positives=1,
    )
    assert report["engineering_protocol_ready"] is True
    assert report["scientific_release_ready"] is False
    assert report["strict_v1_ready"] is False
    assert report["family_partition"]["method"] == "endpoint_family_partition_cross_edges_excluded"
    failed = {row["gate"] for row in report["protocol_gates"] if not row["passed"]}
    assert "resource_clade_independence" in failed
    assert "within_species_multi_resource_support" in failed


def test_preflight_requires_independent_localization_role_scores():
    module = _module()
    interactions, embeddings, family = _diagonal_inputs(n_species=2, n_pairs=4)
    interactions = interactions.drop(
        columns=[
            "ligand_role_score",
            "receptor_role_score",
            "localization_labels_independent",
            "role_label_source",
        ]
    )
    report = module.preflight_v1_protocol(
        interactions,
        embeddings,
        family_table=family,
        family_folds=2,
        min_fold_positives=1,
        min_resource_exclusive_positives=1,
    )
    gates = {row["gate"]: row for row in report["protocol_gates"]}
    assert gates["independent_localization_role_scores"]["passed"] is False
    assert report["scientific_release_ready"] is False
