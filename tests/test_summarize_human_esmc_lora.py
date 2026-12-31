from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).parents[1]


def _module():
    name = "summarize_human_esmc_lora"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _manifest(*, split: str, held_out: str, model_seed: int = 0) -> dict[str, object]:
    is_resource = split == "leave_resource_out"
    return {
        "training_species": ["human"],
        "base_model": "example/esmc-300m",
        "base_revision": "resolved-revision",
        "base_revision_status": "resolved_test_snapshot",
        "base_weight_sha256": "a" * 64,
        "lora_config": {"rank": 8, "alpha": 16.0, "last_n_layers": 8},
        "train_config": {
            "split": "resource" if is_resource else "family",
            "sampling_seed": 0,
            "model_seed": model_seed,
            "epochs": 3,
            "max_train_positives": None,
            "max_test_positives": None,
        },
        "inputs": {
            "interactions": {"sha256": "b" * 64},
            "proteins": {"sha256": "c" * 64},
            "families": {"sha256": "d" * 64},
        },
        "fold": {"split": split, "held_out": held_out},
        "observed_subset_audit": {
            "train_row_identity_sha256": f"train-{held_out}",
            "test_row_identity_sha256": f"test-{held_out}",
            "train_test_pair_identity_overlap": 0,
            "train_test_family_overlap": 0,
            "held_out_resource_present_in_train_positive": False if is_resource else None,
        },
        "observed_rows": {
            "train_positive": 100,
            "train_negative": 100,
            "test_positive": 60,
            "test_negative": 60,
        },
        "full_fold_sampling_audit": {
            "n_train_positive": 100,
            "n_train_negative": 100,
            "n_test_positive": 60,
            "n_test_negative": 60,
        },
        "frozen_pca_lgbm_report": {
            "pr_auc": 0.50,
            "top_k_precision": {"top_100": 0.50, "top_500": 0.50},
        },
        "frozen_metrics": {"pr_auc": 0.50},
        "lora_metrics": {"pr_auc": 0.53},
        "lora_pca_lgbm_report": {
            "pr_auc": 0.53,
            "top_k_precision": {"top_100": 0.50, "top_500": 0.50},
        },
        "resource_stratum_metrics": (
            {
                "exclusive": {
                    "n_positive": 50,
                    "metrics": {
                        "frozen_pca_lgbm": {
                            "pr_auc": 0.50,
                            "precision_at_100": 0.50,
                            "precision_at_500": 0.50,
                        },
                        "frozen_neural_head": {"pr_auc": 0.50},
                        "lora_neural_head": {"pr_auc": 0.53},
                        "lora_pca_lgbm": {
                            "pr_auc": 0.53,
                            "precision_at_100": 0.50,
                            "precision_at_500": 0.50,
                        },
                    },
                }
            }
            if is_resource
            else None
        ),
        "batching_contract": {
            "frozen_and_lora_batch_plan_sha256": ["epoch-0", "epoch-1", "epoch-2"]
        },
        "prefix_cache_contract": {
            "sequence_contract_sha256": f"prefix-{held_out}"
        },
        "provenance": {
            "trainer_sha256": "e" * 64,
            "implementation_sha256": {
                "trainer": "e" * 64,
                "esmc_lora": "f" * 64,
                "train_lr_pair_ranker_v1": "1" * 64,
                "pair_features": "2" * 64,
            },
        },
    }


def _complete_manifests(module) -> list[tuple[Path, dict[str, object]]]:
    manifests = []
    for seed in (0, 1, 2):
        manifests.extend(
            (
                Path(f"seed-{seed}/family-{index}/manifest.json"),
                _manifest(split="leave_family_out", held_out=f"family-{index}", model_seed=seed),
            )
            for index in range(3)
        )
        manifests.extend(
            (
                Path(f"seed-{seed}/resource-{resource}/manifest.json"),
                _manifest(split="leave_resource_out", held_out=resource, model_seed=seed),
            )
            for resource in sorted(module.EXPECTED_RESOURCES)
        )
    return manifests


def test_summary_fails_closed_when_no_manifests_are_present():
    module = _module()

    summary, rows = module.summarize_manifests([], expected_model_seeds=[0])

    assert rows.empty
    assert summary["status"] == "incomplete"
    assert summary["outer_fold_point_estimate_gate_passed"] is False


def test_summary_accepts_only_a_complete_clean_27_run_design():
    module = _module()
    manifests = _complete_manifests(module)

    summary, rows = module.summarize_manifests(manifests, expected_model_seeds=[0, 1, 2])

    assert len(rows) == 27
    assert summary["status"] == "point_estimate_passed"
    assert summary["outer_fold_point_estimate_gate_passed"] is True
    assert summary["internal_promotion_gate_passed"] is False
    assert summary["production_ready"] is False


def test_summary_rejects_smoke_limits_and_missing_resource_audit():
    module = _module()
    manifest = _manifest(split="leave_resource_out", held_out="guide2pharma")
    manifest["train_config"]["max_train_positives"] = 24
    manifest["observed_subset_audit"]["held_out_resource_present_in_train_positive"] = None

    summary, _ = module.summarize_manifests(
        [(Path("smoke/manifest.json"), manifest)],
        expected_model_seeds=[0, 1, 2],
    )

    assert summary["status"] == "incomplete"
    assert summary["outer_fold_point_estimate_gate_passed"] is False
    assert any("smoke-limited" in issue for issue in summary["issues"])
    assert any("held-out resource" in issue for issue in summary["issues"])


def test_summary_rejects_unexpected_model_or_sampling_seeds():
    module = _module()
    manifests = [
        (Path(f"family-{index}/manifest.json"), _manifest(split="leave_family_out", held_out=f"family-{index}"))
        for index in range(3)
    ]
    manifests.extend(
        (Path(f"resource-{resource}/manifest.json"), _manifest(split="leave_resource_out", held_out=resource))
        for resource in sorted(module.EXPECTED_RESOURCES)
    )
    extra = _manifest(split="leave_family_out", held_out="extra-family", model_seed=7)
    extra["train_config"]["sampling_seed"] = 99
    manifests.append((Path("unexpected/manifest.json"), extra))

    summary, _ = module.summarize_manifests(manifests, expected_model_seeds=[0])

    assert summary["status"] == "incomplete"
    assert summary["outer_fold_point_estimate_gate_passed"] is False
    assert any("model seeds" in issue for issue in summary["issues"])
    assert any("sampling seed" in issue for issue in summary["issues"])


def test_summary_rejects_nonfinite_metrics_and_changed_test_rows():
    module = _module()
    manifests = _complete_manifests(module)
    family_seed_one = next(
        manifest
        for path, manifest in manifests
        if "seed-1/family-0" in str(path)
    )
    family_seed_one["observed_subset_audit"]["test_row_identity_sha256"] = "changed-test-rows"
    resource_seed_two = next(
        manifest
        for path, manifest in manifests
        if "seed-2/resource-guide2pharma" in str(path)
    )
    resource_seed_two["lora_pca_lgbm_report"]["pr_auc"] = float("nan")

    summary, _ = module.summarize_manifests(manifests, expected_model_seeds=[0, 1, 2])

    assert summary["status"] == "incomplete"
    assert summary["outer_fold_point_estimate_gate_passed"] is False
    assert any("Test-row identities" in issue for issue in summary["issues"])
    assert any("NaN" in issue for issue in summary["issues"])
