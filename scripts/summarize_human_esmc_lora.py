from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_RESOURCES = {
    "CellChatDB",
    "cellphonedb",
    "celltalkdb",
    "connectomedb2020",
    "guide2pharma",
    "hpmr",
}


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def discover_manifests(root: str | Path) -> list[tuple[Path, dict[str, object]]]:
    output = []
    for path in sorted(Path(root).rglob("manifest.json")):
        if "archive_engineering_smoke" in path.parts:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "lora_config" in payload and "frozen_metrics" in payload:
            output.append((path, payload))
    return output


def _core_config(manifest: dict[str, object]) -> dict[str, object]:
    train = dict(manifest.get("train_config", {}))
    for key in ("split", "sampling_seed", "model_seed", "max_train_positives", "max_test_positives"):
        train.pop(key, None)
    inputs = dict(manifest.get("inputs", {}))
    provenance = dict(manifest.get("provenance", {}))
    return {
        "training_species": manifest.get("training_species"),
        "base_model": manifest.get("base_model"),
        "base_revision": manifest.get("base_revision"),
        "base_revision_status": manifest.get("base_revision_status"),
        "base_weight_sha256": manifest.get("base_weight_sha256"),
        "lora_config": manifest.get("lora_config"),
        "train_core": train,
        "input_sha256": {key: item.get("sha256") for key, item in inputs.items() if isinstance(item, dict)},
        "trainer_sha256": provenance.get("trainer_sha256"),
        "implementation_sha256": provenance.get("implementation_sha256"),
    }


def _manifest_row(path: Path, manifest: dict[str, object]) -> dict[str, object]:
    train = dict(manifest.get("train_config", {}))
    fold = dict(manifest.get("fold", {}))
    observed_audit = dict(manifest.get("observed_subset_audit", {}))
    observed_rows = dict(manifest.get("observed_rows", {}))
    full_audit = dict(manifest.get("full_fold_sampling_audit", {}))
    provenance = dict(manifest.get("provenance", {}))
    batching = dict(manifest.get("batching_contract", {}))
    prefix_cache = dict(manifest.get("prefix_cache_contract", {}))
    implementation = provenance.get("implementation_sha256")
    expected_implementation_keys = {
        "trainer",
        "esmc_lora",
        "train_lr_pair_ranker_v1",
        "pair_features",
    }
    implementation_valid = bool(
        isinstance(implementation, dict)
        and set(implementation) == expected_implementation_keys
        and all(_valid_sha256(value) for value in implementation.values())
    )
    split = str(fold.get("split", ""))
    split_type = "family" if split == "leave_family_out" else ("resource" if split == "leave_resource_out" else split)
    a_report = dict(manifest.get("frozen_pca_lgbm_report", {}))
    d_report = dict(manifest.get("lora_pca_lgbm_report", {}))
    a = float(a_report.get("pr_auc", np.nan))
    b = float(dict(manifest.get("frozen_metrics", {})).get("pr_auc", np.nan))
    c = float(dict(manifest.get("lora_metrics", {})).get("pr_auc", np.nan))
    d = float(d_report.get("pr_auc", np.nan))
    a_top = dict(a_report.get("top_k_precision", {}))
    d_top = dict(d_report.get("top_k_precision", {}))
    resource_strata = manifest.get("resource_stratum_metrics")
    exclusive = dict(resource_strata.get("exclusive", {})) if isinstance(resource_strata, dict) else {}
    exclusive_metrics = dict(exclusive.get("metrics", {}))
    exclusive_a_metrics = dict(exclusive_metrics.get("frozen_pca_lgbm", {}))
    exclusive_b_metrics = dict(exclusive_metrics.get("frozen_neural_head", {}))
    exclusive_c_metrics = dict(exclusive_metrics.get("lora_neural_head", {}))
    exclusive_d_metrics = dict(exclusive_metrics.get("lora_pca_lgbm", {}))
    exclusive_a = float(exclusive_a_metrics.get("pr_auc", np.nan))
    exclusive_b = float(exclusive_b_metrics.get("pr_auc", np.nan))
    exclusive_c = float(exclusive_c_metrics.get("pr_auc", np.nan))
    exclusive_d = float(exclusive_d_metrics.get("pr_auc", np.nan))
    return {
        "path": str(path),
        "split_type": split_type,
        "held_out": str(fold.get("held_out", "")),
        "sampling_seed": int(train.get("sampling_seed", -1)),
        "model_seed": int(train.get("model_seed", -1)),
        "max_train_positives": train.get("max_train_positives"),
        "max_test_positives": train.get("max_test_positives"),
        "a_frozen_pca_lgbm_pr_auc": a,
        "b_frozen_neural_pr_auc": b,
        "c_lora_neural_pr_auc": c,
        "d_lora_pca_lgbm_pr_auc": d,
        "c_minus_b_pr_auc": c - b,
        "d_minus_a_pr_auc": d - a,
        "d_minus_a_precision_at_100": float(d_top.get("top_100", np.nan)) - float(a_top.get("top_100", np.nan)),
        "d_minus_a_precision_at_500": float(d_top.get("top_500", np.nan)) - float(a_top.get("top_500", np.nan)),
        "n_resource_exclusive_positives": int(exclusive.get("n_positive", 0)),
        "exclusive_c_minus_b_pr_auc": exclusive_c - exclusive_b,
        "exclusive_d_minus_a_pr_auc": exclusive_d - exclusive_a,
        "exclusive_d_minus_a_precision_at_100": float(
            exclusive_d_metrics.get("precision_at_100", np.nan)
        )
        - float(exclusive_a_metrics.get("precision_at_100", np.nan)),
        "exclusive_d_minus_a_precision_at_500": float(
            exclusive_d_metrics.get("precision_at_500", np.nan)
        )
        - float(exclusive_a_metrics.get("precision_at_500", np.nan)),
        "observed_pair_overlap": int(observed_audit.get("train_test_pair_identity_overlap", -1)),
        "observed_family_overlap": int(observed_audit.get("train_test_family_overlap", -1)),
        "held_out_resource_present_in_train": observed_audit.get("held_out_resource_present_in_train_positive"),
        "test_row_identity_sha256": str(observed_audit.get("test_row_identity_sha256", "")),
        "train_row_identity_sha256": str(observed_audit.get("train_row_identity_sha256", "")),
        "batch_plan_contract_sha256": (
            _canonical_sha256(batching.get("frozen_and_lora_batch_plan_sha256"))
            if isinstance(batching.get("frozen_and_lora_batch_plan_sha256"), list)
            else ""
        ),
        "prefix_sequence_contract_sha256": str(prefix_cache.get("sequence_contract_sha256", "")),
        "observed_train_positive": int(observed_rows.get("train_positive", -1)),
        "observed_train_negative": int(observed_rows.get("train_negative", -1)),
        "observed_test_positive": int(observed_rows.get("test_positive", -1)),
        "observed_test_negative": int(observed_rows.get("test_negative", -1)),
        "full_train_positive": int(full_audit.get("n_train_positive", -1)),
        "full_train_negative": int(full_audit.get("n_train_negative", -1)),
        "full_test_positive": int(full_audit.get("n_test_positive", -1)),
        "full_test_negative": int(full_audit.get("n_test_negative", -1)),
        "training_species": manifest.get("training_species"),
        "base_revision": str(manifest.get("base_revision", "")),
        "base_revision_status": str(manifest.get("base_revision_status", "")),
        "base_weight_sha256": str(manifest.get("base_weight_sha256", "")),
        "trainer_sha256": str(provenance.get("trainer_sha256", "")),
        "implementation_contract_valid": implementation_valid,
        "config_sha256": _canonical_sha256(_core_config(manifest)),
    }


def _valid_sha256(value: object) -> bool:
    text = str(value)
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text.lower())


def summarize_manifests(
    items: list[tuple[Path, dict[str, object]]],
    *,
    expected_model_seeds: list[int],
    min_macro_delta: float = 0.02,
    min_worst_delta: float = 0.0,
    min_resource_exclusive: int = 50,
) -> tuple[dict[str, object], pd.DataFrame]:
    rows = pd.DataFrame([_manifest_row(path, manifest) for path, manifest in items])
    issues: list[str] = []
    if rows.empty:
        return {
            "status": "incomplete",
            "outer_fold_point_estimate_gate_passed": False,
            "bootstrap_gate_evaluated": False,
            "internal_promotion_gate_passed": False,
            "production_ready": False,
            "issues": ["No human ESMC LoRA fold manifests were found."],
        }, rows
    if len(expected_model_seeds) != 3 or len(set(expected_model_seeds)) != 3:
        issues.append("The canonical gate requires exactly three unique predeclared model seeds.")
    duplicate = rows.duplicated(["split_type", "held_out", "model_seed"], keep=False)
    if duplicate.any():
        issues.append("Duplicate split/held-out/model-seed manifests are present.")
    if rows["config_sha256"].nunique() != 1:
        issues.append("Fold manifests do not share one immutable core configuration.")
    unexpected_split_types = sorted(set(rows["split_type"]) - {"family", "resource"})
    if unexpected_split_types:
        issues.append(f"Unexpected split types are present: {unexpected_split_types}")
    observed_model_seeds = set(rows["model_seed"])
    expected_seed_set = set(expected_model_seeds)
    if observed_model_seeds != expected_seed_set:
        issues.append(
            "Observed model seeds do not exactly match the predeclared seed set: "
            f"observed={sorted(observed_model_seeds)}, expected={sorted(expected_seed_set)}."
        )
    if rows["sampling_seed"].nunique(dropna=False) != 1:
        issues.append("Fold manifests do not hold the pseudo-negative sampling seed fixed.")
    expected_manifest_count = 9 * len(expected_seed_set)
    if len(rows) != expected_manifest_count:
        issues.append(
            f"Expected exactly {expected_manifest_count} fold manifests, observed {len(rows)}."
        )
    if rows[["max_train_positives", "max_test_positives"]].notna().any().any():
        issues.append("At least one manifest is smoke-limited rather than a full outer fold.")
    if (rows["observed_pair_overlap"] != 0).any():
        issues.append("At least one observed subset has train/test pair overlap or lacks the audit.")
    if not rows["training_species"].map(lambda value: value == ["human"]).all():
        issues.append("At least one manifest is not explicitly human-only.")
    base_contract_valid = (
        rows["base_revision"].str.strip().ne("")
        & rows["base_revision_status"].str.startswith("resolved")
        & rows["base_weight_sha256"].map(_valid_sha256)
        & rows["trainer_sha256"].map(_valid_sha256)
        & rows["implementation_contract_valid"]
    )
    if not base_contract_valid.all():
        issues.append("At least one manifest lacks a resolved base-weight or trainer provenance contract.")
    count_pairs = (
        ("observed_train_positive", "full_train_positive"),
        ("observed_train_negative", "full_train_negative"),
        ("observed_test_positive", "full_test_positive"),
        ("observed_test_negative", "full_test_negative"),
    )
    if any((rows[observed] != rows[full]).any() for observed, full in count_pairs):
        issues.append("At least one observed fold row count differs from its complete sampling audit.")
    family = rows.loc[rows["split_type"].eq("family")]
    resource = rows.loc[rows["split_type"].eq("resource")]
    missing: dict[str, object] = {}
    family_sets: dict[int, set[str]] = {}
    for seed in expected_model_seeds:
        family_held = set(family.loc[family["model_seed"].eq(seed), "held_out"])
        family_sets[seed] = family_held
        resource_held = set(resource.loc[resource["model_seed"].eq(seed), "held_out"])
        if len(family_held) != 3:
            missing[f"family_seed_{seed}"] = {"observed": sorted(family_held), "expected_count": 3}
        absent_resources = sorted(EXPECTED_RESOURCES - resource_held)
        extra_resources = sorted(resource_held - EXPECTED_RESOURCES)
        if absent_resources or extra_resources:
            missing[f"resource_seed_{seed}"] = {
                "missing": absent_resources,
                "unexpected": extra_resources,
            }
    if missing:
        issues.append("The required 3 family and 6 resource folds are incomplete for one or more model seeds.")
    complete_family_sets = [held_out for held_out in family_sets.values() if len(held_out) == 3]
    if complete_family_sets and any(held_out != complete_family_sets[0] for held_out in complete_family_sets[1:]):
        issues.append("Family fold identities are inconsistent across model seeds.")
    for (_, held_out), group in rows.groupby(["split_type", "held_out"], sort=False):
        test_hashes = set(group["test_row_identity_sha256"])
        if "" in test_hashes or len(test_hashes) != 1:
            issues.append(f"Test-row identities are not fixed across model seeds for fold {held_out}.")
            break
        test_counts = group[["observed_test_positive", "observed_test_negative"]]
        if any(test_counts[column].nunique() != 1 for column in test_counts):
            issues.append(f"Test-row counts are not fixed across model seeds for fold {held_out}.")
            break
        invariant_contracts = {
            "train-row identities": "train_row_identity_sha256",
            "B/C batch plans": "batch_plan_contract_sha256",
            "prefix-cache sequences": "prefix_sequence_contract_sha256",
        }
        mismatch = next(
            (
                label
                for label, column in invariant_contracts.items()
                if "" in set(group[column]) or group[column].nunique() != 1
            ),
            None,
        )
        if mismatch is not None:
            issues.append(f"{mismatch} are not fixed across model seeds for fold {held_out}.")
            break
    if not family.empty and (family["observed_family_overlap"] != 0).any():
        issues.append("At least one family fold has endpoint-family overlap or lacks the audit.")
    resource_leak_or_missing = resource["held_out_resource_present_in_train"].map(
        lambda value: True if pd.isna(value) else bool(value)
    )
    if not resource.empty and resource_leak_or_missing.any():
        issues.append("At least one resource fold contains its held-out resource in training or lacks the audit.")
    if not resource.empty and (resource["n_resource_exclusive_positives"] < min_resource_exclusive).any():
        issues.append("At least one resource fold has too few resource-exclusive positives.")

    finite_columns = [
        "a_frozen_pca_lgbm_pr_auc",
        "b_frozen_neural_pr_auc",
        "c_lora_neural_pr_auc",
        "d_lora_pca_lgbm_pr_auc",
        "d_minus_a_precision_at_100",
        "d_minus_a_precision_at_500",
    ]
    if not np.isfinite(rows[finite_columns].to_numpy(dtype=float)).all():
        issues.append("At least one outer-fold metric is missing, NaN, or infinite.")
    exclusive_columns = [
        "exclusive_c_minus_b_pr_auc",
        "exclusive_d_minus_a_pr_auc",
        "exclusive_d_minus_a_precision_at_100",
        "exclusive_d_minus_a_precision_at_500",
    ]
    if not resource.empty and not np.isfinite(resource[exclusive_columns].to_numpy(dtype=float)).all():
        issues.append("At least one resource-exclusive metric is missing, NaN, or infinite.")

    metric_summary: dict[str, object] = {}
    point_estimate_pass = True
    for split_type in ("family", "resource"):
        sub = rows.loc[rows["split_type"].eq(split_type)]
        metric_summary[split_type] = {}
        expected_count = (3 if split_type == "family" else 6) * len(expected_seed_set)
        thresholds = {
            "c_minus_b_pr_auc": (min_macro_delta, min_worst_delta),
            "d_minus_a_pr_auc": (min_macro_delta, min_worst_delta),
            "d_minus_a_precision_at_100": (0.0, 0.0),
            "d_minus_a_precision_at_500": (0.0, 0.0),
        }
        for metric, (macro_threshold, worst_threshold) in thresholds.items():
            values = pd.to_numeric(sub[metric], errors="coerce").to_numpy(dtype=float)
            finite_and_complete = bool(len(values) == expected_count and np.isfinite(values).all())
            macro = float(values.mean()) if len(values) and np.isfinite(values).all() else np.nan
            worst = float(values.min()) if len(values) and np.isfinite(values).all() else np.nan
            passed = bool(
                finite_and_complete
                and macro >= macro_threshold
                and worst >= worst_threshold
            )
            metric_summary[split_type][metric] = {
                "n": int(len(values)),
                "expected_n": int(expected_count),
                "macro": macro,
                "worst": worst,
                "threshold_macro": float(macro_threshold),
                "threshold_worst": float(worst_threshold),
                "passed": passed,
            }
            point_estimate_pass = point_estimate_pass and passed
    metric_summary["resource_exclusive"] = {}
    expected_resource_count = 6 * len(expected_seed_set)
    exclusive_thresholds = {
        "exclusive_c_minus_b_pr_auc": (min_macro_delta, min_worst_delta),
        "exclusive_d_minus_a_pr_auc": (min_macro_delta, min_worst_delta),
        "exclusive_d_minus_a_precision_at_100": (0.0, 0.0),
        "exclusive_d_minus_a_precision_at_500": (0.0, 0.0),
    }
    for metric, (macro_threshold, worst_threshold) in exclusive_thresholds.items():
        values = pd.to_numeric(resource[metric], errors="coerce").to_numpy(dtype=float)
        finite_and_complete = bool(len(values) == expected_resource_count and np.isfinite(values).all())
        macro = float(values.mean()) if len(values) and np.isfinite(values).all() else np.nan
        worst = float(values.min()) if len(values) and np.isfinite(values).all() else np.nan
        passed = bool(
            finite_and_complete
            and macro >= macro_threshold
            and worst >= worst_threshold
        )
        metric_summary["resource_exclusive"][metric] = {
            "n": int(len(values)),
            "expected_n": int(expected_resource_count),
            "macro": macro,
            "worst": worst,
            "threshold_macro": float(macro_threshold),
            "threshold_worst": float(worst_threshold),
            "passed": passed,
        }
        point_estimate_pass = point_estimate_pass and passed
    complete = not issues and not missing
    point_estimate_gate_passed = bool(complete and point_estimate_pass)
    summary = {
        "status": (
            "point_estimate_passed"
            if point_estimate_gate_passed
            else ("point_estimate_failed" if complete else "incomplete")
        ),
        "outer_fold_point_estimate_gate_passed": point_estimate_gate_passed,
        "bootstrap_gate_evaluated": False,
        "internal_promotion_gate_passed": False,
        "production_ready": False,
        "production_ready_reason": (
            "Grouped bootstrap, locked mouse, and pre-registered spatial gates are external to this point-estimate aggregator."
        ),
        "expected_model_seeds": expected_model_seeds,
        "predeclared_primary_candidate": "D_lora_embedding_plus_pca_lightgbm",
        "gate_scope": "internal_human_outer_fold_point_estimates_only",
        "remaining_gates": [
            "paired_endpoint_family_or_lr_graph_cluster_bootstrap",
            "locked_mouse_zero_shot",
            "pre_registered_spatial_validation",
        ],
        "n_manifests": int(len(rows)),
        "missing_folds": missing,
        "issues": issues,
        "metric_summary": metric_summary,
        "gate_thresholds": {
            "min_macro_delta_pr_auc": float(min_macro_delta),
            "min_worst_fold_delta_pr_auc": float(min_worst_delta),
            "min_resource_exclusive_positive": int(min_resource_exclusive),
        },
    }
    return summary, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Fail-closed summary of all human-only ESMC LoRA outer folds.")
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-tsv")
    parser.add_argument("--expected-model-seeds", default="0,1,2")
    parser.add_argument("--min-macro-delta", type=float, default=0.02)
    parser.add_argument("--min-worst-delta", type=float, default=0.0)
    parser.add_argument("--min-resource-exclusive", type=int, default=50)
    parser.add_argument(
        "--require-point-estimate-pass",
        action="store_true",
        help="Exit 2 unless the complete 27-run outer-fold point-estimate gate passes.",
    )
    args = parser.parse_args()
    seeds = [int(value) for value in args.expected_model_seeds.split(",") if value.strip()]
    if not seeds:
        parser.error("--expected-model-seeds must contain at least one integer.")
    summary, rows = summarize_manifests(
        discover_manifests(args.input_root),
        expected_model_seeds=seeds,
        min_macro_delta=args.min_macro_delta,
        min_worst_delta=args.min_worst_delta,
        min_resource_exclusive=args.min_resource_exclusive,
    )
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    output_tsv = Path(args.output_tsv) if args.output_tsv else output_json.with_suffix(".tsv")
    rows.to_csv(output_tsv, sep="\t", index=False)
    print(json.dumps({"output_json": str(output_json), "output_tsv": str(output_tsv), **summary}, indent=2))
    if args.require_point_estimate_pass and not summary["outer_fold_point_estimate_gate_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
