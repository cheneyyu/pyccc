from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from pyccc.density import estimate_lr_density_prior
from pyccc.pair_features import make_lr_pair_features


ENTITY_KEY = ("species", "gene_id")
PAIR_KEY = ("species", "ligand_gene", "receptor_gene")
REQUIRED_SPLITS = ("leave_species_out", "leave_resource_out", "leave_family_out")
REQUIRED_BASELINES = (
    "degree_prior",
    "embedding_cosine",
    "expression_only",
    "role_only",
    "density_matched_random",
    "random",
)
DEFAULT_FAMILY_FOLDS = 3


@dataclass(frozen=True)
class V1Config:
    model: str = "lightgbm"
    feature_encoder: str = "pca128_absdiff_hadamard_v1"
    negative_ratio: int = 5
    family_folds: int = DEFAULT_FAMILY_FOLDS
    min_fold_positives: int = 10
    calibration_method: str = "sigmoid"
    min_pr_auc_delta: float = 0.0
    min_family_fold_fraction: float = 0.05
    min_resource_exclusive_positives: int = 10
    max_reference_pairs: int = 20_000
    random_state: int = 0

    def validate(self) -> None:
        if self.model not in {"lightgbm", "sklearn"}:
            raise ValueError("`model` must be one of: lightgbm, sklearn.")
        if self.negative_ratio < 1:
            raise ValueError("`negative_ratio` must be at least 1.")
        if self.family_folds < 2:
            raise ValueError("`family_folds` must be at least 2.")
        if self.min_fold_positives < 1:
            raise ValueError("`min_fold_positives` must be at least 1.")
        if self.calibration_method not in {"sigmoid", "isotonic"}:
            raise ValueError("`calibration_method` must be one of: sigmoid, isotonic.")
        if not 0.0 < self.min_family_fold_fraction <= 0.5:
            raise ValueError("`min_family_fold_fraction` must be in (0, 0.5].")
        if self.min_resource_exclusive_positives < 1:
            raise ValueError("`min_resource_exclusive_positives` must be at least 1.")
        if self.max_reference_pairs < 0:
            raise ValueError("`max_reference_pairs` must be non-negative.")


@dataclass(frozen=True)
class PositiveFold:
    split: str
    held_out: str
    train_index: np.ndarray
    test_index: np.ndarray
    audit: dict[str, object]


def read_embeddings_tsv(path: str | Path) -> pd.DataFrame:
    """Read the serialized embedding TSV used by the existing training scripts."""

    frame = pd.read_csv(path, sep="\t")
    if "embedding" not in frame:
        raise ValueError("Embedding table is missing `embedding`.")
    frame["embedding"] = frame["embedding"].map(_parse_embedding)
    return frame


def prepare_v1_inputs(
    interactions: pd.DataFrame,
    embeddings: pd.DataFrame,
    *,
    family_table: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Normalize positives and enforce species-scoped identities and families.

    The v1 protocol deliberately has no gene-only fallback. A family assignment
    is also mandatory because a skipped leave-family evaluation is not a valid
    scientific release gate.
    """

    raw = interactions.copy()
    required = {"species", "ligand_gene", "receptor_gene", "resource"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Training table is missing required columns: {missing}")
    if "is_positive_label" in raw:
        raw = raw.loc[raw["is_positive_label"].fillna(False).astype(bool)].copy()
    if raw.empty:
        raise ValueError("Training table contains no positive LR rows.")

    for column in required:
        raw[column] = raw[column].fillna("").astype(str).str.strip()
        if raw[column].eq("").any():
            raise ValueError(f"Training table contains empty `{column}` values.")
    if family_table is not None:
        raw = _attach_family_table(raw, family_table)
    else:
        aliases = {
            "ligand_family": ("ligand_family", "ligand_homology_cluster", "ligand_protein_family"),
            "receptor_family": ("receptor_family", "receptor_homology_cluster", "receptor_protein_family"),
        }
        for canonical, names in aliases.items():
            if canonical not in raw:
                for name in names:
                    if name in raw:
                        raw[canonical] = raw[name]
                        break
    family_missing = [column for column in ("ligand_family", "receptor_family") if column not in raw]
    if family_missing:
        raise ValueError(
            "Strict v1 training requires a species/gene homology family table; "
            f"missing columns: {family_missing}."
        )
    for column in ("ligand_family", "receptor_family"):
        raw[column] = raw[column].fillna("").astype(str).str.strip()
        if raw[column].eq("").any():
            n_missing = int(raw[column].eq("").sum())
            raise ValueError(f"Strict leave-family evaluation requires complete `{column}` values ({n_missing} missing).")

    positives = _collapse_positive_identities(raw)
    positives["label"] = 1
    embeddings = _validate_embeddings(embeddings)
    _validate_positive_embedding_coverage(positives, embeddings)
    _validate_family_consistency(positives)
    audit = _input_audit(raw, positives, embeddings)
    return positives.reset_index(drop=True), embeddings.reset_index(drop=True), audit


def build_positive_folds(
    positives: pd.DataFrame,
    *,
    family_folds: int = DEFAULT_FAMILY_FOLDS,
    min_fold_positives: int = 1,
) -> dict[str, list[PositiveFold]]:
    """Create positive-only outer folds before any pseudo-negative sampling."""

    if family_folds < 2:
        raise ValueError("`family_folds` must be at least 2.")
    folds = {
        "leave_species_out": _leave_membership_folds(
            positives,
            column="species",
            split="leave_species_out",
            min_fold_positives=min_fold_positives,
        ),
        "leave_resource_out": _leave_membership_folds(
            positives,
            column="resource",
            split="leave_resource_out",
            min_fold_positives=min_fold_positives,
            semicolon_membership=True,
        ),
        "leave_family_out": _leave_endpoint_family_folds(
            positives,
            n_splits=family_folds,
            min_fold_positives=min_fold_positives,
        ),
    }
    for split, items in folds.items():
        if len(items) < 2:
            raise ValueError(f"Strict `{split}` evaluation requires at least two usable folds; found {len(items)}.")
    return folds


def build_fold_pair_tables(
    positives: pd.DataFrame,
    fold: PositiveFold,
    *,
    negative_ratio: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Sample pseudo-negatives independently after the positive fold is fixed."""

    train_positive = positives.iloc[fold.train_index].copy().reset_index(drop=True)
    test_positive = positives.iloc[fold.test_index].copy().reset_index(drop=True)
    all_positive_keys = _pair_key_set(positives)
    family_lookup = _gene_family_lookup(positives)
    positive_family_pairs = set(
        zip(positives["ligand_family"].astype(str), positives["receptor_family"].astype(str), strict=True)
    )
    test_seed = _stable_seed(random_state, fold.split, fold.held_out, "test")
    train_seed = _stable_seed(random_state, fold.split, fold.held_out, "train")
    test_negative = sample_fold_local_negatives(
        test_positive,
        all_positive_keys=all_positive_keys,
        family_lookup=family_lookup,
        positive_family_pairs=positive_family_pairs,
        negative_ratio=negative_ratio,
        random_state=test_seed,
        partition="test",
    )
    test_negative_keys = _pair_key_set(test_negative)
    train_negative = sample_fold_local_negatives(
        train_positive,
        all_positive_keys=all_positive_keys,
        family_lookup=family_lookup,
        positive_family_pairs=positive_family_pairs,
        negative_ratio=negative_ratio,
        random_state=train_seed,
        partition="train",
        forbidden_keys=test_negative_keys,
    )
    train = _combine_positive_negative(train_positive, train_negative, partition="train", random_state=train_seed)
    test = _combine_positive_negative(test_positive, test_negative, partition="test", random_state=test_seed)
    overlap = _pair_key_set(train) & _pair_key_set(test)
    if overlap:
        raise AssertionError(f"Fold-local sampling leaked {len(overlap)} exact pair identities across train/test.")
    negative_positive_overlap = (
        _pair_key_set(train.loc[train["label"].eq(0)]) | _pair_key_set(test.loc[test["label"].eq(0)])
    ) & all_positive_keys
    if negative_positive_overlap:
        raise AssertionError("A known positive identity was sampled as a pseudo-negative.")
    audit = {
        **fold.audit,
        "negative_sampling_scope": "after_positive_split_fold_local",
        "train_negative_seed": int(train_seed),
        "test_negative_seed": int(test_seed),
        "n_train_positive": int(train["label"].sum()),
        "n_train_negative": int(train["label"].eq(0).sum()),
        "n_test_positive": int(test["label"].sum()),
        "n_test_negative": int(test["label"].eq(0).sum()),
        "train_test_pair_identity_overlap": 0,
        "known_positive_sampled_as_negative": 0,
    }
    return train, test, audit


def sample_fold_local_negatives(
    positive_context: pd.DataFrame,
    *,
    all_positive_keys: set[tuple[str, str, str]],
    family_lookup: dict[tuple[str, str], str],
    positive_family_pairs: set[tuple[str, str]],
    negative_ratio: int,
    random_state: int,
    partition: str,
    forbidden_keys: set[tuple[str, str, str]] | None = None,
) -> pd.DataFrame:
    """Degree-match pseudo-negatives within a fold without replacement.

    Global positive identities and family-pair homologues are rejection-only
    blacklists. They are never exposed as training examples.
    """

    if negative_ratio < 1:
        raise ValueError("`negative_ratio` must be at least 1.")
    if positive_context.empty:
        raise ValueError("Cannot sample negatives from an empty positive fold.")
    rng = np.random.default_rng(random_state)
    forbidden = set(forbidden_keys or ()) | set(all_positive_keys)
    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()
    for species, sub in positive_context.groupby("species", sort=True):
        species = str(species)
        target = int(len(sub) * negative_ratio)
        ligand_counts = sub["ligand_gene"].astype(str).value_counts().sort_index()
        receptor_counts = sub["receptor_gene"].astype(str).value_counts().sort_index()
        ligands = ligand_counts.index.to_numpy(dtype=object)
        receptors = receptor_counts.index.to_numpy(dtype=object)
        ligand_p = ligand_counts.to_numpy(dtype=float)
        receptor_p = receptor_counts.to_numpy(dtype=float)
        ligand_p /= ligand_p.sum()
        receptor_p /= receptor_p.sum()
        endpoint_metadata = _endpoint_metadata(sub)
        clade = _join_memberships(sub["clade"]) if "clade" in sub else ""
        species_rows: list[dict[str, object]] = []
        attempts = 0
        max_attempts = max(2_000, target * 100)
        while len(species_rows) < target and attempts < max_attempts:
            attempts += 1
            ligand = str(rng.choice(ligands, p=ligand_p))
            receptor = str(rng.choice(receptors, p=receptor_p))
            key = (species, ligand, receptor)
            if ligand == receptor or key in forbidden or key in seen:
                continue
            ligand_family = family_lookup[(species, ligand)]
            receptor_family = family_lookup[(species, receptor)]
            if (ligand_family, receptor_family) in positive_family_pairs:
                continue
            species_rows.append(
                _negative_row(
                    species=species,
                    ligand=ligand,
                    receptor=receptor,
                    ligand_family=ligand_family,
                    receptor_family=receptor_family,
                    seed=random_state,
                    partition=partition,
                    endpoint_metadata=endpoint_metadata,
                    clade=clade,
                )
            )
            seen.add(key)
        if len(species_rows) < target:
            candidates = [
                (str(ligand), str(receptor))
                for ligand in ligands
                for receptor in receptors
                if str(ligand) != str(receptor)
            ]
            if candidates:
                order = rng.permutation(len(candidates))
                for position in order:
                    ligand, receptor = candidates[int(position)]
                    key = (species, ligand, receptor)
                    if key in forbidden or key in seen:
                        continue
                    ligand_family = family_lookup[(species, ligand)]
                    receptor_family = family_lookup[(species, receptor)]
                    if (ligand_family, receptor_family) in positive_family_pairs:
                        continue
                    species_rows.append(
                        _negative_row(
                            species=species,
                            ligand=ligand,
                            receptor=receptor,
                            ligand_family=ligand_family,
                            receptor_family=receptor_family,
                            seed=random_state,
                            partition=partition,
                            endpoint_metadata=endpoint_metadata,
                            clade=clade,
                        )
                    )
                    seen.add(key)
                    if len(species_rows) == target:
                        break
        if len(species_rows) != target:
            raise ValueError(
                f"Could sample only {len(species_rows)}/{target} unique `{partition}` pseudo-negatives "
                f"for species `{species}` after positive and family blacklisting."
            )
        rows.extend(species_rows)
    return pd.DataFrame(rows)


def fit_oof_calibrator(
    oof_predictions: pd.DataFrame,
    *,
    method: str = "sigmoid",
    group_column: str = "held_out",
    random_state: int = 0,
) -> tuple[object, dict[str, object], pd.DataFrame]:
    """Cross-fit calibration metrics, then fit the deployment calibrator on OOF scores."""

    required = {"raw_score", "label", group_column}
    missing = sorted(required - set(oof_predictions.columns))
    if missing:
        raise ValueError(f"OOF prediction table is missing columns: {missing}")
    frame = oof_predictions.copy().reset_index(drop=True)
    groups = sorted(frame[group_column].astype(str).unique())
    if len(groups) < 2:
        raise ValueError("OOF calibration requires at least two held-out groups.")
    calibrated = np.full(len(frame), np.nan, dtype=float)
    fold_rows = []
    for group in groups:
        test_mask = frame[group_column].astype(str).eq(group).to_numpy()
        train_mask = ~test_mask
        y_train = frame.loc[train_mask, "label"].astype(int).to_numpy()
        y_test = frame.loc[test_mask, "label"].astype(int).to_numpy()
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            raise ValueError(f"Calibration fold `{group}` does not contain both classes in train and evaluation.")
        calibrator = _fit_calibrator(
            frame.loc[train_mask, "raw_score"].to_numpy(dtype=float),
            y_train,
            method=method,
            random_state=_stable_seed(random_state, "calibrator", group),
        )
        calibrated[test_mask] = _apply_calibrator(
            calibrator,
            frame.loc[test_mask, "raw_score"].to_numpy(dtype=float),
        )
        fold_rows.append(
            {
                "held_out": str(group),
                "n_fit": int(train_mask.sum()),
                "n_evaluate": int(test_mask.sum()),
                "fit_groups": sorted(set(groups) - {str(group)}),
            }
        )
    if not np.isfinite(calibrated).all():
        raise AssertionError("Cross-fitted calibration did not produce a finite score for every OOF row.")
    y = frame["label"].astype(int).to_numpy()
    final_calibrator = _fit_calibrator(
        frame["raw_score"].to_numpy(dtype=float),
        y,
        method=method,
        random_state=random_state,
    )
    frame["crossfit_calibrated_rank_score"] = calibrated
    metrics = {
        "method": method,
        "ranker_prediction_scope": "leave_species_out_oof",
        "calibrator_evaluation_scope": "leave_one_species_score_group_out_crossfit",
        "deployment_calibrator_fit_scope": "all_ranker_oof_scores_after_crossfit_evaluation",
        "score_interpretation": "calibrated rank score under the sampled pseudo-negative distribution, not an interaction probability",
        "n_oof": int(len(frame)),
        "n_oof_positive": int(y.sum()),
        "n_groups": int(len(groups)),
        "brier_score": _brier_score(y, calibrated),
        "ece_10bin": _expected_calibration_error(y, calibrated, n_bins=10),
        "folds": fold_rows,
    }
    return final_calibrator, metrics, frame


def train_pair_ranker_v1(
    interactions: pd.DataFrame,
    embeddings: pd.DataFrame,
    *,
    family_table: pd.DataFrame | None,
    output_dir: str | Path,
    config: V1Config,
    overwrite: bool = False,
) -> dict[str, object]:
    """Train a release-gated v1 ranker without touching bundled v0 artifacts."""

    from joblib import dump

    config.validate()
    positives, embeddings, input_audit = prepare_v1_inputs(
        interactions,
        embeddings,
        family_table=family_table,
    )
    positive_folds = build_positive_folds(
        positives,
        family_folds=config.family_folds,
        min_fold_positives=config.min_fold_positives,
    )
    validation_report: dict[str, object] = {}
    prediction_frames: list[pd.DataFrame] = []
    for split in REQUIRED_SPLITS:
        fold_reports = []
        for fold in positive_folds[split]:
            train, test, sampling_audit = build_fold_pair_tables(
                positives,
                fold,
                negative_ratio=config.negative_ratio,
                random_state=config.random_state,
            )
            report, predictions = _evaluate_fold(
                train,
                test,
                embeddings,
                model=config.model,
                feature_encoder=config.feature_encoder,
                random_state=_stable_seed(config.random_state, split, fold.held_out, "model"),
            )
            report.update(sampling_audit)
            report["held_out"] = fold.held_out
            fold_reports.append(report)
            predictions["split"] = split
            predictions["held_out"] = fold.held_out
            prediction_frames.append(predictions)
        validation_report[split] = _aggregate_fold_reports(fold_reports)

    quality_rows = _quality_gate_rows(
        validation_report,
        required_baselines=REQUIRED_BASELINES,
        min_pr_auc_delta=config.min_pr_auc_delta,
    )
    protocol_rows = _protocol_gate_rows(
        positives,
        positive_folds,
        input_audit=input_audit,
        min_family_fold_fraction=config.min_family_fold_fraction,
        min_resource_exclusive_positives=config.min_resource_exclusive_positives,
    )
    quality_rows = pd.concat([protocol_rows, quality_rows], ignore_index=True, sort=False)
    quality_passed = bool(quality_rows["passed"].all()) if not quality_rows.empty else False
    oof = pd.concat(
        [frame for frame in prediction_frames if frame["split"].iloc[0] == "leave_species_out"],
        ignore_index=True,
    )
    calibrator, calibration_metrics, calibrated_oof = fit_oof_calibrator(
        oof,
        method=config.calibration_method,
        random_state=config.random_state,
    )
    card: dict[str, object] = {
        "model_name": Path(output_dir).name,
        "model_version": "1",
        "model_revision": _training_revision(input_audit, config),
        "model_stack": (
            "esmc300m_independent_localization_lgbm_pair_ranker_clade_density_v1"
            if config.model == "lightgbm"
            else "fixture_or_baseline_pair_ranker_v1"
        ),
        "artifact_status": "validated" if quality_passed else "rejected_quality_gate",
        "model_type": config.model,
        "feature_encoder": config.feature_encoder,
        "entity_key": list(ENTITY_KEY),
        "pair_identity_key": list(PAIR_KEY),
        "exact_pair_identity_deduplicated": True,
        "negative_strategy": "fold_local_degree_matched_pu",
        "negative_ratio": int(config.negative_ratio),
        "negative_sampling_scope": "after_positive_split_fold_local_without_replacement",
        "negative_sampling": {
            "strategy": "fold_local_degree_matched_pu",
            "ratio": int(config.negative_ratio),
            "scope": "after_positive_split_fold_local_without_replacement",
            "replacement": False,
            "known_positive_blacklist": "all_species_scoped_positive_identities_rejection_only",
            "homology_blacklist": "all_known_positive_family_pairs_rejection_only",
        },
        "known_positive_blacklist_scope": "all_species_scoped_positive_identities_rejection_only",
        "homology_blacklist_scope": "all_known_positive_family_pairs_rejection_only",
        "validation_splits": list(REQUIRED_SPLITS),
        "validation_report": validation_report,
        "validation_all_folds_required": True,
        "leave_family_split_method": "endpoint_family_partition_cross_edges_excluded",
        "leave_family_requested_partitions": int(config.family_folds),
        "leave_family_evaluated_partitions": int(len(positive_folds["leave_family_out"])),
        "leave_family_cross_partition_positive_policy": (
            "excluded_from_both_train_and_test_and_counted_in_full_positive_denominator"
        ),
        "calibration_method": config.calibration_method,
        "calibration_metrics": calibration_metrics,
        "calibration_target": "rank score under sampled pseudo-negative distribution",
        "quality_gate_required_baselines": list(REQUIRED_BASELINES),
        "quality_gate_min_pr_auc_delta": float(config.min_pr_auc_delta),
        "quality_gate_min_family_fold_fraction": float(config.min_family_fold_fraction),
        "quality_gate_min_resource_exclusive_positives": int(config.min_resource_exclusive_positives),
        "protocol_gate_passed": bool(protocol_rows["passed"].all()),
        "quality_gate_passed": quality_passed,
        "input_audit": input_audit,
        "training_resources": sorted(_membership_values(positives["resource"])),
        "species_included": sorted(positives["species"].astype(str).unique()),
        "clades_included": sorted(_membership_values(positives.get("clade", pd.Series(dtype=str)))),
        "supported_clades": sorted(_membership_values(positives.get("clade", pd.Series(dtype=str)))),
        "out_of_domain_policy": "fail_closed",
        "embedding_model": _embedding_metadata(embeddings),
    }
    output = Path(output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists: {output}")
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        (staging / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
        quality_rows.to_csv(staging / "quality_gates.tsv", sep="\t", index=False)
        calibrated_oof.to_csv(staging / "oof_calibration.tsv", sep="\t", index=False)
        if quality_passed:
            final_negative = sample_fold_local_negatives(
                positives,
                all_positive_keys=_pair_key_set(positives),
                family_lookup=_gene_family_lookup(positives),
                positive_family_pairs=set(
                    zip(positives["ligand_family"], positives["receptor_family"], strict=True)
                ),
                negative_ratio=config.negative_ratio,
                random_state=_stable_seed(config.random_state, "final"),
                partition="final",
            )
            final_pairs = _combine_positive_negative(
                positives,
                final_negative,
                partition="final",
                random_state=_stable_seed(config.random_state, "final_shuffle"),
            )
            features = make_lr_pair_features(
                final_pairs,
                embeddings,
                encoder=config.feature_encoder,
                fit_pca=True,
            )
            model = _fit_model(config.model, features.X, final_pairs["label"].to_numpy(dtype=int), config.random_state)
            positive_positions = np.flatnonzero(final_pairs["label"].to_numpy(dtype=int) == 1)
            if len(positive_positions) > config.max_reference_pairs:
                rng = np.random.default_rng(config.random_state)
                positive_positions = np.sort(
                    rng.choice(positive_positions, size=config.max_reference_pairs, replace=False)
                )
            reference_pairs = final_pairs.iloc[positive_positions].reset_index(drop=True)
            reference_features = features.X[positive_positions].astype(np.float32, copy=False)
            dump(
                {
                    "model": model,
                    "pca_model": features.pca_model,
                    "feature_encoder": config.feature_encoder,
                    "feature_names": features.feature_names,
                    "calibrator": calibrator,
                    "reference_pairs": reference_pairs,
                    "reference_features": reference_features,
                    "entity_key": list(ENTITY_KEY),
                    "training_protocol": "pair_ranker_v1_fold_local_negatives_oof_calibration",
                    "model_stack": card["model_stack"],
                    "model_revision": card["model_revision"],
                    "supported_clades": card["supported_clades"],
                    "out_of_domain_policy": card["out_of_domain_policy"],
                    "embedding_model": card["embedding_model"],
                },
                staging / "lr_link_model.joblib",
            )
            try:
                density = estimate_lr_density_prior(positives, groupby="clade")
            except ValueError:
                density = None
            if density is not None:
                density.to_csv(staging / "density_prior.tsv", sep="\t", index=False)
        if output.exists():
            shutil.rmtree(output)
        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return card


def preflight_v1_protocol(
    interactions: pd.DataFrame,
    embeddings: pd.DataFrame,
    *,
    family_table: pd.DataFrame,
    family_folds: int = DEFAULT_FAMILY_FOLDS,
    min_fold_positives: int = 10,
    min_family_fold_fraction: float = 0.05,
    min_resource_exclusive_positives: int = 10,
) -> dict[str, object]:
    """Validate real inputs and every positive-only outer split without fitting."""

    positives, embeddings, input_audit = prepare_v1_inputs(
        interactions,
        embeddings,
        family_table=family_table,
    )
    folds = build_positive_folds(
        positives,
        family_folds=family_folds,
        min_fold_positives=min_fold_positives,
    )
    endpoint_families = set(positives["ligand_family"].astype(str)) | set(
        positives["receptor_family"].astype(str)
    )
    family_folds_report = folds["leave_family_out"]
    protocol_gates = _protocol_gate_rows(
        positives,
        folds,
        input_audit=input_audit,
        min_family_fold_fraction=min_family_fold_fraction,
        min_resource_exclusive_positives=min_resource_exclusive_positives,
    )
    scientific_release_ready = bool(protocol_gates["passed"].all())
    return {
        "engineering_protocol_ready": True,
        "scientific_release_ready": scientific_release_ready,
        # Backwards-compatible alias.  "Strict" now means scientifically
        # release-ready, not merely that the code can instantiate every fold.
        "strict_v1_ready": scientific_release_ready,
        "input_audit": input_audit,
        "family_partition": {
            "method": "endpoint_family_partition_cross_edges_excluded",
            "n_endpoint_families": int(len(endpoint_families)),
            "n_partitions": int(len(family_folds_report)),
            "cross_partition_positive_policy": (
                "excluded_from_both_train_and_test_and_counted_in_full_positive_denominator"
            ),
            "cross_partition_positive_excluded_per_fold": [
                int(fold.audit["n_cross_partition_positive_excluded"])
                for fold in family_folds_report
            ],
        },
        "positive_only_folds": {
            split: {
                "n_folds": int(len(items)),
                "held_out": [item.held_out for item in items],
                "audits": [item.audit for item in items],
            }
            for split, items in folds.items()
        },
        "protocol_gates": protocol_gates[
            ["baseline", "observed", "threshold", "passed", "reason"]
        ].rename(columns={"baseline": "gate"}).to_dict("records"),
        "scientific_caveats": [str(reason) for reason in protocol_gates.loc[~protocol_gates["passed"], "reason"]],
    }


def _attach_family_table(interactions: pd.DataFrame, family_table: pd.DataFrame) -> pd.DataFrame:
    family = family_table.copy()
    aliases = {"family_id": ("family_id", "family", "homology_cluster", "cluster_id")}
    for canonical, names in aliases.items():
        if canonical not in family:
            for name in names:
                if name in family:
                    family[canonical] = family[name]
                    break
    required = {"species", "gene_id", "family_id"}
    missing = sorted(required - set(family.columns))
    if missing:
        raise ValueError(f"Family table is missing required columns: {missing}")
    family = family[list(required)].copy()
    for column in required:
        family[column] = family[column].fillna("").astype(str).str.strip()
        if family[column].eq("").any():
            raise ValueError(f"Family table contains empty `{column}` values.")
    if family.duplicated(["species", "gene_id"], keep=False).any():
        duplicated = family.loc[family.duplicated(["species", "gene_id"], keep=False), ["species", "gene_id"]]
        shown = duplicated.drop_duplicates().head(5).to_dict("records")
        raise ValueError(f"Family identities must be unique; duplicates include: {shown}")
    output = interactions.copy()
    for role in ("ligand", "receptor"):
        lookup = family.rename(columns={"gene_id": f"{role}_gene", "family_id": f"{role}_family"})
        output = output.merge(lookup, on=["species", f"{role}_gene"], how="left", validate="many_to_one")
    return output


def _collapse_positive_identities(frame: pd.DataFrame) -> pd.DataFrame:
    metadata = [
        column
        for column in (
            "clade",
            "ligand_family",
            "receptor_family",
            "ligand_role_score",
            "receptor_role_score",
            "ligand_expression_fraction",
            "receptor_expression_fraction",
            "pathway",
            "annotation",
        )
        if column in frame
    ]
    keep = list(PAIR_KEY) + ["resource"] + metadata
    subset = frame[keep].copy()
    rows = []
    numeric_max = {
        "ligand_role_score",
        "receptor_role_score",
        "ligand_expression_fraction",
        "receptor_expression_fraction",
    }
    union_columns = {"resource", "clade", "pathway", "annotation"}
    for identity, sub in subset.groupby(list(PAIR_KEY), sort=False, dropna=False):
        row = dict(zip(PAIR_KEY, identity, strict=True))
        for column in subset.columns:
            if column in PAIR_KEY:
                continue
            if column in union_columns:
                row[column] = _join_memberships(sub[column])
            elif column in numeric_max:
                values = pd.to_numeric(sub[column], errors="coerce").dropna()
                row[column] = float(values.max()) if not values.empty else 0.0
            else:
                values = sorted({str(value).strip() for value in sub[column].dropna() if str(value).strip()})
                if len(values) > 1:
                    raise ValueError(f"Positive identity {identity} has conflicting `{column}` values: {values[:5]}")
                row[column] = values[0] if values else ""
        rows.append(row)
    output = pd.DataFrame(rows)
    for column in (
        "ligand_role_score",
        "receptor_role_score",
        "ligand_expression_fraction",
        "receptor_expression_fraction",
    ):
        if column not in output:
            output[column] = 0.0
    return output


def _validate_embeddings(embeddings: pd.DataFrame) -> pd.DataFrame:
    output = embeddings.copy()
    required = {"species", "gene_id", "embedding"}
    missing = sorted(required - set(output.columns))
    if missing:
        raise ValueError(
            "Strict v1 training has no gene-only embedding fallback; "
            f"embedding table is missing: {missing}."
        )
    for column in ("species", "gene_id"):
        output[column] = output[column].fillna("").astype(str).str.strip()
        if output[column].eq("").any():
            raise ValueError(f"Embedding table contains empty `{column}` values.")
    if output.duplicated(list(ENTITY_KEY), keep=False).any():
        duplicates = output.loc[output.duplicated(list(ENTITY_KEY), keep=False), list(ENTITY_KEY)]
        raise ValueError(f"Embedding entity keys must be unique: {duplicates.drop_duplicates().head(5).to_dict('records')}")
    values = [np.asarray(value, dtype=np.float32) for value in output["embedding"]]
    shapes = {value.shape for value in values}
    if len(shapes) != 1 or not shapes or len(next(iter(shapes))) != 1:
        raise ValueError("All embeddings must be one-dimensional and share one size.")
    if any(not np.isfinite(value).all() for value in values):
        raise ValueError("Embedding table contains non-finite vectors.")
    output["embedding"] = values
    return output


def _validate_positive_embedding_coverage(positives: pd.DataFrame, embeddings: pd.DataFrame) -> None:
    available = set(zip(embeddings["species"].astype(str), embeddings["gene_id"].astype(str), strict=True))
    required = {
        (str(row.species), str(gene))
        for row in positives.itertuples(index=False)
        for gene in (row.ligand_gene, row.receptor_gene)
    }
    missing = sorted(required - available)
    if missing:
        raise ValueError(f"Missing embeddings for {len(missing)} species-scoped LR entities: {missing[:5]}")


def _validate_family_consistency(positives: pd.DataFrame) -> None:
    _gene_family_lookup(positives)


def _input_audit(raw: pd.DataFrame, positives: pd.DataFrame, embeddings: pd.DataFrame) -> dict[str, object]:
    gene_species_counts = embeddings.groupby("gene_id")["species"].nunique()
    cross_species_gene_ids = sorted(gene_species_counts[gene_species_counts.gt(1)].index.astype(str))
    resource_clade_confounded = False
    if "clade" in positives:
        pairs = pd.DataFrame(
            [
                {"resource": resource, "clade": clade}
                for row in positives[["resource", "clade"]].itertuples(index=False)
                for resource in _split_memberships(row.resource)
                for clade in _split_memberships(row.clade)
            ]
        )
        resource_clade_confounded = bool(
            not pairs.empty
            and
            pairs.groupby("resource")["clade"].nunique().le(1).all()
            and pairs.groupby("clade")["resource"].nunique().le(1).all()
        )
    species_resources = {
        str(species): sorted(_membership_values(sub["resource"]))
        for species, sub in positives.groupby("species", sort=True)
    }
    resource_species: dict[str, list[str]] = {}
    for resource in sorted(_membership_values(positives["resource"])):
        resource_species[resource] = sorted(
            {
                str(row.species)
                for row in positives[["species", "resource"]].itertuples(index=False)
                if resource in _split_memberships(row.resource)
            }
        )
    resource_has_within_species_comparator = {
        resource: any(len(species_resources[species]) >= 2 for species in species_list)
        for resource, species_list in resource_species.items()
    }
    role_score_columns = {"ligand_role_score", "receptor_role_score"}
    role_scores_present = role_score_columns.issubset(raw.columns)
    role_scores_finite = False
    if role_scores_present:
        role_values = raw[sorted(role_score_columns)].apply(pd.to_numeric, errors="coerce")
        role_scores_finite = bool(
            role_values.notna().all().all()
            and np.isfinite(role_values.to_numpy(dtype=float)).all()
            and role_values.ge(0.0).all().all()
            and role_values.le(1.0).all().all()
        )
    independent_flags = (
        raw["localization_labels_independent"].map(_strict_boolean)
        if "localization_labels_independent" in raw
        else pd.Series(False, index=raw.index)
    )
    role_sources = (
        raw["role_label_source"].fillna("").astype(str).str.strip()
        if "role_label_source" in raw
        else pd.Series("", index=raw.index)
    )
    forbidden_role_source = role_sources.str.lower().str.contains(
        r"lr.endpoint|ligand.like|receptor.like|cellchat|plantcellchat",
        regex=True,
    )
    independent_role_scores = bool(
        role_scores_present
        and role_scores_finite
        and independent_flags.all()
        and role_sources.ne("").all()
        and not forbidden_role_source.any()
    )
    return {
        "n_input_positive_rows": int(len(raw)),
        "n_unique_species_scoped_positive_pairs": int(len(positives)),
        "n_collapsed_duplicate_rows": int(len(raw) - len(positives)),
        "n_species": int(positives["species"].nunique()),
        "species_counts": {str(key): int(value) for key, value in positives["species"].value_counts().sort_index().items()},
        "resources": sorted(_membership_values(positives["resource"])),
        "n_resources": int(len(_membership_values(positives["resource"]))),
        "resource_clade_perfectly_confounded": resource_clade_confounded,
        "species_resources": species_resources,
        "resource_species": resource_species,
        "resource_has_within_species_comparator": resource_has_within_species_comparator,
        "all_resources_have_within_species_comparator": bool(
            resource_has_within_species_comparator
            and all(resource_has_within_species_comparator.values())
        ),
        "role_scores_present": role_scores_present,
        "role_scores_finite_unit_interval": role_scores_finite,
        "role_label_sources": sorted(set(role_sources[role_sources.ne("")])),
        "independent_localization_role_scores": independent_role_scores,
        "family_assignment_complete": True,
        "n_families": int(len(set(positives["ligand_family"]) | set(positives["receptor_family"]))),
        "embedding_entity_key": list(ENTITY_KEY),
        "n_embeddings": int(len(embeddings)),
        "cross_species_reused_gene_ids": cross_species_gene_ids,
        "input_fingerprints": {
            "algorithm": "sha256",
            "positive_training_frame": _canonical_frame_sha256(positives),
            "embedding_matrix": _embedding_matrix_sha256(embeddings),
            "family_assignments": _family_assignment_sha256(positives),
        },
    }


def _leave_membership_folds(
    positives: pd.DataFrame,
    *,
    column: str,
    split: str,
    min_fold_positives: int,
    semicolon_membership: bool = False,
) -> list[PositiveFold]:
    if semicolon_membership:
        groups = sorted(_membership_values(positives[column]))
    else:
        groups = sorted(positives[column].astype(str).unique())
    folds = []
    for group in groups:
        if semicolon_membership:
            test_mask = positives[column].map(lambda value: group in _split_memberships(value)).to_numpy(dtype=bool)
        else:
            test_mask = positives[column].astype(str).eq(str(group)).to_numpy()
        train_mask = ~test_mask
        n_train = int(train_mask.sum())
        n_test = int(test_mask.sum())
        if n_train < min_fold_positives or n_test < min_fold_positives:
            continue
        audit = _fold_positive_audit(positives, train_mask, test_mask, split=split, held_out=str(group))
        folds.append(
            PositiveFold(
                split=split,
                held_out=str(group),
                train_index=np.flatnonzero(train_mask),
                test_index=np.flatnonzero(test_mask),
                audit=audit,
            )
        )
    return folds


def _leave_endpoint_family_folds(
    positives: pd.DataFrame,
    *,
    n_splits: int,
    min_fold_positives: int,
) -> list[PositiveFold]:
    """Partition endpoint families, excluding cross-partition LR positives.

    Requiring every LR edge to belong to either train or test forces all
    families in a connected LR graph into one component.  Real LR graphs have
    a giant component, making that scheme numerically useless.  Here each
    family is assigned to exactly one deterministic partition.  A fold trains
    only on pairs with both families outside the held-out partition and tests
    only pairs with both families inside it; cross-partition edges are omitted
    and explicitly audited.  Train/test endpoint-family overlap remains zero.
    """

    family_counts = pd.concat(
        [positives["ligand_family"].astype(str), positives["receptor_family"].astype(str)],
        ignore_index=True,
    ).value_counts()
    families = sorted(family_counts.index.astype(str))
    if len(families) < 2:
        raise ValueError("Strict leave-family evaluation requires at least two endpoint families.")
    n_partitions = min(int(n_splits), len(families))
    partitions: list[list[str]] = [[] for _ in range(n_partitions)]
    loads = np.zeros(n_partitions, dtype=int)
    for family in sorted(families, key=lambda value: (-int(family_counts[value]), value)):
        partition = int(np.argmin(loads))
        partitions[partition].append(family)
        loads[partition] += int(family_counts[family])

    folds = []
    ligand_family = positives["ligand_family"].astype(str)
    receptor_family = positives["receptor_family"].astype(str)
    for fold_index, held_values in enumerate(partitions):
        held_families = set(held_values)
        ligand_held = ligand_family.isin(held_families).to_numpy()
        receptor_held = receptor_family.isin(held_families).to_numpy()
        test_mask = ligand_held & receptor_held
        train_mask = ~ligand_held & ~receptor_held
        excluded_mask = ~(train_mask | test_mask)
        train_index = np.flatnonzero(train_mask)
        test_index = np.flatnonzero(test_mask)
        if len(train_index) < min_fold_positives or len(test_index) < min_fold_positives:
            continue
        held_hash = hashlib.sha256("\n".join(sorted(held_families)).encode("utf-8")).hexdigest()[:16]
        held_out = f"endpoint_family_partition_{fold_index}:{held_hash}"
        audit = _fold_positive_audit(
            positives,
            train_mask,
            test_mask,
            split="leave_family_out",
            held_out=held_out,
        )
        if int(audit["train_test_family_overlap"]) != 0:
            raise AssertionError("Endpoint-family partition leaked a family across train/test.")
        n_cross_partition = int(excluded_mask.sum())
        if n_cross_partition != int(audit["n_positive_excluded_from_train_and_test"]):
            raise AssertionError("Cross-partition exclusion audit does not cover the full positive universe.")
        audit.update(
            {
                "family_split_method": "endpoint_family_partition_cross_edges_excluded",
                "n_held_out_families": int(len(held_families)),
                "held_out_family_sha256": held_hash,
                "n_cross_partition_positive_excluded": n_cross_partition,
                "cross_partition_positive_fraction": float(excluded_mask.mean()),
                "cross_partition_positive_policy": (
                    "excluded_from_both_train_and_test_and_counted_in_full_positive_denominator"
                ),
            }
        )
        folds.append(
            PositiveFold(
                split="leave_family_out",
                held_out=held_out,
                train_index=train_index.astype(int),
                test_index=test_index.astype(int),
                audit=audit,
            )
        )
    return folds


def _fold_positive_audit(
    positives: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    *,
    split: str,
    held_out: str,
) -> dict[str, object]:
    train_mask = np.asarray(train_mask, dtype=bool)
    test_mask = np.asarray(test_mask, dtype=bool)
    if len(train_mask) != len(positives) or len(test_mask) != len(positives):
        raise ValueError("Positive fold masks must cover the complete positive universe.")
    if np.any(train_mask & test_mask):
        raise AssertionError("A positive identity cannot be assigned to both train and test.")
    train = positives.loc[train_mask]
    test = positives.loc[test_mask]
    pair_overlap = _pair_key_set(train) & _pair_key_set(test)
    train_entities = _entity_set(train)
    test_entities = _entity_set(test)
    train_families = set(train["ligand_family"].astype(str)) | set(train["receptor_family"].astype(str))
    test_families = set(test["ligand_family"].astype(str)) | set(test["receptor_family"].astype(str))
    train_resources = _membership_values(train["resource"])
    total = max(int(len(positives)), 1)
    n_excluded = int(len(positives) - len(train) - len(test))
    exclusive_resource_positives = 0
    consensus_resource_positives = 0
    if split == "leave_resource_out":
        memberships = test["resource"].map(_split_memberships)
        exclusive_resource_positives = int(
            memberships.map(lambda values: values == [held_out]).sum()
        )
        consensus_resource_positives = int(
            memberships.map(lambda values: held_out in values and len(values) > 1).sum()
        )
    return {
        "positive_split_before_negative_sampling": True,
        "n_total_positive_before_partition": int(len(positives)),
        "n_train_positive_before_sampling": int(len(train)),
        "n_test_positive_before_sampling": int(len(test)),
        "n_positive_excluded_from_train_and_test": n_excluded,
        "train_positive_fraction": float(len(train) / total),
        "test_positive_fraction": float(len(test) / total),
        "train_test_positive_pair_identity_overlap": int(len(pair_overlap)),
        "train_test_species_scoped_entity_overlap": int(len(train_entities & test_entities)),
        "train_test_family_overlap": int(len(train_families & test_families)),
        "held_out_resource_present_in_train": bool(
            split == "leave_resource_out" and held_out in train_resources
        ),
        "n_test_resource_exclusive_positive": exclusive_resource_positives,
        "n_test_resource_consensus_positive": consensus_resource_positives,
    }


def _gene_family_lookup(positives: pd.DataFrame) -> dict[tuple[str, str], str]:
    lookup: dict[tuple[str, str], str] = {}
    for row in positives.itertuples(index=False):
        for gene, family in (
            (str(row.ligand_gene), str(row.ligand_family)),
            (str(row.receptor_gene), str(row.receptor_family)),
        ):
            key = (str(row.species), gene)
            previous = lookup.get(key)
            if previous is not None and previous != family:
                raise ValueError(f"Species-scoped entity {key} has conflicting families: {previous}, {family}")
            lookup[key] = family
    return lookup


def _negative_row(
    *,
    species: str,
    ligand: str,
    receptor: str,
    ligand_family: str,
    receptor_family: str,
    seed: int,
    partition: str,
    endpoint_metadata: dict[tuple[str, str, str], float],
    clade: str,
) -> dict[str, object]:
    row: dict[str, object] = {
        "species": species,
        "ligand_gene": ligand,
        "receptor_gene": receptor,
        "ligand_family": ligand_family,
        "receptor_family": receptor_family,
        "resource": "__pseudo_negative__",
        "label": 0,
        "negative_strategy": "fold_local_degree_matched_pu",
        "negative_seed": int(seed),
        "sampling_partition": partition,
        "ligand_role_score": endpoint_metadata.get(("ligand", ligand, "role_score"), 0.0),
        "receptor_role_score": endpoint_metadata.get(("receptor", receptor, "role_score"), 0.0),
        "ligand_expression_fraction": endpoint_metadata.get(("ligand", ligand, "expression_fraction"), 0.0),
        "receptor_expression_fraction": endpoint_metadata.get(("receptor", receptor, "expression_fraction"), 0.0),
    }
    if clade:
        row["clade"] = clade
    return row


def _endpoint_metadata(context: pd.DataFrame) -> dict[tuple[str, str, str], float]:
    metadata: dict[tuple[str, str, str], float] = {}
    for role in ("ligand", "receptor"):
        gene_column = f"{role}_gene"
        for suffix in ("role_score", "expression_fraction"):
            value_column = f"{role}_{suffix}"
            if value_column not in context:
                continue
            values = pd.to_numeric(context[value_column], errors="coerce")
            grouped = values.groupby(context[gene_column].astype(str), sort=False).max().dropna()
            metadata.update(
                {(role, str(gene), suffix): float(value) for gene, value in grouped.items()}
            )
    return metadata


def _combine_positive_negative(
    positive: pd.DataFrame,
    negative: pd.DataFrame,
    *,
    partition: str,
    random_state: int,
) -> pd.DataFrame:
    positive = positive.copy()
    positive["label"] = 1
    positive["negative_strategy"] = ""
    positive["negative_seed"] = np.nan
    positive["sampling_partition"] = partition
    columns = sorted(set(positive.columns) | set(negative.columns))
    output = pd.concat(
        [positive.reindex(columns=columns), negative.reindex(columns=columns)],
        ignore_index=True,
    )
    return output.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def _evaluate_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
    embeddings: pd.DataFrame,
    *,
    model: str,
    feature_encoder: str,
    random_state: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    y_train = train["label"].to_numpy(dtype=int)
    y_test = test["label"].to_numpy(dtype=int)
    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        raise ValueError("Every strict validation fold must contain both classes in train and test.")
    train_features = make_lr_pair_features(train, embeddings, encoder=feature_encoder, fit_pca=True)
    test_features = make_lr_pair_features(
        test,
        embeddings,
        encoder=feature_encoder,
        pca_model=train_features.pca_model,
    )
    classifier = _fit_model(model, train_features.X, y_train, random_state)
    raw_score = _predict_scores(classifier, test_features.X)
    model_metrics = _classification_metrics(y_test, raw_score)
    baseline_scores = _baseline_scores(
        train,
        test,
        test_features,
        random_state=random_state,
    )
    baseline_metrics = {
        name: _classification_metrics(y_test, score)
        for name, score in baseline_scores.items()
    }
    report = {
        "status": "ok",
        "pr_auc": model_metrics["pr_auc"],
        "roc_auc": model_metrics["roc_auc"],
        "top_k_precision": model_metrics["top_k_precision"],
        "top_k_recall": model_metrics["top_k_recall"],
        "top_k_enrichment": model_metrics["top_k_enrichment"],
        "baseline_pr_auc": {name: item["pr_auc"] for name, item in baseline_metrics.items()},
        "baseline_top_k_precision": {name: item["top_k_precision"] for name, item in baseline_metrics.items()},
        "baseline_delta_pr_auc": {
            name: float(model_metrics["pr_auc"] - item["pr_auc"])
            for name, item in baseline_metrics.items()
        },
        "feature_encoder_fit": "training_fold_only",
    }
    predictions = test[list(PAIR_KEY) + ["label"]].copy()
    predictions["raw_score"] = raw_score
    return report, predictions


def _fit_model(model: str, X: np.ndarray, y: np.ndarray, random_state: int):
    if model == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("LightGBM v1 training requires `pyccc[predict]`.") from exc
        classifier = LGBMClassifier(
            objective="binary",
            n_estimators=350,
            learning_rate=0.04,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=30,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.5,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        )
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier

        classifier = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=160,
            max_leaf_nodes=31,
            l2_regularization=0.5,
            random_state=random_state,
        )
    classifier.fit(X, y)
    return classifier


def _predict_scores(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        value = np.asarray(model.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-value))
    return np.asarray(model.predict(X), dtype=float)


def _baseline_scores(train: pd.DataFrame, test: pd.DataFrame, test_features, *, random_state: int) -> dict[str, np.ndarray]:
    positive_train = train.loc[train["label"].eq(1)]
    ligand_degree = positive_train.groupby(["species", "ligand_gene"]).size()
    receptor_degree = positive_train.groupby(["species", "receptor_gene"]).size()
    degree = np.asarray(
        [
            (float(ligand_degree.get((str(row.species), str(row.ligand_gene)), 0)) + 1.0)
            * (float(receptor_degree.get((str(row.species), str(row.receptor_gene)), 0)) + 1.0)
            for row in test.itertuples(index=False)
        ],
        dtype=float,
    )
    degree = degree / degree.max() if degree.size and degree.max() > 0 else degree
    cosine_index = test_features.feature_names.index("cosine")
    cosine = test_features.X[:, cosine_index].astype(float)
    cosine = (cosine + 1.0) / 2.0
    expression = (
        pd.to_numeric(test.get("ligand_expression_fraction", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        * pd.to_numeric(test.get("receptor_expression_fraction", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    )
    role = (
        pd.to_numeric(test.get("ligand_role_score", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        * pd.to_numeric(test.get("receptor_role_score", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    )
    rng = np.random.default_rng(random_state)
    density_random = np.zeros(len(test), dtype=float)
    for species, index in test.groupby("species", sort=True).groups.items():
        train_species = positive_train["species"].astype(str).eq(str(species)).mean()
        density_random[np.asarray(list(index), dtype=int)] = float(train_species) + 1e-6 * rng.random(len(index))
    return {
        "degree_prior": degree,
        "embedding_cosine": cosine,
        "expression_only": expression,
        "role_only": role,
        "density_matched_random": density_random,
        "random": rng.random(len(test)),
    }


def _classification_metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, object]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="mergesort")
    prevalence = float(y_true.mean())
    precision: dict[str, float] = {}
    recall: dict[str, float] = {}
    enrichment: dict[str, float] = {}
    for requested in (100, 500, 1000, 5000):
        k = min(requested, len(y_true))
        key = f"top_{requested}"
        positives = int(y_true[order[:k]].sum())
        precision[key] = float(positives / k) if k else np.nan
        recall[key] = float(positives / max(int(y_true.sum()), 1))
        enrichment[key] = float(precision[key] / prevalence) if prevalence > 0 else np.nan
    return {
        "pr_auc": float(average_precision_score(y_true, score)),
        "roc_auc": float(roc_auc_score(y_true, score)),
        "top_k_precision": precision,
        "top_k_recall": recall,
        "top_k_enrichment": enrichment,
    }


def _aggregate_fold_reports(folds: Sequence[dict[str, object]]) -> dict[str, object]:
    if not folds or any(item.get("status") != "ok" for item in folds):
        return {"status": "failed", "reason": "all strict folds are required", "folds": list(folds)}
    baseline_names = sorted({name for fold in folds for name in fold["baseline_pr_auc"]})
    summary = {
        "n_folds": int(len(folds)),
        "mean_pr_auc": float(np.mean([float(fold["pr_auc"]) for fold in folds])),
        "min_pr_auc": float(np.min([float(fold["pr_auc"]) for fold in folds])),
        "mean_roc_auc": float(np.mean([float(fold["roc_auc"]) for fold in folds])),
        "mean_baseline_pr_auc": {
            name: float(np.mean([float(fold["baseline_pr_auc"][name]) for fold in folds]))
            for name in baseline_names
        },
        "min_delta_pr_auc_to_baseline": {
            name: float(
                np.min(
                    [
                        float(fold["pr_auc"]) - float(fold["baseline_pr_auc"][name])
                        for fold in folds
                    ]
                )
            )
            for name in baseline_names
        },
        "mean_top_k_precision": _mean_nested_metric(folds, "top_k_precision"),
        "mean_baseline_top_k_precision": {
            name: {
                key: float(np.mean([float(fold["baseline_top_k_precision"][name][key]) for fold in folds]))
                for key in folds[0]["baseline_top_k_precision"][name]
            }
            for name in baseline_names
        },
    }
    return {"status": "ok", "all_folds_required": True, "folds": list(folds), "summary": summary}


def _mean_nested_metric(folds: Sequence[dict[str, object]], field: str) -> dict[str, float]:
    return {
        key: float(np.mean([float(fold[field][key]) for fold in folds]))
        for key in folds[0][field]
    }


def _protocol_gate_rows(
    positives: pd.DataFrame,
    positive_folds: dict[str, list[PositiveFold]],
    *,
    input_audit: dict[str, object],
    min_family_fold_fraction: float,
    min_resource_exclusive_positives: int,
) -> pd.DataFrame:
    """Return fail-closed data-design gates which precede model metrics.

    A runnable split is not automatically an interpretable external
    validation.  These gates reject resource/clade confounding and unstable
    endpoint-family partitions.  Cross-partition LR positives are excluded
    from each affected fold and remain in the denominator used for balance.
    """

    del positives  # the fold audits and input audit are the frozen evidence
    rows: list[dict[str, object]] = []

    def add(gate: str, passed: bool, observed: object, threshold: object, reason: str) -> None:
        rows.append(
            {
                "gate_type": "protocol",
                "split": "protocol",
                "scope": "input_design",
                "baseline": gate,
                "model_pr_auc": np.nan,
                "baseline_pr_auc": np.nan,
                "delta_pr_auc": np.nan,
                "observed": observed,
                "threshold": threshold,
                "passed": bool(passed),
                "reason": "ok" if passed else reason,
            }
        )

    confounded = bool(input_audit.get("resource_clade_perfectly_confounded", True))
    add(
        "resource_clade_independence",
        not confounded,
        not confounded,
        True,
        "Resource membership is perfectly confounded with clade; leave-resource is not independent evidence.",
    )
    resource_comparators = input_audit.get("resource_has_within_species_comparator", {})
    all_have_comparator = bool(
        isinstance(resource_comparators, dict)
        and resource_comparators
        and all(bool(value) for value in resource_comparators.values())
    )
    missing_comparators = (
        sorted(str(key) for key, value in resource_comparators.items() if not value)
        if isinstance(resource_comparators, dict)
        else []
    )
    add(
        "within_species_multi_resource_support",
        all_have_comparator,
        ";".join(missing_comparators) if missing_comparators else "all",
        "all resources",
        "Some resources have no species in which another resource is available: " + ", ".join(missing_comparators),
    )

    resource_folds = positive_folds.get("leave_resource_out", [])
    exclusive_counts = [
        int(fold.audit.get("n_test_resource_exclusive_positive", 0))
        for fold in resource_folds
    ]
    min_exclusive = min(exclusive_counts) if exclusive_counts else 0
    add(
        "held_out_resource_exclusive_positives",
        bool(exclusive_counts and min_exclusive >= int(min_resource_exclusive_positives)),
        min_exclusive,
        int(min_resource_exclusive_positives),
        "At least one held-out resource lacks enough resource-exclusive positive pairs.",
    )

    family_folds = positive_folds.get("leave_family_out", [])
    family_fractions = [
        min(
            float(fold.audit.get("train_positive_fraction", 0.0)),
            float(fold.audit.get("test_positive_fraction", 0.0)),
        )
        for fold in family_folds
    ]
    min_fraction = min(family_fractions) if family_fractions else 0.0
    add(
        "family_fold_balance",
        bool(family_fractions and min_fraction >= float(min_family_fold_fraction)),
        min_fraction,
        float(min_family_fold_fraction),
        "An endpoint-family partition fold is too small to be a stable external evaluation.",
    )
    independent_roles = bool(input_audit.get("independent_localization_role_scores", False))
    add(
        "independent_localization_role_scores",
        independent_roles,
        independent_roles,
        True,
        "Pair-ranker role features/baseline lack complete independent localization scores.",
    )
    return pd.DataFrame(rows)


def _quality_gate_rows(
    validation_report: dict[str, object],
    *,
    required_baselines: Sequence[str],
    min_pr_auc_delta: float,
) -> pd.DataFrame:
    rows = []
    for split in REQUIRED_SPLITS:
        report = validation_report.get(split, {})
        if not isinstance(report, dict) or report.get("status") != "ok":
            rows.append(
                {"gate_type": "performance", "split": split, "scope": "all_folds", "baseline": "", "model_pr_auc": np.nan, "baseline_pr_auc": np.nan, "delta_pr_auc": np.nan, "passed": False, "reason": "split failed"}
            )
            continue
        summary = report["summary"]
        for baseline in required_baselines:
            baseline_score = summary["mean_baseline_pr_auc"].get(baseline, np.nan)
            model_score = float(summary["mean_pr_auc"])
            delta = model_score - float(baseline_score) if np.isfinite(baseline_score) else np.nan
            worst_delta = float(summary["min_delta_pr_auc_to_baseline"].get(baseline, np.nan))
            for scope, scoped_delta in (("macro", delta), ("worst_fold", worst_delta)):
                passed = bool(np.isfinite(scoped_delta) and scoped_delta >= min_pr_auc_delta)
                rows.append(
                    {
                        "gate_type": "performance",
                        "split": split,
                        "scope": scope,
                        "baseline": baseline,
                        "model_pr_auc": model_score if scope == "macro" else np.nan,
                        "baseline_pr_auc": baseline_score if scope == "macro" else np.nan,
                        "delta_pr_auc": scoped_delta,
                        "passed": passed,
                        "reason": "ok" if passed else f"{scope} PR-AUC delta below threshold",
                    }
                )
    return pd.DataFrame(rows)


def _fit_calibrator(raw_score: np.ndarray, y: np.ndarray, *, method: str, random_state: int):
    if method == "sigmoid":
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(random_state=random_state)
        model.fit(np.asarray(raw_score, dtype=float).reshape(-1, 1), np.asarray(y, dtype=int))
        return model
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        model = IsotonicRegression(out_of_bounds="clip")
        model.fit(np.asarray(raw_score, dtype=float), np.asarray(y, dtype=int))
        return model
    raise ValueError("Unsupported calibration method.")


def _apply_calibrator(calibrator, raw_score: np.ndarray) -> np.ndarray:
    values = np.asarray(raw_score, dtype=float)
    if hasattr(calibrator, "predict_proba"):
        return np.asarray(calibrator.predict_proba(values.reshape(-1, 1))[:, 1], dtype=float)
    return np.asarray(calibrator.predict(values), dtype=float)


def _brier_score(y: np.ndarray, score: np.ndarray) -> float:
    return float(np.mean((np.asarray(score, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def _expected_calibration_error(y: np.ndarray, score: np.ndarray, *, n_bins: int) -> float:
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for index in range(n_bins):
        lower = bins[index]
        upper = bins[index + 1]
        mask = (score >= lower) & ((score < upper) if index < n_bins - 1 else (score <= upper))
        if mask.any():
            total += float(mask.mean()) * abs(float(y[mask].mean()) - float(score[mask].mean()))
    return float(total)


def _embedding_metadata(embeddings: pd.DataFrame) -> dict[str, object]:
    return {
        "model_name": sorted(_clean_values(embeddings.get("model_name", pd.Series(dtype=str)))),
        "model_revision": sorted(_clean_values(embeddings.get("model_revision", pd.Series(dtype=str)))),
        "model_revision_status": sorted(
            _clean_values(embeddings.get("model_revision_status", pd.Series(dtype=str)))
        ),
        "model_weight_file": sorted(
            _clean_values(embeddings.get("model_weight_file", pd.Series(dtype=str)))
        ),
        "model_weight_sha256": sorted(
            _clean_values(embeddings.get("model_weight_sha256", pd.Series(dtype=str)))
        ),
        "embedding_backend": sorted(_clean_values(embeddings.get("embedding_backend", pd.Series(dtype=str)))),
        "base_model_revision": sorted(
            _clean_values(embeddings.get("base_model_revision", pd.Series(dtype=str)))
        ),
        "base_model_weight_sha256": sorted(
            _clean_values(embeddings.get("base_model_weight_sha256", pd.Series(dtype=str)))
        ),
        "adapter_sha256": sorted(
            _clean_values(embeddings.get("adapter_sha256", pd.Series(dtype=str)))
        ),
        "adapter_contract_sha256": sorted(
            _clean_values(embeddings.get("adapter_contract_sha256", pd.Series(dtype=str)))
        ),
        "pooling": sorted(_clean_values(embeddings.get("pooling", pd.Series(dtype=str)))),
        "n_embeddings": int(len(embeddings)),
        "embedding_dimension": int(len(embeddings["embedding"].iloc[0])),
    }


def _clean_values(values: Iterable[object]) -> set[str]:
    return {str(value).strip() for value in values if pd.notna(value) and str(value).strip()}


def _training_revision(input_audit: dict[str, object], config: V1Config) -> str:
    payload = {
        "schema": "pair_ranker_v1_fold_local_negatives_oof_calibration",
        "input_fingerprints": input_audit.get("input_fingerprints", {}),
        "config": vars(config),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _canonical_frame_sha256(frame: pd.DataFrame) -> str:
    columns = sorted(str(column) for column in frame.columns)
    ordered = frame[columns].copy()
    for column in columns:
        if ordered[column].map(lambda value: isinstance(value, np.ndarray)).any():
            ordered[column] = ordered[column].map(
                lambda value: np.asarray(value, dtype="<f4").tobytes().hex()
                if isinstance(value, np.ndarray)
                else value
            )
    sort_columns = [column for column in PAIR_KEY if column in ordered]
    if sort_columns:
        ordered = ordered.sort_values(sort_columns, kind="mergesort")
    payload = ordered.to_csv(
        sep="\t",
        index=False,
        lineterminator="\n",
        float_format="%.17g",
        na_rep="<NA>",
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _embedding_matrix_sha256(embeddings: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    ordered = embeddings.sort_values(list(ENTITY_KEY), kind="mergesort")
    for row in ordered.itertuples(index=False):
        digest.update(str(row.species).encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(str(row.gene_id).encode("utf-8"))
        digest.update(b"\x1e")
        digest.update(np.asarray(row.embedding, dtype="<f4").tobytes(order="C"))
        digest.update(b"\x1d")
    return digest.hexdigest()


def _family_assignment_sha256(positives: pd.DataFrame) -> str:
    lookup = _gene_family_lookup(positives)
    digest = hashlib.sha256()
    for (species, gene), family in sorted(lookup.items()):
        digest.update(f"{species}\x1f{gene}\x1f{family}\n".encode("utf-8"))
    return digest.hexdigest()


def _pair_key_set(frame: pd.DataFrame) -> set[tuple[str, str, str]]:
    if frame.empty:
        return set()
    return set(
        zip(
            frame["species"].astype(str),
            frame["ligand_gene"].astype(str),
            frame["receptor_gene"].astype(str),
            strict=True,
        )
    )


def _entity_set(frame: pd.DataFrame) -> set[tuple[str, str]]:
    return {
        (str(row.species), str(gene))
        for row in frame.itertuples(index=False)
        for gene in (row.ligand_gene, row.receptor_gene)
    }


def _membership_values(values: Iterable[object]) -> set[str]:
    output: set[str] = set()
    for value in values:
        output.update(_split_memberships(value))
    return output


def _split_memberships(value: object) -> list[str]:
    return sorted({item.strip() for item in str(value).replace("|", ";").split(";") if item.strip()})


def _strict_boolean(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no", "", "nan", "none"}:
        return False
    raise ValueError(f"Expected a strict boolean value, got `{value}`.")


def _join_memberships(values: Iterable[object]) -> str:
    return ";".join(sorted(_membership_values(values)))


def _parse_embedding(value: object) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.astype(np.float32, copy=False)
    return np.asarray([float(item) for item in str(value).split(",")], dtype=np.float32)


def _stable_seed(base: int, *parts: object) -> int:
    payload = "\x1f".join([str(int(base)), *(str(part) for part in parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], byteorder="little", signed=False)


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, sep="\t")


def _audit_without_families(interactions: pd.DataFrame, embeddings: pd.DataFrame) -> dict[str, object]:
    positives = interactions.copy()
    if "is_positive_label" in positives:
        positives = positives.loc[positives["is_positive_label"].fillna(False).astype(bool)]
    key = list(PAIR_KEY)
    gene_species = embeddings.groupby("gene_id")["species"].nunique() if {"gene_id", "species"}.issubset(embeddings) else pd.Series(dtype=int)
    resource_values = positives.get("resource", pd.Series(dtype=str))
    resources = sorted(_membership_values(resource_values))
    resource_clade_confounded = False
    if {"resource", "clade"}.issubset(positives):
        pairs = positives[["resource", "clade"]].copy()
        pairs["resource"] = pairs["resource"].map(
            lambda value: _split_memberships(value)[0] if _split_memberships(value) else ""
        )
        resource_clade_confounded = bool(
            pairs.groupby("resource")["clade"].nunique().le(1).all()
            and pairs.groupby("clade")["resource"].nunique().le(1).all()
        )
    return {
        "n_positive_rows": int(len(positives)),
        "n_unique_species_scoped_pairs": int(positives[key].drop_duplicates().shape[0]) if set(key).issubset(positives) else None,
        "species_counts": {str(key): int(value) for key, value in positives.get("species", pd.Series(dtype=str)).value_counts().sort_index().items()},
        "resource_counts": {str(key): int(value) for key, value in positives.get("resource", pd.Series(dtype=str)).value_counts().sort_index().items()},
        "n_resources": int(len(resources)),
        "leave_resource_out_possible": bool(len(resources) >= 2),
        "resource_clade_perfectly_confounded": resource_clade_confounded,
        "family_columns": [column for column in positives if "family" in column.lower() or "homolog" in column.lower()],
        "embedding_has_species_key": bool({"species", "gene_id"}.issubset(embeddings)),
        "n_cross_species_reused_gene_ids": int(gene_species.gt(1).sum()),
        "cross_species_reused_gene_ids": sorted(gene_species[gene_species.gt(1)].index.astype(str)),
        "strict_v1_ready": False,
        "blocking_reason": "A complete species/gene homology family table is required for strict leave-family evaluation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a leakage-audited v1 LR pair ranker with fold-local negatives and OOF calibration."
    )
    parser.add_argument("--training-lr", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--families", help="TSV/Parquet with species, gene_id, family_id. Required unless --audit-only is used.")
    parser.add_argument("--output-dir")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--audit-json")
    parser.add_argument("--model", default="lightgbm", choices=["lightgbm", "sklearn"])
    parser.add_argument("--negative-ratio", type=int, default=5)
    parser.add_argument("--family-folds", type=int, default=DEFAULT_FAMILY_FOLDS)
    parser.add_argument("--min-fold-positives", type=int, default=10)
    parser.add_argument("--calibration-method", default="sigmoid", choices=["sigmoid", "isotonic"])
    parser.add_argument("--min-pr-auc-delta", type=float, default=0.0)
    parser.add_argument("--min-family-fold-fraction", type=float, default=0.05)
    parser.add_argument("--min-resource-exclusive-positives", type=int, default=10)
    parser.add_argument("--max-reference-pairs", type=int, default=20_000)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    interactions = _read_table(args.training_lr)
    embeddings = read_embeddings_tsv(args.embeddings)
    if args.audit_only and args.preflight_only:
        parser.error("Use only one of --audit-only and --preflight-only.")
    if args.audit_only:
        audit = _audit_without_families(interactions, embeddings)
        text = json.dumps(audit, indent=2)
        if args.audit_json:
            Path(args.audit_json).write_text(text, encoding="utf-8")
        print(text)
        return
    if not args.families:
        parser.error("--families is required for strict v1 training.")
    family_table = _read_table(args.families)
    if args.preflight_only:
        report = preflight_v1_protocol(
            interactions,
            embeddings,
            family_table=family_table,
            family_folds=args.family_folds,
            min_fold_positives=args.min_fold_positives,
            min_family_fold_fraction=args.min_family_fold_fraction,
            min_resource_exclusive_positives=args.min_resource_exclusive_positives,
        )
        text = json.dumps(report, indent=2)
        if args.audit_json:
            Path(args.audit_json).write_text(text, encoding="utf-8")
        print(text)
        return
    if not args.output_dir:
        parser.error("--output-dir is required for training.")
    config = V1Config(
        model=args.model,
        negative_ratio=args.negative_ratio,
        family_folds=args.family_folds,
        min_fold_positives=args.min_fold_positives,
        calibration_method=args.calibration_method,
        min_pr_auc_delta=args.min_pr_auc_delta,
        min_family_fold_fraction=args.min_family_fold_fraction,
        min_resource_exclusive_positives=args.min_resource_exclusive_positives,
        max_reference_pairs=args.max_reference_pairs,
        random_state=args.random_state,
    )
    card = train_pair_ranker_v1(
        interactions,
        embeddings,
        family_table=family_table,
        output_dir=args.output_dir,
        config=config,
        overwrite=args.overwrite,
    )
    print(json.dumps({"output_dir": args.output_dir, "artifact_status": card["artifact_status"], "quality_gate_passed": card["quality_gate_passed"]}, indent=2))


if __name__ == "__main__":
    main()
