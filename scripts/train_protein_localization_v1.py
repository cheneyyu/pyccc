from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


ENTITY_KEY = ("species", "gene_id")
DEFAULT_TASKS = ("secreted", "membrane")
REQUIRED_SPLITS = ("leave_species_out", "leave_family_out")
BASELINES = ("class_prevalence", "nearest_centroid", "embedding_norm", "random")
SCORE_INTERPRETATION = (
    "sequence-derived secreted or cell-surface/plasma-membrane localization score trained from independent evidence; "
    "not a ligand/receptor endpoint score and not evidence of a biochemical LR interaction"
)

_TRUE_LABELS = {"1", "true", "t", "yes", "y", "positive", "pos", "localized"}
_FALSE_LABELS = {"0", "false", "f", "no", "n", "negative", "neg", "not_localized"}
_UNKNOWN_LABELS = {"", "na", "nan", "none", "null", "unknown", "unlabeled", "unlabelled", "-1"}
_FORBIDDEN_EVIDENCE_MARKERS = (
    "ligand_like",
    "receptor_like",
    "lr_endpoint",
    "interaction_endpoint",
    "known_lr_pair",
    "training_lr",
    "cellchatdb_endpoint",
    "plantcellchatdb_endpoint",
)


@dataclass(frozen=True)
class LocalizationV1Config:
    model: str = "lightgbm"
    tasks: tuple[str, ...] = DEFAULT_TASKS
    family_folds: int = 5
    min_fold_per_class: int = 5
    min_external_folds: int = 2
    min_macro_pr_auc_delta: float = 0.02
    min_worst_pr_auc_delta: float = 0.0
    random_state: int = 0
    evidence_columns: tuple[str, ...] = ("evidence_source", "evidence_code")
    supported_clades: tuple[str, ...] = ()

    def validate(self) -> None:
        if self.model not in {"lightgbm", "sklearn"}:
            raise ValueError("`model` must be one of: lightgbm, sklearn.")
        if not self.tasks or len(set(self.tasks)) != len(self.tasks):
            raise ValueError("`tasks` must contain unique localization task names.")
        if any(not str(task).strip() for task in self.tasks):
            raise ValueError("Localization task names must be non-empty.")
        if self.family_folds < 2:
            raise ValueError("`family_folds` must be at least 2.")
        if self.min_fold_per_class < 1:
            raise ValueError("`min_fold_per_class` must be at least 1.")
        if self.min_external_folds < 2:
            raise ValueError("`min_external_folds` must be at least 2.")
        if not self.evidence_columns:
            raise ValueError("At least one independent evidence column is required.")
        if any(not str(clade).strip() for clade in self.supported_clades):
            raise ValueError("Supported clade names must be non-empty.")


@dataclass(frozen=True)
class ExternalFold:
    split: str
    held_out: str
    train_index: np.ndarray
    test_index: np.ndarray
    audit: dict[str, object]


def read_embedding_table(path: str | Path) -> pd.DataFrame:
    frame = _read_table(path)
    if "embedding" not in frame:
        raise ValueError("Embedding table is missing `embedding`.")
    frame["embedding"] = frame["embedding"].map(_parse_embedding)
    return frame


def prepare_localization_inputs(
    annotations: pd.DataFrame,
    embeddings: pd.DataFrame | None = None,
    *,
    family_table: pd.DataFrame | None = None,
    tasks: Sequence[str] = DEFAULT_TASKS,
    evidence_columns: Sequence[str] = ("evidence_source", "evidence_code"),
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Validate independently annotated localization labels and embeddings.

    Labels are tri-state. Only explicit 0/1 labels become training examples;
    unknown or missing values remain missing and are never converted to a
    negative class. Every labeled row must carry external evidence provenance.
    """

    task_names = tuple(str(task).strip() for task in tasks)
    if not task_names:
        raise ValueError("At least one localization task is required.")
    annotation = annotations.copy()
    _validate_entity_columns(annotation, table_name="Annotation table")
    _validate_unique_entities(annotation, table_name="Annotation table")

    if embeddings is None:
        if "embedding" not in annotation:
            raise ValueError("Provide `embeddings` or an `embedding` column in the annotation table.")
        prepared = annotation.copy()
        prepared["embedding"] = prepared["embedding"].map(_parse_embedding)
        embedding_metadata = prepared.copy()
    else:
        embedding = embeddings.copy()
        _validate_entity_columns(embedding, table_name="Embedding table")
        _validate_unique_entities(embedding, table_name="Embedding table")
        if "embedding" not in embedding:
            raise ValueError("Embedding table is missing `embedding`.")
        embedding["embedding"] = embedding["embedding"].map(_parse_embedding)
        embedding_metadata = embedding.copy()
        annotation_columns = [column for column in annotation if column != "embedding"]
        prepared = annotation[annotation_columns].merge(
            embedding,
            on=list(ENTITY_KEY),
            how="left",
            validate="one_to_one",
            indicator=True,
            suffixes=("", "_embedding"),
        )
        missing_embedding = prepared["_merge"].ne("both")
        if missing_embedding.any():
            shown = _format_entity_examples(prepared.loc[missing_embedding])
            raise ValueError(
                f"Missing embeddings for {int(missing_embedding.sum())} annotated proteins: {shown}"
            )
        prepared = prepared.drop(columns="_merge")

    _validate_embedding_vectors(prepared)
    prepared = _attach_families(prepared, family_table)
    resolved_evidence: dict[str, list[str]] = {}
    label_audit: dict[str, object] = {}
    for task in task_names:
        label_column = f"{task}_label"
        if label_column not in prepared:
            raise ValueError(f"Annotation table is missing `{label_column}`.")
        prepared[label_column] = _parse_tristate_labels(prepared[label_column], column=label_column)
        task_evidence = _resolve_evidence_columns(prepared, task, evidence_columns)
        resolved_evidence[task] = task_evidence
        labeled = prepared[label_column].notna()
        _validate_independent_evidence(
            prepared.loc[labeled],
            task=task,
            evidence_columns=task_evidence,
        )
        values = prepared.loc[labeled, label_column].astype(int)
        label_audit[task] = {
            "label_column": label_column,
            "n_positive": int(values.eq(1).sum()),
            "n_negative": int(values.eq(0).sum()),
            "n_unknown_excluded": int((~labeled).sum()),
            "evidence_columns": task_evidence,
        }

    gene_species = prepared.groupby("gene_id", sort=True)["species"].nunique()
    audit: dict[str, object] = {
        "entity_key": list(ENTITY_KEY),
        "n_annotation_rows": int(len(prepared)),
        "n_species": int(prepared["species"].nunique()),
        "n_homology_families": int(prepared["family_id"].nunique()),
        "embedding_dimension": int(len(prepared.iloc[0]["embedding"])),
        "cross_species_reused_gene_ids": sorted(gene_species[gene_species.gt(1)].index.astype(str)),
        "unknown_labels_are_negatives": False,
        "lr_endpoint_labels_used": False,
        "localization_labels_independent": True,
        "resolved_evidence_columns": resolved_evidence,
        "labels": label_audit,
        "embedding_model": _embedding_metadata(embedding_metadata),
        "input_fingerprint": _input_fingerprint(prepared, task_names),
    }
    return prepared.reset_index(drop=True), audit


def build_external_folds(
    labeled: pd.DataFrame,
    *,
    split: str,
    family_folds: int,
    min_fold_per_class: int,
) -> tuple[list[ExternalFold], pd.DataFrame]:
    """Build strict species or homology-family external folds.

    Returned audit rows include unusable candidate folds rather than silently
    dropping them. The release gate separately requires a configured number of
    usable folds.
    """

    if split not in REQUIRED_SPLITS:
        raise ValueError(f"Unsupported split `{split}`; expected one of {REQUIRED_SPLITS}.")
    if "label" not in labeled:
        raise ValueError("Labeled frame is missing canonical `label`.")
    frame = labeled.reset_index(drop=True)
    if frame.empty:
        return [], pd.DataFrame([_empty_fold_audit(split, "no_labeled_rows")])
    if split == "leave_species_out":
        candidates = []
        species_values = sorted(frame["species"].astype(str).unique())
        for species in species_values:
            test = np.flatnonzero(frame["species"].astype(str).eq(species).to_numpy())
            train = np.flatnonzero(~frame["species"].astype(str).eq(species).to_numpy())
            candidates.append((species, train, test, [species]))
    else:
        from sklearn.model_selection import GroupKFold

        groups = frame["family_id"].astype(str).to_numpy()
        unique_groups = np.unique(groups)
        if len(unique_groups) < 2:
            return [], pd.DataFrame([_empty_fold_audit(split, "fewer_than_two_families")])
        n_splits = min(int(family_folds), len(unique_groups))
        candidates = []
        dummy = np.zeros((len(frame), 1), dtype=np.float32)
        for fold_index, (train, test) in enumerate(GroupKFold(n_splits=n_splits).split(dummy, frame["label"], groups)):
            held_out_families = sorted(set(groups[test]))
            candidates.append((f"family_fold_{fold_index + 1:02d}", train, test, held_out_families))

    folds: list[ExternalFold] = []
    audit_rows: list[dict[str, object]] = []
    for held_out, train_index, test_index, held_out_groups in candidates:
        y_train = frame.iloc[train_index]["label"].astype(int).to_numpy()
        y_test = frame.iloc[test_index]["label"].astype(int).to_numpy()
        train_counts = np.bincount(y_train, minlength=2)
        test_counts = np.bincount(y_test, minlength=2)
        reasons = []
        if train_counts.min() < min_fold_per_class:
            reasons.append("train_class_support")
        if test_counts.min() < min_fold_per_class:
            reasons.append("test_class_support")
        train_families = set(frame.iloc[train_index]["family_id"].astype(str))
        test_families = set(frame.iloc[test_index]["family_id"].astype(str))
        family_overlap = len(train_families & test_families) if split == "leave_family_out" else 0
        if family_overlap:
            reasons.append("family_leakage")
        train_entities = set(zip(frame.iloc[train_index]["species"], frame.iloc[train_index]["gene_id"], strict=True))
        test_entities = set(zip(frame.iloc[test_index]["species"], frame.iloc[test_index]["gene_id"], strict=True))
        identity_overlap = len(train_entities & test_entities)
        if identity_overlap:
            reasons.append("entity_identity_leakage")
        row = {
            "split": split,
            "held_out": str(held_out),
            "status": "usable" if not reasons else "skipped",
            "reason": "ok" if not reasons else ";".join(reasons),
            "n_train": int(len(train_index)),
            "n_test": int(len(test_index)),
            "n_train_positive": int(train_counts[1]),
            "n_train_negative": int(train_counts[0]),
            "n_test_positive": int(test_counts[1]),
            "n_test_negative": int(test_counts[0]),
            "n_held_out_groups": int(len(held_out_groups)),
            "held_out_groups": ";".join(str(value) for value in held_out_groups),
            "train_test_family_overlap": int(family_overlap),
            "train_test_entity_overlap": int(identity_overlap),
        }
        audit_rows.append(row)
        if not reasons:
            folds.append(
                ExternalFold(
                    split=split,
                    held_out=str(held_out),
                    train_index=np.asarray(train_index, dtype=int),
                    test_index=np.asarray(test_index, dtype=int),
                    audit=row,
                )
            )
    return folds, pd.DataFrame(audit_rows)


def evaluate_localization_task(
    prepared: pd.DataFrame,
    *,
    task: str,
    config: LocalizationV1Config,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    label_column = f"{task}_label"
    labeled = prepared.loc[prepared[label_column].notna()].copy().reset_index(drop=True)
    labeled["label"] = labeled[label_column].astype(int)
    metric_rows: list[dict[str, object]] = []
    audit_frames: list[pd.DataFrame] = []
    split_reports: dict[str, object] = {}
    if labeled.empty or labeled["label"].nunique() < 2:
        for split in REQUIRED_SPLITS:
            audit = pd.DataFrame([_empty_fold_audit(split, "task_has_fewer_than_two_classes")])
            audit.insert(0, "task", task)
            audit_frames.append(audit)
            split_reports[split] = {
                "status": "failed",
                "reason": "task_has_fewer_than_two_classes",
                "n_usable_folds": 0,
            }
        return pd.DataFrame(metric_rows), pd.concat(audit_frames, ignore_index=True), split_reports

    X = _embedding_matrix(labeled)
    for split in REQUIRED_SPLITS:
        folds, audit = build_external_folds(
            labeled,
            split=split,
            family_folds=config.family_folds,
            min_fold_per_class=config.min_fold_per_class,
        )
        audit.insert(0, "task", task)
        audit_frames.append(audit)
        for fold in folds:
            y_train = labeled.iloc[fold.train_index]["label"].astype(int).to_numpy()
            y_test = labeled.iloc[fold.test_index]["label"].astype(int).to_numpy()
            seed = _stable_seed(config.random_state, task, split, fold.held_out)
            model = _fit_localization_model(
                X[fold.train_index],
                y_train,
                model=config.model,
                random_state=seed,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="X does not have valid feature names")
                model_scores = model.predict_proba(X[fold.test_index])[:, 1].astype(float)
            scorers = {"model": model_scores}
            scorers.update(
                _baseline_scores(
                    X[fold.train_index],
                    y_train,
                    X[fold.test_index],
                    random_state=seed,
                )
            )
            for scorer, scores in scorers.items():
                metrics = _classification_metrics(y_test, scores)
                metric_rows.append(
                    {
                        "task": task,
                        "split": split,
                        "held_out": fold.held_out,
                        "scorer": scorer,
                        "n_train": int(len(fold.train_index)),
                        "n_test": int(len(fold.test_index)),
                        "n_test_positive": int(y_test.sum()),
                        "n_test_negative": int(len(y_test) - y_test.sum()),
                        **metrics,
                    }
                )
        split_metrics = pd.DataFrame([row for row in metric_rows if row["split"] == split])
        split_reports[split] = _aggregate_split_metrics(
            split_metrics,
            n_candidate_folds=int(len(audit)),
            n_usable_folds=int(len(folds)),
        )
    return pd.DataFrame(metric_rows), pd.concat(audit_frames, ignore_index=True), split_reports


def train_protein_localization_v1(
    annotations: pd.DataFrame,
    embeddings: pd.DataFrame | None = None,
    *,
    family_table: pd.DataFrame | None,
    output_dir: str | Path,
    config: LocalizationV1Config = LocalizationV1Config(),
    overwrite: bool = False,
) -> dict[str, object]:
    """Train release-gated localization models from external evidence only."""

    from joblib import dump

    config.validate()
    prepared, input_audit = prepare_localization_inputs(
        annotations,
        embeddings,
        family_table=family_table,
        tasks=config.tasks,
        evidence_columns=config.evidence_columns,
    )
    all_metrics: list[pd.DataFrame] = []
    all_audits: list[pd.DataFrame] = []
    validation_report: dict[str, object] = {}
    for task in config.tasks:
        metrics, audits, report = evaluate_localization_task(prepared, task=task, config=config)
        all_metrics.append(metrics)
        all_audits.append(audits)
        validation_report[task] = report
    fold_metrics = pd.concat(all_metrics, ignore_index=True) if all_metrics else pd.DataFrame()
    fold_audit = pd.concat(all_audits, ignore_index=True) if all_audits else pd.DataFrame()
    quality_gates = _quality_gate_table(validation_report, config=config)
    quality_passed = bool(not quality_gates.empty and quality_gates["passed"].all())

    card: dict[str, object] = {
        "model_name": Path(output_dir).name,
        "model_version": "1",
        "model_stack": (
            "esmc300m_independent_localization_lgbm_v1"
            if config.model == "lightgbm"
            else "fixture_or_baseline_localization_v1"
        ),
        "model_type": "protein_localization_classifier",
        "classifier": config.model,
        "artifact_status": "validated" if quality_passed else "rejected_quality_gate",
        "entity_key": list(ENTITY_KEY),
        "tasks": list(config.tasks),
        "task_definitions": {
            "secreted": "explicit extracellular/secreted localization",
            "membrane": "explicit cell-surface/plasma-membrane localization, not generic organelle membrane localization",
        },
        "score_columns": {task: f"{task}_localization_score" for task in config.tasks},
        "score_interpretation": SCORE_INTERPRETATION,
        "canonical_runtime_artifact": "role_model.joblib",
        "explicit_localization_artifact": "protein_localization_v1.joblib",
        "role_label_source": "independent_localization_evidence",
        "localization_labels_independent": True,
        "lr_endpoint_labels_used": False,
        "supported_clades": sorted({str(value).strip().lower() for value in config.supported_clades}),
        "out_of_domain_policy": "fail_closed",
        "unknown_labels_are_negatives": False,
        "validation_splits": list(REQUIRED_SPLITS),
        "validation_all_splits_required": True,
        "validation_report": validation_report,
        "quality_gate_passed": quality_passed,
        "quality_gate_config": {
            "min_external_folds": int(config.min_external_folds),
            "min_fold_per_class": int(config.min_fold_per_class),
            "min_macro_pr_auc_delta_vs_best_baseline": float(config.min_macro_pr_auc_delta),
            "min_worst_fold_pr_auc_delta_vs_best_baseline": float(config.min_worst_pr_auc_delta),
            "required_baselines": list(BASELINES),
        },
        "embedding_model": input_audit["embedding_model"],
        "input_audit": input_audit,
        "training_config": asdict(config),
    }

    output = Path(output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists: {output}")
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        (staging / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
        quality_gates.to_csv(staging / "quality_gates.tsv", sep="\t", index=False)
        fold_metrics.to_csv(staging / "fold_metrics.tsv", sep="\t", index=False)
        fold_audit.to_csv(staging / "fold_audit.tsv", sep="\t", index=False)
        if quality_passed:
            models: dict[str, object] = {}
            n_training: dict[str, int] = {}
            for task in config.tasks:
                label_column = f"{task}_label"
                labeled = prepared.loc[prepared[label_column].notna()].copy()
                y = labeled[label_column].astype(int).to_numpy()
                models[task] = _fit_localization_model(
                    _embedding_matrix(labeled),
                    y,
                    model=config.model,
                    random_state=_stable_seed(config.random_state, task, "final"),
                )
                n_training[task] = int(len(labeled))
            payload = {
                "models": models,
                "classifier": config.model,
                "model_stack": card["model_stack"],
                "tasks": list(config.tasks),
                "task_definitions": {
                    "secreted": "explicit extracellular/secreted localization",
                    "membrane": "explicit cell-surface/plasma-membrane localization",
                },
                "score_columns": {task: f"{task}_localization_score" for task in config.tasks},
                "score_interpretation": SCORE_INTERPRETATION,
                "entity_key": list(ENTITY_KEY),
                "training_protocol": "localization_v1_independent_evidence_species_family_external_validation",
                "localization_labels_independent": True,
                "lr_endpoint_labels_used": False,
                "supported_clades": card["supported_clades"],
                "out_of_domain_policy": card["out_of_domain_policy"],
                "n_training_by_task": n_training,
                "embedding_dimension": int(input_audit["embedding_dimension"]),
            }
            explicit_artifact = staging / "protein_localization_v1.joblib"
            dump(payload, explicit_artifact)
            shutil.copyfile(explicit_artifact, staging / "role_model.joblib")
        if output.exists():
            shutil.rmtree(output)
        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return card


def preflight_localization_v1(
    annotations: pd.DataFrame,
    embeddings: pd.DataFrame | None = None,
    *,
    family_table: pd.DataFrame | None,
    config: LocalizationV1Config = LocalizationV1Config(),
) -> dict[str, object]:
    """Validate label provenance, identities, and external-fold support."""

    config.validate()
    prepared, input_audit = prepare_localization_inputs(
        annotations,
        embeddings,
        family_table=family_table,
        tasks=config.tasks,
        evidence_columns=config.evidence_columns,
    )
    tasks: dict[str, object] = {}
    ready = True
    for task in config.tasks:
        label_column = f"{task}_label"
        labeled = prepared.loc[prepared[label_column].notna()].copy().reset_index(drop=True)
        labeled["label"] = labeled[label_column].astype(int)
        split_report: dict[str, object] = {}
        for split in REQUIRED_SPLITS:
            folds, audit = build_external_folds(
                labeled,
                split=split,
                family_folds=config.family_folds,
                min_fold_per_class=config.min_fold_per_class,
            )
            usable = int(len(folds))
            split_ready = usable >= config.min_external_folds
            ready = ready and split_ready
            split_report[split] = {
                "ready": split_ready,
                "n_candidate_folds": int(len(audit)),
                "n_usable_folds": usable,
                "folds": audit.to_dict(orient="records"),
            }
        tasks[task] = split_report
    return {
        "scientific_release_preflight_ready": bool(ready),
        "input_audit": input_audit,
        "tasks": tasks,
        "config": asdict(config),
    }


def _aggregate_split_metrics(
    metrics: pd.DataFrame,
    *,
    n_candidate_folds: int,
    n_usable_folds: int,
) -> dict[str, object]:
    if metrics.empty or "model" not in set(metrics.get("scorer", [])):
        return {
            "status": "failed",
            "reason": "no_usable_external_folds",
            "n_candidate_folds": int(n_candidate_folds),
            "n_usable_folds": int(n_usable_folds),
        }
    model = metrics.loc[metrics["scorer"].eq("model")].sort_values("held_out")
    baseline = metrics.loc[metrics["scorer"].isin(BASELINES)].copy()
    pivot = baseline.pivot(index="held_out", columns="scorer", values="pr_auc")
    missing_baselines = sorted(set(BASELINES) - set(pivot.columns))
    if missing_baselines:
        return {
            "status": "failed",
            "reason": f"missing_baselines:{','.join(missing_baselines)}",
            "n_candidate_folds": int(n_candidate_folds),
            "n_usable_folds": int(n_usable_folds),
        }
    best = pivot.loc[model["held_out"]].max(axis=1).to_numpy(dtype=float)
    model_pr = model["pr_auc"].to_numpy(dtype=float)
    deltas = model_pr - best
    baseline_summary = {
        scorer: {
            "macro_pr_auc": float(pivot[scorer].mean()),
            "worst_fold_pr_auc": float(pivot[scorer].min()),
        }
        for scorer in BASELINES
    }
    return {
        "status": "ok",
        "n_candidate_folds": int(n_candidate_folds),
        "n_usable_folds": int(n_usable_folds),
        "macro_pr_auc": float(model_pr.mean()),
        "worst_fold_pr_auc": float(model_pr.min()),
        "macro_roc_auc": float(model["roc_auc"].mean()),
        "worst_fold_roc_auc": float(model["roc_auc"].min()),
        "macro_pr_auc_delta_vs_foldwise_best_baseline": float(deltas.mean()),
        "worst_fold_pr_auc_delta_vs_foldwise_best_baseline": float(deltas.min()),
        "baseline_summary": baseline_summary,
        "folds": model[
            ["held_out", "n_train", "n_test", "n_test_positive", "n_test_negative", "pr_auc", "roc_auc"]
        ].to_dict(orient="records"),
    }


def _quality_gate_table(
    validation_report: dict[str, object],
    *,
    config: LocalizationV1Config,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for task in config.tasks:
        task_report = validation_report.get(task, {})
        for split in REQUIRED_SPLITS:
            report = task_report.get(split, {}) if isinstance(task_report, dict) else {}
            status_ok = isinstance(report, dict) and report.get("status") == "ok"
            n_folds = int(report.get("n_usable_folds", 0)) if isinstance(report, dict) else 0
            macro_delta = (
                float(report.get("macro_pr_auc_delta_vs_foldwise_best_baseline", np.nan))
                if isinstance(report, dict)
                else np.nan
            )
            worst_delta = (
                float(report.get("worst_fold_pr_auc_delta_vs_foldwise_best_baseline", np.nan))
                if isinstance(report, dict)
                else np.nan
            )
            passed = bool(
                status_ok
                and n_folds >= config.min_external_folds
                and np.isfinite(macro_delta)
                and macro_delta >= config.min_macro_pr_auc_delta
                and np.isfinite(worst_delta)
                and worst_delta >= config.min_worst_pr_auc_delta
            )
            reasons = []
            if not status_ok:
                reasons.append(str(report.get("reason", "split_failed")) if isinstance(report, dict) else "split_failed")
            if n_folds < config.min_external_folds:
                reasons.append("insufficient_external_folds")
            if not np.isfinite(macro_delta) or macro_delta < config.min_macro_pr_auc_delta:
                reasons.append("macro_pr_auc_delta_below_threshold")
            if not np.isfinite(worst_delta) or worst_delta < config.min_worst_pr_auc_delta:
                reasons.append("worst_fold_pr_auc_delta_below_threshold")
            rows.append(
                {
                    "task": task,
                    "split": split,
                    "n_usable_folds": n_folds,
                    "required_folds": int(config.min_external_folds),
                    "macro_pr_auc": report.get("macro_pr_auc", np.nan) if isinstance(report, dict) else np.nan,
                    "worst_fold_pr_auc": report.get("worst_fold_pr_auc", np.nan) if isinstance(report, dict) else np.nan,
                    "macro_pr_auc_delta_vs_best_baseline": macro_delta,
                    "required_macro_delta": float(config.min_macro_pr_auc_delta),
                    "worst_fold_pr_auc_delta_vs_best_baseline": worst_delta,
                    "required_worst_delta": float(config.min_worst_pr_auc_delta),
                    "passed": passed,
                    "reason": "ok" if passed else ";".join(dict.fromkeys(reasons)),
                }
            )
    return pd.DataFrame(rows)


def _fit_localization_model(
    X: np.ndarray,
    y: np.ndarray,
    *,
    model: str,
    random_state: int,
):
    if len(np.unique(y)) < 2:
        raise ValueError("Localization model training requires explicit positive and negative labels.")
    X_array = np.asarray(X, dtype=np.float32)
    y_array = np.asarray(y, dtype=int)
    if model == "sklearn":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=2_000,
                        random_state=random_state,
                        solver="liblinear",
                    ),
                ),
            ]
        ).fit(X_array, y_array)
    if model == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError(
                "LightGBM is required for the default localization-v1 classifier. "
                "Install the pyccc `predict` extra or explicitly use model='sklearn'."
            ) from exc
        classifier = LGBMClassifier(
            class_weight="balanced",
            learning_rate=0.05,
            n_estimators=300,
            num_leaves=31,
            random_state=random_state,
            n_jobs=1,
            verbosity=-1,
        )
        return classifier.fit(X_array, y_array)
    raise ValueError("`model` must be one of: lightgbm, sklearn.")


def _baseline_scores(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    random_state: int,
) -> dict[str, np.ndarray]:
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    mean = X_train.mean(axis=0)
    scale = X_train.std(axis=0)
    scale[scale < 1e-8] = 1.0
    train_z = (X_train - mean) / scale
    test_z = (X_test - mean) / scale
    y_array = np.asarray(y_train, dtype=int)
    positive_centroid = train_z[y_array == 1].mean(axis=0)
    negative_centroid = train_z[y_array == 0].mean(axis=0)
    positive_distance = np.linalg.norm(test_z - positive_centroid, axis=1)
    negative_distance = np.linalg.norm(test_z - negative_centroid, axis=1)
    rng = np.random.default_rng(random_state)
    prevalence = float(np.mean(y_train))
    return {
        "class_prevalence": np.full(len(X_test), prevalence, dtype=float),
        "nearest_centroid": negative_distance - positive_distance,
        "embedding_norm": np.linalg.norm(test_z, axis=1),
        "random": rng.random(len(X_test)),
    }


def _classification_metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y_true, dtype=int)
    values = np.asarray(score, dtype=float)
    return {
        "pr_auc": float(average_precision_score(y, values)),
        "roc_auc": float(roc_auc_score(y, values)),
    }


def _attach_families(frame: pd.DataFrame, family_table: pd.DataFrame | None) -> pd.DataFrame:
    prepared = frame.copy()
    family_aliases = ("family_id", "homology_family", "homology_group", "protein_family")
    if family_table is not None:
        families = family_table.copy()
        _validate_entity_columns(families, table_name="Family table")
        _validate_unique_entities(families, table_name="Family table")
        family_column = next((column for column in family_aliases if column in families), None)
        if family_column is None:
            raise ValueError("Family table must contain `family_id` or a recognized homology-family alias.")
        families = families[[*ENTITY_KEY, family_column]].rename(columns={family_column: "family_id"})
        if "family_id" in prepared:
            prepared = prepared.drop(columns="family_id")
        prepared = prepared.merge(families, on=list(ENTITY_KEY), how="left", validate="one_to_one")
    elif "family_id" not in prepared:
        family_column = next((column for column in family_aliases[1:] if column in prepared), None)
        if family_column is None:
            raise ValueError(
                "Strict v1 localization training requires a homology family/group for every annotated protein."
            )
        prepared = prepared.rename(columns={family_column: "family_id"})
    prepared["family_id"] = prepared["family_id"].fillna("").astype(str).str.strip()
    missing = prepared["family_id"].eq("")
    if missing.any():
        shown = _format_entity_examples(prepared.loc[missing])
        raise ValueError(f"Missing homology family/group for {int(missing.sum())} proteins: {shown}")
    return prepared


def _resolve_evidence_columns(frame: pd.DataFrame, task: str, requested: Sequence[str]) -> list[str]:
    resolved = []
    for column in requested:
        task_specific = f"{task}_{column}"
        if task_specific in frame:
            resolved.append(task_specific)
        elif column in frame:
            resolved.append(str(column))
        else:
            raise ValueError(
                f"Task `{task}` requires independent evidence column `{task_specific}` or `{column}`."
            )
    return resolved


def _validate_independent_evidence(
    labeled: pd.DataFrame,
    *,
    task: str,
    evidence_columns: Sequence[str],
) -> None:
    if labeled.empty:
        return
    for column in evidence_columns:
        values = labeled[column].fillna("").astype(str).str.strip()
        missing = values.eq("")
        if missing.any():
            shown = _format_entity_examples(labeled.loc[missing])
            raise ValueError(
                f"Task `{task}` has {int(missing.sum())} labeled proteins without `{column}` evidence: {shown}"
            )
    evidence_text = labeled[list(evidence_columns)].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    circular = evidence_text.map(lambda value: any(marker in value for marker in _FORBIDDEN_EVIDENCE_MARKERS))
    if circular.any():
        shown = _format_entity_examples(labeled.loc[circular])
        raise ValueError(
            f"Task `{task}` contains LR-endpoint-derived evidence, which is forbidden for localization v1: {shown}"
        )
    if "localization_evidence_independent" in labeled:
        attested = labeled["localization_evidence_independent"].map(_parse_attestation)
        if not bool(attested.all()):
            shown = _format_entity_examples(labeled.loc[~attested])
            raise ValueError(f"Task `{task}` contains evidence not attested independent of LR endpoints: {shown}")


def _parse_tristate_labels(series: pd.Series, *, column: str) -> pd.Series:
    output = pd.Series(pd.NA, index=series.index, dtype="Int8")
    invalid: list[str] = []
    for index, raw in series.items():
        if pd.isna(raw):
            continue
        if isinstance(raw, (bool, np.bool_)):
            output.loc[index] = int(raw)
            continue
        if isinstance(raw, (int, np.integer)) and int(raw) in {-1, 0, 1}:
            if int(raw) >= 0:
                output.loc[index] = int(raw)
            continue
        if isinstance(raw, (float, np.floating)) and float(raw) in {-1.0, 0.0, 1.0}:
            if float(raw) >= 0:
                output.loc[index] = int(raw)
            continue
        value = str(raw).strip().lower()
        if value in _TRUE_LABELS:
            output.loc[index] = 1
        elif value in _FALSE_LABELS:
            output.loc[index] = 0
        elif value in _UNKNOWN_LABELS:
            continue
        else:
            invalid.append(str(raw))
    if invalid:
        shown = ", ".join(sorted(set(invalid))[:5])
        raise ValueError(f"`{column}` contains invalid tri-state labels: {shown}")
    return output


def _parse_attestation(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value) == 1
    return str(value).strip().lower() in _TRUE_LABELS


def _parse_embedding(value: object) -> np.ndarray:
    if isinstance(value, np.ndarray):
        array = value.astype(np.float32, copy=False)
    elif isinstance(value, (list, tuple)):
        array = np.asarray(value, dtype=np.float32)
    else:
        text = str(value).strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        separator = "," if "," in text else None
        array = np.asarray([float(item) for item in text.split(separator) if item.strip()], dtype=np.float32)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("Each embedding must be a non-empty finite one-dimensional vector.")
    return array


def _validate_embedding_vectors(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError("Localization annotation table is empty.")
    dimensions = frame["embedding"].map(lambda value: int(len(_parse_embedding(value))))
    if dimensions.nunique() != 1:
        raise ValueError(f"Embedding dimensions are inconsistent: {sorted(dimensions.unique())}")
    frame["embedding"] = frame["embedding"].map(_parse_embedding)


def _embedding_matrix(frame: pd.DataFrame) -> np.ndarray:
    return np.vstack(frame["embedding"].map(lambda value: np.asarray(value, dtype=np.float32))).astype(
        np.float32,
        copy=False,
    )


def _validate_entity_columns(frame: pd.DataFrame, *, table_name: str) -> None:
    missing = sorted(set(ENTITY_KEY) - set(frame.columns))
    if missing:
        raise ValueError(
            f"{table_name} is missing {missing}; localization v1 has no gene-only or cross-species fallback."
        )
    for column in ENTITY_KEY:
        values = frame[column].fillna("").astype(str).str.strip()
        if values.eq("").any():
            raise ValueError(f"{table_name} contains empty `{column}` values.")
        frame[column] = values


def _validate_unique_entities(frame: pd.DataFrame, *, table_name: str) -> None:
    duplicated = frame.duplicated(list(ENTITY_KEY), keep=False)
    if duplicated.any():
        shown = _format_entity_examples(frame.loc[duplicated])
        raise ValueError(f"{table_name} has duplicate species-scoped protein identities: {shown}")


def _format_entity_examples(frame: pd.DataFrame, limit: int = 5) -> str:
    return ", ".join(
        f"{row.species}::{row.gene_id}"
        for row in frame[[*ENTITY_KEY]].drop_duplicates().head(limit).itertuples(index=False)
    )


def _input_fingerprint(frame: pd.DataFrame, tasks: Sequence[str]) -> str:
    digest = hashlib.sha256()
    columns = [*ENTITY_KEY, "family_id", *(f"{task}_label" for task in tasks)]
    normalized = frame[columns].copy().sort_values(list(ENTITY_KEY), kind="mergesort")
    digest.update(normalized.to_csv(index=False).encode("utf-8"))
    for embedding in frame.sort_values(list(ENTITY_KEY), kind="mergesort")["embedding"]:
        digest.update(np.asarray(embedding, dtype="<f4").tobytes())
    return digest.hexdigest()


def _embedding_metadata(frame: pd.DataFrame) -> dict[str, object]:
    metadata: dict[str, object] = {"n_available_embeddings": int(len(frame))}
    for column in (
        "model_name",
        "model_revision",
        "model_revision_status",
        "model_weight_file",
        "model_weight_sha256",
        "embedding_backend",
        "pooling",
    ):
        if column in frame:
            metadata[column] = sorted(
                {str(value) for value in frame[column].dropna().astype(str) if str(value).strip()}
            )
        else:
            metadata[column] = []
    return metadata


def _empty_fold_audit(split: str, reason: str) -> dict[str, object]:
    return {
        "split": split,
        "held_out": "",
        "status": "skipped",
        "reason": reason,
        "n_train": 0,
        "n_test": 0,
        "n_train_positive": 0,
        "n_train_negative": 0,
        "n_test_positive": 0,
        "n_test_negative": 0,
        "n_held_out_groups": 0,
        "held_out_groups": "",
        "train_test_family_overlap": 0,
        "train_test_entity_overlap": 0,
    }


def _stable_seed(base: int, *parts: object) -> int:
    text = "::".join([str(base), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "little")


def _read_table(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if source.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(source)
    if source.suffix.lower() == ".csv":
        return pd.read_csv(source)
    return pd.read_csv(source, sep="\t")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train v1 secreted/membrane localization classifiers from independent evidence with "
            "species and homology-family external validation."
        )
    )
    parser.add_argument("--annotations", required=True, help="TSV/CSV/Parquet with species, gene_id, tri-state labels, and evidence.")
    parser.add_argument("--embeddings", help="Optional embedding table; omit when annotations contains embedding.")
    parser.add_argument("--families", help="Optional species/gene homology family table; omit when annotations contains family_id.")
    parser.add_argument("--output-dir")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--audit-json")
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--model", default="lightgbm", choices=["lightgbm", "sklearn"])
    parser.add_argument("--evidence-columns", default="evidence_source,evidence_code")
    parser.add_argument(
        "--supported-clades",
        default="",
        help="Comma-separated release domain, for example `animal`; empty keeps the artifact non-production.",
    )
    parser.add_argument("--family-folds", type=int, default=5)
    parser.add_argument("--min-fold-per-class", type=int, default=5)
    parser.add_argument("--min-external-folds", type=int, default=2)
    parser.add_argument("--min-macro-pr-auc-delta", type=float, default=0.02)
    parser.add_argument("--min-worst-pr-auc-delta", type=float, default=0.0)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    annotations = _read_table(args.annotations)
    embeddings = read_embedding_table(args.embeddings) if args.embeddings else None
    families = _read_table(args.families) if args.families else None
    config = LocalizationV1Config(
        model=args.model,
        tasks=tuple(value.strip() for value in args.tasks.split(",") if value.strip()),
        family_folds=args.family_folds,
        min_fold_per_class=args.min_fold_per_class,
        min_external_folds=args.min_external_folds,
        min_macro_pr_auc_delta=args.min_macro_pr_auc_delta,
        min_worst_pr_auc_delta=args.min_worst_pr_auc_delta,
        random_state=args.random_state,
        evidence_columns=tuple(value.strip() for value in args.evidence_columns.split(",") if value.strip()),
        supported_clades=tuple(value.strip().lower() for value in args.supported_clades.split(",") if value.strip()),
    )
    if args.preflight_only:
        report = preflight_localization_v1(
            annotations,
            embeddings,
            family_table=families,
            config=config,
        )
        text = json.dumps(report, indent=2)
        if args.audit_json:
            Path(args.audit_json).write_text(text, encoding="utf-8")
        print(text)
        return
    if not args.output_dir:
        parser.error("--output-dir is required unless --preflight-only is used.")
    card = train_protein_localization_v1(
        annotations,
        embeddings,
        family_table=families,
        output_dir=args.output_dir,
        config=config,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "output_dir": args.output_dir,
                "artifact_status": card["artifact_status"],
                "quality_gate_passed": card["quality_gate_passed"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
