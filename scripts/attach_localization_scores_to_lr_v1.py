from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Mapping
import warnings

import numpy as np
import pandas as pd


ENTITY_KEY = ("species", "gene_id")
PAIR_KEY = ("species", "ligand_gene", "receptor_gene")
REQUIRED_TASKS = ("secreted", "membrane")
SCORE_SEMANTICS = (
    "sequence-derived localization ranking score; not a calibrated probability, "
    "not an LR-endpoint score, and not a biochemical interaction probability"
)
OUTPUT_SCORE_COLUMNS = (
    "ligand_secreted_localization_score",
    "ligand_surface_localization_score",
    "receptor_secreted_localization_score",
    "receptor_surface_localization_score",
    "ligand_role_score",
    "receptor_role_score",
)
OUTPUT_PROVENANCE_COLUMNS = (
    "localization_labels_independent",
    "role_label_source",
    "localization_model_name",
    "localization_model_classifier",
    "localization_training_protocol",
    "localization_model_fingerprint",
    "localization_model_card_fingerprint",
    "localization_input_fingerprint",
    "role_score_semantics",
)


def load_localization_artifact(path: str | Path) -> dict[str, object]:
    """Load and fail-closed validate a localization-v1 deployment artifact."""

    from joblib import load

    requested = Path(path)
    if requested.is_dir():
        card_path = requested / "model_card.json"
        candidates = [
            requested / "role_model.joblib",
            requested / "protein_localization_v1.joblib",
        ]
        existing = [candidate for candidate in candidates if candidate.is_file()]
        if not existing:
            raise FileNotFoundError(
                "Localization model directory contains neither role_model.joblib nor "
                "protein_localization_v1.joblib."
            )
        if len(existing) == 2 and sha256_file(existing[0]) != sha256_file(existing[1]):
            raise ValueError("Localization deployment artifacts disagree: joblib checksums are different.")
        model_path = existing[0]
    elif requested.is_file():
        model_path = requested
        card_path = requested.parent / "model_card.json"
        sibling_candidates = [
            requested.parent / "role_model.joblib",
            requested.parent / "protein_localization_v1.joblib",
        ]
        siblings = [candidate for candidate in sibling_candidates if candidate.is_file()]
        if len(siblings) == 2 and sha256_file(siblings[0]) != sha256_file(siblings[1]):
            raise ValueError("Localization deployment artifacts disagree: joblib checksums are different.")
    else:
        raise FileNotFoundError(f"Localization model path does not exist: {requested}")
    if not card_path.is_file():
        raise FileNotFoundError(f"Localization model card does not exist: {card_path}")
    try:
        card = json.loads(card_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read localization model card: {card_path}") from exc
    if not isinstance(card, dict):
        raise ValueError("Localization model card must be a JSON object.")
    payload = load(model_path)
    if not isinstance(payload, dict):
        raise ValueError("Localization model payload must be a dictionary.")
    expected_dimension = validate_localization_artifact(card, payload)
    model_sha256 = sha256_file(model_path)
    card_sha256 = sha256_file(card_path)
    composite = hashlib.sha256(f"{model_sha256}\n{card_sha256}".encode("utf-8")).hexdigest()
    return {
        "payload": payload,
        "card": card,
        "model_path": model_path,
        "card_path": card_path,
        "model_sha256": model_sha256,
        "card_sha256": card_sha256,
        "model_fingerprint": composite,
        "expected_embedding_dimension": expected_dimension,
    }


def validate_localization_artifact(card: Mapping[str, object], payload: Mapping[str, object]) -> int:
    if str(card.get("artifact_status", "")).strip() != "validated":
        raise ValueError(
            "Localization model card must have artifact_status='validated'; "
            f"found {card.get('artifact_status', 'missing')!r}."
        )
    if card.get("quality_gate_passed") is not True:
        raise ValueError("Localization model card must record quality_gate_passed=true.")
    if str(card.get("model_type", "")).strip() != "protein_localization_classifier":
        raise ValueError("Localization model card must have model_type='protein_localization_classifier'.")
    if not str(card.get("model_name", "")).strip():
        raise ValueError("Localization model card is missing model_name provenance.")
    if not str(card.get("classifier", "")).strip():
        raise ValueError("Localization model card is missing classifier provenance.")
    if card.get("localization_labels_independent") is not True:
        raise ValueError("Localization model card does not attest independent localization labels.")
    if card.get("lr_endpoint_labels_used") is not False:
        raise ValueError("Localization model card must explicitly record lr_endpoint_labels_used=false.")
    if str(card.get("role_label_source", "")).strip() != "independent_localization_evidence":
        raise ValueError("Localization model card has an unsupported role_label_source.")
    if list(card.get("entity_key", [])) != list(ENTITY_KEY):
        raise ValueError("Localization model card must use the species-scoped entity key [species, gene_id].")
    card_tasks = {str(task) for task in card.get("tasks", [])}
    payload_tasks = {str(task) for task in payload.get("tasks", [])}
    required = set(REQUIRED_TASKS)
    if not required.issubset(card_tasks) or not required.issubset(payload_tasks):
        raise ValueError("Localization v1 requires both secreted and membrane tasks in card and payload.")
    card_definitions = card.get("task_definitions")
    payload_definitions = payload.get("task_definitions")
    if not isinstance(card_definitions, Mapping) or not isinstance(payload_definitions, Mapping):
        raise ValueError("Localization v1 card and payload must include explicit task_definitions.")
    for source, definitions in (("card", card_definitions), ("payload", payload_definitions)):
        membrane_definition = str(definitions.get("membrane", "")).lower()
        if "surface" not in membrane_definition and "plasma" not in membrane_definition:
            raise ValueError(
                f"Localization membrane task in {source} must be explicitly defined as cell-surface/plasma-membrane."
            )
    models = payload.get("models")
    if not isinstance(models, Mapping) or not required.issubset({str(key) for key in models}):
        raise ValueError("Localization payload is missing secreted or membrane task models.")
    if payload.get("localization_labels_independent") is not True:
        raise ValueError("Localization payload does not attest independent localization labels.")
    if payload.get("lr_endpoint_labels_used") is not False:
        raise ValueError("Localization payload must explicitly record lr_endpoint_labels_used=false.")
    if list(payload.get("entity_key", [])) != list(ENTITY_KEY):
        raise ValueError("Localization payload must use the species-scoped entity key [species, gene_id].")
    training_protocol = str(payload.get("training_protocol", "")).strip()
    if not training_protocol.startswith("localization_v1_"):
        raise ValueError("Localization payload is missing localization_v1 training protocol provenance.")
    expected_dimension = payload.get("embedding_dimension")
    if expected_dimension is None or int(expected_dimension) < 1:
        raise ValueError("Localization payload is missing a positive embedding_dimension.")
    card_dimension = card.get("input_audit", {}).get("embedding_dimension") if isinstance(card.get("input_audit"), dict) else None
    if card_dimension is not None and int(card_dimension) != int(expected_dimension):
        raise ValueError("Localization card and payload disagree on embedding dimension.")
    card_classifier = str(card.get("classifier", "")).strip()
    payload_classifier = str(payload.get("classifier", "")).strip()
    if card_classifier and payload_classifier and card_classifier != payload_classifier:
        raise ValueError("Localization card and payload disagree on classifier.")
    return int(expected_dimension)


def attach_localization_scores(
    interactions: pd.DataFrame,
    embeddings: pd.DataFrame,
    *,
    artifact: Mapping[str, object],
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Attach localization-v1 endpoint scores to species-scoped LR pairs."""

    pair_frame = _validate_interactions(interactions)
    embedding_frame, embedding_dimension = _validate_embeddings(embeddings)
    expected_dimension = int(artifact["expected_embedding_dimension"])
    if embedding_dimension != expected_dimension:
        raise ValueError(
            f"Localization model expects {expected_dimension} embedding features, got {embedding_dimension}."
        )
    reserved = sorted((set(OUTPUT_SCORE_COLUMNS) | set(OUTPUT_PROVENANCE_COLUMNS)) & set(pair_frame.columns))
    if reserved:
        raise ValueError(f"Interaction table already contains localization output columns: {reserved}")

    endpoints = pd.concat(
        [
            pair_frame[["species", "ligand_gene"]].rename(columns={"ligand_gene": "gene_id"}),
            pair_frame[["species", "receptor_gene"]].rename(columns={"receptor_gene": "gene_id"}),
        ],
        ignore_index=True,
    ).drop_duplicates(list(ENTITY_KEY)).sort_values(list(ENTITY_KEY), kind="mergesort").reset_index(drop=True)
    endpoint_embeddings = endpoints.merge(
        embedding_frame[[*ENTITY_KEY, "embedding"]],
        on=list(ENTITY_KEY),
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    missing = endpoint_embeddings["_merge"].ne("both")
    if missing.any():
        shown = _format_entities(endpoint_embeddings.loc[missing])
        raise ValueError(f"Missing embeddings for {int(missing.sum())} LR endpoints: {shown}")
    endpoint_embeddings = endpoint_embeddings.drop(columns="_merge")
    X = np.vstack(endpoint_embeddings["embedding"]).astype(np.float32, copy=False)
    payload = artifact["payload"]
    models = payload["models"]
    secreted = _predict_task_score(models["secreted"], X, task="secreted")
    surface = _predict_task_score(models["membrane"], X, task="membrane")
    endpoint_scores = endpoint_embeddings[[*ENTITY_KEY]].copy()
    endpoint_scores["secreted_localization_score"] = secreted
    endpoint_scores["surface_localization_score"] = surface

    ligand_scores = endpoint_scores.rename(
        columns={
            "gene_id": "ligand_gene",
            "secreted_localization_score": "ligand_secreted_localization_score",
            "surface_localization_score": "ligand_surface_localization_score",
        }
    )
    receptor_scores = endpoint_scores.rename(
        columns={
            "gene_id": "receptor_gene",
            "secreted_localization_score": "receptor_secreted_localization_score",
            "surface_localization_score": "receptor_surface_localization_score",
        }
    )
    output = pair_frame.merge(
        ligand_scores,
        on=["species", "ligand_gene"],
        how="left",
        validate="many_to_one",
    ).merge(
        receptor_scores,
        on=["species", "receptor_gene"],
        how="left",
        validate="many_to_one",
    )
    output["ligand_role_score"] = np.maximum(
        output["ligand_secreted_localization_score"].to_numpy(dtype=float),
        output["ligand_surface_localization_score"].to_numpy(dtype=float),
    )
    output["receptor_role_score"] = output["receptor_surface_localization_score"].to_numpy(dtype=float)

    interactions_fingerprint = canonical_frame_sha256(pair_frame, sort_by=PAIR_KEY)
    embeddings_fingerprint = embedding_matrix_sha256(embedding_frame)
    input_components = {
        "interactions": interactions_fingerprint,
        "embeddings": embeddings_fingerprint,
    }
    input_fingerprint = hashlib.sha256(
        json.dumps(input_components, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    card = artifact["card"]
    output["localization_labels_independent"] = True
    output["role_label_source"] = str(card["role_label_source"])
    output["localization_model_name"] = str(card.get("model_name", ""))
    output["localization_model_classifier"] = str(card.get("classifier", payload.get("classifier", "")))
    output["localization_training_protocol"] = str(payload.get("training_protocol", ""))
    output["localization_model_fingerprint"] = str(artifact["model_fingerprint"])
    output["localization_model_card_fingerprint"] = str(artifact["card_sha256"])
    output["localization_input_fingerprint"] = input_fingerprint
    output["role_score_semantics"] = SCORE_SEMANTICS
    if output[list(OUTPUT_SCORE_COLUMNS)].isna().any().any():
        raise AssertionError("Localization attachment produced missing scores despite complete endpoint coverage.")

    audit = {
        "schema_version": "attach_localization_scores_to_lr_v1/1",
        "status": "success",
        "entity_key": list(ENTITY_KEY),
        "pair_key": list(PAIR_KEY),
        "n_interactions": int(len(pair_frame)),
        "n_unique_endpoints": int(len(endpoints)),
        "n_embeddings": int(len(embedding_frame)),
        "n_endpoints_missing_embedding": 0,
        "embedding_dimension": int(embedding_dimension),
        "localization_labels_independent": True,
        "role_label_source": str(card["role_label_source"]),
        "score_contract": {
            "ligand_role_score": "max(secreted_localization_score, surface_localization_score)",
            "receptor_role_score": "surface_localization_score",
            "semantics": SCORE_SEMANTICS,
        },
        "fingerprints": {
            "model_artifact_sha256": str(artifact["model_sha256"]),
            "model_card_sha256": str(artifact["card_sha256"]),
            "model_composite_sha256": str(artifact["model_fingerprint"]),
            "interaction_content_sha256": interactions_fingerprint,
            "embedding_matrix_sha256": embeddings_fingerprint,
            "input_composite_sha256": input_fingerprint,
        },
    }
    return output, audit


def run_attachment(
    *,
    localization_model: str | Path,
    embeddings_path: str | Path,
    interactions_path: str | Path,
    output_path: str | Path,
    manifest_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, object]:
    output = Path(output_path)
    manifest = Path(manifest_path) if manifest_path is not None else Path(f"{output}.manifest.json")
    existing = [path for path in (output, manifest) if path.exists()]
    if existing and not overwrite:
        raise FileExistsError("Output already exists: " + ", ".join(str(path) for path in existing))
    artifact = load_localization_artifact(localization_model)
    embeddings = read_embedding_table(embeddings_path)
    interactions = _read_table(interactions_path)
    scored, audit = attach_localization_scores(interactions, embeddings, artifact=artifact)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_tsv_atomic(scored, output)
    audit["inputs"] = {
        "interactions": {"path": str(interactions_path), "file_sha256": sha256_file(interactions_path)},
        "embeddings": {"path": str(embeddings_path), "file_sha256": sha256_file(embeddings_path)},
        "localization_model": {"path": str(artifact["model_path"]), "file_sha256": artifact["model_sha256"]},
        "localization_model_card": {"path": str(artifact["card_path"]), "file_sha256": artifact["card_sha256"]},
    }
    audit["output"] = {
        "path": str(output),
        "file_sha256": sha256_file(output),
        "content_sha256": canonical_frame_sha256(scored, sort_by=PAIR_KEY),
        "n_rows": int(len(scored)),
    }
    _write_json_atomic(audit, manifest)
    return audit


def read_embedding_table(path: str | Path) -> pd.DataFrame:
    frame = _read_table(path)
    if "embedding" not in frame:
        raise ValueError("Embedding table is missing `embedding`.")
    frame["embedding"] = frame["embedding"].map(_parse_embedding)
    return frame


def _validate_interactions(interactions: pd.DataFrame) -> pd.DataFrame:
    frame = interactions.copy()
    missing = sorted(set(PAIR_KEY) - set(frame.columns))
    if missing:
        raise ValueError(f"Interaction table is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Interaction table is empty.")
    for column in PAIR_KEY:
        values = frame[column].fillna("").astype(str).str.strip()
        if values.eq("").any():
            raise ValueError(f"Interaction table contains empty `{column}` values.")
        frame[column] = values
    duplicated = frame.duplicated(list(PAIR_KEY), keep=False)
    if duplicated.any():
        shown = ", ".join(
            f"{row.species}::{row.ligand_gene}->{row.receptor_gene}"
            for row in frame.loc[duplicated, list(PAIR_KEY)].drop_duplicates().head(5).itertuples(index=False)
        )
        raise ValueError(f"Interaction table contains duplicate species-scoped LR pairs: {shown}")
    return frame.reset_index(drop=True)


def _validate_embeddings(embeddings: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    frame = embeddings.copy()
    missing = sorted({*ENTITY_KEY, "embedding"} - set(frame.columns))
    if missing:
        raise ValueError(f"Embedding table is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Embedding table is empty.")
    for column in ENTITY_KEY:
        values = frame[column].fillna("").astype(str).str.strip()
        if values.eq("").any():
            raise ValueError(f"Embedding table contains empty `{column}` values.")
        frame[column] = values
    duplicated = frame.duplicated(list(ENTITY_KEY), keep=False)
    if duplicated.any():
        shown = _format_entities(frame.loc[duplicated])
        raise ValueError(f"Embedding table contains duplicate species-scoped identities: {shown}")
    frame["embedding"] = frame["embedding"].map(_parse_embedding)
    dimensions = frame["embedding"].map(len)
    if dimensions.nunique() != 1:
        raise ValueError(f"Embedding table has inconsistent dimensions: {sorted(dimensions.unique())}")
    return frame.reset_index(drop=True), int(dimensions.iloc[0])


def _predict_task_score(model: object, X: np.ndarray, *, task: str) -> np.ndarray:
    if isinstance(model, Mapping) and "constant" in model:
        scores = np.full(len(X), float(model["constant"]), dtype=float)
    else:
        if not hasattr(model, "predict_proba"):
            raise ValueError(f"Localization task model `{task}` does not provide predict_proba.")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            prediction = np.asarray(model.predict_proba(X), dtype=float)
        if prediction.ndim != 2 or prediction.shape != (len(X), 2):
            raise ValueError(
                f"Localization task model `{task}` returned predict_proba shape {prediction.shape}; "
                f"expected ({len(X)}, 2)."
            )
        scores = prediction[:, 1]
    if scores.shape != (len(X),) or not np.isfinite(scores).all():
        raise ValueError(f"Localization task model `{task}` produced non-finite or malformed scores.")
    if np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError(
            f"Localization task model `{task}` produced scores outside the normalized [0, 1] range. "
            "This range check does not imply probability calibration."
        )
    return scores.astype(float, copy=False)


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


def embedding_matrix_sha256(embeddings: pd.DataFrame) -> str:
    frame, dimension = _validate_embeddings(embeddings)
    digest = hashlib.sha256()
    digest.update(f"dimension={dimension}\n".encode("utf-8"))
    for row in frame.sort_values(list(ENTITY_KEY), kind="mergesort").itertuples(index=False):
        digest.update(f"{row.species}\0{row.gene_id}\0".encode("utf-8"))
        digest.update(np.asarray(row.embedding, dtype="<f4").tobytes())
    return digest.hexdigest()


def canonical_frame_sha256(frame: pd.DataFrame, *, sort_by: tuple[str, ...]) -> str:
    missing = sorted(set(sort_by) - set(frame.columns))
    if missing:
        raise ValueError(f"Cannot fingerprint frame; missing sort columns: {missing}")
    columns = sorted(str(column) for column in frame.columns)
    normalized = frame[columns].copy()
    for column in columns:
        normalized[column] = normalized[column].map(_canonical_scalar)
    order = [*sort_by, *(column for column in columns if column not in sort_by)]
    normalized = normalized.sort_values(order, kind="mergesort").reset_index(drop=True)
    payload = normalized.to_csv(sep="\t", index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _canonical_scalar(value: object) -> str:
    if value is None or (not isinstance(value, (list, tuple, np.ndarray)) and pd.isna(value)):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (float, np.floating)):
        return format(float(value), ".17g")
    if isinstance(value, np.ndarray):
        return ",".join(format(float(item), ".9g") for item in value)
    return str(value)


def sha256_file(path: str | Path, *, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def _format_entities(frame: pd.DataFrame, limit: int = 5) -> str:
    return ", ".join(
        f"{row.species}::{row.gene_id}"
        for row in frame[[*ENTITY_KEY]].drop_duplicates().head(limit).itertuples(index=False)
    )


def _read_table(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if source.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(source)
    if source.suffix.lower() == ".csv":
        return pd.read_csv(source)
    return pd.read_csv(source, sep="\t")


def _write_tsv_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{path.name}.staging-", dir=path.parent))
    temporary = staging / path.name
    try:
        frame.to_csv(temporary, sep="\t", index=False)
        temporary.replace(path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _write_json_atomic(data: Mapping[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{path.name}.staging-", dir=path.parent))
    temporary = staging / path.name
    try:
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Attach validated localization-v1 secreted/cell-surface scores to species-scoped LR pairs."
        )
    )
    parser.add_argument("--localization-model", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--interactions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--manifest-json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    report = run_attachment(
        localization_model=args.localization_model,
        embeddings_path=args.embeddings,
        interactions_path=args.interactions,
        output_path=args.output,
        manifest_path=args.manifest_json,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": report["output"]["path"],
                "manifest": args.manifest_json or f"{args.output}.manifest.json",
                "n_interactions": report["n_interactions"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
