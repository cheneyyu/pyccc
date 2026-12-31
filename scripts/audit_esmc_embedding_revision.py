from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pyccc.embeddings import (
    ESMC_300M_MODEL_NAME,
    _esmc_package_weight_sha256,
    embed_proteins_esmc,
)


ENTITY_KEY = ("species", "gene_id")


def _sha256(path: str | Path, *, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _parse_embedding(value: object) -> np.ndarray:
    text = str(value).strip().removeprefix("[").removesuffix("]")
    array = np.fromstring(text, sep="," if "," in text else " ", dtype=np.float32)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError("Stored embeddings must be finite one-dimensional vectors.")
    return array


def _sample_keys(embeddings: pd.DataFrame, *, sample_size: int) -> pd.DataFrame:
    keys = embeddings[list(ENTITY_KEY)].drop_duplicates().sort_values(list(ENTITY_KEY)).reset_index(drop=True)
    if keys.empty:
        raise ValueError("Embedding table is empty.")
    n = min(max(int(sample_size), 1), len(keys))
    positions = np.linspace(0, len(keys) - 1, num=n, dtype=int)
    return keys.iloc[np.unique(positions)].reset_index(drop=True)


def audit_embedding_revision(
    proteins: pd.DataFrame,
    stored_embeddings: pd.DataFrame,
    *,
    sample_size: int,
    device: str,
    batch_size: int,
    max_sequence_length: int,
    min_cosine: float,
    max_abs_diff: float,
) -> dict[str, object]:
    missing_protein = sorted(set((*ENTITY_KEY, "protein_id", "protein_sequence")) - set(proteins))
    missing_embedding = sorted(set((*ENTITY_KEY, "embedding")) - set(stored_embeddings))
    if missing_protein:
        raise ValueError(f"Protein table is missing columns: {missing_protein}")
    if missing_embedding:
        raise ValueError(f"Embedding table is missing columns: {missing_embedding}")
    if proteins.duplicated(list(ENTITY_KEY)).any() or stored_embeddings.duplicated(list(ENTITY_KEY)).any():
        raise ValueError("Protein and embedding tables must use unique species-scoped gene identities.")

    stored = stored_embeddings.copy()
    stored["embedding"] = stored["embedding"].map(_parse_embedding)
    keys = _sample_keys(stored, sample_size=sample_size)
    sample = keys.merge(
        proteins[list(ENTITY_KEY) + ["protein_id", "protein_sequence"]],
        on=list(ENTITY_KEY),
        how="left",
        validate="one_to_one",
    )
    if sample["protein_sequence"].isna().any():
        raise ValueError("Sampled embeddings are missing source protein sequences.")

    recomputed = embed_proteins_esmc(
        sample,
        model_name=ESMC_300M_MODEL_NAME,
        backend="esmc",
        device=device,
        batch_size=batch_size,
        max_sequence_length=max_sequence_length,
    )
    compared = keys.merge(
        stored[list(ENTITY_KEY) + ["embedding"]],
        on=list(ENTITY_KEY),
        validate="one_to_one",
    ).merge(
        recomputed[
            list(ENTITY_KEY)
            + ["embedding", "model_revision", "model_revision_status", "model_weight_file"]
        ],
        on=list(ENTITY_KEY),
        suffixes=("_stored", "_recomputed"),
        validate="one_to_one",
    )
    rows: list[dict[str, object]] = []
    for row in compared.itertuples(index=False):
        observed = np.asarray(row.embedding_stored, dtype=np.float32)
        expected = np.asarray(row.embedding_recomputed, dtype=np.float32)
        if observed.shape != expected.shape:
            raise ValueError(f"Embedding dimension mismatch for {row.species}:{row.gene_id}.")
        cosine = float(np.dot(observed, expected) / (np.linalg.norm(observed) * np.linalg.norm(expected)))
        rows.append(
            {
                "species": str(row.species),
                "gene_id": str(row.gene_id),
                "dimension": int(observed.size),
                "cosine": cosine,
                "max_abs_diff": float(np.max(np.abs(observed - expected))),
                "mean_abs_diff": float(np.mean(np.abs(observed - expected))),
            }
        )

    revisions = sorted({str(value) for value in recomputed["model_revision"] if str(value)})
    statuses = sorted({str(value) for value in recomputed["model_revision_status"] if str(value)})
    weight_files = sorted({str(value) for value in recomputed["model_weight_file"] if str(value)})
    stored_revisions = sorted(
        {str(value) for value in stored_embeddings.get("model_revision", pd.Series(dtype=str)) if str(value)}
    )
    stored_statuses = sorted(
        {
            str(value)
            for value in stored_embeddings.get("model_revision_status", pd.Series(dtype=str))
            if str(value)
        }
    )
    stored_weight_files = sorted(
        {str(value) for value in stored_embeddings.get("model_weight_file", pd.Series(dtype=str)) if str(value)}
    )
    stored_weight_sha256 = sorted(
        {
            str(value)
            for value in stored_embeddings.get("model_weight_sha256", pd.Series(dtype=str))
            if str(value)
        }
    )
    expected_weight_sha256 = _esmc_package_weight_sha256()
    metadata_matches = bool(
        len(revisions) == 1
        and stored_revisions == revisions
        and stored_statuses == ["resolved_package_snapshot"]
        and stored_weight_files == weight_files
        and stored_weight_sha256 == [expected_weight_sha256]
    )
    passed = bool(
        len(revisions) == 1
        and statuses == ["resolved_package_snapshot"]
        and metadata_matches
        and all(row["cosine"] >= float(min_cosine) for row in rows)
        and all(row["max_abs_diff"] <= float(max_abs_diff) for row in rows)
    )
    return {
        "schema_version": "audit_esmc_embedding_revision/1",
        "status": "passed" if passed else "failed",
        "sampling": {
            "method": "sorted_species_gene_even_quantiles",
            "requested": int(sample_size),
            "evaluated": int(len(rows)),
        },
        "thresholds": {"min_cosine": float(min_cosine), "max_abs_diff": float(max_abs_diff)},
        "resolved_model": {
            "model_name": ESMC_300M_MODEL_NAME,
            "model_revision": revisions[0] if len(revisions) == 1 else "",
            "model_revision_status": statuses,
            "model_weight_file": weight_files[0] if len(weight_files) == 1 else "",
            "model_weight_sha256": expected_weight_sha256,
        },
        "stored_metadata": {
            "model_revision": stored_revisions,
            "model_revision_status": stored_statuses,
            "model_weight_file": stored_weight_files,
            "model_weight_sha256": stored_weight_sha256,
            "matches_recomputed_snapshot": metadata_matches,
        },
        "summary": {
            "min_cosine": float(min(row["cosine"] for row in rows)),
            "max_abs_diff": float(max(row["max_abs_diff"] for row in rows)),
            "max_mean_abs_diff": float(max(row["mean_abs_diff"] for row in rows)),
        },
        "comparisons": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recompute a deterministic endpoint sample and audit an ESMC embedding snapshot."
    )
    parser.add_argument("--proteins", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--sample-size", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-sequence-length", type=int, default=2048)
    parser.add_argument("--min-cosine", type=float, default=0.9999)
    parser.add_argument("--max-abs-diff", type=float, default=0.005)
    args = parser.parse_args()

    protein_path = Path(args.proteins)
    embedding_path = Path(args.embeddings)
    report = audit_embedding_revision(
        pd.read_csv(protein_path, sep="\t"),
        pd.read_csv(embedding_path, sep="\t"),
        sample_size=args.sample_size,
        device=args.device,
        batch_size=args.batch_size,
        max_sequence_length=args.max_sequence_length,
        min_cosine=args.min_cosine,
        max_abs_diff=args.max_abs_diff,
    )
    report["inputs"] = {
        "proteins": {"path": str(protein_path), "sha256": _sha256(protein_path)},
        "embeddings": {"path": str(embedding_path), "sha256": _sha256(embedding_path)},
    }
    from esm.utils.constants.esm3 import data_root

    weight_path = (
        data_root("esmc-300")
        / "data"
        / "weights"
        / str(report["resolved_model"]["model_weight_file"])
    )
    observed_weight_sha256 = _sha256(weight_path)
    if observed_weight_sha256 != report["resolved_model"]["model_weight_sha256"]:
        report["status"] = "failed"
    report["resolved_model"]["model_weight_sha256_verified"] = observed_weight_sha256
    report["resolved_model"]["model_weight_path"] = str(weight_path)
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_json": str(output), "status": report["status"], **report["summary"]}, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
