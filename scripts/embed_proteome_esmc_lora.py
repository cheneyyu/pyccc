from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from joblib import dump

import pyccc as pc
from pyccc.embeddings import ESMC_300M_MODEL_NAME, _esmc_package_revision, _esmc_package_weight_sha256
from pyccc.esmc_lora import esmc_mean_pool, load_esmc_lora_adapter


ESMC_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYBXZOU")


def _sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(str(sequence).encode("utf-8")).hexdigest()


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _validate_sequences(proteins: pd.DataFrame) -> pd.DataFrame:
    source = proteins.copy()
    source["protein_sequence"] = (
        source["protein_sequence"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.rstrip("*")
    )
    invalid = source["protein_sequence"].map(
        lambda value: not value or bool(set(value) - ESMC_AMINO_ACIDS)
    )
    if bool(invalid.any()):
        examples = source.loc[
            invalid,
            ["gene_id", "protein_id", "protein_sequence"],
        ].head(5)
        details = [
            {
                "gene_id": str(row.gene_id),
                "protein_id": str(row.protein_id),
                "invalid_characters": "".join(
                    sorted(set(str(row.protein_sequence)) - ESMC_AMINO_ACIDS)
                ),
                "sequence_length": len(str(row.protein_sequence)),
            }
            for row in examples.itertuples(index=False)
        ]
        raise ValueError(
            f"{int(invalid.sum())} protein sequences are empty or contain characters "
            f"outside the ESMC amino-acid vocabulary; examples={details}."
        )
    return source


def _write_embeddings(embeddings: pd.DataFrame, output_path: Path) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix == ".joblib":
        dump(embeddings, output_path, compress=3)
        return "joblib_dataframe_v1"
    output = embeddings.copy()
    output["embedding"] = output["embedding"].map(
        lambda value: ",".join(f"{float(item):.7g}" for item in value)
    )
    output.to_csv(output_path, sep="\t", index=False)
    return "tsv_comma_vector_v1"


def embed_with_adapter(
    proteins: pd.DataFrame,
    *,
    adapter_dir: str | Path,
    device: str = "auto",
    batch_size: int = 4,
    max_sequence_length: int = 2048,
) -> tuple[pd.DataFrame, dict[str, object]]:
    try:
        import torch
        from esm.models.esmc import ESMC
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Adapter embedding requires pyccc[predict].") from exc
    required = {"gene_id", "protein_id", "protein_sequence"}
    missing = sorted(required - set(proteins))
    if missing:
        raise ValueError(f"Protein table is missing columns: {missing}")
    if batch_size < 1 or max_sequence_length < 1:
        raise ValueError("batch_size and max_sequence_length must be positive.")
    proteins = _validate_sequences(proteins)
    resolved_device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    model = ESMC.from_pretrained("esmc_300m", device=torch.device(resolved_device))
    if getattr(model, "_use_flash_attn", False):
        raise RuntimeError("The pyccc lightweight LoRA embedding path requires non-flash ESMC attention.")
    revision, revision_status, weight_file = _esmc_package_revision()
    runtime_weight = _esmc_package_weight_sha256()
    adapter = load_esmc_lora_adapter(
        model,
        adapter_dir,
        expected_base_model=ESMC_300M_MODEL_NAME,
        expected_base_revision=revision,
        expected_base_weight_sha256=runtime_weight,
    )
    effective_payload = {
        "base_model": ESMC_300M_MODEL_NAME,
        "base_revision": revision,
        "base_weight_sha256": runtime_weight,
        "adapter_contract_sha256": adapter["adapter_contract_sha256"],
        "pooling": "mean",
        "max_sequence_length": int(max_sequence_length),
    }
    effective_revision = hashlib.sha256(
        json.dumps(effective_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    effective_weight_sha256 = hashlib.sha256(
        f"{runtime_weight}\x1f{adapter['adapter_sha256']}".encode("utf-8")
    ).hexdigest()
    model.eval()
    source = proteins.reset_index(drop=True).copy()
    source["_pyccc_input_order"] = range(len(source))
    source["_pyccc_embedded_length"] = (
        source["protein_sequence"]
        .astype(str)
        .str.len()
        .clip(upper=max_sequence_length)
    )
    source = source.sort_values(
        ["_pyccc_embedded_length", "_pyccc_input_order"],
        kind="stable",
    ).reset_index(drop=True)
    rows: list[dict[str, object]] = []
    with torch.inference_mode():
        for start in range(0, len(source), batch_size):
            chunk = source.iloc[start : start + batch_size]
            sequences = chunk["protein_sequence"].astype(str).tolist()
            context = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if str(resolved_device).startswith("cuda")
                else torch.autocast(device_type="cpu", enabled=False)
            )
            with context:
                embeddings = esmc_mean_pool(
                    model,
                    sequences,
                    max_sequence_length=max_sequence_length,
                    checkpoint_blocks=False,
                )
            for item, sequence, embedding in zip(chunk.to_dict("records"), sequences, embeddings, strict=True):
                row = {
                    key: item[key]
                    for key in ("species", "gene_id", "protein_id")
                    if key in item
                }
                row.update(
                    {
                        "_pyccc_input_order": int(item["_pyccc_input_order"]),
                        "sequence_hash": _sequence_sha256(sequence),
                        "sequence_sha256": _sequence_sha256(sequence),
                        "embedding": embedding.float().cpu().numpy(),
                        "model_name": ESMC_300M_MODEL_NAME,
                        "model_revision": effective_revision,
                        "requested_model_revision": revision,
                        "model_revision_status": "resolved_base_plus_adapter_contract",
                        "model_weight_file": f"{weight_file}+adapter.pt",
                        "model_weight_sha256": effective_weight_sha256,
                        "embedding_model_name": ESMC_300M_MODEL_NAME,
                        "embedding_backend": "esmc_attention_lora",
                        "base_model_revision": revision,
                        "base_model_revision_status": revision_status,
                        "base_model_weight_file": weight_file,
                        "base_model_weight_sha256": runtime_weight,
                        "adapter_sha256": adapter["adapter_sha256"],
                        "adapter_contract_sha256": adapter["adapter_contract_sha256"],
                        "pooling": "mean",
                        "sequence_length": len(sequence),
                        "embedded_length": min(len(sequence), max_sequence_length),
                        "is_truncated": len(sequence) > max_sequence_length,
                    }
                )
                rows.append(row)
    embedding_frame = (
        pd.DataFrame(rows)
        .sort_values("_pyccc_input_order", kind="stable")
        .drop(columns="_pyccc_input_order")
        .reset_index(drop=True)
    )
    audit = {
        "format": "pyccc_esmc_lora_embedding_v1",
        "base_model": ESMC_300M_MODEL_NAME,
        "base_revision": revision,
        "base_weight_sha256": runtime_weight,
        "adapter_sha256": adapter["adapter_sha256"],
        "adapter_contract_sha256": adapter["adapter_contract_sha256"],
        "effective_model_revision": effective_revision,
        "effective_model_weight_sha256": effective_weight_sha256,
        "adapter_dir": str(adapter_dir),
        "n_proteins": len(rows),
        "max_sequence_length": int(max_sequence_length),
        "n_truncated": int(sum(bool(row["is_truncated"]) for row in rows)),
        "device": resolved_device,
        "length_bucketed_batches": True,
        "output_order": "restored_input_order",
        "sequence_validation": "nonempty_esmc_amino_acids_fail_closed",
    }
    return embedding_frame, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed proteins with base ESMC-300M plus a pyccc LoRA adapter.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--protein-fasta")
    inputs.add_argument("--protein-table")
    parser.add_argument(
        "--species",
        help="Inject a species label when the input table does not already contain one.",
    )
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--audit-json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-sequence-length", type=int, default=2048)
    parser.add_argument("--max-proteins", type=int, help="Optional deterministic prefix limit for smoke tests.")
    args = parser.parse_args()
    proteins = (
        pc.load_protein_fasta(args.protein_fasta)
        if args.protein_fasta
        else pd.read_csv(args.protein_table, sep="\t")
    )
    if args.species is not None:
        if (
            "species" in proteins
            and not proteins["species"].astype(str).eq(str(args.species)).all()
        ):
            parser.error(
                "--species conflicts with labels already present in the protein table."
            )
        proteins["species"] = str(args.species)
    if args.max_proteins is not None:
        if args.max_proteins < 1:
            parser.error("--max-proteins must be positive.")
        proteins = proteins.head(args.max_proteins).copy()
    embeddings, audit = embed_with_adapter(
        proteins,
        adapter_dir=args.adapter_dir,
        device=args.device,
        batch_size=args.batch_size,
        max_sequence_length=args.max_sequence_length,
    )
    output_path = Path(args.output)
    output_format = _write_embeddings(embeddings, output_path)
    input_path = Path(args.protein_fasta or args.protein_table)
    audit.update(
        {
            "input_path": str(input_path.resolve()),
            "input_sha256": _file_sha256(input_path),
            "output_path": str(output_path.resolve()),
            "output_format": output_format,
            "output_sha256": _file_sha256(output_path),
            "species_labels": sorted(
                embeddings.get("species", pd.Series(dtype=str))
                .astype(str)
                .unique()
                .tolist()
            ),
        }
    )
    audit_path = Path(args.audit_json) if args.audit_json else output_path.with_suffix(output_path.suffix + ".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output_path), "audit": str(audit_path), **audit}, indent=2))


if __name__ == "__main__":
    main()
