from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd


ESMC_300M_MODEL_NAME = "biohub/esmc-300m-2024-12"


def embed_proteins_esmc(
    proteins: pd.DataFrame,
    *,
    model_name: str = ESMC_300M_MODEL_NAME,
    batch_size: int = 8,
    device: str = "auto",
    pooling: str = "mean",
    cache_dir: str | Path | None = None,
    model_revision: str | None = None,
    backend: str = "auto",
    fake_dim: int = 32,
    max_sequence_length: int | None = 2048,
) -> pd.DataFrame:
    """Embed protein sequences with ESMC or a deterministic hash backend.

    The default `backend="auto"` loads ESMC-300M through the official `esm`
    package and therefore requires the experimental `predict` extra. Tests and
    toy examples can use `backend="hash"` to avoid downloads while preserving
    cache semantics.
    """

    _validate_protein_frame(proteins)
    if backend not in {"auto", "esmc", "hash"}:
        raise ValueError("`backend` must be one of: auto, esmc, hash.")
    if pooling != "mean":
        raise ValueError("Only mean pooling is supported.")
    cache_root = Path(cache_dir) if cache_dir is not None else None
    protein_frame = proteins.reset_index(drop=True)
    rows: list[dict[str, object] | None] = [None] * len(protein_frame)
    resolved_backend = _resolve_embedding_backend(backend, model_name)
    model_bundle = None
    for chunk in _chunks(protein_frame, batch_size):
        missing: list[tuple[int, object]] = []
        for position, row in zip(chunk.index, chunk.itertuples(index=False), strict=True):
            seq_hash = _sequence_hash(row.protein_sequence)
            cached = _read_cached_embedding(
                cache_root,
                seq_hash,
                model_name=model_name,
                model_revision=model_revision,
                pooling=pooling,
                backend=resolved_backend,
                max_sequence_length=max_sequence_length,
                fake_dim=fake_dim,
            )
            if cached is None:
                missing.append((int(position), row))
            else:
                rows[int(position)] = _embedding_row(
                    row,
                    seq_hash,
                    cached,
                    model_name=model_name,
                    model_revision=model_revision,
                    pooling=pooling,
                    backend=resolved_backend,
                    max_sequence_length=max_sequence_length,
                )
        if missing:
            missing_rows = [row for _, row in missing]
            if resolved_backend == "hash":
                embeddings = [_hash_embedding(row.protein_sequence, dim=fake_dim) for row in missing_rows]
            else:
                if model_bundle is None:
                    model_bundle = _load_embedding_model(model_name=model_name, model_revision=model_revision, device=device)
                embeddings = _embed_with_model(missing_rows, model_bundle=model_bundle, max_sequence_length=max_sequence_length)
            for (position, row), emb in zip(missing, embeddings, strict=True):
                seq_hash = _sequence_hash(row.protein_sequence)
                _write_cached_embedding(
                    cache_root,
                    seq_hash,
                    emb,
                    model_name=model_name,
                    model_revision=model_revision,
                    pooling=pooling,
                    backend=resolved_backend,
                    max_sequence_length=max_sequence_length,
                    fake_dim=fake_dim,
                )
                rows[position] = _embedding_row(
                    row,
                    seq_hash,
                    emb,
                    model_name=model_name,
                    model_revision=model_revision,
                    pooling=pooling,
                    backend=resolved_backend,
                    max_sequence_length=max_sequence_length,
                )
    return pd.DataFrame([row for row in rows if row is not None])


def _validate_protein_frame(proteins: pd.DataFrame) -> None:
    missing = [col for col in ("gene_id", "protein_id", "protein_sequence") if col not in proteins.columns]
    if missing:
        raise ValueError(f"Protein table is missing required columns: {missing}")
    if proteins.empty:
        raise ValueError("Protein table is empty.")
    if proteins["protein_sequence"].fillna("").astype(str).str.len().eq(0).any():
        raise ValueError("Protein table contains empty sequences.")


def _chunks(frame: pd.DataFrame, batch_size: int) -> Iterator[pd.DataFrame]:
    if batch_size <= 0:
        raise ValueError("`batch_size` must be positive.")
    for start in range(0, len(frame), batch_size):
        yield frame.iloc[start : start + batch_size]


def _sequence_hash(sequence: str) -> str:
    return hashlib.sha256(str(sequence).encode("utf-8")).hexdigest()


def _resolve_embedding_backend(backend: str, model_name: str) -> str:
    return "hash" if backend == "hash" or model_name in {"hash", "fake"} else "esmc"


def _cache_path(
    cache_root: Path | None,
    seq_hash: str,
    *,
    model_name: str,
    model_revision: str | None,
    pooling: str,
    backend: str,
    max_sequence_length: int | None,
    fake_dim: int,
) -> Path | None:
    if cache_root is None:
        return None
    model_key = hashlib.sha1(
        f"{model_name}|{model_revision or ''}|{pooling}|{backend}|maxlen={max_sequence_length or ''}|fake_dim={fake_dim if backend == 'hash' else ''}".encode("utf-8")
    ).hexdigest()[:16]
    return cache_root / model_key / f"{seq_hash}.npz"


def _read_cached_embedding(
    cache_root: Path | None,
    seq_hash: str,
    *,
    model_name: str,
    model_revision: str | None,
    pooling: str,
    backend: str,
    max_sequence_length: int | None,
    fake_dim: int,
) -> np.ndarray | None:
    path = _cache_path(
        cache_root,
        seq_hash,
        model_name=model_name,
        model_revision=model_revision,
        pooling=pooling,
        backend=backend,
        max_sequence_length=max_sequence_length,
        fake_dim=fake_dim,
    )
    if path is None or not path.exists():
        return None
    expected = {
        "model_name": model_name,
        "model_revision": model_revision or "",
        "pooling": pooling,
        "sequence_hash": seq_hash,
        "embedding_backend": backend,
        "max_sequence_length": max_sequence_length,
        "fake_dim": int(fake_dim) if backend == "hash" else None,
    }
    expected.update(_embedding_cache_identity(model_name=model_name, backend=backend))
    try:
        with np.load(path, allow_pickle=False) as payload:
            embedding = np.asarray(payload["embedding"], dtype=np.float32)
            metadata = json.loads(str(payload["metadata"].item()))
        if any(metadata.get(key) != value for key, value in expected.items()):
            return None
        if embedding.ndim != 1 or embedding.size == 0 or not np.isfinite(embedding).all():
            return None
        if backend == "hash" and embedding.size != int(fake_dim):
            return None
        return embedding
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _write_cached_embedding(
    cache_root: Path | None,
    seq_hash: str,
    embedding: np.ndarray,
    *,
    model_name: str,
    model_revision: str | None,
    pooling: str,
    backend: str,
    max_sequence_length: int | None,
    fake_dim: int,
) -> None:
    path = _cache_path(
        cache_root,
        seq_hash,
        model_name=model_name,
        model_revision=model_revision,
        pooling=pooling,
        backend=backend,
        max_sequence_length=max_sequence_length,
        fake_dim=fake_dim,
    )
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_name": model_name,
        "model_revision": model_revision or "",
        "pooling": pooling,
        "sequence_hash": seq_hash,
        "embedding_backend": backend,
        "max_sequence_length": max_sequence_length,
        "fake_dim": int(fake_dim) if backend == "hash" else None,
    }
    metadata.update(_embedding_cache_identity(model_name=model_name, backend=backend))
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(temporary, embedding=np.asarray(embedding, dtype=np.float32), metadata=json.dumps(metadata))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _embedding_row(
    row,
    seq_hash: str,
    embedding: np.ndarray,
    *,
    model_name: str,
    model_revision: str | None,
    pooling: str,
    backend: str = "esmc",
    max_sequence_length: int | None,
) -> dict[str, object]:
    sequence_length = int(len(str(row.protein_sequence)))
    embedded_length = min(sequence_length, int(max_sequence_length)) if max_sequence_length is not None else sequence_length
    package_revision = _esmc_package_revision() if backend == "esmc" and _is_esmc_300m(model_name) else None
    resolved_revision = package_revision[0] if package_revision is not None else (model_revision or "")
    revision_status = package_revision[1] if package_revision is not None else "resolved_or_not_requested"
    out = {
        "gene_id": str(row.gene_id),
        "protein_id": str(row.protein_id),
        "sequence_hash": seq_hash,
        "embedding": np.asarray(embedding, dtype=np.float32),
        "model_name": model_name,
        "model_revision": resolved_revision,
        "requested_model_revision": model_revision or "",
        "model_revision_status": revision_status,
        "embedding_backend": backend,
        "pooling": pooling,
        "sequence_length": sequence_length,
        "embedded_length": embedded_length,
        "is_truncated": bool(embedded_length < sequence_length),
    }
    if hasattr(row, "species"):
        out["species"] = str(row.species)
    if package_revision is not None:
        out["model_weight_file"] = package_revision[2]
        weight_sha256 = _esmc_package_weight_sha256()
        if weight_sha256:
            out["model_weight_sha256"] = weight_sha256
    return out


def _embedding_cache_identity(*, model_name: str, backend: str) -> dict[str, object]:
    """Bind cached ESMC vectors to the resolved snapshot and weight bytes."""

    if backend != "esmc" or not _is_esmc_300m(model_name):
        return {}
    revision, status, weight_file = _esmc_package_revision()
    return {
        "resolved_model_revision": revision,
        "model_revision_status": status,
        "model_weight_file": weight_file,
        "model_weight_sha256": _esmc_package_weight_sha256(),
    }


def _hash_embedding(sequence: str, *, dim: int) -> np.ndarray:
    digest = hashlib.sha256(str(sequence).encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    norm = np.linalg.norm(vec)
    return vec if norm == 0 else vec / norm


def _load_embedding_model(*, model_name: str, model_revision: str | None, device: str):
    if _is_esmc_300m(model_name):
        return _load_esm_package_model(device=device)
    return _load_transformers_model(model_name=model_name, model_revision=model_revision, device=device)


def _is_esmc_300m(model_name: str) -> bool:
    return str(model_name).lower() in {"biohub/esmc-300m-2024-12", "esmc_300m", "esmc-300m-2024-12"}


@lru_cache(maxsize=1)
def _esmc_package_revision() -> tuple[str, str, str]:
    """Resolve the immutable Hugging Face snapshot used by the ESM package."""

    weight_name = "esmc_300m_2024_12_v0.pth"
    try:
        from esm.utils.constants.esm3 import data_root

        weight_path = data_root("esmc-300") / "data" / "weights" / weight_name
        snapshot = _huggingface_snapshot_from_path(weight_path)
        if weight_path.is_file() and snapshot:
            return snapshot, "resolved_package_snapshot", weight_name
    except (ImportError, OSError, ValueError, IndexError):
        pass
    return "", "unresolved_package_alias", weight_name


def _huggingface_snapshot_from_path(path: str | Path) -> str:
    """Read a snapshot id without following the final blob symlink."""

    parts = Path(path).absolute().parts
    try:
        snapshot_index = parts.index("snapshots")
        return str(parts[snapshot_index + 1]).strip()
    except (ValueError, IndexError):
        return ""


@lru_cache(maxsize=1)
def _esmc_package_weight_sha256() -> str:
    """Resolve or compute the immutable ESMC package weight digest."""

    try:
        from esm.utils.constants.esm3 import data_root

        weight_path = data_root("esmc-300") / "data" / "weights" / "esmc_300m_2024_12_v0.pth"
        digest = hashlib.sha256()
        with weight_path.open("rb") as handle:
            while block := handle.read(1024 * 1024):
                digest.update(block)
        return digest.hexdigest()
    except (ImportError, OSError):
        return ""


def _load_esm_package_model(*, device: str):
    try:
        import torch
        from esm.models.esmc import ESMC, _BatchedESMProteinTensor
        from esm.sdk.api import LogitsConfig
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Install DB-free prediction support with `pyccc[predict]` to embed proteins with ESMC.") from exc

    resolved_device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    model = ESMC.from_pretrained("esmc_300m").to(resolved_device)
    model.eval()
    return {"backend": "esm_package", "torch": torch, "model": model, "device": resolved_device, "BatchedTensor": _BatchedESMProteinTensor, "LogitsConfig": LogitsConfig}


def _load_transformers_model(*, model_name: str, model_revision: str | None, device: str):
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Install DB-free prediction support with `pyccc[predict]` to embed proteins with ESMC.") from exc

    resolved_device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, revision=model_revision, trust_remote_code=True).to(resolved_device)
    model.eval()
    return {"backend": "transformers", "torch": torch, "tokenizer": tokenizer, "model": model, "device": resolved_device}


def _embed_with_model(rows, *, model_bundle, max_sequence_length: int | None) -> list[np.ndarray]:
    if model_bundle.get("backend") == "esm_package":
        return _embed_with_esm_package(rows, model_bundle=model_bundle, max_sequence_length=max_sequence_length)
    return _embed_with_transformers(rows, model_bundle=model_bundle, max_sequence_length=max_sequence_length)


def _embed_with_esm_package(rows, *, model_bundle, max_sequence_length: int | None) -> list[np.ndarray]:
    torch = model_bundle["torch"]
    model = model_bundle["model"]
    BatchedTensor = model_bundle["BatchedTensor"]
    LogitsConfig = model_bundle["LogitsConfig"]
    sequences = []
    lengths = []
    for row in rows:
        sequence = str(row.protein_sequence)
        if max_sequence_length is not None:
            sequence = sequence[: int(max_sequence_length)]
        sequences.append(sequence)
        lengths.append(len(sequence))
    with torch.no_grad():
        tokens = model._tokenize(sequences)
        output = model.logits(BatchedTensor(sequence=tokens), LogitsConfig(sequence=True, return_embeddings=True))
        hidden = output.embeddings.detach().cpu().numpy()
    embeddings = []
    for idx, length in enumerate(lengths):
        arr = hidden[idx]
        if arr.shape[0] >= length + 2:
            arr = arr[1 : length + 1]
        elif arr.shape[0] > length:
            arr = arr[:length]
        embeddings.append(arr.mean(axis=0).astype(np.float32))
    return embeddings


def _embed_with_transformers(rows, *, model_bundle, max_sequence_length: int | None) -> list[np.ndarray]:
    torch = model_bundle["torch"]
    tokenizer = model_bundle["tokenizer"]
    model = model_bundle["model"]
    resolved_device = model_bundle["device"]
    sequences = [" ".join(str(row.protein_sequence)) for row in rows]
    with torch.no_grad():
        tokenizer_kwargs = {"return_tensors": "pt", "padding": True, "truncation": True}
        if max_sequence_length is not None:
            tokenizer_kwargs["max_length"] = int(max_sequence_length)
        encoded = tokenizer(sequences, **tokenizer_kwargs).to(resolved_device)
        output = model(**encoded)
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None and isinstance(output, tuple):
            hidden = output[0]
        if hidden is None:
            raise RuntimeError("The ESMC model output did not expose `last_hidden_state`.")
        mask = encoded.get("attention_mask")
        if mask is None:
            pooled = hidden.mean(dim=1)
        else:
            mask_f = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
    return [item.detach().cpu().numpy().astype(np.float32) for item in pooled]
