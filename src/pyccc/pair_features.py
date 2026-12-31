from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Sequence

import numpy as np
import pandas as pd


@dataclass
class LRPairFeatures:
    """Feature matrix plus pair metadata for LR pair ranking."""

    pairs: pd.DataFrame
    X: np.ndarray
    feature_names: list[str]
    encoder: str
    pca_model: object | None = None


def make_lr_pair_features(
    pairs: pd.DataFrame,
    embeddings: pd.DataFrame,
    *,
    encoder: str = "pca128_absdiff_hadamard_v1",
    pca_model: object | None = None,
    fit_pca: bool = False,
    pca_components: int = 128,
) -> LRPairFeatures:
    """Build deterministic two-vector LR pair features from protein embeddings."""

    if encoder != "pca128_absdiff_hadamard_v1":
        raise ValueError("Only `pca128_absdiff_hadamard_v1` is supported.")
    pair_frame = _canonical_pair_columns(pairs)
    key_mode = _embedding_key_mode(pair_frame, embeddings)
    emb_lookup = _embedding_lookup(embeddings, key_mode=key_mode)
    ligand_keys = _pair_embedding_keys(pair_frame, role="ligand", key_mode=key_mode)
    receptor_keys = _pair_embedding_keys(pair_frame, role="receptor", key_mode=key_mode)
    ligand = _stack_embeddings(ligand_keys, emb_lookup, role="ligand")
    receptor = _stack_embeddings(receptor_keys, emb_lookup, role="receptor")
    pca_fit_matrix = None
    if fit_pca and pca_model is None:
        # Fit on each training-fold endpoint once. Repeating an embedding for
        # every incident pair would let high-degree proteins dominate the
        # representation and makes strict outer-fold evaluation needlessly
        # expensive.
        unique_endpoint_keys = list(dict.fromkeys([*ligand_keys, *receptor_keys]))
        pca_fit_matrix = np.vstack([emb_lookup[key] for key in unique_endpoint_keys]).astype(np.float32)
    ligand_z, receptor_z, pca_model = _maybe_pca(
        ligand,
        receptor,
        pca_model=pca_model,
        fit_pca=fit_pca,
        n_components=pca_components,
        fit_matrix=pca_fit_matrix,
    )
    cosine = _cosine(ligand_z, receptor_z)[:, None]
    euclidean = np.linalg.norm(ligand_z - receptor_z, axis=1)[:, None]
    ligand_length = _length_feature(pair_frame, embeddings, ligand_keys, prefix="ligand", key_mode=key_mode)[:, None]
    receptor_length = _length_feature(pair_frame, embeddings, receptor_keys, prefix="receptor", key_mode=key_mode)[:, None]
    ligand_role = pd.to_numeric(pair_frame.get("ligand_role_score", pd.Series([0.0] * len(pair_frame))), errors="coerce").fillna(0.0).to_numpy()[:, None]
    receptor_role = pd.to_numeric(pair_frame.get("receptor_role_score", pd.Series([0.0] * len(pair_frame))), errors="coerce").fillna(0.0).to_numpy()[:, None]
    blocks = [
        ligand_z,
        receptor_z,
        np.abs(ligand_z - receptor_z),
        ligand_z * receptor_z,
        cosine,
        euclidean,
        ligand_length,
        receptor_length,
        ligand_role,
        receptor_role,
    ]
    X = np.hstack(blocks).astype(np.float32)
    feature_names = (
        [f"ligand_z_{i}" for i in range(ligand_z.shape[1])]
        + [f"receptor_z_{i}" for i in range(receptor_z.shape[1])]
        + [f"absdiff_z_{i}" for i in range(ligand_z.shape[1])]
        + [f"hadamard_z_{i}" for i in range(ligand_z.shape[1])]
        + ["cosine", "euclidean", "ligand_length_log1p", "receptor_length_log1p", "ligand_role_score", "receptor_role_score"]
    )
    return LRPairFeatures(pair_frame.reset_index(drop=True), X, feature_names, encoder, pca_model=pca_model)


def _canonical_pair_columns(pairs: pd.DataFrame) -> pd.DataFrame:
    out = pairs.copy()
    aliases = {
        "ligand_gene": ("ligand_gene", "ligand"),
        "receptor_gene": ("receptor_gene", "receptor"),
    }
    for canonical, names in aliases.items():
        if canonical not in out.columns:
            for name in names:
                if name in out.columns:
                    out[canonical] = out[name]
                    break
    missing = [col for col in ("ligand_gene", "receptor_gene") if col not in out.columns]
    if missing:
        raise ValueError(f"Pair table is missing required columns: {missing}")
    out["ligand_gene"] = out["ligand_gene"].astype(str)
    out["receptor_gene"] = out["receptor_gene"].astype(str)
    return out


def _embedding_key_mode(pairs: pd.DataFrame, embeddings: pd.DataFrame) -> str:
    pair_has_species = "species" in pairs.columns or {"ligand_species", "receptor_species"}.issubset(pairs.columns)
    if "species" in embeddings.columns and pair_has_species:
        return "species_gene"
    duplicated = embeddings["gene_id"].astype(str).duplicated(keep=False) if "gene_id" in embeddings else pd.Series(dtype=bool)
    if duplicated.any():
        shown = ", ".join(embeddings.loc[duplicated, "gene_id"].astype(str).drop_duplicates().head(5))
        raise ValueError(
            "Embedding `gene_id` values are ambiguous without a pair-level species key; "
            f"duplicates include: {shown}. Add `species` to both tables."
        )
    return "gene"


def _embedding_lookup(embeddings: pd.DataFrame, *, key_mode: str) -> dict[Hashable, np.ndarray]:
    missing = [col for col in ("gene_id", "embedding") if col not in embeddings.columns]
    if missing:
        raise ValueError(f"Embedding table is missing required columns: {missing}")
    if key_mode == "species_gene" and "species" not in embeddings:
        raise ValueError("Species-scoped embedding lookup requires an embedding `species` column.")
    keys: list[Hashable]
    if key_mode == "species_gene":
        keys = list(zip(embeddings["species"].astype(str), embeddings["gene_id"].astype(str), strict=True))
    else:
        keys = embeddings["gene_id"].astype(str).tolist()
    duplicated = pd.Index(keys).duplicated(keep=False)
    if duplicated.any():
        shown = ", ".join(map(str, pd.Index(keys)[duplicated].unique()[:5]))
        raise ValueError(f"Embedding identity keys must be unique; duplicates include: {shown}")
    values = [np.asarray(value, dtype=np.float32) for value in embeddings["embedding"]]
    shapes = {value.shape for value in values}
    if len(shapes) != 1 or not shapes or len(next(iter(shapes))) != 1:
        raise ValueError("All embedding vectors must be one-dimensional and have the same size.")
    if any(not np.isfinite(value).all() for value in values):
        raise ValueError("Embedding table contains non-finite values.")
    return dict(zip(keys, values, strict=True))


def _pair_embedding_keys(pairs: pd.DataFrame, *, role: str, key_mode: str) -> list[Hashable]:
    genes = pairs[f"{role}_gene"].astype(str)
    if key_mode == "gene":
        return genes.tolist()
    species_column = f"{role}_species" if f"{role}_species" in pairs else "species"
    if species_column not in pairs:
        raise ValueError(f"Species-scoped embeddings require `{species_column}` in the pair table.")
    return list(zip(pairs[species_column].astype(str), genes, strict=True))


def _stack_embeddings(keys: Sequence[Hashable], lookup: dict[Hashable, np.ndarray], *, role: str) -> np.ndarray:
    missing = [key for key in keys if key not in lookup]
    if missing:
        shown = ", ".join(map(str, missing[:5]))
        raise ValueError(f"Missing {role} embeddings for {len(missing)} identities: {shown}")
    return np.vstack([lookup[key] for key in keys]).astype(np.float32)


def _maybe_pca(
    ligand: np.ndarray,
    receptor: np.ndarray,
    *,
    pca_model: object | None,
    fit_pca: bool,
    n_components: int,
    fit_matrix: np.ndarray | None,
):
    if ligand.shape[1] <= n_components and pca_model is None:
        return ligand, receptor, None
    if pca_model is None:
        if not fit_pca:
            return ligand[:, :n_components], receptor[:, :n_components], None
        from sklearn.decomposition import PCA

        training_values = np.asarray(fit_matrix, dtype=np.float32) if fit_matrix is not None else np.vstack([ligand, receptor])
        n = min(n_components, ligand.shape[1], max(1, training_values.shape[0] - 1))
        pca_model = PCA(n_components=n, random_state=0)
        pca_model.fit(training_values)
    return pca_model.transform(ligand).astype(np.float32), pca_model.transform(receptor).astype(np.float32), pca_model


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(axis=1), denom, out=np.zeros(len(a), dtype=np.float32), where=denom > 0)


def _length_feature(
    pairs: pd.DataFrame,
    embeddings: pd.DataFrame,
    keys: Sequence[Hashable],
    *,
    prefix: str,
    key_mode: str,
) -> np.ndarray:
    col = f"{prefix}_length"
    if col in pairs.columns:
        return np.log1p(pairs[col].astype(float).to_numpy())
    if "sequence_length" in embeddings.columns:
        if key_mode == "species_gene":
            identity = list(zip(embeddings["species"].astype(str), embeddings["gene_id"].astype(str), strict=True))
        else:
            identity = embeddings["gene_id"].astype(str).tolist()
        lookup = dict(zip(identity, pd.to_numeric(embeddings["sequence_length"], errors="coerce").fillna(0.0), strict=True))
        return np.log1p(np.asarray([lookup.get(key, 0.0) for key in keys], dtype=float))
    return np.zeros(len(pairs), dtype=float)
