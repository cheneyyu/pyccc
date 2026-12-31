from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import sparse


_STRATEGY_CROSS = "role_expression_cross_product"
_STRATEGY_NEIGHBOR = "embedding_nearest_neighbor"
_STRATEGY_BOTH = f"{_STRATEGY_CROSS};{_STRATEGY_NEIGHBOR}"
_STRATEGY_DTYPE = pd.CategoricalDtype(
    categories=[_STRATEGY_CROSS, _STRATEGY_NEIGHBOR, _STRATEGY_BOTH],
    ordered=False,
)


@dataclass(frozen=True)
class DBFreeCandidateConfig:
    """Validated controls for DB-free ligand-receptor candidate generation."""

    expression_min_fraction: float = 0.02
    ligand_role_min: float = 0.30
    receptor_role_min: float = 0.30
    max_ligands: int = 3000
    max_receptors: int = 3000
    max_candidate_pairs: int = 5_000_000
    nearest_neighbor_pairs: int = 0
    nearest_neighbors_per_ligand: int = 10
    expression_groupby: str | None = None

    def validate(self) -> None:
        for name in ("expression_min_fraction", "ligand_role_min", "receptor_role_min"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"`{name}` must be a finite value in [0, 1].")
        for name in ("max_ligands", "max_receptors", "max_candidate_pairs", "nearest_neighbors_per_ligand"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"`{name}` must be at least 1.")
        if int(self.nearest_neighbor_pairs) < 0:
            raise ValueError("`nearest_neighbor_pairs` must be non-negative.")


def generate_lr_candidates_dbfree(
    adata,
    proteins: pd.DataFrame,
    roles: pd.DataFrame,
    *,
    embeddings: pd.DataFrame | None = None,
    gene_id_key: str | None = None,
    expression_layer: str | None = None,
    expression_use_raw: bool = False,
    expression_groupby: str | None = None,
    expression_min_fraction: float = 0.02,
    ligand_role_min: float = 0.30,
    receptor_role_min: float = 0.30,
    max_ligands: int = 3000,
    max_receptors: int = 3000,
    max_candidate_pairs: int = 5_000_000,
    nearest_neighbor_pairs: int = 0,
    nearest_neighbors_per_ligand: int = 10,
    ligand_candidates: str | Path | Sequence[str] | None = None,
    receptor_candidates: str | Path | Sequence[str] | None = None,
) -> pd.DataFrame:
    """Generate bounded DB-free LR candidates without Python row materialization.

    Candidate rows are built as typed arrays, which keeps peak memory close to
    the returned DataFrame size even for million-pair runs. Optional embedding
    neighbors are always retained up to their requested budget; the remaining
    budget is filled with deterministic role/expression cross-product rows.

    The returned frame stores a compact generation report in
    ``frame.attrs["candidate_generation"]``.
    """

    config = DBFreeCandidateConfig(
        expression_min_fraction=expression_min_fraction,
        ligand_role_min=ligand_role_min,
        receptor_role_min=receptor_role_min,
        max_ligands=max_ligands,
        max_receptors=max_receptors,
        max_candidate_pairs=max_candidate_pairs,
        nearest_neighbor_pairs=nearest_neighbor_pairs,
        nearest_neighbors_per_ligand=nearest_neighbors_per_ligand,
        expression_groupby=expression_groupby,
    )
    config.validate()
    if expression_layer is not None and expression_use_raw:
        raise ValueError("`expression_layer` and `expression_use_raw=True` are mutually exclusive.")
    if config.nearest_neighbor_pairs and embeddings is None:
        raise ValueError("`embeddings` is required when `nearest_neighbor_pairs` is greater than 0.")

    expressed = _expressed_gene_fractions(
        adata,
        gene_id_key=gene_id_key,
        layer=expression_layer,
        use_raw=expression_use_raw,
        groupby=expression_groupby,
    )
    expressed = expressed[expressed["expression_fraction"] >= config.expression_min_fraction]
    role_frame, role_report = _canonical_role_frame(proteins, roles)
    role_frame = role_frame.merge(expressed, on="gene_id", how="inner", validate="one_to_one")

    if ligand_candidates is not None:
        ligands = role_frame[role_frame["gene_id"].isin(_candidate_list(ligand_candidates))].copy()
    else:
        ligands = role_frame[role_frame["ligand_like_score"] >= config.ligand_role_min].copy()
    if receptor_candidates is not None:
        receptors = role_frame[role_frame["gene_id"].isin(_candidate_list(receptor_candidates))].copy()
    else:
        receptors = role_frame[role_frame["receptor_like_score"] >= config.receptor_role_min].copy()

    ligands = _rank_role_candidates(ligands, score="ligand_like_score", limit=config.max_ligands)
    receptors = _rank_role_candidates(receptors, score="receptor_like_score", limit=config.max_receptors)
    if ligands.empty or receptors.empty:
        raise ValueError("No ligand or receptor candidates remain after role/expression filtering.")

    neighbors = _embedding_nearest_neighbor_candidates(
        ligands,
        receptors,
        embeddings,
        top_pairs=min(config.nearest_neighbor_pairs, config.max_candidate_pairs),
        neighbors_per_ligand=config.nearest_neighbors_per_ligand,
    )
    cross_pool = _cross_product_candidates(
        ligands,
        receptors,
        limit=config.max_candidate_pairs,
    )
    candidates = _combine_candidate_frames(
        cross_pool,
        neighbors,
        limit=config.max_candidate_pairs,
    )
    if candidates.empty:
        raise ValueError("Candidate generation produced no non-self LR pairs.")

    combined_count = int(candidates["candidate_strategy"].astype(str).str.contains(_STRATEGY_NEIGHBOR, regex=False).sum())
    report = {
        **asdict(config),
        **role_report,
        "expression_source": "raw.X" if expression_use_raw else f"layers[{expression_layer}]" if expression_layer else "X",
        "expression_groupby": expression_groupby or "",
        "expression_fraction_mode": "max_within_group" if expression_groupby else "global",
        "n_expression_genes": int(len(expressed)),
        "n_ligand_candidates": int(len(ligands)),
        "n_receptor_candidates": int(len(receptors)),
        "n_cross_product_candidates": int(len(candidates)),
        "n_nearest_neighbor_candidates": combined_count,
        "n_candidates": int(len(candidates)),
        "candidate_budget_utilization": float(len(candidates) / config.max_candidate_pairs),
    }
    candidates.attrs["candidate_generation"] = report
    return candidates


def _canonical_role_frame(proteins: pd.DataFrame, roles: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    protein_required = {"gene_id", "protein_id"}
    role_required = {"gene_id", "protein_id", "ligand_like_score", "receptor_like_score"}
    missing_proteins = sorted(protein_required - set(proteins.columns))
    missing_roles = sorted(role_required - set(roles.columns))
    if missing_proteins:
        raise ValueError(f"Protein table is missing required columns: {missing_proteins}")
    if missing_roles:
        raise ValueError(f"Role table is missing required columns: {missing_roles}")

    protein_keys = proteins[["gene_id", "protein_id"]].copy()
    role_frame = roles.copy()
    for frame in (protein_keys, role_frame):
        frame["gene_id"] = frame["gene_id"].astype(str)
        frame["protein_id"] = frame["protein_id"].astype(str)
    protein_keys = protein_keys.drop_duplicates()
    role_frame = role_frame.merge(protein_keys, on=["gene_id", "protein_id"], how="inner", validate="many_to_one")

    score_columns = (
        "ligand_like_score",
        "receptor_like_score",
        "secreted_like_score",
        "membrane_like_score",
        "ecm_like_score",
        "out_of_domain_score",
    )
    defaults = {
        "secreted_like_score": "ligand_like_score",
        "membrane_like_score": "receptor_like_score",
        "ecm_like_score": None,
        "out_of_domain_score": None,
    }
    for column in score_columns:
        if column not in role_frame:
            source = defaults.get(column)
            role_frame[column] = role_frame[source] if source else 0.0
        role_frame[column] = pd.to_numeric(role_frame[column], errors="coerce")
    required_finite = role_frame[["ligand_like_score", "receptor_like_score"]].notna().all(axis=1)
    role_frame = role_frame.loc[required_finite].copy()
    for column in score_columns:
        role_frame[column] = role_frame[column].fillna(0.0).clip(0.0, 1.0)

    before = len(role_frame)
    role_frame = role_frame.groupby("gene_id", sort=False, as_index=False)[list(score_columns)].max()
    return role_frame, {
        "n_role_protein_rows": int(before),
        "n_role_genes": int(len(role_frame)),
        "n_duplicate_role_gene_rows_collapsed": int(before - len(role_frame)),
    }


def _rank_role_candidates(frame: pd.DataFrame, *, score: str, limit: int) -> pd.DataFrame:
    return (
        frame.sort_values(
            [score, "expression_fraction", "gene_id"],
            ascending=[False, False, True],
            kind="mergesort",
        )
        .head(int(limit))
        .reset_index(drop=True)
    )


def _cross_product_candidates(ligands: pd.DataFrame, receptors: pd.DataFrame, *, limit: int) -> pd.DataFrame:
    if limit <= 0 or ligands.empty or receptors.empty:
        return _empty_candidate_frame(include_cosine=False)

    ligand_genes = ligands["gene_id"].astype(str).to_numpy()
    receptor_genes = receptors["gene_id"].astype(str).to_numpy()
    self_overlap = len(set(ligand_genes) & set(receptor_genes))
    pool_limit = min(len(ligands) * len(receptors), int(limit) + self_overlap)
    base, remainder = divmod(pool_limit, len(ligands))
    counts = np.full(len(ligands), min(base, len(receptors)), dtype=np.int64)
    if base < len(receptors) and remainder:
        counts[: min(remainder, len(ligands))] += 1
    ligand_index = np.repeat(np.arange(len(ligands), dtype=np.int64), counts)
    receptor_index = np.concatenate([np.arange(count, dtype=np.int64) for count in counts if count])
    frame = _candidate_frame_from_indices(
        ligands,
        receptors,
        ligand_index,
        receptor_index,
        strategy=_STRATEGY_CROSS,
    )
    frame = frame[frame["ligand_gene"].to_numpy() != frame["receptor_gene"].to_numpy()]
    return frame.head(int(limit)).reset_index(drop=True)


def _embedding_nearest_neighbor_candidates(
    ligands: pd.DataFrame,
    receptors: pd.DataFrame,
    embeddings: pd.DataFrame | None,
    *,
    top_pairs: int,
    neighbors_per_ligand: int,
    block_size: int = 256,
) -> pd.DataFrame:
    if embeddings is None or top_pairs <= 0:
        return _empty_candidate_frame(include_cosine=True)
    _validate_embedding_table(embeddings)
    lookup = {str(row.gene_id): np.asarray(row.embedding, dtype=np.float32) for row in embeddings.itertuples(index=False)}
    ligands = ligands[ligands["gene_id"].astype(str).isin(lookup)].reset_index(drop=True)
    receptors = receptors[receptors["gene_id"].astype(str).isin(lookup)].reset_index(drop=True)
    if ligands.empty or receptors.empty:
        raise ValueError("Embedding nearest-neighbor candidate generation found no ligand/receptor embeddings.")

    receptor_vectors = _l2_normalize(
        np.vstack([lookup[gene] for gene in receptors["gene_id"].astype(str)]).astype(np.float32)
    )
    k = min(int(neighbors_per_ligand), len(receptors))
    ligand_indices: list[np.ndarray] = []
    receptor_indices: list[np.ndarray] = []
    cosine_values: list[np.ndarray] = []
    for start in range(0, len(ligands), block_size):
        stop = min(start + block_size, len(ligands))
        block = ligands.iloc[start:stop]
        ligand_vectors = _l2_normalize(
            np.vstack([lookup[gene] for gene in block["gene_id"].astype(str)]).astype(np.float32)
        )
        cosine = ligand_vectors @ receptor_vectors.T
        if k == len(receptors):
            top_index = np.broadcast_to(np.arange(k, dtype=np.int64), (len(block), k)).copy()
        else:
            top_index = np.argpartition(-cosine, kth=k - 1, axis=1)[:, :k]
        top_scores = np.take_along_axis(cosine, top_index, axis=1)
        local_order = np.argsort(-top_scores, axis=1, kind="stable")
        top_index = np.take_along_axis(top_index, local_order, axis=1)
        top_scores = np.take_along_axis(top_scores, local_order, axis=1)
        ligand_index = np.repeat(np.arange(start, stop, dtype=np.int64), k)
        receptor_index = top_index.reshape(-1).astype(np.int64, copy=False)
        scores = top_scores.reshape(-1).astype(np.float32, copy=False)
        keep = (
            ligands["gene_id"].astype(str).to_numpy()[ligand_index]
            != receptors["gene_id"].astype(str).to_numpy()[receptor_index]
        )
        ligand_indices.append(ligand_index[keep])
        receptor_indices.append(receptor_index[keep])
        cosine_values.append(scores[keep])

    ligand_index = np.concatenate(ligand_indices) if ligand_indices else np.empty(0, dtype=np.int64)
    receptor_index = np.concatenate(receptor_indices) if receptor_indices else np.empty(0, dtype=np.int64)
    cosine = np.concatenate(cosine_values) if cosine_values else np.empty(0, dtype=np.float32)
    if len(cosine) > top_pairs:
        order = np.argsort(-cosine, kind="stable")[: int(top_pairs)]
        ligand_index = ligand_index[order]
        receptor_index = receptor_index[order]
        cosine = cosine[order]
    frame = _candidate_frame_from_indices(
        ligands,
        receptors,
        ligand_index,
        receptor_index,
        strategy=_STRATEGY_NEIGHBOR,
        embedding_cosine=cosine,
    )
    return frame.drop_duplicates(["ligand_gene", "receptor_gene"], keep="first").reset_index(drop=True)


def _candidate_frame_from_indices(
    ligands: pd.DataFrame,
    receptors: pd.DataFrame,
    ligand_index: np.ndarray,
    receptor_index: np.ndarray,
    *,
    strategy: str,
    embedding_cosine: np.ndarray | None = None,
) -> pd.DataFrame:
    def ligand_values(column: str, fallback: str | float) -> np.ndarray:
        values = ligands[column] if column in ligands else ligands[fallback] if isinstance(fallback, str) else fallback
        if np.isscalar(values):
            return np.full(len(ligand_index), values, dtype=np.float32)
        return pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)[ligand_index]

    def receptor_values(column: str, fallback: str | float) -> np.ndarray:
        values = receptors[column] if column in receptors else receptors[fallback] if isinstance(fallback, str) else fallback
        if np.isscalar(values):
            return np.full(len(receptor_index), values, dtype=np.float32)
        return pd.to_numeric(values, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)[receptor_index]

    frame = pd.DataFrame(
        {
            "ligand_gene": ligands["gene_id"].astype(str).to_numpy()[ligand_index],
            "receptor_gene": receptors["gene_id"].astype(str).to_numpy()[receptor_index],
            "ligand_role_score": ligand_values("ligand_like_score", 0.0),
            "receptor_role_score": receptor_values("receptor_like_score", 0.0),
            "ligand_secreted_like_score": ligand_values("secreted_like_score", "ligand_like_score"),
            "ligand_membrane_like_score": ligand_values("membrane_like_score", 0.0),
            "receptor_secreted_like_score": receptor_values("secreted_like_score", 0.0),
            "receptor_membrane_like_score": receptor_values("membrane_like_score", "receptor_like_score"),
            "ligand_expression_fraction": ligand_values("expression_fraction", 0.0),
            "receptor_expression_fraction": receptor_values("expression_fraction", 0.0),
            "ligand_expression_global_fraction": ligand_values("expression_global_fraction", "expression_fraction"),
            "receptor_expression_global_fraction": receptor_values("expression_global_fraction", "expression_fraction"),
            "ligand_expression_group_max_fraction": ligand_values("expression_group_max_fraction", "expression_fraction"),
            "receptor_expression_group_max_fraction": receptor_values("expression_group_max_fraction", "expression_fraction"),
            "candidate_strategy": pd.Series([strategy] * len(ligand_index), dtype=_STRATEGY_DTYPE),
        }
    )
    if embedding_cosine is not None:
        frame["embedding_cosine"] = np.asarray(embedding_cosine, dtype=np.float32)
    return frame


def _combine_candidate_frames(cross: pd.DataFrame, neighbors: pd.DataFrame, *, limit: int) -> pd.DataFrame:
    if neighbors.empty:
        return cross.head(int(limit)).reset_index(drop=True)
    neighbors = neighbors.head(int(limit)).copy()
    neighbors["candidate_strategy"] = pd.Series([_STRATEGY_BOTH] * len(neighbors), dtype=_STRATEGY_DTYPE)
    neighbor_index = pd.MultiIndex.from_frame(neighbors[["ligand_gene", "receptor_gene"]])
    if cross.empty:
        return neighbors.reset_index(drop=True)
    cross_index = pd.MultiIndex.from_frame(cross[["ligand_gene", "receptor_gene"]])
    cross = cross.loc[~cross_index.isin(neighbor_index)]
    cross = cross.head(max(0, int(limit) - len(neighbors)))
    if "embedding_cosine" not in cross:
        cross = cross.copy()
        cross["embedding_cosine"] = np.float32(np.nan)
    out = pd.concat([cross, neighbors], ignore_index=True)
    out["candidate_strategy"] = out["candidate_strategy"].astype(_STRATEGY_DTYPE)
    return out.head(int(limit)).reset_index(drop=True)


def _expressed_gene_fractions(
    adata,
    *,
    gene_id_key: str | None,
    layer: str | None,
    use_raw: bool,
    groupby: str | None,
) -> pd.DataFrame:
    if use_raw:
        if adata.raw is None:
            raise ValueError("`expression_use_raw=True` requires `adata.raw`.")
        x = adata.raw.X
        var = adata.raw.var
        var_names = adata.raw.var_names
    else:
        if layer is not None:
            if layer not in adata.layers:
                raise KeyError(f"Expression layer `{layer}` is not present in `adata.layers`.")
            x = adata.layers[layer]
        else:
            x = adata.X
        var = adata.var
        var_names = adata.var_names
    if x.shape[0] == 0:
        raise ValueError("Expression matrix contains no observations.")
    if groupby is not None and groupby not in adata.obs:
        raise KeyError(f"Expression grouping column `{groupby}` is not present in `adata.obs`.")
    if gene_id_key is None:
        genes = pd.Index(var_names.astype(str))
    else:
        if gene_id_key not in var:
            raise KeyError(f"Gene identifier column `{gene_id_key}` is not present in the selected expression var table.")
        genes = pd.Index(var[gene_id_key].astype(str))
    presence, unique_genes = _gene_presence_matrix(x, genes)
    global_fraction = _presence_mean(presence)
    if groupby is None:
        group_max_fraction = global_fraction.copy()
    else:
        labels = adata.obs[groupby].astype(str).to_numpy()
        group_values = []
        for label in pd.Index(labels).unique():
            mask = labels == str(label)
            if mask.any():
                group_values.append(_presence_mean(presence[mask]))
        group_max_fraction = np.max(np.vstack(group_values), axis=0) if group_values else global_fraction.copy()
    selected_fraction = group_max_fraction if groupby is not None else global_fraction
    return pd.DataFrame(
        {
            "gene_id": unique_genes.astype(str),
            "expression_fraction": selected_fraction.astype(float),
            "expression_global_fraction": global_fraction.astype(float),
            "expression_group_max_fraction": group_max_fraction.astype(float),
        }
    )


def _gene_presence_matrix(x, genes: pd.Index):
    presence = (x > 0).astype(np.int8) if sparse.issparse(x) else (np.asarray(x) > 0)
    if genes.is_unique:
        return (presence.tocsr() if sparse.issparse(presence) else presence), genes
    codes, unique_genes = pd.factorize(genes, sort=False)
    if sparse.issparse(presence):
        mapping = sparse.csr_matrix(
            (np.ones(len(codes), dtype=np.int8), (np.arange(len(codes)), codes)),
            shape=(len(codes), len(unique_genes)),
        )
        return ((presence.tocsr() @ mapping) > 0).astype(np.int8), pd.Index(unique_genes)
    grouped = np.zeros((presence.shape[0], len(unique_genes)), dtype=bool)
    for code in range(len(unique_genes)):
        grouped[:, code] = presence[:, codes == code].any(axis=1)
    return grouped, pd.Index(unique_genes)


def _presence_mean(presence) -> np.ndarray:
    if sparse.issparse(presence):
        return np.asarray(presence.mean(axis=0)).ravel().astype(float)
    return np.asarray(presence, dtype=float).mean(axis=0)


def _validate_embedding_table(embeddings: pd.DataFrame) -> None:
    missing = sorted({"gene_id", "embedding"} - set(embeddings.columns))
    if missing:
        raise ValueError(f"Embedding table is missing required columns: {missing}")
    duplicated = embeddings["gene_id"].astype(str).duplicated(keep=False)
    if duplicated.any():
        shown = ", ".join(embeddings.loc[duplicated, "gene_id"].astype(str).drop_duplicates().head(5))
        raise ValueError(f"Embedding gene IDs must be unique for target-species prediction; duplicates include: {shown}")
    dimensions = {np.asarray(value).shape for value in embeddings["embedding"]}
    if len(dimensions) != 1 or not dimensions or len(next(iter(dimensions))) != 1:
        raise ValueError("All embeddings must be finite one-dimensional vectors with the same shape.")
    if any(not np.isfinite(np.asarray(value, dtype=float)).all() for value in embeddings["embedding"]):
        raise ValueError("Embedding table contains non-finite values.")


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    denominator = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, denominator, out=np.zeros_like(x, dtype=np.float32), where=denominator > 0)


def _empty_candidate_frame(*, include_cosine: bool) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {
        "ligand_gene": pd.Series(dtype=str),
        "receptor_gene": pd.Series(dtype=str),
        "ligand_role_score": pd.Series(dtype=np.float32),
        "receptor_role_score": pd.Series(dtype=np.float32),
        "ligand_secreted_like_score": pd.Series(dtype=np.float32),
        "ligand_membrane_like_score": pd.Series(dtype=np.float32),
        "receptor_secreted_like_score": pd.Series(dtype=np.float32),
        "receptor_membrane_like_score": pd.Series(dtype=np.float32),
        "ligand_expression_fraction": pd.Series(dtype=np.float32),
        "receptor_expression_fraction": pd.Series(dtype=np.float32),
        "ligand_expression_global_fraction": pd.Series(dtype=np.float32),
        "receptor_expression_global_fraction": pd.Series(dtype=np.float32),
        "ligand_expression_group_max_fraction": pd.Series(dtype=np.float32),
        "receptor_expression_group_max_fraction": pd.Series(dtype=np.float32),
        "candidate_strategy": pd.Series(dtype=_STRATEGY_DTYPE),
    }
    if include_cosine:
        columns["embedding_cosine"] = pd.Series(dtype=np.float32)
    return pd.DataFrame(columns)


def _candidate_list(value: str | Path | Sequence[str]) -> set[str]:
    if isinstance(value, Path):
        if not value.exists():
            raise FileNotFoundError(f"Candidate ID file does not exist: {value}")
        return {line.strip() for line in value.read_text(encoding="utf-8").splitlines() if line.strip()}
    if isinstance(value, str) and Path(value).exists():
        return {line.strip() for line in Path(value).read_text(encoding="utf-8").splitlines() if line.strip()}
    if isinstance(value, str):
        return {value}
    return {str(item) for item in value}
