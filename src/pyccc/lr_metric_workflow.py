"""Bridge sequence-only pair-metric scores into native CCC inference.

This module is the only place where :mod:`pyccc.lr_metric` outputs are
adapted to the canonical LR table consumed by
:func:`pyccc.analysis.compute_communication`.  It does not modify
``lr_metric.py``, training scripts, analysis code, or plotting code.

Score semantics (rank, not probability):

* ``model_score`` from :class:`ProteinPairRanker` is a sequence-compatibility
  **rank** used as an LR prior.  It is not a biochemical binding probability
  and no LR database lookup is performed at scoring time.  The ``species`` /
  gene columns only identify which cached embeddings to score.
* ``direction_score`` is annotation-direction only.  ``NaN`` is legal when the
  metric head has no direction supervision (``direction_weight=0``).
* V3 additionally preserves ``compatibility_logit``, ``raw_score``, and optional
  localization ``eligibility_score`` / ``candidate_score``. These remain
  separate; this workflow still applies only ``model_score`` by default.
* Downstream, ``prob = expression_score * lr_prior_score(model_score)`` with a
  **single** multiplication performed inside native
  ``compute_communication(..., lr_score_column='model_score')``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from .lr_metric import ProteinPairRanker

__all__ = ["score_metric_candidates", "compute_metric_communication"]

_DEFAULT_PATHWAY = "MLP candidate"
_MODEL_SCORE_COLUMN = "model_score"


def _resolve_ranker(model: ProteinPairRanker | str | Path) -> tuple[ProteinPairRanker, str]:
    """Return ``(ranker, model_name)`` without re-loading when possible."""
    if isinstance(model, ProteinPairRanker):
        ranker = model
        try:
            arch = ranker.config.architecture
        except Exception:  # pragma: no cover - defensive
            arch = "unknown"
        return ranker, f"ProteinPairRanker[{arch}]"
    if isinstance(model, (str, Path)):
        path = Path(model)
        ranker = ProteinPairRanker.load(path)
        return ranker, path.name
    raise TypeError(
        "`model` must be a ProteinPairRanker instance or a joblib path, "
        f"got {type(model).__name__}."
    )


def _feature_encoder_label(ranker: ProteinPairRanker) -> str:
    """Human-readable encoder label that is clearly assignable per row."""
    try:
        arch = ranker.config.architecture
    except Exception:  # pragma: no cover - defensive
        arch = "unknown"
    dim = getattr(ranker, "dimension", "unknown")
    parts = [f"ProteinPairRanker[{arch}]", f"sequence_embedding_dim={dim}"]
    pca = getattr(ranker, "pca", None)
    if pca is not None and hasattr(pca, "n_components_"):
        try:
            parts.append(f"pca={int(pca.n_components_)}")
        except Exception:  # pragma: no cover - defensive
            parts.append("pca=fitted")
    contract = getattr(ranker, "embedding_contract", None)
    if isinstance(contract, dict) and contract:
        keys = ",".join(sorted(str(k) for k in contract))
        parts.append(f"embedding_contract={keys}")
    return ";".join(parts)


def _is_missing_species(value: object) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip() == ""


def _resolve_species(pairs: pd.DataFrame, species: str | None) -> pd.Series:
    """Resolve per-row species, filling missing entries from ``species=``."""
    if "species" in pairs.columns:
        resolved = pairs["species"].copy()
        if species is not None:
            mask = resolved.map(_is_missing_species)
            if mask.any():
                resolved = resolved.copy()
                resolved.loc[mask] = str(species)
        missing = resolved.map(_is_missing_species)
        if missing.any():
            bad = int(missing.sum())
            raise ValueError(
                f"`pairs` has {bad} row(s) with missing/ambiguous `species`; "
                "pass `species=` to fill them, or set a per-row `species` value "
                "that matches the embedding table."
            )
        return resolved.astype(str).str.strip()
    if species is None:
        raise ValueError(
            "`pairs` has no `species` column and no `species=` was provided; "
            "species is required to match rows to the embedding table "
            "(embedding `species`/`gene_id` identities must match exactly)."
        )
    return pd.Series([str(species)] * len(pairs), index=pairs.index, name="species")


def _resolve_gene_series(pairs: pd.DataFrame, *, gene_kind: str) -> pd.Series:
    """Resolve ``ligand_gene``/``receptor_gene`` from gene or CCC columns."""
    gene_col = f"{gene_kind}_gene"
    ccc_col = gene_kind  # "ligand" or "receptor"
    if gene_col in pairs.columns:
        series = pairs[gene_col]
    elif ccc_col in pairs.columns:
        series = pairs[ccc_col]
    else:
        raise ValueError(
            f"`pairs` requires `{gene_col}` (or alias `{ccc_col}`) for {gene_kind} identity."
        )
    if series.map(_is_missing_species).any():
        raise ValueError(f"`pairs` has missing {gene_col}/{ccc_col} identities.")
    return series.astype(str).str.strip()


def _resolve_ccc_series(pairs: pd.DataFrame, *, gene_kind: str, gene_series: pd.Series) -> pd.Series:
    """Resolve canonical CCC ``ligand``/``receptor`` (fall back to gene ids)."""
    ccc_col = gene_kind
    if ccc_col in pairs.columns:
        series = pairs[ccc_col].astype(object)
        # Fill missing CCC labels from gene ids; keep explicit labels otherwise.
        mask = series.map(_is_missing_species)
        if mask.any():
            series = series.copy()
            series.loc[mask] = gene_series.loc[mask].to_numpy()
        return series.astype(str).str.strip()
    return gene_series.astype(str)


def score_metric_candidates(
    pairs: pd.DataFrame,
    embeddings: pd.DataFrame,
    *,
    model: ProteinPairRanker | str | Path,
    species: str | None = None,
    device: str = "cpu",
    batch_size: int = 4096,
) -> pd.DataFrame:
    """Score candidate pairs with a sequence-only :class:`ProteinPairRanker`.

    Parameters
    ----------
    pairs:
        Candidate table with ``species`` + ``ligand_gene``/``receptor_gene``,
        or the CCC aliases ``ligand``/``receptor``.  A missing ``species``
        column (or missing entries) may be filled with ``species=``; remaining
        ambiguity raises a clear ``ValueError``.  Any extra columns are treated
        as opaque identity/metadata and preserved in input row order.
    embeddings:
        Protein embedding table with ``species``, ``gene_id``, ``embedding``
        columns.  Every ``(species, gene)`` referenced by ``pairs`` must exist
        exactly once in this table (checked by the ranker; no fallback).
    model:
        A fitted :class:`ProteinPairRanker` instance (reused directly, avoiding
        repeated loads) or a joblib path understood by
        :meth:`ProteinPairRanker.load`.
    species:
        Species label used only to fill missing ``species`` entries.
    device, batch_size:
        Passed through to :meth:`ProteinPairRanker.predict`.

    Returns
    -------
    DataFrame in **input row order** with canonical CCC columns
    ``ligand``, ``receptor``, ``pathway`` (``'MLP candidate'`` when absent),
    the resolved ``species``/``ligand_gene``/``receptor_gene`` identities, all
    original columns, plus ``model_score``, ``direction_score`` (``NaN`` is
    legal without direction supervision), ``model_name`` and
    ``feature_encoder``. V3 raw logits/scores and optional eligibility/candidate
    scores are also preserved. Named endpoint localization columns, when
    supplied, are passed to the ranker without changing ``model_score``.

    Notes
    -----
    Scores are compatibility **ranks**, not binding probabilities, and no LR
    database lookup is performed.  The same entry point works for any
    architecture, including v3 symmetric residual ensembles, so a ``tree``
    ranker can still be used as a control.
    """
    if not isinstance(pairs, pd.DataFrame):
        raise TypeError("`pairs` must be a pandas DataFrame.")
    if pairs.empty:
        raise ValueError("Candidate pair table is empty.")
    if not isinstance(embeddings, pd.DataFrame):
        raise TypeError("`embeddings` must be a pandas DataFrame.")
    if int(batch_size) < 1:
        raise ValueError("`batch_size` must be at least 1.")

    ranker, model_name = _resolve_ranker(model)
    feature_encoder = _feature_encoder_label(ranker)

    species_series = _resolve_species(pairs, species)
    ligand_gene = _resolve_gene_series(pairs, gene_kind="ligand")
    receptor_gene = _resolve_gene_series(pairs, gene_kind="receptor")
    ligand = _resolve_ccc_series(pairs, gene_kind="ligand", gene_series=ligand_gene)
    receptor = _resolve_ccc_series(pairs, gene_kind="receptor", gene_series=receptor_gene)

    if "pathway" in pairs.columns:
        pathway = pairs["pathway"].astype(object).copy()
        mask = pathway.map(_is_missing_species)
        if mask.any():
            pathway.loc[mask] = _DEFAULT_PATHWAY
        pathway = pathway.astype(str)
    else:
        pathway = pd.Series([_DEFAULT_PATHWAY] * len(pairs), index=pairs.index, name="pathway")

    scorer_input = pd.DataFrame(
        {
            "species": species_series.astype(str).str.strip().to_numpy(),
            "ligand_gene": ligand_gene.astype(str).str.strip().to_numpy(),
            "receptor_gene": receptor_gene.astype(str).str.strip().to_numpy(),
        }
    )
    # Localization is an explicit, separate eligibility channel in v3. Pass
    # only its named endpoint columns; all other input metadata stays opaque.
    localization_columns = (
        "ligand_role_score", "receptor_role_score",
        "ligand_secreted_localization_score", "ligand_surface_localization_score",
        "receptor_surface_localization_score",
    )
    for column in localization_columns:
        if column in pairs:
            scorer_input[column] = pairs[column].to_numpy()
    # Pre-check for a clearer error than a raw KeyError when genes are absent.
    # The ranker itself remains the source of truth for embedding validation
    # (uniqueness, finiteness, dimension, embedding contract).
    try:
        embed_keys = set(
            zip(
                embeddings["species"].astype(str).str.strip(),
                embeddings["gene_id"].astype(str).str.strip(),
            )
        )
    except KeyError:
        embed_keys = set()
    if embed_keys:
        missing: list[str] = []
        for sp, lg, rg in zip(
            scorer_input["species"], scorer_input["ligand_gene"], scorer_input["receptor_gene"]
        ):
            for gene in (lg, rg):
                if (str(sp), str(gene)) not in embed_keys and len(missing) < 5:
                    missing.append(f"({sp!r}, {gene!r})")
        if missing:
            raise ValueError(
                "`pairs` references (species, gene) identities absent from the "
                f"embedding table (e.g. {', '.join(missing)}); species/gene "
                "must match `embeddings` exactly."
            )

    scored = ranker.predict(scorer_input, embeddings, device=device, batch_size=int(batch_size))
    model_scores = pd.to_numeric(scored["model_score"], errors="coerce").to_numpy(dtype=float)
    direction_scores = pd.to_numeric(scored["direction_score"], errors="coerce").to_numpy(dtype=float)

    out = pairs.copy()
    out["species"] = species_series.astype(str).str.strip().to_numpy()
    out["ligand_gene"] = ligand_gene.astype(str).to_numpy()
    out["receptor_gene"] = receptor_gene.astype(str).to_numpy()
    out["ligand"] = ligand.astype(str).to_numpy()
    out["receptor"] = receptor.astype(str).to_numpy()
    out["pathway"] = pathway.astype(str).to_numpy()
    out["model_score"] = model_scores
    out["direction_score"] = direction_scores
    for column in ("compatibility_logit", "raw_score", "eligibility_score", "candidate_score"):
        if column in scored:
            out[column] = scored[column].to_numpy()
    out["model_name"] = str(model_name)
    out["feature_encoder"] = str(feature_encoder)
    out.attrs["metric_score_semantics"] = (
        "model_score is a sequence-compatibility rank, not a biochemical binding "
        "probability; no LR lookup was used at scoring time."
    )
    out.attrs["metric_model_name"] = str(model_name)
    out.attrs["metric_feature_encoder"] = str(feature_encoder)
    return out


def _prepare_metric_lr_table(
    scored_pairs: pd.DataFrame, *, max_pairs: int | None
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Stable-sort by ``model_score``, optionally take top-N, dedup identity."""
    if not isinstance(scored_pairs, pd.DataFrame):
        raise TypeError("`scored_pairs` must be a pandas DataFrame.")
    if scored_pairs.empty:
        raise ValueError("`scored_pairs` is empty.")
    for column in ("ligand", "receptor", _MODEL_SCORE_COLUMN):
        if column not in scored_pairs.columns:
            # Accept gene-level aliases for robustness; pathway is defaulted below.
            if column in ("ligand", "receptor"):
                gene_col = f"{column}_gene"
                if gene_col not in scored_pairs.columns:
                    raise ValueError(
                        f"`scored_pairs` requires `{column}` (or alias `{gene_col}`) "
                        "and `model_score` columns."
                    )
                continue
            raise ValueError(
                f"`scored_pairs` requires `ligand`, `receptor`, and `{_MODEL_SCORE_COLUMN}` columns."
            )

    frame = scored_pairs.copy()
    if "ligand" not in frame.columns:
        frame["ligand"] = frame["ligand_gene"].astype(str)
    if "receptor" not in frame.columns:
        frame["receptor"] = frame["receptor_gene"].astype(str)
    if "pathway" not in frame.columns:
        frame["pathway"] = _DEFAULT_PATHWAY
    else:
        missing_pathway = frame["pathway"].astype(object).map(_is_missing_species)
        if missing_pathway.any():
            frame.loc[missing_pathway, "pathway"] = _DEFAULT_PATHWAY
    frame["ligand"] = frame["ligand"].astype(str).str.strip()
    frame["receptor"] = frame["receptor"].astype(str).str.strip()
    frame["pathway"] = frame["pathway"].astype(str)
    bad = frame["ligand"].eq("") | frame["receptor"].eq("")
    if bad.any():
        raise ValueError("`scored_pairs` has empty ligand/receptor identities.")

    scores = pd.to_numeric(frame[_MODEL_SCORE_COLUMN], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("`model_score` must contain finite values.")
    frame[_MODEL_SCORE_COLUMN] = scores

    n_input = int(len(frame))
    # Stable descending sort keeps input order among ties, then head(topN).
    try:
        ordered = frame.sort_values(
            _MODEL_SCORE_COLUMN, ascending=False, kind="stable", na_position="last"
        )
    except TypeError:  # pragma: no cover - older pandas without kind="stable"
        ordered = frame.sort_values(
            _MODEL_SCORE_COLUMN, ascending=False, kind="mergesort", na_position="last"
        )
    selection: dict[str, object] = {
        "sort": "model_score desc stable",
        "n_input_pairs": n_input,
        "max_pairs": None if max_pairs is None else int(max_pairs),
    }
    if max_pairs is not None:
        if int(max_pairs) < 1:
            raise ValueError("`max_pairs` must be a positive integer or None.")
        ordered = ordered.head(int(max_pairs))
    # Keep the highest-ranked row per CCC identity; input was already sorted.
    deduped = ordered.drop_duplicates(["ligand", "receptor", "pathway"], keep="first")
    selection["n_unique_pairs"] = int(len(deduped))
    selection["n_selected_pairs"] = int(len(ordered))
    selection["dedup"] = "ligand,receptor,pathway keep max model_score"
    return deduped.reset_index(drop=True), selection


def compute_metric_communication(
    adata,
    groupby: str,
    scored_pairs: pd.DataFrame,
    *,
    max_pairs: int | None = None,
    **kwargs,
) -> "CCCResult":
    """Compute CCC for metric-ranked pairs with a single prior multiplication.

    The input table is stable-sorted by ``model_score`` (optional top-N via
    ``max_pairs``), deduplicated on ``(ligand, receptor, pathway)`` keeping the
    highest rank, then passed once to native
    :func:`pyccc.analysis.compute_communication` with
    ``lr_score_column='model_score'``.  Native code retains
    ``expression_score``, ``lr_prior_score``, ``communication_score`` and sets
    ``prob = expression_score * lr_prior_score`` (``communication_score``);
    this wrapper never pre-multiplies, so the prior is applied exactly once.

    Extra ``**kwargs`` (``min_pct``, ``aggregate``, ``score_method``,
    ``n_permutations``, …) are forwarded to native inference; expression
    coverage filtering follows the native implementation.  A conflicting
    ``lr_score_column`` kwarg is rejected.  With the default
    ``n_permutations=0`` no p-values are fabricated: native ``pvalue``/``qvalue``
    remain ``NaN`` with ``inference_status='score_only'``.
    """
    from .analysis import CCCResult, compute_communication
    from .database import CellChatDB

    _ = CCCResult  # re-exported for type checking; actual class from analysis
    if "lr_score_column" in kwargs:
        raise ValueError(
            "Passing `lr_score_column` conflicts with the metric workflow, which "
            "always uses `lr_score_column='model_score'`. Remove it from kwargs."
        )
    lr_table, selection = _prepare_metric_lr_table(scored_pairs, max_pairs=max_pairs)

    # Meaningful resource name for provenance; CellChatDB preserves extra
    # scalar columns (model_score, direction_score, model_name, ...) as
    # per-pair metadata propagated into the interaction rows.
    resource = CellChatDB(lr_table, name="mlp_metric_candidates")
    result = compute_communication(
        adata,
        groupby,
        resource,
        lr_score_column=_MODEL_SCORE_COLUMN,
        **kwargs,
    )

    if "model_name" in lr_table.columns:
        model_names = sorted({str(v) for v in lr_table["model_name"].dropna().astype(str)})
        metric_model = ";".join(model_names) if model_names else "unknown"
    else:
        metric_model = str(scored_pairs.attrs.get("metric_model_name", "unknown"))
    if "feature_encoder" in lr_table.columns:
        encoders = sorted({str(v) for v in lr_table["feature_encoder"].dropna().astype(str)})
        metric_encoder = ";".join(encoders) if encoders else "unknown"
    else:
        metric_encoder = str(scored_pairs.attrs.get("metric_feature_encoder", "unknown"))

    result.metadata["metric_score_semantics"] = (
        "model_score is a sequence-compatibility rank, not a biochemical binding "
        "probability; prob = expression_score * lr_prior_score(model_score) with "
        "a single multiplication performed by native compute_communication."
    )
    result.metadata["metric_lr_score_column"] = _MODEL_SCORE_COLUMN
    result.metadata["metric_model_name"] = metric_model
    result.metadata["metric_feature_encoder"] = metric_encoder
    result.metadata["metric_selection"] = selection
    result.metadata["metric_direction_note"] = (
        "direction_score is annotation-direction only; NaN is legal when the "
        "metric head has no direction supervision."
    )
    return result
