"""Auditable common denominators for CellChat-style comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from .analysis import (_filter_lr_to_genes, _get_matrix,
                       _lr_expression_gene_candidates, _subset_matrix_columns)
from .database import CellChatDB, normalize_lr_table


def audit_expression_scale(samples, lr_table, *, layer=None, use_raw=False,
                           gene_symbols_key=None, cofactor_adjust=False,
                           condition_key=None, condition=None):
    """Return one row per sample, with maximum, driving gene and common divisor.

    Supply a mapping of labels to AnnData objects in the same expression units.
    Only evaluable LR genes (and requested cofactors) contribute. A shared
    divisor is insufficient to fix library-depth or batch differences. Fit it
    once on a reference panel and reuse it to freeze the scale across reruns.
    """
    if not samples or (use_raw and layer is not None):
        raise ValueError("Specify nonempty samples and a single expression source.")
    lr = lr_table.interactions if isinstance(lr_table, CellChatDB) else normalize_lr_table(lr_table)
    rows = []
    reference = None
    for label, adata in samples.items():
        if condition_key is not None and condition is not None:
            adata = adata[adata.obs[condition_key].astype(str).to_numpy() == str(condition)]
        x, names = _get_matrix(adata, layer=layer, use_raw=use_raw, gene_symbols_key=gene_symbols_key)
        lookup = {g.upper(): g for g in names.astype(str)}
        eligible = _filter_lr_to_genes(lr, lookup)
        genes = _lr_expression_gene_candidates(eligible, lookup, include_cofactors=cofactor_adjust)
        if not genes or not adata.n_obs:
            raise ValueError(f"No evaluable LR data for {label!r}.")
        signature = frozenset(g.upper() for g in genes)
        if reference is not None and reference != signature:
            raise ValueError("LR feature sets differ. Harmonize features before fitting a shared scale.")
        reference = signature
        x, names = _subset_matrix_columns(x, names, genes)
        if sparse.issparse(x):
            x = x.tocsr(copy=True)
            x.sum_duplicates()
            values = x.data
        else:
            values = np.asarray(x).ravel()
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Use finite nonnegative expression for the scale audit.")
        maximum = float(values.max(initial=0))
        winner = int(np.argmax(values)) if maximum > 0 else None
        col = None if winner is None else (x.indices[winner] if sparse.issparse(x) else winner % x.shape[1])
        rows.append(dict(sample=label, n_cells=adata.n_obs, n_genes=len(genes),
                         maximum=maximum, max_gene=None if col is None else str(names[col]),
                         n_at_max=int(np.sum(values == maximum)) if maximum else int(np.prod(x.shape))))
    audit = pd.DataFrame(rows).set_index("sample")
    audit["shared_scale"] = audit.maximum.max() or 1.0
    return audit


def rescale_hill_scores(scores, *, source_scale, target_scale, hill=1.0,
                        coreceptor_ratio=1.0, source_multiplier=1.0,
                        target_multiplier=1.0):
    """Transport individual Hill scores from one divisor to another.

    The default is for plain Hill scores computed from homogeneous ligand
    and receptor summaries. Apply this before summing edges. If the scores
    include cofactors or spatial/population weights, supply the ratio of
    target to source coreceptor factors inside the Hill transform and the
    complete outside multipliers at each scale. These cannot be inferred
    from the archived score alone. All arguments are broadcast by position.

    This operation holds the set of edges fixed. It does not recover
    censored scores, refit expression gates, or recalculate P values.
    Refit from cells when the modifiers or source scale are unknown.
    """
    from scipy.special import expit

    p, old, new, n, ratio, w0, w1 = np.broadcast_arrays(*(
        np.asarray(v, dtype=float) for v in (
            scores, source_scale, target_scale, hill,
            coreceptor_ratio, source_multiplier, target_multiplier,
        )
    ))
    if not all(np.isfinite(a).all() for a in (p, old, new, n, ratio, w0, w1)):
        raise ValueError("All score transport inputs must be finite.")
    if any((a <= 0).any() for a in (old, new, n, ratio, w0)) or (w1 < 0).any():
        raise ValueError("Scales, exponent, coreceptor ratio and source multiplier must be positive. "
                         "Target multipliers must be nonnegative.")
    if (p < 0).any() or (p >= w0).any():
        raise ValueError("Each score must lie in [0, source_multiplier). Check for saturation or missing modifiers.")
    with np.errstate(divide="ignore"):
        log_odds = np.log(p) - np.log(w0 - p)
        offset = n * (2 * (np.log(old) - np.log(new)) + np.log(ratio))
    return w1 * expit(log_odds + offset)
