"""Rank receiver cell types conditional on a specified ligand, not a sender."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import _complex_genes
from .database import CellChatDB, normalize_lr_table


def rank_receivers(expression: pd.DataFrame, lr_table, *, relative=True, smoothing=0.1):
    """Score receptor support in an expression table (cell types by genes).

    Use nonnegative, comparable expression units such as equal-donor means
    of counts per million within donor and cell type. Do not use z scores.
    Relative mode averages geometric means of chain availability relative
    to each chain's own mean across types. Smoothing is added on this
    relative scale. Unmeasured and globally silent complexes are excluded
    with explicit counts. A ligand with no usable receptor receives NA.
    The scores rank receivers within one ligand on a fixed panel of types.
    They are neither calibrated probabilities nor evidence of direct action.
    """
    if not isinstance(expression, pd.DataFrame) or expression.empty:
        raise ValueError("Provide a nonempty expression DataFrame.")
    if not expression.index.is_unique or not expression.columns.is_unique:
        raise ValueError("Cell types and gene symbols must each be unique.")
    if not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("smoothing must be finite and nonnegative.")
    values = expression.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Use finite nonnegative expression.")
    names = {str(g): i for i, g in enumerate(expression.columns)}
    lr = lr_table.interactions if isinstance(lr_table, CellChatDB) else normalize_lr_table(lr_table)
    out = []
    for ligand, rows in lr.groupby("ligand", sort=False, observed=True):
        entries = sorted({tuple(sorted(set(_complex_genes(r)))) for r in rows.receptor})
        profiles = []
        missing = silent = 0
        for chains in entries:
            if not chains or not all(g in names for g in chains):
                missing += 1
                continue
            z = values[:, [names[g] for g in chains]]
            means = z.mean(axis=0)
            if np.any(means == 0):
                silent += 1
                continue
            if relative:
                z = z / means + smoothing
            with np.errstate(divide="ignore"):
                profiles.append(np.exp(np.log(z).mean(axis=1)))
        scores = np.full(len(expression), np.nan)
        if profiles:
            scores = np.mean(profiles, axis=0) if relative else np.sum(profiles, axis=0)
        out.append(pd.DataFrame(dict(ligand=ligand, receiver=expression.index,
                                     score=scores, used=len(profiles),
                                     missing=missing, silent=silent)))
    if not out:
        raise ValueError("No ligand entries supplied.")
    result = pd.concat(out, ignore_index=True)
    result["rank"] = result.groupby("ligand", observed=True).score.rank(ascending=False)
    return result
