"""Equal-donor expression summaries for descriptive communication scores."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import sparse

from .analysis import (CCCResult, _get_matrix, _filter_lr_to_genes,
                       _lr_expression_gene_candidates, _subset_matrix_columns,
                       _score_lr_table_vectorized)
from .database import CellChatDB, normalize_lr_table


@dataclass
class DonorSummary:
    """Mean expression and detection, donor-level values and inclusion counts."""
    mean: pd.DataFrame
    detection: pd.DataFrame
    by_donor: pd.DataFrame
    detection_by_donor: pd.DataFrame
    cell_counts: pd.DataFrame
    included: pd.DataFrame
    network: CCCResult


def donor_communication(adata, groupby, donor_key, lr_table, *, expression_scale,
                        min_cells=1, complete=True, cofactor_adjust=False,
                        min_pct=0.0, layer=None, use_raw=False,
                        gene_symbols_key=None, condition=None):
    """Average donors before CellChat-style scoring on a fixed scale.

    Subset to one condition and a fixed cell-type panel first. The condition
    argument only labels the result. Supply nonnegative expression in common
    units, for example log1p counts per 10,000 using full-library totals.
    Each donor gets weight 1/k among k eligible donors in each type. With
    complete=True retain donors eligible for all types. With complete=False
    allow the donor set to differ between types. Excluded types are never
    imputed as zero. Use the cell count and inclusion tables to audit coverage.

    This score is evaluated at the mean expression. It differs from a mean
    of donor-specific communication scores. It does not test differential
    communication. No cell-level P values are produced.
    """
    if (isinstance(expression_scale, (bool, np.bool_)) or not isinstance(
            expression_scale, (int, float, np.integer, np.floating))
            or not np.isfinite(expression_scale) or expression_scale <= 0):
        raise ValueError("expression_scale must be a finite positive number.")
    if isinstance(min_cells, bool) or not isinstance(min_cells, (int, np.integer)) or min_cells < 1:
        raise ValueError("min_cells must be a positive integer.")
    if not 0 <= min_pct <= 1:
        raise ValueError("min_pct must lie in [0,1].")
    if groupby == donor_key or not adata.n_obs or adata.obs[[groupby, donor_key]].isna().any().any():
        raise ValueError("Use distinct donor and cell-type columns with nonmissing observations.")
    if layer is not None and use_raw:
        raise ValueError("Choose either a layer or raw.")
    groups = adata.obs[groupby].astype(str)
    donors = adata.obs[donor_key].astype(str)
    if groups.nunique() != adata.obs[groupby].nunique() or donors.nunique() != adata.obs[donor_key].nunique():
        raise ValueError("Ambiguous group or donor labels after conversion to text.")
    x, names = _get_matrix(adata, layer=layer, use_raw=use_raw, gene_symbols_key=gene_symbols_key)
    lookup = {str(g).upper(): str(g) for g in names}
    if len(lookup) != len(names):
        raise ValueError("Resolve duplicated gene symbols before scoring.")
    lr = lr_table.interactions if isinstance(lr_table, CellChatDB) else normalize_lr_table(lr_table)
    lr = _filter_lr_to_genes(lr, lookup)
    genes = _lr_expression_gene_candidates(lr, lookup, include_cofactors=cofactor_adjust)
    if not genes:
        raise ValueError("No evaluable ligand and receptor genes.")
    x, names = _subset_matrix_columns(x, names, genes)
    if sparse.issparse(x):
        x = x.tocsr(copy=True)
        x.sum_duplicates()
        data = x.data
    else:
        x = np.asarray(x)
        data = x
    if not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("Nonnegative finite input is required.")
    labels = pd.MultiIndex.from_arrays([donors, groups], names=[donor_key, groupby])
    code, strata = labels.factorize(sort=True)
    sizes = np.bincount(code)
    counts = pd.Series(sizes, index=strata).unstack(fill_value=0)
    counts.index.name, counts.columns.name = donor_key, groupby
    ok = counts >= min_cells
    if complete:
        ok.loc[~ok.all(axis=1), :] = False
    if not ok.any(axis=0).all():
        raise ValueError("At least one cell type has no eligible donors. Review the panel and min_cells.")
    use = ok.to_numpy()[counts.index.get_indexer(strata.get_level_values(0)),
                        counts.columns.get_indexer(strata.get_level_values(1))]
    weights = sparse.csr_matrix((1.0 / sizes[code], (code, np.arange(len(code)))),
                                shape=(len(sizes), len(labels)))[use]

    def summarize(mat):
        avg = weights @ mat
        if sparse.issparse(avg):
            avg = avg.toarray()
        table = pd.DataFrame(avg, index=strata[use].set_names([donor_key, groupby]), columns=names)
        return table, table.groupby(level=1).mean()
    indiv, mean = summarize(x)
    det, fraction = summarize(x > 0)
    det, fraction = det.clip(0, 1), fraction.clip(0, 1)
    annotated = _score_lr_table_vectorized(
        lr, mean / float(expression_scale), fraction, list(mean.index), min_pct=min_pct, min_expr=0.,
        gene_lookup=lookup, score_method="cellchat", complex_aggregate="geometric_mean",
        cofactor_adjust=cofactor_adjust)
    annotated["pvalue"] = np.nan
    annotated["qvalue"] = np.nan
    annotated["condition"] = condition or ""
    result = CCCResult(annotated, groupby, list(mean.index), condition=condition, metadata={
        "score_semantics": "expression_only", "aggregate": "equal_donor_mean",
        "expression_scale": float(expression_scale), "donor_key": donor_key,
        "min_pct": float(min_pct), "min_cells": int(min_cells), "complete": bool(complete),
        "cofactor_adjust": bool(cofactor_adjust), "n_permutations": 0,
        "eligible_donors_by_type": ok.sum().to_dict()})
    return DonorSummary(mean, fraction, indiv, det, counts, ok, result)
