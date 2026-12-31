"""Sparse Tukey summaries with one value sort across all label shuffles."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


def _summarize(ptr, rows, data, codes, sizes):
    n = len(sizes)
    p = len(ptr) - 1
    means = np.zeros((n, p))
    pct = np.zeros((n, p))
    seen = np.zeros(n, np.int64)
    # Descending expression order: the implicit zeros are the tail. The
    # descending 1/4, 1/2, 3/4 positions give ascending Q3, Q2, Q1.
    for j in range(p):
        seen.fill(0)
        vals = np.zeros((n, 3, 2))
        for k in range(ptr[j], ptr[j+1]):
            g = codes[rows[k]]
            rank = seen[g]
            seen[g] += 1
            pct[g, j] += 1.0 / sizes[g]
            if rank < (sizes[g]-1)//4:
                continue
            for b in range(3):
                pos4 = (sizes[g]-1)*(3-b)
                if rank == (pos4+3)//4:
                    vals[g,b,0] = data[k]
                if rank == pos4//4:
                    vals[g,b,1] = data[k]
        for g in range(n):
            for b in range(3):
                a = vals[g,b,0]
                f = ((sizes[g]-1)*(b+1) % 4) * .25
                q = a + f * (vals[g,b,1] - a)
                means[g,j] += q * (2 if b == 1 else 1)
            means[g,j] /= 4
    return means, pct


def prepare(x, labels, groups):
    """Return an immutable index for nonnegative, canonical sparse data."""
    if not sparse.issparse(x) or x.dtype.kind not in 'iuf':
        return None
    if x.data.size and (not np.isfinite(x.data).all() or x.data.min() < 0):
        return None
    codes = pd.Index(groups).get_indexer(labels)
    if codes.min() < 0:
        return None
    sizes = np.bincount(codes, minlength=len(groups))
    if sizes.min() == 0:
        return None
    try:
        from numba import njit
    except ImportError:
        return None
    c = x.astype(np.float64, copy=False).tocsc(copy=True)
    c.sort_indices()
    if not c.has_canonical_format:
        return None
    c.eliminate_zeros()
    for a, b in zip(c.indptr[:-1], c.indptr[1:]):
        order = np.argsort(c.data[a:b])[::-1]
        c.indices[a:b] = c.indices[a:b][order]
        c.data[a:b] = c.data[a:b][order]
    kernel = njit(cache=True, nogil=True)(_summarize)

    def compute(shuffled, names):
        e, f = kernel(c.indptr, c.indices, c.data, shuffled, sizes)
        return (pd.DataFrame(e, index=groups, columns=names),
                pd.DataFrame(f, index=groups, columns=names))
    return codes, compute
