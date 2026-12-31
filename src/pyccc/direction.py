"""Bounds for a change of units in a matched pair of CellChat-style scores."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

_COUNTS = ("co_A_n", "co_I_n", "agonist_n", "antagonist_n")
_EPS = 1.e-10


def _limits(p, r, ca, ci, ag, ant, h, k, sender=1., receiver=1.):
    """Bound p at divisor r times its original one. Counts may be conservative."""
    z = 1 / r
    a = (1 + z * receiver) / (1 + receiver)
    t = z ** h

    def outer(cap):
        # Bound each external modifier at one endpoint of the edge.
        y_max = np.power(cap / k, h)
        u_max = (1 + 2 * y_max) / (1 + y_max)
        y = np.minimum(y_max, 1 / np.sqrt(2 * t))
        agonist = ((1 + 2 * t * y) * (1 + y)) / ((1 + t * y) * (1 + 2 * y))
        antagonist = (1 + y_max) / (1 + t * y_max)
        return u_max, 1 + y_max, agonist, antagonist

    us, vs, gs, bs = outer(sender)
    ur, vr, gr, br = outer(receiver)
    # Apply both endpoint factors, including repeated factors for a self-edge.
    h_min = p / (us * ur) ** ag
    log_peak = np.log(sender) + np.log(receiver) + ca * np.log1p(receiver)
    h_max = np.minimum(p * (vs * vr) ** ant, expit(h * (log_peak - np.log(k))))
    if np.any(h_min > h_max * (1 + 1e-11)) or np.any(h_min >= 1):
        raise ValueError("Scores incompatible with Hill settings or modifier counts.")
    h_max = np.maximum(h_min, h_max)
    k_min = (z * z * a ** ca) ** h
    k_max = (z * z / a ** ci) ** h

    def update(mult, old):
        return mult / ((1 - old) + mult * old)

    # The derivative of new H / old H changes sign at a unit odds multiplier.
    lo = p * (gs * gr) ** ag * update(k_min, np.where(k_min <= 1, h_min, h_max))
    hi = p * (bs * br) ** ant * update(k_max, np.where(k_max <= 1, h_max, h_min))
    if not np.all(np.isfinite(lo) & np.isfinite(hi) & (lo > 0) & (hi >= lo * (1 - 1e-11))):
        raise ValueError("Bounds are outside the supported numerical range.")
    return lo, np.maximum(lo, hi)


def audit_hill_direction(rows: pd.DataFrame, *, hill=1.0, kh=0.5,
                         summary_caps=None) -> pd.DataFrame:
    """Screen matched positive edges for reversal at the larger original divisor.

    Supply a table with score_low and score_high (ordered by their *divisors*),
    ratio (larger divisor divided by smaller), and co_A_n, co_I_n, agonist_n,
    antagonist_n. Give nonnegative integer counts of genes per modifier class,
    counted once even for the two outer classes. Conservative upper counts
    covering both arms are valid. Use zero only for an absent modifier class.

    Optional summary_caps names two columns of normalized summary upper
    bounds (sender, receiver) in the smaller-divisor arm. Every relevant
    gene including modifiers must obey them. A single column may be named
    twice for a condition-wide bound. Omit to use one at both endpoints.

    Requires unrounded, positive scores with the same positive Hill parameters
    for the signal and outer factors, homogeneous group summaries, original
    normalized expression in [0, 1], and fixed gates. Do not use with population
    weights, spatial weights, pathway totals or unmodelled factors.

    Returns a copy with bounds on the first score and decision (same, reverse,
    unresolved). The second score stays fixed. For plain edges the log2
    critical divisor ratio also identifies the boundary for any common
    divisor. Ties within 1e-10 in log2 score ratio are unresolved. These
    numerical checks do not estimate sampling uncertainty or significance.
    """
    if not isinstance(rows, pd.DataFrame) or not rows.columns.is_unique:
        raise ValueError("Supply a DataFrame with distinct columns.")
    required = ["score_low", "score_high", "ratio", *_COUNTS]
    missing = [key for key in required if key not in rows]
    if missing:
        raise ValueError(f"Missing direction audit fields {missing}")
    if not np.isscalar(hill) or not np.isscalar(kh):
        raise ValueError("Use one common pair of Hill parameters.")
    h, k = float(hill), float(kh)
    p, q, r, *counts = rows[required].to_numpy(dtype=float, na_value=np.nan).T
    if (not np.isfinite([h, k]).all() or min(h, k) <= 0 or
            not np.all(np.isfinite([p, q, r])) or np.any((p <= 0) | (q <= 0) | (r < 1))):
        raise ValueError("Use finite positive scores and Hill parameters, with ratio >= 1.")
    if any(not np.all(np.isfinite(v) & (v >= 0) & (v == np.floor(v))) for v in counts):
        raise ValueError("Modifier counts must be nonnegative integers.")
    caps = ()
    if summary_caps is not None:
        if (not isinstance(summary_caps, (tuple, list)) or len(summary_caps) != 2 or
                any(not isinstance(c, str) or c not in rows for c in summary_caps)):
            raise ValueError("summary_caps must name two columns (sender, receiver).")
        caps = tuple(rows[c].to_numpy(dtype=float, na_value=np.nan) for c in summary_caps)
        if any(not np.all(np.isfinite(x) & (x > 0) & (x <= 1)) for x in caps):
            raise ValueError("Summary upper bounds must lie in (0, 1].")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="raise"):
            _limits(q, 1., *counts, h, k)
            lo, hi = _limits(p, r, *counts, h, k, *caps)
    except (FloatingPointError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Hill inputs are outside the supported numerical range.") from exc

    before = np.log2(p) - np.log2(q)
    left, right = np.log2(lo) - np.log2(q), np.log2(hi) - np.log2(q)
    flip = ((before > _EPS) & (right < -_EPS)) | ((before < -_EPS) & (left > _EPS))
    same = ((before > _EPS) & (left > _EPS)) | ((before < -_EPS) & (right < -_EPS))
    output = rows.copy()
    output["new_low_min"], output["new_low_max"] = lo, hi
    output["decision"] = np.select([flip, same], ["reverse", "same"], default="unresolved")
    mask = np.logical_and.reduce([v == 0 for v in counts])
    critical = np.full(len(p), np.nan)
    critical[mask] = (before[mask] - np.log2(1 - p[mask]) + np.log2(1 - q[mask])) / (2 * h)
    output["plain_log2_critical_ratio"] = critical
    output["plain_log2_margin"] = critical - np.log2(r)
    return output


def audit_hill_sum(rows: pd.DataFrame, *, edge_keys, hill=1.0, kh=0.5,
                   summary_caps=None) -> pd.DataFrame:
    """Bound one sum over an identical fixed set of matched positive edges.

    Supply one comparison with one consistent low/high orientation. Give
    edge_keys as the column names forming a unique sender, receiver and
    interaction identity. For pathway totals, pass a single pathway at a
    time. Other inputs follow audit_hill_direction. Never drop unresolved
    edges before summing. Selection changes require a fresh comparison.

    Returns one row in the smaller-divisor over larger-divisor orientation.
    The two shared_ratio limits enclose the new ratio for the entire sum.
    The original higher-divisor total remains fixed. An interval touching
    equality or an original tie gives an unresolved decision.
    """
    checked = audit_hill_direction(rows, hill=hill, kh=kh, summary_caps=summary_caps)
    if checked.empty or checked["ratio"].astype(float).nunique() != 1:
        raise ValueError("Supply one nonempty comparison with a single divisor ratio.")
    if (not isinstance(edge_keys, (tuple, list)) or not edge_keys or
            any(not isinstance(c, str) or c not in rows for c in edge_keys) or
            len(set(edge_keys)) != len(edge_keys)):
        raise ValueError("edge_keys must name distinct edge identity columns.")
    keys = rows[list(edge_keys)]
    if (keys.isna().any().any() or keys.duplicated().any() or
            any(keys[c].astype("string").str.strip().eq("").any() for c in keys)):
        raise ValueError("Each matched edge needs a complete, unique identity.")
    from math import fsum
    try:
        p, q, lo, hi = (fsum(checked[c].astype(float)) for c in
                        ("score_low", "score_high", "new_low_min", "new_low_max"))
        ratios = np.array([p / q, lo / q, hi / q])
    except OverflowError as exc:
        raise ValueError("Sum outside supported numerical range.") from exc
    if not np.all(np.isfinite(ratios) & (ratios > 0)):
        raise ValueError("Sum ratios outside supported numerical range.")
    before, left, right = np.log2(ratios)
    decision = "unresolved"
    if abs(before) > _EPS and (left > _EPS or right < -_EPS):
        decision = "same" if (before > 0) == (left > 0) else "reverse"
    return pd.DataFrame([dict(n_edges=len(rows), score_low_sum=p, score_high_sum=q,
                              new_low_sum_min=lo, new_low_sum_max=hi,
                              original_ratio=ratios[0], shared_ratio_min=ratios[1],
                              shared_ratio_max=ratios[2], decision=decision)])
