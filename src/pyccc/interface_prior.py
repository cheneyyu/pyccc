"""Reference-contact prior for additive transcript mass, independent of the ranking model.

Only build_reference() sees spatial coordinates. score_interfaces() operates
on dissociated target cell-type means, counts and a reference lookup table.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def build_reference(labels, coords, *, radius_scale=1.0):
    """Directed adjacent cell counts and expectation under random-label mixing.

    Radius is the median bin-to-sixth-neighbor distance. A one-count
    pseudocount is applied in pool_reference(), never per section.
    """
    if np.ndim(labels) != 1 or pd.isna(labels).any():
        raise ValueError("Supply one cell type per observation without missing values.")
    typ = np.asarray(labels, dtype=str)
    loc = np.asarray(coords, float)
    n = len(typ)
    if n < 7 or loc.shape != (n, 2) or not np.isfinite(loc).all():
        raise ValueError("Check coordinate shape and sample size")
    tree = cKDTree(loc)
    r = float(np.median(tree.query(loc, k=7)[0][:, 6])) * radius_scale
    if not np.isfinite(r) or r <= 0:
        raise ValueError("Radius must be positive and finite")
    edge = tree.sparse_distance_matrix(
        tree, r + max(1e-8, r * 1e-10), output_type="coo_matrix"
    )
    i = edge.row[edge.row != edge.col]
    j = edge.col[edge.row != edge.col]
    u, g, nc = np.unique(typ, return_inverse=True, return_counts=True)
    m = len(u)
    a, b = np.where(~np.eye(m, dtype=bool))
    denom = len(i) / (n * (n - 1))
    obs = np.bincount(g[i] * m + g[j], minlength=m * m).reshape(m, m)
    return pd.DataFrame(
        dict(
            sender=u[a],
            receiver=u[b],
            observed=obs[a, b],
            expected=denom * nc[a] * nc[b],
        )
    )


def pool_reference(sections, alpha=1.0):
    """Pool reference sections with shrinkage toward random mixing."""
    if not np.isfinite(alpha) or alpha <= 0 or not len(sections):
        raise ValueError("Supply a reference and positive pseudocount")
    for frame in sections:
        values = frame[["observed", "expected"]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Contact summaries must be finite and nonnegative.")
    table = (
        pd.concat(sections)
        .groupby(["sender", "receiver"], as_index=False)[["observed", "expected"]]
        .sum()
    )
    table["ratio"] = (table.observed + alpha) / (table.expected + alpha)
    return table


def score_interfaces(types, sizes, ligand_mean, receptor_mean, reference):
    """Return all heterotypic axes and three scores for each aligned gene-pair column.

    The reference adjusts expected numbers of contacts. It does not estimate
    molecules per contact, secretion, occupancy or physical interaction.
    """
    if np.ndim(types) != 1 or pd.isna(types).any():
        raise ValueError("Supply distinct nonmissing cell type names.")
    if reference[["sender", "receiver", "ratio"]].isna().any().any():
        raise ValueError("Reference labels and ratios must be nonmissing.")
    names = np.asarray(types, dtype=str)
    n = np.asarray(sizes, float)
    l = np.asarray(ligand_mean, float)
    r = np.asarray(receptor_mean, float)
    if len(names) < 2 or len(np.unique(names)) != len(names):
        raise ValueError("Distinct cell type names required")
    if (
        n.shape != names.shape
        or l.ndim != 2
        or l.shape != r.shape
        or len(l) != len(names)
    ):
        raise ValueError("Input shape mismatch")
    if (
        np.any(n <= 0)
        or np.any(l < 0)
        or np.any(r < 0)
        or not all(np.isfinite(x).all() for x in [n, l, r])
    ):
        raise ValueError("Require positive sizes and nonnegative expression")
    a, b = np.where(~np.eye(len(names), dtype=bool))
    axes = pd.DataFrame(dict(sender=names[a], receiver=names[b], abundance=n[a] * n[b]))
    axes = axes.merge(
        reference[["sender", "receiver", "ratio"]],
        on=["sender", "receiver"],
        how="left",
        sort=False,
        validate="one_to_one",
    )
    axes["covered"] = axes.ratio.notna()
    axes["ratio"] = axes.ratio.fillna(1.0)
    if not np.isfinite(axes.ratio).all() or (axes.ratio <= 0).any():
        raise ValueError("Invalid contact template")
    value = l[a] * r[b]
    mass = axes.abundance.to_numpy()[:, None] * value
    weighted = axes.ratio.to_numpy()[:, None] * mass
    return axes, dict(mean=value, abundance=mass, template=weighted)


def rank_contact_mass(
    group_mean, group_size, pairs, reference, *, top_k=None, batch_size=128
):
    """Rank cell-type interfaces by estimated total heterotypic transcript mass.

    Parameters
    ----------
    group_mean : pandas.DataFrame
        One nonnegative expression mean per cell type (index) and gene (columns).
        These can be arithmetic means of log1p(CP10K).
    group_size : pandas.Series
        Cell counts or externally supplied tissue abundances indexed by the
        same type names. Avoid sample counts if sampling deliberately enriched
        selected types, unless that enrichment is the intended estimand.
    pairs : pandas.DataFrame
        Columns pair_id, ligand and receptor. Ordered, distinct molecular pairs.
    reference : pandas.DataFrame
        Output of pool_reference(). Unseen labels get a neutral multiplier.
    top_k : int or None
        Return at most this many interfaces per pair plus ties. A zero-mass
        panel has undefined fractions and ranks, so it appears only when
        top_k is None.
    batch_size : int
        Number of molecular pairs to score per matrix operation.

    Returns a long table. Contributions sum to one within molecular pair if
    all axes are returned and the pair has any predicted mass. Raw products
    have an arbitrary scale. Do not compare them across sequencing platforms.
    """
    if not isinstance(group_mean, pd.DataFrame) or not isinstance(
        group_size, pd.Series
    ):
        raise TypeError("Use labeled group means and sizes")
    if (
        not group_mean.index.is_unique
        or not group_mean.columns.is_unique
        or not group_size.index.is_unique
    ):
        raise ValueError("Expected unique cell-type and gene labels")
    if not {"pair_id", "ligand", "receptor"} <= set(pairs.columns):
        raise ValueError("Need pair_id, ligand and receptor columns")
    if (
        not len(pairs)
        or pairs[["pair_id", "ligand", "receptor"]].isna().any().any()
        or not pairs.pair_id.is_unique
    ):
        raise ValueError("Supply nonempty pairs with complete, unique IDs")
    if (
        batch_size < 1
        or int(batch_size) != batch_size
        or (top_k is not None and (top_k < 1 or int(top_k) != top_k))
    ):
        raise ValueError("Positive integer batch size and rank limit required")
    missing = set(pairs.ligand) | set(pairs.receptor)
    missing -= set(group_mean.columns)
    if missing:
        raise KeyError(f"Absent expression features: {sorted(missing)[:5]}")
    count = group_size.reindex(group_mean.index)
    blocks = []
    for start in range(0, len(pairs), int(batch_size)):
        sub = pairs.iloc[start : start + int(batch_size)]
        axes, val = score_interfaces(
            group_mean.index,
            count,
            group_mean.loc[:, sub.ligand.to_list()],
            group_mean.loc[:, sub.receptor.to_list()],
            reference,
        )
        scores = val["template"]
        total = scores.sum(axis=0)
        frac = np.divide(
            scores, total, out=np.full_like(scores, np.nan), where=total > 0
        )
        rank = pd.DataFrame(-scores).rank(method="min", axis=0).to_numpy()
        rank[:, total == 0] = np.nan
        ok = np.ones_like(rank, dtype=bool) if top_k is None else rank <= top_k
        i, j = np.where(ok)
        block = axes.iloc[i].reset_index(drop=True)
        block["pair_id"] = sub.pair_id.to_numpy()[j]
        block["ligand"] = sub.ligand.to_numpy()[j]
        block["receptor"] = sub.receptor.to_numpy()[j]
        block["mean_product"] = val["mean"][i, j]
        block["mass"] = scores[i, j]
        block["fraction"] = frac[i, j]
        block["rank"] = rank[i, j]
        block["_order"] = j
        blocks.append(
            block.sort_values(["_order", "rank", "sender", "receiver"]).drop(
                columns="_order"
            )
        )
    return pd.concat(blocks, ignore_index=True)
