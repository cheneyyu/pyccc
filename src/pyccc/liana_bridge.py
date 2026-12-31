from __future__ import annotations

import pandas as pd

from .analysis import CCCResult
from .importers import ImportProvenance, ScoreSpec, import_liana_results


def run_liana(adata, *, groupby: str, resource_name: str = "consensus", **kwargs):
    """Run LIANA's rank aggregate method when LIANA is installed.

    This is a thin optional bridge. It returns LIANA's modified AnnData and
    stores results in `adata.uns["liana_res"]` following LIANA conventions.
    """

    try:
        import liana as li
    except ImportError as exc:
        raise ImportError("Install LIANA support with `uv sync --extra liana`.") from exc

    li.mt.rank_aggregate(adata, groupby=groupby, resource_name=resource_name, **kwargs)
    return adata


def from_liana_results(
    liana_res: pd.DataFrame,
    *,
    groupby: str,
    groups: list[str] | None = None,
    condition: str | None = None,
    score_col: str | None = None,
    pvalue_col: str | None = None,
) -> CCCResult:
    """Compatibility wrapper around :func:`import_liana_results`.

    The selected LIANA metric is copied to ``score`` on its native scale.
    In particular, rank columns are no longer inverted and relabelled as a
    probability. All original LIANA columns remain available with an
    ``upstream__`` prefix.
    """

    df = liana_res.copy()
    if "ligand_complex" not in df and "ligand" in df:
        df["ligand_complex"] = df["ligand"]
    if "receptor_complex" not in df and "receptor" in df:
        df["receptor_complex"] = df["receptor"]
    if score_col is None:
        for candidate in ("magnitude_rank", "lr_means", "score", "prob"):
            if candidate in df.columns:
                score_col = candidate
                break
    if score_col is None:
        raise ValueError("Could not infer a LIANA score column; pass `score_col=`.")

    if pvalue_col is None:
        for candidate in (
            "cellphone_pvals",
            "pvalue",
            "p_value",
            "padj",
        ):
            if candidate in df.columns:
                pvalue_col = candidate
                break
    is_rank = "rank" in str(score_col).lower()
    spec = ScoreSpec(
        value_column=str(score_col),
        name=str(score_col),
        semantics=(
            f"LIANA {score_col} retained on its native scale; "
            + (
                "lower values indicate stronger rank"
                if is_rank
                else "orientation follows the selected LIANA metric"
            )
        ),
        higher_is_better=not is_rank,
        scale="rank_[0,1]" if is_rank else "native_upstream_scale",
        pvalue_column=(
            None if pvalue_col == "cellphone_pvals" else pvalue_col
        ),
        pvalue_semantics=(
            None
            if pvalue_col == "cellphone_pvals"
            else (
                f"upstream statistical column {pvalue_col}"
                if pvalue_col
                else None
            )
        ),
        auxiliary_statistics=(
            {
                "cellphone_pvals": (
                    "LIANA CellPhoneDB component p-value; not a p-value for "
                    f"the selected {score_col} metric"
                )
            }
            if pvalue_col == "cellphone_pvals"
            else {}
        ),
    )
    return import_liana_results(
        df,
        groupby=groupby,
        groups=groups,
        condition=condition,
        score_spec=spec,
        provenance=ImportProvenance(
            upstream_method="LIANA+",
            method_version="unknown",
            upstream_resource="unknown",
            resource_version=None,
            result_type="liana_res",
        ),
    )
