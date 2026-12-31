"""Traceable derived views with signed, weighted, and multi-parent inputs.

The basic :class:`pyccc.CCCResult` preparation methods aggregate rows from one
result.  This module covers two transformations that need richer provenance:

* a condition contrast with two independently fingerprinted parent results;
* a signaling-role point where one interaction row may contribute once as an
  outgoing row and once as an incoming row.

Both transformations use the trace-schema-v2 contribution table and a
machine-readable transformation DAG.  The condition contrast owns a standard
``CCCResult`` containing exact copies of both parents' source rows, including
their upstream row identities.  It can therefore use the normal ``.pyccc``
archive reader without relying on live parent Python objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ._plot_data import (
    PreparedTraceView,
    _json_compatible,
    _mark_version_id,
    _result_fingerprint,
    _semantic_mark_id,
    attach_trace,
)
from .analysis import (
    CCCResult,
    TRACE_BIOLOGICAL_ROW_KEY_COLUMN,
    TRACE_ROW_CONTENT_HASH_COLUMN,
    TRACE_ROW_ID_COLUMN,
    TRACE_ROW_INSTANCE_ID_COLUMN,
    identity_contract,
)


_IDENTITY_COLUMNS = (
    TRACE_ROW_ID_COLUMN,
    TRACE_ROW_INSTANCE_ID_COLUMN,
    TRACE_ROW_CONTENT_HASH_COLUMN,
    TRACE_BIOLOGICAL_ROW_KEY_COLUMN,
)


@dataclass(frozen=True)
class DerivedTraceResult:
    """A persistent derived result and its registered trace view.

    ``result`` is a normal :class:`CCCResult`; consequently ``trace()``,
    ``to_file()`` and ``from_file()`` use the same fail-closed archive and
    fingerprint checks as single-parent views.
    """

    result: CCCResult
    view_type: str

    @property
    def view(self) -> PreparedTraceView:
        """Return the one registered view having ``view_type``."""

        matches = [
            view
            for view in self.result.trace_views
            if getattr(view, "view_type", None) == self.view_type
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one {self.view_type!r} view; found {len(matches)}."
            )
        return matches[0]

    @property
    def marks(self) -> pd.DataFrame:
        """Backend-neutral rendered-mark table."""

        return self.view.marks

    @property
    def mapping(self) -> pd.DataFrame:
        """Row-level signed/weighted contribution table."""

        return self.view.mapping

    def trace(self, mark_id: str):
        """Resolve a derived mark to rows and transformation context."""

        return self.result.trace(mark_id)

    def to_file(self, path: str | Path) -> Path:
        """Persist source rows, parent provenance, and trace mapping."""

        return self.result.to_file(path)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        view_type: str = "condition_contrast",
    ) -> "DerivedTraceResult":
        """Restore a derived result in a fresh Python process."""

        return cls(CCCResult.from_file(path), view_type=view_type)


def prepare_condition_contrast(
    a: CCCResult,
    b: CCCResult,
    *,
    label_a: str | None = None,
    label_b: str | None = None,
    value: str = "prob",
    by: Sequence[str] = ("source", "target"),
    significant_only: bool = False,
    pvalue_cutoff: float | None = None,
) -> DerivedTraceResult:
    """Prepare a true two-parent signed condition contrast.

    Every mark reports ``sum(value in A) - sum(value in B)``.  Its contribution
    table retains the parent fingerprint, upstream row-instance identity,
    coefficient ``+1`` or ``-1``, and condition role.  Missing groups in either
    parent contribute zero rather than requiring a pre-joined comparison
    table.
    """

    label_a = str(label_a or a.condition or "condition_a")
    label_b = str(label_b or b.condition or "condition_b")
    if label_a == label_b:
        raise ValueError("Condition labels must be distinct.")
    key_columns = _normalize_key_columns(by)
    parent_a = _filtered_parent_rows(
        a,
        value=value,
        key_columns=key_columns,
        significant_only=significant_only,
        pvalue_cutoff=pvalue_cutoff,
    )
    parent_b = _filtered_parent_rows(
        b,
        value=value,
        key_columns=key_columns,
        significant_only=significant_only,
        pvalue_cutoff=pvalue_cutoff,
    )
    fingerprint_a = _result_fingerprint(a)
    fingerprint_b = _result_fingerprint(b)
    parent_id_a = _parent_id(label_a, "condition_a")
    parent_id_b = _parent_id(label_b, "condition_b")
    stored_a = _source_copy(
        parent_a,
        label=label_a,
        role="condition_a",
        parent_id=parent_id_a,
        parent_condition=a.condition,
    )
    stored_b = _source_copy(
        parent_b,
        label=label_b,
        role="condition_b",
        parent_id=parent_id_b,
        parent_condition=b.condition,
    )
    stored_rows = pd.concat(
        [stored_a, stored_b],
        ignore_index=True,
        sort=False,
    )
    groups = list(
        dict.fromkeys([*map(str, a.groups), *map(str, b.groups)])
    )
    parent_results = [
        {
            "parent_id": parent_id_a,
            "result_fingerprint": fingerprint_a,
            "role": "condition_a",
            "condition": label_a,
        },
        {
            "parent_id": parent_id_b,
            "result_fingerprint": fingerprint_b,
            "role": "condition_b",
            "condition": label_b,
        },
    ]
    owner = CCCResult(
        interactions=stored_rows,
        groupby=(
            a.groupby
            if a.groupby == b.groupby
            else f"{a.groupby}|{b.groupby}"
        ),
        groups=groups,
        condition=f"{label_a}-minus-{label_b}",
        lr_name=f"contrast:{a.lr_name}|{b.lr_name}",
        pvalue_cutoff=(
            float(a.pvalue_cutoff)
            if pvalue_cutoff is None
            else float(pvalue_cutoff)
        ),
        metadata={
            "inference_parameters": {
                "derived_view": "condition_contrast",
                "value": value,
                "group_by": list(key_columns),
                "significant_only": bool(significant_only),
                "pvalue_cutoff": pvalue_cutoff,
            },
            "parent_results": parent_results,
        },
        provenance={
            "derivation": "signed_condition_contrast",
            "parent_results": parent_results,
        },
    )
    aggregate_a = _aggregate_parent(
        owner.interactions[
            owner.interactions["_trace_parent_role"] == "condition_a"
        ],
        key_columns=key_columns,
        value=value,
        suffix="a",
    )
    aggregate_b = _aggregate_parent(
        owner.interactions[
            owner.interactions["_trace_parent_role"] == "condition_b"
        ],
        key_columns=key_columns,
        value=value,
        suffix="b",
    )
    marks = aggregate_a.merge(
        aggregate_b,
        on=list(key_columns),
        how="outer",
        validate="one_to_one",
    )
    for column in ("value_a", "value_b", "row_count_a", "row_count_b"):
        marks[column] = pd.to_numeric(
            marks.get(column, 0.0),
            errors="coerce",
        ).fillna(0.0)
    marks["delta"] = marks["value_a"] - marks["value_b"]
    marks["label"] = marks.apply(
        lambda row: _mark_label(row, key_columns),
        axis=1,
    )
    marks = marks.sort_values(
        ["delta", *key_columns],
        ascending=[False, *([True] * len(key_columns))],
        kind="stable",
    ).reset_index(drop=True)
    filters = {
        "value": value,
        "group_by": list(key_columns),
        "significant_only": bool(significant_only),
        "pvalue_cutoff": pvalue_cutoff,
    }
    formula = (
        f"delta = sum({value} from {label_a}) "
        f"- sum({value} from {label_b})"
    )
    marks = _attach_mark_identity(
        owner,
        marks,
        view_type="condition_contrast",
        key_columns=key_columns,
        filters=filters,
        formula=formula,
    )
    mapping = _condition_mapping(
        owner,
        marks,
        key_columns=key_columns,
        parent_id_a=parent_id_a,
        parent_id_b=parent_id_b,
    )
    transformation = {
        "schema_version": 1,
        "output": "marks",
        "steps": [
            {
                "node_id": "select-a",
                "operation": "parent_select",
                "parent_id": parent_id_a,
                "parameters": _json_compatible(filters),
            },
            {
                "node_id": "select-b",
                "operation": "parent_select",
                "parent_id": parent_id_b,
                "parameters": _json_compatible(filters),
            },
            {
                "node_id": "aggregate-a",
                "operation": "groupby_aggregate",
                "inputs": ["select-a"],
                "group_by": list(key_columns),
                "formula": f"value_a = sum({value})",
            },
            {
                "node_id": "aggregate-b",
                "operation": "groupby_aggregate",
                "inputs": ["select-b"],
                "group_by": list(key_columns),
                "formula": f"value_b = sum({value})",
            },
            {
                "node_id": "signed-contrast",
                "operation": "signed_contrast",
                "inputs": ["aggregate-a", "aggregate-b"],
                "formula": "delta = value_a - value_b",
            },
        ],
        "contribution_semantics": {
            "parent_id": "fingerprinted parent result and condition role",
            "coefficient": "+1 for condition_a; -1 for condition_b",
            "role": "condition_a or condition_b",
            "upstream_row_instance_id": (
                "row instance identity in the corresponding parent result"
            ),
        },
    }
    view = PreparedTraceView(
        view_type="condition_contrast",
        marks=marks,
        mapping=mapping,
        filters=_json_compatible(filters),
        formula=formula,
        result_fingerprint=_result_fingerprint(owner),
        inference_parameters=_json_compatible(
            owner.metadata["inference_parameters"]
        ),
        transformation=transformation,
        parent_results=parent_results,
        identity_contract=identity_contract(),
    )
    owner._register_trace_view(view)
    return DerivedTraceResult(owner, view_type="condition_contrast")


def prepare_signaling_roles(
    result: CCCResult,
    *,
    groups: Iterable[str] | None = None,
    pathways: Iterable[str] | None = None,
    value: str = "prob",
    significant_only: bool = False,
    pvalue_cutoff: float | None = None,
) -> PreparedTraceView:
    """Prepare outgoing/incoming signaling-role points.

    Marks are grouped by cell group and pathway.  Autocrine rows appear twice
    in the contribution table—once with role ``outgoing`` and once with role
    ``incoming``—while the returned source-row table contains the row only
    once.
    """

    result._refresh_row_ids()
    frame = (
        result.significant(pvalue_cutoff)
        if significant_only
        else result.interactions.copy()
    )
    required = {"source", "target", "pathway", value, *_IDENTITY_COLUMNS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            "Interactions are missing required columns: "
            + ", ".join(sorted(missing))
            + "."
        )
    selected_groups = (
        list(dict.fromkeys(map(str, groups)))
        if groups is not None
        else list(dict.fromkeys(map(str, result.groups)))
    )
    selected_pathways = (
        list(dict.fromkeys(map(str, pathways)))
        if pathways is not None
        else None
    )
    frame["source"] = frame["source"].astype(str)
    frame["target"] = frame["target"].astype(str)
    frame["pathway"] = frame["pathway"].astype(str)
    if selected_pathways is not None:
        frame = frame[frame["pathway"].isin(selected_pathways)].copy()
    outgoing = frame[frame["source"].isin(selected_groups)].copy()
    outgoing["group"] = outgoing["source"]
    outgoing["_trace_role"] = "outgoing"
    incoming = frame[frame["target"].isin(selected_groups)].copy()
    incoming["group"] = incoming["target"]
    incoming["_trace_role"] = "incoming"
    contributions = pd.concat(
        [outgoing, incoming],
        ignore_index=True,
        sort=False,
    )
    contributions["_trace_value"] = pd.to_numeric(
        contributions[value],
        errors="coerce",
    ).fillna(0.0)
    role_values = (
        contributions.groupby(
            ["group", "pathway", "_trace_role"],
            observed=True,
            sort=False,
        )
        .agg(
            role_value=("_trace_value", "sum"),
            role_row_count=(TRACE_ROW_INSTANCE_ID_COLUMN, "size"),
        )
        .reset_index()
    )
    value_wide = role_values.pivot(
        index=["group", "pathway"],
        columns="_trace_role",
        values="role_value",
    ).fillna(0.0)
    count_wide = role_values.pivot(
        index=["group", "pathway"],
        columns="_trace_role",
        values="role_row_count",
    ).fillna(0)
    marks = value_wide.rename_axis(columns=None).reset_index()
    for role in ("outgoing", "incoming"):
        if role not in marks:
            marks[role] = 0.0
        marks[f"{role}_row_count"] = (
            count_wide[role].to_numpy()
            if role in count_wide
            else np.zeros(len(marks), dtype=int)
        )
    marks["total"] = marks["outgoing"] + marks["incoming"]
    marks["label"] = (
        marks["group"].astype(str)
        + " | "
        + marks["pathway"].astype(str)
    )
    marks = marks.sort_values(
        ["total", "group", "pathway"],
        ascending=[False, True, True],
        kind="stable",
    ).reset_index(drop=True)
    filters = {
        "groups": selected_groups,
        "pathways": selected_pathways,
        "value": value,
        "significant_only": bool(significant_only),
        "pvalue_cutoff": pvalue_cutoff,
    }
    formula = (
        f"outgoing = sum({value} where source = group); "
        f"incoming = sum({value} where target = group); "
        "total = outgoing + incoming"
    )
    marks = _attach_mark_identity(
        result,
        marks,
        view_type="signaling_role",
        key_columns=("group", "pathway"),
        filters=filters,
        formula=formula,
    )
    fingerprint = _result_fingerprint(result)
    mapping = (
        contributions[
            [
                "group",
                "pathway",
                "_trace_role",
                *_IDENTITY_COLUMNS,
            ]
        ]
        .merge(
            marks[["group", "pathway", "mark_id"]],
            on=["group", "pathway"],
            how="inner",
            validate="many_to_one",
            sort=False,
        )
        .rename(columns={"_trace_role": "role"})
    )
    mapping = mapping[
        [
            "mark_id",
            TRACE_ROW_ID_COLUMN,
            TRACE_ROW_INSTANCE_ID_COLUMN,
            TRACE_ROW_CONTENT_HASH_COLUMN,
            TRACE_BIOLOGICAL_ROW_KEY_COLUMN,
            "role",
        ]
    ].rename(
        columns={
            TRACE_ROW_ID_COLUMN: "row_id",
            TRACE_ROW_INSTANCE_ID_COLUMN: "row_instance_id",
            TRACE_ROW_CONTENT_HASH_COLUMN: "row_content_hash",
            TRACE_BIOLOGICAL_ROW_KEY_COLUMN: "biological_row_key",
        }
    )
    mapping["parent_id"] = f"result:{fingerprint}"
    mapping["coefficient"] = 1.0
    mapping = mapping[
        [
            "mark_id",
            "row_id",
            "row_instance_id",
            "row_content_hash",
            "biological_row_key",
            "parent_id",
            "coefficient",
            "role",
        ]
    ].reset_index(drop=True)
    parent_results = [
        {
            "parent_id": f"result:{fingerprint}",
            "result_fingerprint": fingerprint,
            "role": "interaction_rows",
            "condition": result.condition,
        }
    ]
    transformation = {
        "schema_version": 1,
        "output": "marks",
        "steps": [
            {
                "node_id": "filtered-rows",
                "operation": "filter",
                "parameters": _json_compatible(filters),
            },
            {
                "node_id": "role-fanout",
                "operation": "role_fanout",
                "inputs": ["filtered-rows"],
                "rules": [
                    {
                        "role": "outgoing",
                        "predicate": "source == group",
                        "coefficient": 1.0,
                    },
                    {
                        "role": "incoming",
                        "predicate": "target == group",
                        "coefficient": 1.0,
                    },
                ],
            },
            {
                "node_id": "role-aggregate",
                "operation": "groupby_aggregate",
                "inputs": ["role-fanout"],
                "group_by": ["group", "pathway", "role"],
                "formula": f"role_value = sum({value})",
            },
            {
                "node_id": "role-point",
                "operation": "pivot_and_sum",
                "inputs": ["role-aggregate"],
                "formula": "total = outgoing + incoming",
            },
        ],
        "contribution_semantics": {
            "coefficient": "1.0 for each role-specific contribution",
            "role": "outgoing or incoming",
            "multiplicity": (
                "an autocrine row contributes twice with different roles"
            ),
        },
    }
    view = PreparedTraceView(
        view_type="signaling_role",
        marks=marks,
        mapping=mapping,
        filters=_json_compatible(filters),
        formula=formula,
        result_fingerprint=fingerprint,
        inference_parameters=_json_compatible(
            result.metadata.get("inference_parameters", {})
        ),
        transformation=transformation,
        parent_results=parent_results,
        identity_contract=identity_contract(),
    )
    result._register_trace_view(view)
    return view


def plot_condition_contrast(
    contrast: DerivedTraceResult,
    *,
    ax=None,
    title: str | None = None,
):
    """Render pickable signed-contrast bars carrying ``mark_id``."""

    view = contrast.view
    marks = view.marks.sort_values("delta", kind="stable").reset_index(
        drop=True
    )
    if ax is None:
        _, ax = plt.subplots(
            figsize=(6.0, max(2.8, 0.34 * max(len(marks), 1)))
        )
    colors = np.where(marks["delta"].to_numpy() >= 0, "#b2182b", "#2166ac")
    bars = ax.barh(
        np.arange(len(marks)),
        marks["delta"].to_numpy(dtype=float),
        color=colors,
        alpha=0.88,
    )
    ax.set_yticks(np.arange(len(marks)), marks["label"].astype(str))
    ax.axvline(0.0, color="#52525b", linewidth=0.8)
    ax.set_xlabel("Signed condition difference")
    ax.set_title(title or "Condition contrast")
    for patch, mark_id in zip(bars.patches, marks["mark_id"]):
        _bind_single_artist(patch, str(mark_id))
    attach_trace(ax, view)
    attach_trace(ax.figure, view)
    return ax


def plot_signaling_roles(
    result: CCCResult,
    view: PreparedTraceView | None = None,
    *,
    ax=None,
    title: str | None = None,
):
    """Render pickable outgoing/incoming signaling-role points."""

    if view is None:
        view = prepare_signaling_roles(result)
    if view.view_type != "signaling_role":
        raise ValueError("`view` must be a signaling-role trace view.")
    marks = view.marks.reset_index(drop=True)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.8))
    sizes = 40.0 + 140.0 * _unit_scale(marks["total"].to_numpy(dtype=float))
    scatter = ax.scatter(
        marks["outgoing"],
        marks["incoming"],
        s=sizes,
        c=np.arange(len(marks)),
        cmap="viridis",
        alpha=0.86,
        edgecolor="white",
        linewidth=0.55,
    )
    # The renderer treats this shared collection gid as a container and
    # resolves the selected point through ``_pyccc_mark_ids``.
    scatter.set_gid("pyccc-lr-bubble-marks")
    scatter._pyccc_mark_ids = tuple(map(str, marks["mark_id"]))
    scatter.set_picker(True)
    if hasattr(scatter, "set_urls"):
        scatter.set_urls(
            [
                f"pyccc-mark:{mark_id}"
                for mark_id in marks["mark_id"].astype(str)
            ]
        )
    ax.set_xlabel("Outgoing score")
    ax.set_ylabel("Incoming score")
    ax.set_title(title or "Signaling roles")
    attach_trace(ax, view)
    attach_trace(ax.figure, view)
    return ax


def traceability_coverage_matrix() -> pd.DataFrame:
    """Return explicit coverage for every visual surface advertised by pyccc."""

    columns = [
        "view",
        "implementation_status",
        "mark_identity",
        "source_row_recovery",
        "machine_readable_formula",
        "multi_parent_result",
        "signed_or_weighted_contribution",
        "archive_round_trip",
        "renderer_level_selection",
        "static_sidecar_recovery",
        "scope_note",
    ]
    rows = [
        (
            "network edge",
            "yes",
            "yes",
            "yes",
            "yes",
            "no",
            "direct coefficient",
            "yes",
            "Matplotlib/plotnine/Plotly",
            "SVG/PDF/HTML",
            "direct row aggregate",
        ),
        (
            "pathway bar",
            "yes",
            "yes",
            "yes",
            "yes",
            "no",
            "direct coefficient",
            "yes",
            "Matplotlib/plotnine/Plotly",
            "SVG/PDF/HTML",
            "direct row aggregate",
        ),
        (
            "LR bubble",
            "yes",
            "yes",
            "yes",
            "yes",
            "no",
            "direct coefficient",
            "yes",
            "Matplotlib/plotnine/Plotly",
            "SVG/PDF/HTML",
            "direct row aggregate",
        ),
        (
            "interactive Plotly network/bar/bubble",
            "yes",
            "customdata mark ID",
            "yes",
            "yes",
            "no",
            "direct coefficient",
            "yes",
            "Plotly hover/click/select",
            "HTML/customdata + sidecar",
            "same registered mappings as the three direct views",
        ),
        (
            "condition contrast",
            "yes",
            "yes",
            "yes",
            "yes",
            "yes",
            "+1/-1 by parent",
            "yes",
            "Matplotlib",
            "SVG/PDF",
            "two fingerprinted parent results",
        ),
        (
            "signaling-role point",
            "yes",
            "yes",
            "yes",
            "yes",
            "no",
            "role-specific fan-out",
            "yes",
            "Matplotlib",
            "SVG/PDF",
            "autocrine row may contribute in two roles",
        ),
        (
            "heatmap",
            "partial",
            "prepared values only",
            "no registered mapping",
            "no",
            "no",
            "no",
            "no",
            "no",
            "no",
            "normalization denominators not represented",
        ),
        (
            "spatial",
            "no",
            "no",
            "no",
            "no",
            "no",
            "no",
            "no",
            "no",
            "no",
            "coordinates/graph/distance lineage not represented",
        ),
        (
            "report",
            "partial",
            "constituent registered marks",
            "yes for registered views",
            "yes for registered views",
            "only embedded registered views",
            "only embedded registered views",
            "yes",
            "PDF page/panel locator",
            "PDF",
            "report-level transformation is not registered",
        ),
        (
            "signaling-pattern/river",
            "no",
            "no",
            "no",
            "no",
            "no",
            "no",
            "no",
            "no",
            "no",
            "matrix factorization/flow lineage not represented",
        ),
    ]
    return pd.DataFrame(rows, columns=columns)


def _normalize_key_columns(by: Sequence[str]) -> tuple[str, ...]:
    key_columns = tuple(dict.fromkeys(map(str, by)))
    if not key_columns:
        raise ValueError("`by` must contain at least one grouping column.")
    return key_columns


def _filtered_parent_rows(
    result: CCCResult,
    *,
    value: str,
    key_columns: Sequence[str],
    significant_only: bool,
    pvalue_cutoff: float | None,
) -> pd.DataFrame:
    result._refresh_row_ids()
    frame = (
        result.significant(pvalue_cutoff)
        if significant_only
        else result.interactions.copy()
    )
    required = {value, *key_columns, *_IDENTITY_COLUMNS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            "Interactions are missing required columns: "
            + ", ".join(sorted(missing))
            + "."
        )
    return frame


def _source_copy(
    frame: pd.DataFrame,
    *,
    label: str,
    role: str,
    parent_id: str,
    parent_condition: str | None,
) -> pd.DataFrame:
    stored = frame.copy()
    if "condition" in stored:
        stored["_trace_upstream_condition"] = stored["condition"].astype(
            object
        )
    else:
        condition = parent_condition if parent_condition is not None else label
        stored["condition"] = pd.Series(
            str(condition),
            index=stored.index,
            dtype="string",
        )
        stored["_trace_upstream_condition"] = stored["condition"]
    stored["_trace_parent_label"] = str(label)
    stored["_trace_parent_id"] = str(parent_id)
    stored["_trace_parent_role"] = str(role)
    stored["_trace_upstream_row_instance_id"] = stored[
        TRACE_ROW_INSTANCE_ID_COLUMN
    ].astype(str)
    stored["_trace_upstream_row_content_hash"] = stored[
        TRACE_ROW_CONTENT_HASH_COLUMN
    ].astype(str)
    stored["_trace_upstream_biological_row_key"] = stored[
        TRACE_BIOLOGICAL_ROW_KEY_COLUMN
    ].astype(str)
    return stored.drop(columns=list(_IDENTITY_COLUMNS), errors="ignore")


def _aggregate_parent(
    frame: pd.DataFrame,
    *,
    key_columns: Sequence[str],
    value: str,
    suffix: str,
) -> pd.DataFrame:
    working = frame.copy()
    working["_trace_value"] = pd.to_numeric(
        working[value],
        errors="coerce",
    ).fillna(0.0)
    return (
        working.groupby(list(key_columns), observed=True, sort=False)
        .agg(
            **{
                f"value_{suffix}": ("_trace_value", "sum"),
                f"row_count_{suffix}": (
                    TRACE_ROW_INSTANCE_ID_COLUMN,
                    "size",
                ),
            }
        )
        .reset_index()
    )


def _attach_mark_identity(
    result: CCCResult,
    marks: pd.DataFrame,
    *,
    view_type: str,
    key_columns: Sequence[str],
    filters: dict[str, object],
    formula: str,
) -> pd.DataFrame:
    marks = marks.copy()
    fingerprint = _result_fingerprint(result)
    semantic_context = {
        "view_type": view_type,
        "filters": _json_compatible(filters),
        "formula": formula,
        "identity_contract": identity_contract(),
    }
    semantic = [
        _semantic_mark_id(
            view_type,
            semantic_context,
            {column: row[column] for column in key_columns},
        )
        for _, row in marks.iterrows()
    ]
    versions = [
        _mark_version_id(item, result_fingerprint=fingerprint)
        for item in semantic
    ]
    marks.insert(0, "mark_id", versions)
    marks.insert(1, "semantic_mark_id", semantic)
    marks.insert(2, "mark_version_id", versions)
    return marks


def _condition_mapping(
    owner: CCCResult,
    marks: pd.DataFrame,
    *,
    key_columns: Sequence[str],
    parent_id_a: str,
    parent_id_b: str,
) -> pd.DataFrame:
    columns = [
        *key_columns,
        *_IDENTITY_COLUMNS,
        "_trace_parent_id",
        "_trace_parent_role",
        "_trace_upstream_row_instance_id",
    ]
    mapping = owner.interactions[columns].merge(
        marks[[*key_columns, "mark_id"]],
        on=list(key_columns),
        how="inner",
        validate="many_to_one",
        sort=False,
    )
    mapping["parent_id"] = mapping["_trace_parent_id"]
    mapping["role"] = mapping["_trace_parent_role"]
    mapping["coefficient"] = np.where(
        mapping["role"] == "condition_a",
        1.0,
        -1.0,
    )
    expected_parent_ids = {parent_id_a, parent_id_b}
    unknown_parent_ids = set(mapping["parent_id"]).difference(
        expected_parent_ids
    )
    if unknown_parent_ids:
        raise ValueError(
            "Signed contrast mapping contains an unregistered parent."
        )
    mapping = mapping.rename(
        columns={
            TRACE_ROW_ID_COLUMN: "row_id",
            TRACE_ROW_INSTANCE_ID_COLUMN: "row_instance_id",
            TRACE_ROW_CONTENT_HASH_COLUMN: "row_content_hash",
            TRACE_BIOLOGICAL_ROW_KEY_COLUMN: "biological_row_key",
            "_trace_upstream_row_instance_id": (
                "upstream_row_instance_id"
            ),
        }
    )
    return mapping[
        [
            "mark_id",
            "row_id",
            "row_instance_id",
            "row_content_hash",
            "biological_row_key",
            "parent_id",
            "upstream_row_instance_id",
            "coefficient",
            "role",
        ]
    ].reset_index(drop=True)


def _parent_id(label: str, role: str) -> str:
    """Return a semantic parent address resolved by ``parent_results``."""

    return f"parent:{role}:{label}"


def _mark_label(row: pd.Series, key_columns: Sequence[str]) -> str:
    if tuple(key_columns) == ("source", "target"):
        return f"{row['source']} \N{RIGHTWARDS ARROW} {row['target']}"
    return " | ".join(f"{column}={row[column]}" for column in key_columns)


def _bind_single_artist(artist, mark_id: str) -> None:
    artist.set_gid(mark_id)
    artist._pyccc_mark_id = mark_id
    artist.set_picker(True)
    if hasattr(artist, "set_url"):
        artist.set_url(f"pyccc-mark:{mark_id}")


def _unit_scale(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.zeros_like(values, dtype=float)
    minimum = float(finite.min())
    maximum = float(finite.max())
    if maximum <= minimum:
        return np.ones_like(values, dtype=float)
    return np.clip((values - minimum) / (maximum - minimum), 0.0, 1.0)
