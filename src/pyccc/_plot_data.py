from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd

from .analysis import (
    CANONICALIZATION_VERSION,
    CCCResult,
    HASH_ALGORITHM,
    IDENTITY_SCHEMA_VERSION,
    TRACE_BIOLOGICAL_ROW_KEY_COLUMN,
    TRACE_ROW_ID_COLUMN,
    TRACE_ROW_CONTENT_HASH_COLUMN,
    TRACE_ROW_INSTANCE_ID_COLUMN,
    _canonical_bytes,
    _legacy_v1_canonical_interaction_rows,
    _legacy_v1_row_id_map,
    _json_compatible,
    compute_pathway_communication,
    identity_contract,
)

TRACE_SCHEMA_VERSION = 2
SUPPORTED_TRACE_SCHEMA_VERSIONS = {1, 2}
TRACE_EXTERNAL_MAPPING_THRESHOLD = 50_000
TRACE_VIEWS_ATTRIBUTE = "_pyccc_trace_views"


@dataclass
class TraceSelection:
    """Rows and analysis context contributing to one visual mark."""

    mark_id: str
    view_type: str
    mark: dict[str, object]
    rows: pd.DataFrame
    filters: dict[str, object]
    formula: str
    inference_parameters: dict[str, object]
    contributions: pd.DataFrame | None = None
    transformation: dict[str, object] | None = None
    parent_results: list[dict[str, object]] | None = None


@dataclass
class PreparedTraceView:
    """Backend-neutral marks and their mapping to interaction rows."""

    view_type: str
    marks: pd.DataFrame
    mapping: pd.DataFrame
    filters: dict[str, object]
    formula: str
    result_fingerprint: str
    inference_parameters: dict[str, object]
    transformation: dict[str, object]
    parent_results: list[dict[str, object]]
    identity_contract: dict[str, object]
    schema_version: int = TRACE_SCHEMA_VERSION

    @property
    def semantic_view_id(self) -> str:
        payload = {
            "view_type": self.view_type,
            "filters": self.filters,
            "formula": self.formula,
            "transformation": self.transformation,
        }
        return (
            "semantic-view-"
            + hashlib.sha256(_canonical_json(payload)).hexdigest()
        )

    @property
    def view_version_id(self) -> str:
        payload = {
            "semantic_view_id": self.semantic_view_id,
            "result_fingerprint": self.result_fingerprint,
        }
        return (
            "view-version-"
            + hashlib.sha256(_canonical_json(payload)).hexdigest()
        )

    @property
    def view_id(self) -> str:
        """Compatibility alias for the result-state-specific view version."""

        return self.view_version_id

    def trace(self, result: CCCResult, mark_id: str) -> TraceSelection:
        """Resolve one mark back to its contributing interaction rows."""

        return trace_mark(result, self, mark_id)

    @classmethod
    def from_sidecar_dict(
        cls,
        payload: dict[str, object],
        *,
        legacy_row_id_map: dict[str, str] | None = None,
        result_fingerprint_override: str | None = None,
    ) -> PreparedTraceView:
        """Reconstruct a prepared view from its machine-readable payload."""

        required = {
            "schema_version",
            "view_type",
            "result_fingerprint",
            "filters",
            "formula",
            "inference_parameters",
            "marks",
        }
        missing = required.difference(payload)
        if missing:
            raise ValueError(
                "Trace view is missing fields: "
                + ", ".join(sorted(missing))
                + "."
            )
        source_schema_version = int(payload["schema_version"])
        if source_schema_version not in SUPPORTED_TRACE_SCHEMA_VERSIONS:
            raise ValueError(
                "Unsupported trace schema version "
                f"{payload['schema_version']!r}."
            )
        mark_records: list[dict[str, object]] = []
        mapping_records: list[dict[str, object]] = []
        mapping_defaults = dict(payload.get("mapping_defaults") or {})
        for raw_record in payload["marks"]:
            record = dict(raw_record)
            row_ids = record.pop("row_ids", [])
            contributions = record.pop("contributions", [])
            if "mark_id" not in record:
                raise ValueError("A trace mark is missing `mark_id`.")
            mark_id = str(record["mark_id"])
            if source_schema_version == 1:
                record.setdefault(
                    "semantic_mark_id",
                    _legacy_semantic_mark_id(
                        str(payload["view_type"]),
                        mark_id,
                    ),
                )
                record.setdefault("mark_version_id", mark_id)
            else:
                if "semantic_mark_id" not in record:
                    raise ValueError(
                        "A version-2 trace mark is missing "
                        "`semantic_mark_id`."
                    )
                if str(record.get("mark_version_id")) != mark_id:
                    raise ValueError(
                        "`mark_id` must equal the result-state-specific "
                        "`mark_version_id`."
                    )
                expected_mark_version_id = _mark_version_id(
                    str(record["semantic_mark_id"]),
                    result_fingerprint=str(payload["result_fingerprint"]),
                )
                if mark_id != expected_mark_version_id:
                    raise ValueError(
                        "Trace mark identifier does not match its semantic "
                        "identity and result fingerprint."
                    )
            mark_records.append(record)
            if contributions:
                for raw_contribution in contributions:
                    contribution = dict(raw_contribution)
                    row_instance_id = str(
                        contribution.pop(
                            "row_instance_id",
                            contribution.pop("row_id", ""),
                        )
                    )
                    if not row_instance_id:
                        raise ValueError(
                            "A trace contribution is missing "
                            "`row_instance_id`."
                        )
                    if source_schema_version == 1 and legacy_row_id_map:
                        row_instance_id = legacy_row_id_map.get(
                            row_instance_id,
                            row_instance_id,
                        )
                    mapping_records.append(
                        {
                            "mark_id": mark_id,
                            "row_id": row_instance_id,
                            "row_instance_id": row_instance_id,
                            **mapping_defaults,
                            **contribution,
                        }
                    )
            else:
                for row_id in row_ids:
                    row_instance_id = str(row_id)
                    if source_schema_version == 1 and legacy_row_id_map:
                        row_instance_id = legacy_row_id_map.get(
                            row_instance_id,
                            row_instance_id,
                        )
                    mapping_records.append(
                        {
                            "mark_id": mark_id,
                            "row_id": row_instance_id,
                            "row_instance_id": row_instance_id,
                            **mapping_defaults,
                        }
                    )
        marks = pd.DataFrame(mark_records)
        mapping = pd.DataFrame(mapping_records)
        if mapping.empty:
            mapping = pd.DataFrame(
                columns=["mark_id", "row_id", "row_instance_id"]
            )
        source_identity_contract = payload.get("identity_contract")
        if source_schema_version == 2:
            _validate_identity_contract(source_identity_contract)
        else:
            source_identity_contract = {
                **identity_contract(),
                "migrated_from_trace_schema": 1,
                "legacy_mark_identity": True,
            }
        result_fingerprint = (
            str(result_fingerprint_override)
            if result_fingerprint_override is not None
            else str(payload["result_fingerprint"])
        )
        view = cls(
            view_type=str(payload["view_type"]),
            marks=marks,
            mapping=mapping,
            filters=dict(payload["filters"] or {}),
            formula=str(payload["formula"]),
            result_fingerprint=result_fingerprint,
            inference_parameters=dict(
                payload["inference_parameters"] or {}
            ),
            transformation=dict(
                payload.get("transformation")
                or _legacy_transformation(
                    str(payload["view_type"]),
                    str(payload["formula"]),
                    dict(payload["filters"] or {}),
                )
            ),
            parent_results=[
                dict(parent)
                for parent in (
                    payload.get("parent_results")
                    or [
                        {
                            "parent_id": "result:" + result_fingerprint,
                            "result_fingerprint": result_fingerprint,
                            "role": "interaction_rows",
                        }
                    ]
                )
            ],
            identity_contract=dict(source_identity_contract or {}),
            schema_version=TRACE_SCHEMA_VERSION,
        )
        expected_view_id = payload.get("view_id")
        if (
            source_schema_version == TRACE_SCHEMA_VERSION
            and expected_view_id is not None
            and view.view_id != expected_view_id
        ):
            raise ValueError("Trace view identifier does not match its payload.")
        expected_semantic_view_id = payload.get("semantic_view_id")
        if (
            source_schema_version == TRACE_SCHEMA_VERSION
            and expected_semantic_view_id is not None
            and view.semantic_view_id != expected_semantic_view_id
        ):
            raise ValueError(
                "Semantic trace-view identifier does not match its payload."
            )
        expected_view_version_id = payload.get("view_version_id")
        if (
            source_schema_version == TRACE_SCHEMA_VERSION
            and expected_view_version_id is not None
            and view.view_version_id != expected_view_version_id
        ):
            raise ValueError(
                "Trace-view version identifier does not match its payload."
            )
        return view

    def to_sidecar_dict(
        self,
        *,
        include_mapping: bool = True,
        include_marks: bool = True,
    ) -> dict[str, object]:
        _validate_identity_contract(self.identity_contract)
        mapping_defaults, stored_mapping_columns = (
            _mapping_storage_contract(self.mapping)
        )
        mapping_groups = (
            {
                str(mark_id): group.copy()
                for mark_id, group in self.mapping.groupby(
                    "mark_id",
                    sort=False,
                    observed=True,
                )
            }
            if include_mapping and not self.mapping.empty
            else {}
        )
        marks: list[dict[str, object]] = []
        for record in (
            self.marks.to_dict("records") if include_marks else []
        ):
            mark_id = str(record["mark_id"])
            converted = _json_compatible(record)
            mapping = mapping_groups.get(mark_id)
            if mapping is None:
                if include_mapping:
                    converted["row_ids"] = []
            else:
                converted["row_ids"] = mapping["row_id"].astype(str).tolist()
                if stored_mapping_columns:
                    converted["contributions"] = [
                        _json_compatible(
                            {
                                "row_instance_id": str(
                                    raw.get(
                                        "row_instance_id",
                                        raw.get("row_id"),
                                    )
                                ),
                                **{
                                    column: raw[column]
                                    for column in stored_mapping_columns
                                },
                            }
                        )
                        for raw in mapping.to_dict("records")
                    ]
            marks.append(converted)
        return {
            "schema_version": self.schema_version,
            "view_id": self.view_id,
            "semantic_view_id": self.semantic_view_id,
            "view_version_id": self.view_version_id,
            "view_type": self.view_type,
            "result_fingerprint": self.result_fingerprint,
            "identity_contract": _json_compatible(self.identity_contract),
            "filters": _json_compatible(self.filters),
            "formula": self.formula,
            "transformation": _json_compatible(self.transformation),
            "parent_results": _json_compatible(self.parent_results),
            "mapping_defaults": _json_compatible(mapping_defaults),
            "mapping_stored_columns": stored_mapping_columns,
            "inference_parameters": _json_compatible(
                self.inference_parameters
            ),
            "marks": marks,
        }


def prepare_network_edges(
    result: CCCResult,
    *,
    value: str = "prob",
    pathway: str | Iterable[str] | None = None,
    significant_only: bool = False,
    pvalue_cutoff: float | None = None,
) -> PreparedTraceView:
    """Prepare source-target network edges with row-level provenance."""

    frame = _filtered_rows(
        result,
        significant_only=significant_only,
        pvalue_cutoff=pvalue_cutoff,
    )
    _require_columns(frame, {"source", "target"})
    pathways = _normalize_values(pathway)
    if pathways is not None:
        _require_columns(frame, {"pathway"})
        frame = frame[frame["pathway"].astype(str).isin(pathways)].copy()
    frame["source"] = frame["source"].astype(str)
    frame["target"] = frame["target"].astype(str)
    key_columns = ["source", "target"]
    if value == "count":
        marks = (
            frame.groupby(key_columns, observed=True, sort=False)
            .agg(value=(TRACE_ROW_ID_COLUMN, "size"))
            .reset_index()
        )
        marks["value"] = marks["value"].astype(float)
        formula = "value = count(contributing rows)"
    else:
        if value not in frame.columns:
            raise ValueError(f"`{value}` is not available in interactions.")
        frame["_trace_value"] = pd.to_numeric(
            frame[value],
            errors="coerce",
        ).fillna(0.0)
        marks = (
            frame.groupby(key_columns, observed=True, sort=False)
            .agg(
                value=("_trace_value", "sum"),
                row_count=(TRACE_ROW_ID_COLUMN, "size"),
            )
            .reset_index()
        )
        formula = f"value = sum({value}) over contributing interaction rows"
    if "row_count" not in marks.columns:
        counts = (
            frame.groupby(key_columns, observed=True, sort=False)
            .size()
            .rename("row_count")
            .reset_index()
        )
        marks = marks.merge(counts, on=key_columns, how="left")
    marks = marks.sort_values(
        ["value", "source", "target"],
        ascending=[False, True, True],
        kind="stable",
    ).reset_index(drop=True)
    filters = {
        "pathways": pathways,
        "value": value,
        **_significance_filters(
            result,
            significant_only=significant_only,
            pvalue_cutoff=pvalue_cutoff,
        ),
    }
    return _finalize_view(
        result,
        view_type="network_edge",
        source_rows=frame,
        marks=marks,
        key_columns=key_columns,
        filters=filters,
        formula=formula,
    )


def prepare_pathway_bars(
    result: CCCResult,
    *,
    top_n: int | None = 30,
    significant_only: bool = False,
    pvalue_cutoff: float | None = None,
) -> PreparedTraceView:
    """Prepare pathway totals and map every bar to contributing rows."""

    if top_n is not None and top_n < 1:
        raise ValueError("`top_n` must be positive or None.")
    frame = _filtered_rows(
        result,
        significant_only=significant_only,
        pvalue_cutoff=pvalue_cutoff,
    )
    _require_columns(frame, {"pathway", "prob"})
    frame["pathway"] = frame["pathway"].astype(str)
    frame["_trace_prob"] = pd.to_numeric(
        frame["prob"],
        errors="coerce",
    ).fillna(0.0)
    marks = (
        frame.groupby("pathway", observed=True, sort=False)
        .agg(
            prob=("_trace_prob", "sum"),
            count=(TRACE_ROW_ID_COLUMN, "size"),
            mean_prob=("_trace_prob", "mean"),
        )
        .sort_values(["prob", "count"], ascending=False, kind="stable")
        .reset_index()
    )
    if top_n is not None:
        marks = marks.head(int(top_n)).copy()
    frame = frame[frame["pathway"].isin(marks["pathway"])].copy()
    filters = {
        "top_n": top_n,
        **_significance_filters(
            result,
            significant_only=significant_only,
            pvalue_cutoff=pvalue_cutoff,
        ),
    }
    return _finalize_view(
        result,
        view_type="pathway_bar",
        source_rows=frame,
        marks=marks,
        key_columns=["pathway"],
        filters=filters,
        formula=(
            "prob = sum(prob); count = count(contributing rows); "
            "mean_prob = mean(prob)"
        ),
    )


def prepare_lr_bubbles(
    result: CCCResult,
    *,
    sources: Sequence[str] | None = None,
    targets: Sequence[str] | None = None,
    pathways: Sequence[str] | None = None,
    interactions: Sequence[str] | None = None,
    top_n: int | None = None,
    top_pairs: int | None = None,
    compact_pairs: bool = False,
    size_by: str = "prob",
    max_pvalue: float | None = None,
    significant_only: bool = False,
    pvalue_cutoff: float | None = None,
) -> PreparedTraceView:
    """Prepare LR bubble marks with stable IDs and source-row mappings."""

    if size_by not in {"prob", "pvalue"}:
        raise ValueError("`size_by` must be 'prob' or 'pvalue'.")
    if top_n is not None and top_n < 1:
        raise ValueError("`top_n` must be positive or None.")
    if top_pairs is not None and top_pairs < 1:
        raise ValueError("`top_pairs` must be positive or None.")
    frame = _filtered_rows(
        result,
        significant_only=significant_only,
        pvalue_cutoff=pvalue_cutoff,
    )
    _require_columns(
        frame,
        {"source", "target", "ligand", "receptor", "pathway", "prob"},
    )
    sources_normalized = _normalize_values(sources)
    targets_normalized = _normalize_values(targets)
    pathways_normalized = _normalize_values(pathways)
    for column, selected in (
        ("source", sources_normalized),
        ("target", targets_normalized),
        ("pathway", pathways_normalized),
    ):
        frame[column] = frame[column].astype(str)
        if selected is not None:
            frame = frame[frame[column].isin(selected)].copy()
    frame["ligand"] = frame["ligand"].astype(str)
    frame["receptor"] = frame["receptor"].astype(str)
    frame["interaction"] = _interaction_labels(frame)
    interactions_normalized = _normalize_values(interactions)
    if interactions_normalized is not None:
        frame = frame[
            frame["interaction"].isin(interactions_normalized)
        ].copy()
    if max_pvalue is not None:
        if not 0 <= max_pvalue <= 1:
            raise ValueError("`max_pvalue` must be between 0 and 1.")
        if "pvalue" not in frame.columns:
            frame = frame.iloc[0:0].copy()
        else:
            pvalues = pd.to_numeric(frame["pvalue"], errors="coerce")
            frame = frame[pvalues.le(float(max_pvalue))].copy()
    if top_n is not None:
        keep_interactions = (
            frame.assign(
                _trace_prob=pd.to_numeric(
                    frame["prob"],
                    errors="coerce",
                ).fillna(0.0)
            )
            .groupby("interaction", observed=True)["_trace_prob"]
            .sum()
            .sort_values(ascending=False, kind="stable")
            .head(int(top_n))
            .index
        )
        frame = frame[frame["interaction"].isin(keep_interactions)].copy()
    frame["pair"] = (
        frame["source"].astype(str) + " -> " + frame["target"].astype(str)
    )
    if top_pairs is not None:
        keep_pairs = (
            frame.assign(
                _trace_prob=pd.to_numeric(
                    frame["prob"],
                    errors="coerce",
                ).fillna(0.0)
            )
            .groupby("pair", observed=True)["_trace_prob"]
            .sum()
            .sort_values(ascending=False, kind="stable")
            .head(int(top_pairs))
            .index
        )
        frame = frame[frame["pair"].isin(keep_pairs)].copy()
    key_columns = [
        "source",
        "target",
        "ligand",
        "receptor",
        "pathway",
        "interaction",
    ]
    frame["_trace_prob"] = pd.to_numeric(
        frame["prob"],
        errors="coerce",
    ).fillna(0.0)
    aggregations: dict[str, tuple[str, str]] = {
        "prob": ("_trace_prob", "sum"),
        "count": (TRACE_ROW_ID_COLUMN, "size"),
        "mean_prob": ("_trace_prob", "mean"),
    }
    if "pvalue" in frame.columns:
        frame["_trace_pvalue"] = pd.to_numeric(
            frame["pvalue"],
            errors="coerce",
        )
        aggregations["pvalue"] = ("_trace_pvalue", "min")
    if "qvalue" in frame.columns:
        frame["_trace_qvalue"] = pd.to_numeric(
            frame["qvalue"],
            errors="coerce",
        )
        aggregations["qvalue"] = ("_trace_qvalue", "min")
    marks = (
        frame.groupby(key_columns, observed=True, sort=False)
        .agg(**aggregations)
        .reset_index()
    )
    marks["pair"] = (
        marks["source"].astype(str) + " -> " + marks["target"].astype(str)
    )
    if compact_pairs:
        marks["pair"] = marks["pair"].map(_compact_pair)
    if size_by == "pvalue":
        if "pvalue" in marks.columns:
            pvalues = pd.to_numeric(marks["pvalue"], errors="coerce")
            marks["size_value"] = (
                -np.log10(pvalues.where(pvalues > 0))
            ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        else:
            marks["size_value"] = 0.0
    else:
        marks["size_value"] = marks["prob"]
    marks = marks.sort_values(
        ["prob", "source", "target", "interaction"],
        ascending=[False, True, True, True],
        kind="stable",
    ).reset_index(drop=True)
    filters = {
        "sources": sources_normalized,
        "targets": targets_normalized,
        "pathways": pathways_normalized,
        "interactions": interactions_normalized,
        "top_n_interactions": top_n,
        "top_n_source_target_pairs": top_pairs,
        "compact_pair_labels": bool(compact_pairs),
        "size_by": size_by,
        "max_pvalue": max_pvalue,
        **_significance_filters(
            result,
            significant_only=significant_only,
            pvalue_cutoff=pvalue_cutoff,
        ),
    }
    formula = (
        "prob = sum(prob) for identical source, target, ligand, receptor, "
        "pathway and interaction labels; size_value = prob"
        if size_by == "prob"
        else "prob = sum(prob); pvalue = min(pvalue); "
        "size_value = -log10(pvalue)"
    )
    return _finalize_view(
        result,
        view_type="lr_bubble",
        source_rows=frame,
        marks=marks,
        key_columns=key_columns,
        filters=filters,
        formula=formula,
    )


def trace_mark(
    result: CCCResult,
    prepared: PreparedTraceView,
    mark_id: str,
) -> TraceSelection:
    """Return the exact rows, filters and formula behind ``mark_id``."""

    current_fingerprint = _result_fingerprint(result)
    if prepared.result_fingerprint != current_fingerprint:
        raise ValueError(
            "Cannot trace a stale prepared view: the CCCResult content or "
            "analysis context has changed. Prepare the view again."
        )

    selected_mark = prepared.marks[
        prepared.marks["mark_id"].astype(str) == str(mark_id)
    ]
    if selected_mark.empty:
        raise KeyError(
            f"{mark_id!r} is not present in {prepared.view_type!r}."
        )
    row_ids = prepared.mapping.loc[
        prepared.mapping["mark_id"].astype(str) == str(mark_id),
    ].copy()
    if "row_instance_id" in row_ids.columns:
        row_id_values = row_ids["row_instance_id"].astype(str)
    else:
        row_id_values = row_ids["row_id"].astype(str)
    unique_row_ids = list(dict.fromkeys(row_id_values.tolist()))
    rows = result.interactions[
        result.interactions[TRACE_ROW_INSTANCE_ID_COLUMN]
        .astype(str)
        .isin(unique_row_ids)
    ].copy()
    if len(rows) != len(unique_row_ids):
        missing = sorted(
            set(unique_row_ids).difference(
                rows[TRACE_ROW_INSTANCE_ID_COLUMN].astype(str)
            )
        )
        raise ValueError(
            "Trace mapping references rows absent from this result: "
            + ", ".join(missing)
            + "."
        )
    if len(rows):
        order = {
            row_id: index
            for index, row_id in enumerate(unique_row_ids)
        }
        rows["_trace_order"] = (
            rows[TRACE_ROW_INSTANCE_ID_COLUMN]
            .astype(str)
            .map(order)
            .astype(int)
        )
        rows = (
            rows.sort_values("_trace_order", kind="stable")
            .drop(columns="_trace_order")
            .reset_index(drop=True)
        )
    return TraceSelection(
        mark_id=str(mark_id),
        view_type=prepared.view_type,
        mark=_json_compatible(selected_mark.iloc[0].to_dict()),
        rows=rows,
        filters=_json_compatible(prepared.filters),
        formula=prepared.formula,
        inference_parameters=_json_compatible(
            prepared.inference_parameters
        ),
        contributions=row_ids.reset_index(drop=True),
        transformation=_json_compatible(prepared.transformation),
        parent_results=_json_compatible(prepared.parent_results),
    )


def attach_trace(target, prepared: PreparedTraceView):
    """Attach a prepared mapping to a Matplotlib, Plotly or plotnine object."""

    _attach_trace_single(target, prepared)
    figure = getattr(target, "figure", None)
    if figure is not None and figure is not target:
        _attach_trace_single(figure, prepared)
    return target


def get_trace_views(target) -> tuple[PreparedTraceView, ...]:
    """Return mappings attached to a plotting object."""

    views = getattr(target, TRACE_VIEWS_ATTRIBUTE, ())
    return tuple(
        view for view in views if isinstance(view, PreparedTraceView)
    )


def write_trace_sidecar(
    artifact_path: str | os.PathLike[str],
    trace_source,
    *,
    sidecar_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Write a JSON mark-to-row mapping next to a PDF, SVG, HTML or image."""

    artifact = Path(artifact_path)
    views = _coerce_trace_views(trace_source)
    if not views:
        raise ValueError("No pyccc trace mapping is attached or supplied.")
    sidecar = (
        Path(sidecar_path)
        if sidecar_path is not None
        else artifact.with_name(f"{artifact.name}.trace.json")
    )
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    external_mapping: dict[str, object] | None = None
    mapping_entries = sum(len(view.mapping) for view in views)
    if mapping_entries > TRACE_EXTERNAL_MAPPING_THRESHOLD:
        mapping_path = sidecar.with_name(
            f"{sidecar.name}.mapping.jsonl.gz"
        )
        external_mapping = _write_mapping_jsonl(
            views,
            mapping_path,
            compressed=True,
        )
        view_payloads = [
            view.to_sidecar_dict(include_mapping=False)
            for view in views
        ]
    else:
        view_payloads = [view.to_sidecar_dict() for view in views]
    payload: dict[str, object] = {
        "schema": "pyccc-visual-trace",
        "schema_version": TRACE_SCHEMA_VERSION,
        "identity_contract": identity_contract(),
        "compatibility": {
            "mode": "exact-result-state",
            "result_fingerprint_required": True,
            "subset_allowed": False,
            "superset_allowed": False,
            "artifact_verification": (
                "adjacent artifact basename and SHA-256 must match when "
                "verify_artifact=True"
            ),
        },
        "artifact": artifact.name,
        "artifact_sha256": (
            _sha256_file(artifact) if artifact.is_file() else None
        ),
        "views": view_payloads,
    }
    if external_mapping is not None:
        payload["mapping_storage"] = external_mapping
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{sidecar.name}.",
            suffix=".tmp",
            dir=sidecar.parent,
            delete=False,
        ) as handle:
            handle.write(encoded)
            handle.write("\n")
            temporary_path = Path(handle.name)
        os.replace(temporary_path, sidecar)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return sidecar.resolve()


def load_trace_sidecar(
    path: str | os.PathLike[str],
    *,
    result: CCCResult | None = None,
    verify_artifact: bool = True,
) -> tuple[PreparedTraceView, ...]:
    """Load a sidecar and optionally register it on a restored result."""

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{source} is not a valid pyccc trace sidecar.") from exc
    if payload.get("schema") != "pyccc-visual-trace":
        raise ValueError(f"{source} has an unsupported trace schema.")
    source_schema_version = payload.get("schema_version")
    if source_schema_version not in SUPPORTED_TRACE_SCHEMA_VERSIONS:
        raise ValueError(
            f"{source} uses trace schema version "
            f"{source_schema_version!r}; supported versions are "
            f"{sorted(SUPPORTED_TRACE_SCHEMA_VERSIONS)}."
        )
    if source_schema_version == TRACE_SCHEMA_VERSION:
        _validate_identity_contract(payload.get("identity_contract"))
    artifact_name = payload.get("artifact")
    expected_checksum = payload.get("artifact_sha256")
    if verify_artifact and artifact_name and expected_checksum:
        artifact = source.parent / str(artifact_name)
        if not artifact.is_file():
            raise ValueError(
                f"{source} cannot verify its adjacent artifact "
                f"{artifact_name!r}; move or copy the artifact and sidecar "
                "together, or explicitly pass verify_artifact=False."
            )
        if _sha256_file(artifact) != expected_checksum:
            raise ValueError(
                f"{source} does not match the adjacent artifact checksum."
            )
    legacy_row_id_map = None
    current_fingerprint = None
    if result is not None:
        current_fingerprint = _result_fingerprint(result)
        if source_schema_version == 1:
            expected_legacy_fingerprint = _legacy_v1_result_fingerprint(result)
            view_payloads = payload.get("views", [])
            for view_payload in view_payloads:
                if (
                    str(view_payload.get("result_fingerprint", ""))
                    != expected_legacy_fingerprint
                ):
                    raise ValueError(
                        "Trace sidecar is stale or was produced from a "
                        "different CCCResult."
                    )
            legacy_row_id_map = _legacy_v1_row_id_map(result.interactions)
    views = tuple(
        PreparedTraceView.from_sidecar_dict(
            view_payload,
            legacy_row_id_map=legacy_row_id_map,
            result_fingerprint_override=(
                current_fingerprint if source_schema_version == 1 else None
            ),
        )
        for view_payload in payload.get("views", [])
    )
    if not views:
        raise ValueError(f"{source} contains no trace views.")
    mapping_storage = payload.get("mapping_storage")
    if mapping_storage is not None:
        mapping_path = _validate_external_mapping_path(
            source,
            mapping_storage,
        )
        mapping_frames = _read_mapping_jsonl(
            mapping_path,
            mapping_storage,
            compressed=True,
        )
        for view_index, view in enumerate(views):
            if view_index not in mapping_frames:
                raise ValueError(
                    f"{source} external mapping omits view {view_index}."
                )
            view.mapping = mapping_frames[view_index]
    if result is not None:
        fingerprint = current_fingerprint or _result_fingerprint(result)
        for view in views:
            if view.result_fingerprint != fingerprint:
                raise ValueError(
                    "Trace sidecar is stale or was produced from a different "
                    "CCCResult."
                )
            result._register_trace_view(view)
    return views


def _finalize_view(
    result: CCCResult,
    *,
    view_type: str,
    source_rows: pd.DataFrame,
    marks: pd.DataFrame,
    key_columns: Sequence[str],
    filters: dict[str, object],
    formula: str,
) -> PreparedTraceView:
    marks = marks.copy()
    fingerprint = _result_fingerprint(result)
    semantic_view_context = {
        "view_type": view_type,
        "filters": _json_compatible(filters),
        "formula": formula,
        "canonicalization_version": CANONICALIZATION_VERSION,
    }
    semantic_mark_ids = [
        _semantic_mark_id(
            view_type,
            semantic_view_context,
            {
                column: row[column]
                for column in key_columns
            },
        )
        for _, row in marks.iterrows()
    ]
    mark_version_ids = [
        _mark_version_id(
            semantic_mark_id,
            result_fingerprint=fingerprint,
        )
        for semantic_mark_id in semantic_mark_ids
    ]
    marks["semantic_mark_id"] = semantic_mark_ids
    marks["mark_version_id"] = mark_version_ids
    marks["mark_id"] = mark_version_ids
    ordered_columns = [
        "mark_id",
        "semantic_mark_id",
        "mark_version_id",
        *[
            column
            for column in marks.columns
            if column
            not in {"mark_id", "semantic_mark_id", "mark_version_id"}
        ],
    ]
    marks = marks[ordered_columns]
    if source_rows.empty or marks.empty:
        mapping = pd.DataFrame(
            columns=[
                "mark_id",
                "row_id",
                "row_instance_id",
                "row_content_hash",
                "biological_row_key",
                "parent_id",
                "coefficient",
                "role",
            ]
        )
    else:
        identity_columns = [
            TRACE_ROW_ID_COLUMN,
            TRACE_ROW_INSTANCE_ID_COLUMN,
            TRACE_ROW_CONTENT_HASH_COLUMN,
            TRACE_BIOLOGICAL_ROW_KEY_COLUMN,
        ]
        mapping = (
            source_rows[[*key_columns, *identity_columns]]
            .merge(
                marks[[*key_columns, "mark_id"]],
                on=list(key_columns),
                how="inner",
                validate="many_to_one",
            )[
                [
                    "mark_id",
                    TRACE_ROW_ID_COLUMN,
                    TRACE_ROW_INSTANCE_ID_COLUMN,
                    TRACE_ROW_CONTENT_HASH_COLUMN,
                    TRACE_BIOLOGICAL_ROW_KEY_COLUMN,
                ]
            ]
            .rename(
                columns={
                    TRACE_ROW_ID_COLUMN: "row_id",
                    TRACE_ROW_INSTANCE_ID_COLUMN: "row_instance_id",
                    TRACE_ROW_CONTENT_HASH_COLUMN: "row_content_hash",
                    TRACE_BIOLOGICAL_ROW_KEY_COLUMN: "biological_row_key",
                }
            )
            .reset_index(drop=True)
        )
        mapping["parent_id"] = "result:" + fingerprint
        mapping["coefficient"] = 1.0
        mapping["role"] = "contributor"
    inference_parameters = result.metadata.get("inference_parameters", {})
    parent_results = [
        {
            "parent_id": "result:" + fingerprint,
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
                "operation": "filter",
                "parameters": _json_compatible(filters),
            },
            {
                "operation": "groupby_aggregate",
                "group_by": list(key_columns),
                "formula": formula,
            },
        ],
        "contribution_semantics": {
            "coefficient": (
                "signed or weighted multiplier; 1.0 for direct contributing "
                "rows"
            ),
            "role": "contributor",
        },
    }
    prepared = PreparedTraceView(
        view_type=view_type,
        marks=marks.reset_index(drop=True),
        mapping=mapping,
        filters=_json_compatible(filters),
        formula=formula,
        result_fingerprint=fingerprint,
        inference_parameters=_json_compatible(inference_parameters),
        transformation=transformation,
        parent_results=parent_results,
        identity_contract=identity_contract(),
    )
    result._register_trace_view(prepared)
    return prepared


def _filtered_rows(
    result: CCCResult,
    *,
    significant_only: bool,
    pvalue_cutoff: float | None,
) -> pd.DataFrame:
    result._refresh_row_ids()
    frame = (
        result.significant(pvalue_cutoff)
        if significant_only
        else result.interactions.copy()
    )
    return frame


def _significance_filters(
    result: CCCResult,
    *,
    significant_only: bool,
    pvalue_cutoff: float | None,
) -> dict[str, object]:
    cutoff = result.pvalue_cutoff if pvalue_cutoff is None else pvalue_cutoff
    significance_column: str | None = None
    if significant_only:
        if (
            "qvalue" in result.interactions.columns
            and result.interactions["qvalue"].notna().any()
        ):
            significance_column = "qvalue"
        elif (
            "pvalue" in result.interactions.columns
            and result.interactions["pvalue"].notna().any()
        ):
            significance_column = "pvalue"
    return {
        "significant_only": bool(significant_only),
        "significance_column": significance_column,
        "pvalue_cutoff": float(cutoff),
    }


def _normalize_values(
    values: str | Iterable[str] | None,
) -> list[str] | None:
    if values is None:
        return None
    if isinstance(values, str):
        return [values]
    return list(dict.fromkeys(str(value) for value in values))


def _require_columns(frame: pd.DataFrame, columns: set[str]) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(
            "Interactions are missing required columns: "
            + ", ".join(sorted(missing))
            + "."
        )


def _interaction_labels(frame: pd.DataFrame) -> pd.Series:
    fallback = (
        frame["ligand"].astype(str) + " - " + frame["receptor"].astype(str)
    )
    if "interaction_name_2" not in frame.columns:
        return fallback
    labels = (
        frame["interaction_name_2"].fillna("").astype(str).str.strip()
    )
    return labels.where(labels != "", fallback)


def _compact_pair(pair: str) -> str:
    source, separator, target = str(pair).partition(" -> ")
    if not separator:
        return str(pair)
    return f"{_compact_label(source)} -> {_compact_label(target)}"


def _compact_label(label: str, max_len: int = 14) -> str:
    text = str(label)
    if len(text) <= max_len:
        return text
    return f"{text[: max_len - 1]}…"


def _result_fingerprint(result: CCCResult) -> str:
    result._refresh_row_ids()
    return _result_fingerprint_from_cached_state(result)


def _result_fingerprint_from_cached_state(result: CCCResult) -> str:
    """Fingerprint a result whose row identities were already validated.

    Archive restoration uses this internal helper only after entry checksums,
    manifest redundancy and persisted identity columns have passed.  Normal
    user-facing calls continue through :func:`_result_fingerprint`, which
    first detects in-place DataFrame edits.
    """

    context = {
        "identity_schema_version": IDENTITY_SCHEMA_VERSION,
        "canonicalization_version": CANONICALIZATION_VERSION,
        "hash_algorithm": HASH_ALGORITHM,
        "interaction_content_multiset_sha256": (
            result._interaction_content_fingerprint
        ),
        "groupby": result.groupby,
        "groups": result.groups,
        "condition": result.condition,
        "lr_name": result.lr_name,
        "pvalue_cutoff": result.pvalue_cutoff,
        "metadata": result.metadata,
        "provenance": result.provenance,
    }
    cache_key = hashlib.sha256(_canonical_json(context)).hexdigest()
    if (
        result._result_fingerprint_cache is not None
        and result._result_fingerprint_cache[0] == cache_key
    ):
        return result._result_fingerprint_cache[1]
    fingerprint = hashlib.sha256(_canonical_json(context)).hexdigest()
    result._result_fingerprint_cache = (cache_key, fingerprint)
    return fingerprint


def _legacy_v1_result_fingerprint(result: CCCResult) -> str:
    """Reproduce the trace fingerprint emitted by schema version 1."""

    payload = {
        "canonical_interaction_rows": sorted(
            _legacy_v1_canonical_interaction_rows(result.interactions)
        ),
        "groupby": result.groupby,
        "groups": result.groups,
        "condition": result.condition,
        "lr_name": result.lr_name,
        "pvalue_cutoff": result.pvalue_cutoff,
        "metadata": result.metadata,
    }
    return hashlib.sha256(_legacy_v1_canonical_json(payload)).hexdigest()


def _semantic_mark_id(
    view_type: str,
    view_context: dict[str, object],
    key: dict[str, object],
) -> str:
    payload = {"view": view_context, "key": _json_compatible(key)}
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()
    return f"semantic-mark-{view_type.replace('_', '-')}-{digest}"


def _mark_version_id(
    semantic_mark_id: str,
    *,
    result_fingerprint: str,
) -> str:
    payload = {
        "semantic_mark_id": semantic_mark_id,
        "result_fingerprint": result_fingerprint,
    }
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()
    return f"mark-version-{digest}"


def _legacy_semantic_mark_id(view_type: str, legacy_mark_id: str) -> str:
    payload = {
        "view_type": view_type,
        "legacy_mark_id": legacy_mark_id,
        "migration": "trace-schema-v1",
    }
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()
    return f"semantic-mark-legacy-{digest}"


def _canonical_json(value: object) -> bytes:
    return _canonical_bytes(value)


def _legacy_v1_canonical_json(value: object) -> bytes:
    return json.dumps(
        _json_compatible(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _validate_identity_contract(contract: object) -> None:
    if not isinstance(contract, dict):
        raise ValueError("Trace payload is missing its identity contract.")
    expected = identity_contract()
    for field in (
        "schema_version",
        "canonicalization_version",
        "hash_algorithm",
    ):
        if contract.get(field) != expected[field]:
            raise ValueError(
                f"Unsupported trace identity contract field {field!r}: "
                f"{contract.get(field)!r}."
            )


def _legacy_transformation(
    view_type: str,
    formula: str,
    filters: dict[str, object],
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "output": "marks",
        "migrated_from_trace_schema": 1,
        "steps": [
            {"operation": "filter", "parameters": filters},
            {
                "operation": "legacy_aggregate",
                "view_type": view_type,
                "formula": formula,
            },
        ],
    }


def _attach_trace_single(target, prepared: PreparedTraceView) -> None:
    existing = list(getattr(target, TRACE_VIEWS_ATTRIBUTE, ()))
    if all(view.view_id != prepared.view_id for view in existing):
        existing.append(prepared)
    setattr(target, TRACE_VIEWS_ATTRIBUTE, tuple(existing))


def _coerce_trace_views(trace_source) -> tuple[PreparedTraceView, ...]:
    if isinstance(trace_source, PreparedTraceView):
        return (trace_source,)
    if isinstance(trace_source, (list, tuple)):
        views: list[PreparedTraceView] = []
        for item in trace_source:
            views.extend(_coerce_trace_views(item))
        unique: dict[str, PreparedTraceView] = {
            view.view_id: view for view in views
        }
        return tuple(unique.values())
    return get_trace_views(trace_source)


def _mapping_storage_contract(
    mapping: pd.DataFrame,
) -> tuple[dict[str, object], list[str]]:
    """Factor constant/default mapping fields out of per-row serialization."""

    defaults: dict[str, object] = {}
    stored: list[str] = []
    derived = {
        "row_id",
        "row_instance_id",
        "row_content_hash",
        "biological_row_key",
    }
    for column in mapping.columns:
        if column in {"mark_id", *derived}:
            continue
        values = mapping[column]
        if len(values) == 0:
            continue
        first = values.iloc[0]
        try:
            is_constant = values.nunique(dropna=False) == 1
        except TypeError:
            is_constant = values.map(
                lambda value: (
                    _canonical_json(value) == _canonical_json(first)
                )
            ).all()
        if is_constant:
            defaults[column] = _json_compatible(first)
        else:
            stored.append(str(column))
    return defaults, stored


def _write_mapping_jsonl(
    views: Sequence[PreparedTraceView],
    path: Path,
    *,
    compressed: bool,
) -> dict[str, object]:
    """Stream view mappings to a compact record-array companion."""

    path.parent.mkdir(parents=True, exist_ok=True)
    schemas: list[dict[str, object]] = []
    contracts: list[tuple[dict[str, object], list[str]]] = []
    for view_index, view in enumerate(views):
        defaults, stored = _mapping_storage_contract(view.mapping)
        columns = ["mark_id", "row_instance_id", *stored]
        schemas.append(
            {
                "view_index": view_index,
                "view_id": view.view_id,
                "columns": columns,
                "defaults": defaults,
                "derived_columns": [
                    "row_id",
                    "row_content_hash",
                    "biological_row_key",
                ],
            }
        )
        contracts.append((defaults, stored))
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
        opener = gzip.open if compressed else open
        with opener(temporary_path, "wt", encoding="utf-8", newline="\n") as handle:
            for view_index, view in enumerate(views):
                _, stored = contracts[view_index]
                columns = ["mark_id", "row_instance_id", *stored]
                mapping = view.mapping
                for record in mapping.loc[:, columns].itertuples(
                    index=False,
                    name=None,
                ):
                    handle.write(
                        json.dumps(
                            [view_index, *[_json_compatible(v) for v in record]],
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                    )
                    handle.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return {
        "format": (
            "gzip-jsonl-record-array"
            if compressed
            else "jsonl-record-array"
        ),
        "schema_version": 1,
        "path": path.name,
        "sha256": _sha256_file(path),
        "entry_count": int(sum(len(view.mapping) for view in views)),
        "views": schemas,
    }


def _read_mapping_jsonl(
    path: Path,
    storage: object,
    *,
    compressed: bool,
) -> dict[int, pd.DataFrame]:
    if not isinstance(storage, dict):
        raise ValueError("Trace mapping storage metadata is invalid.")
    expected_format = (
        "gzip-jsonl-record-array"
        if compressed
        else "jsonl-record-array"
    )
    if storage.get("format") != expected_format:
        raise ValueError(
            f"Unsupported trace mapping format {storage.get('format')!r}."
        )
    if not path.is_file():
        raise ValueError(f"Trace mapping companion {path} is missing.")
    if _sha256_file(path) != storage.get("sha256"):
        raise ValueError(f"Trace mapping companion {path} failed checksum.")
    schemas = storage.get("views")
    if not isinstance(schemas, list):
        raise ValueError("Trace mapping storage has no view schemas.")
    accumulators: dict[int, dict[str, list[object]]] = {}
    defaults_by_view: dict[int, dict[str, object]] = {}
    for raw_schema in schemas:
        schema = dict(raw_schema)
        view_index = int(schema["view_index"])
        columns = [str(column) for column in schema["columns"]]
        if columns[:2] != ["mark_id", "row_instance_id"]:
            raise ValueError("Trace mapping schema has invalid key columns.")
        accumulators[view_index] = {column: [] for column in columns}
        defaults_by_view[view_index] = dict(schema.get("defaults") or {})
    opener = gzip.open if compressed else open
    observed_entries = 0
    try:
        with opener(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                view_index = int(record[0])
                if view_index not in accumulators:
                    raise ValueError(
                        "Trace mapping record references an unknown view."
                    )
                columns = list(accumulators[view_index])
                values = record[1:]
                if len(values) != len(columns):
                    raise ValueError(
                        "Trace mapping record has an invalid width."
                    )
                for column, value in zip(columns, values):
                    accumulators[view_index][column].append(value)
                observed_entries += 1
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Trace mapping companion {path} is invalid.") from exc
    if observed_entries != int(storage.get("entry_count", -1)):
        raise ValueError("Trace mapping entry count does not match metadata.")
    frames: dict[int, pd.DataFrame] = {}
    for view_index, columns in accumulators.items():
        frame = pd.DataFrame(columns)
        frame["row_id"] = frame["row_instance_id"].astype(str)
        for column, value in defaults_by_view[view_index].items():
            frame[column] = value
        frames[view_index] = frame
    return frames


def _validate_external_mapping_path(
    sidecar: Path,
    storage: object,
) -> Path:
    if not isinstance(storage, dict):
        raise ValueError(f"{sidecar} has invalid mapping-storage metadata.")
    name = str(storage.get("path", ""))
    if not name or Path(name).name != name:
        raise ValueError(f"{sidecar} has an unsafe mapping companion path.")
    return sidecar.parent / name


def write_trace_archive_payload(
    views: Sequence[PreparedTraceView],
    directory: Path,
) -> dict[str, object]:
    """Write trace view metadata, marks and mappings outside the manifest."""

    metadata_path = directory / "trace_views.jsonl"
    marks_path = directory / "trace_marks.jsonl"
    with metadata_path.open("w", encoding="utf-8", newline="\n") as handle:
        for view in views:
            handle.write(
                json.dumps(
                    view.to_sidecar_dict(
                        include_mapping=False,
                        include_marks=False,
                    ),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            )
            handle.write("\n")
    mark_count = 0
    with marks_path.open("w", encoding="utf-8", newline="\n") as handle:
        for view_index, view in enumerate(views):
            for record in view.marks.to_dict("records"):
                handle.write(
                    json.dumps(
                        [view_index, _json_compatible(record)],
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                )
                handle.write("\n")
                mark_count += 1
    mapping_path = directory / "trace_mapping.jsonl"
    mapping_storage = _write_mapping_jsonl(
        views,
        mapping_path,
        compressed=False,
    )
    return {
        "format": "pyccc-trace-archive-v1",
        "schema_version": TRACE_SCHEMA_VERSION,
        "view_metadata": {
            "path": metadata_path.name,
            "sha256": _sha256_file(metadata_path),
            "count": len(views),
        },
        "marks": {
            "path": marks_path.name,
            "sha256": _sha256_file(marks_path),
            "count": mark_count,
        },
        "mapping": mapping_storage,
    }


def read_trace_archive_payload(
    archive_path: Path,
    storage: object,
) -> tuple[PreparedTraceView, ...]:
    """Read version-2 trace payload files with checksum validation."""

    if not isinstance(storage, dict) or storage.get(
        "format"
    ) != "pyccc-trace-archive-v1":
        raise ValueError(f"{archive_path} has invalid trace storage.")
    with tempfile.TemporaryDirectory(prefix=".pyccc-trace-read-") as temporary:
        root = Path(temporary)
        extracted: dict[str, Path] = {}
        specifications = {
            "view_metadata": storage.get("view_metadata"),
            "marks": storage.get("marks"),
            "mapping": storage.get("mapping"),
        }
        try:
            with zipfile.ZipFile(archive_path, mode="r") as archive:
                for label, raw_specification in specifications.items():
                    specification = dict(raw_specification or {})
                    name = str(specification.get("path", ""))
                    if not name or Path(name).name != name:
                        raise ValueError(
                            f"{archive_path} has an unsafe trace entry."
                        )
                    target = root / name
                    digest = hashlib.sha256()
                    with archive.open(name, mode="r") as source:
                        with target.open("wb") as handle:
                            for chunk in iter(
                                lambda: source.read(1024 * 1024),
                                b"",
                            ):
                                digest.update(chunk)
                                handle.write(chunk)
                    if digest.hexdigest() != specification.get("sha256"):
                        raise ValueError(
                            f"{archive_path} failed {label} checksum."
                        )
                    extracted[label] = target
        except (KeyError, zipfile.BadZipFile) as exc:
            raise ValueError(
                f"{archive_path} is missing a trace payload."
            ) from exc
        metadata_records: list[dict[str, object]] = []
        try:
            with extracted["view_metadata"].open(
                "r",
                encoding="utf-8",
            ) as handle:
                for line in handle:
                    if line.strip():
                        metadata_records.append(json.loads(line))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"{archive_path} has invalid trace-view metadata."
            ) from exc
        if len(metadata_records) != int(
            dict(storage["view_metadata"]).get("count", -1)
        ):
            raise ValueError(
                f"{archive_path} has an invalid trace-view count."
            )
        marks_by_view: dict[int, list[dict[str, object]]] = {
            index: [] for index in range(len(metadata_records))
        }
        observed_marks = 0
        try:
            with extracted["marks"].open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    view_index, record = json.loads(line)
                    view_index = int(view_index)
                    if view_index not in marks_by_view:
                        raise ValueError(
                            "Trace mark references an unknown view."
                        )
                    marks_by_view[view_index].append(dict(record))
                    observed_marks += 1
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"{archive_path} has invalid trace marks."
            ) from exc
        if observed_marks != int(dict(storage["marks"]).get("count", -1)):
            raise ValueError(f"{archive_path} has an invalid mark count.")
        mapping_frames = _read_mapping_jsonl(
            extracted["mapping"],
            storage["mapping"],
            compressed=False,
        )
        views: list[PreparedTraceView] = []
        for view_index, metadata in enumerate(metadata_records):
            payload = dict(metadata)
            payload["marks"] = marks_by_view[view_index]
            view = PreparedTraceView.from_sidecar_dict(payload)
            if view_index not in mapping_frames:
                raise ValueError(
                    f"{archive_path} mapping omits a trace view."
                )
            view.mapping = mapping_frames[view_index]
            mapped_mark_ids = set(
                view.mapping["mark_id"].astype(str)
            )
            declared_mark_ids = set(view.marks["mark_id"].astype(str))
            unknown_mark_ids = sorted(
                mapped_mark_ids.difference(declared_mark_ids)
            )
            if unknown_mark_ids:
                raise ValueError(
                    f"{archive_path} mapping references unknown trace marks."
                )
            mapping_schemas = dict(storage["mapping"]).get("views", [])
            if view_index >= len(mapping_schemas):
                raise ValueError(
                    f"{archive_path} mapping omits a trace-view schema."
                )
            mapping_view_id = str(
                dict(mapping_schemas[view_index]).get("view_id", "")
            )
            if mapping_view_id != view.view_id:
                raise ValueError(
                    f"{archive_path} mapping belongs to another trace view."
                )
            views.append(view)
        return tuple(views)


def _hydrate_mapping_from_result(
    view: PreparedTraceView,
    result: CCCResult,
) -> None:
    """Restore derived row identities and validate every mapped instance."""

    if view.mapping.empty:
        return
    mapping = view.mapping.copy()
    if "row_instance_id" not in mapping.columns:
        mapping["row_instance_id"] = mapping["row_id"].astype(str)
    mapping["row_instance_id"] = mapping["row_instance_id"].astype(str)
    lookup_columns = [
        TRACE_ROW_INSTANCE_ID_COLUMN,
        TRACE_ROW_CONTENT_HASH_COLUMN,
        TRACE_BIOLOGICAL_ROW_KEY_COLUMN,
    ]
    lookup = result.interactions.loc[:, lookup_columns].copy()
    lookup[TRACE_ROW_INSTANCE_ID_COLUMN] = lookup[
        TRACE_ROW_INSTANCE_ID_COLUMN
    ].astype(str)
    if not lookup[TRACE_ROW_INSTANCE_ID_COLUMN].is_unique:
        raise ValueError("CCCResult row-instance identities are not unique.")
    missing = sorted(
        set(mapping["row_instance_id"]).difference(
            lookup[TRACE_ROW_INSTANCE_ID_COLUMN]
        )
    )
    if missing:
        raise ValueError(
            "Trace mapping references rows absent from this result: "
            + ", ".join(missing[:10])
            + ("..." if len(missing) > 10 else "")
            + "."
        )
    for column in ("row_content_hash", "biological_row_key"):
        if column in mapping.columns:
            mapping = mapping.drop(columns=column)
    mapping = mapping.merge(
        lookup.rename(
            columns={
                TRACE_ROW_INSTANCE_ID_COLUMN: "row_instance_id",
                TRACE_ROW_CONTENT_HASH_COLUMN: "row_content_hash",
                TRACE_BIOLOGICAL_ROW_KEY_COLUMN: "biological_row_key",
            }
        ),
        on="row_instance_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    mapping["row_id"] = mapping["row_instance_id"]
    view.mapping = mapping


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pathway_flow_table(
    result: CCCResult,
    *,
    mode: str,
    pathways: Sequence[str] | None,
    groups: Sequence[str] | None,
    top_n: int | None,
    min_prob: float,
    significant_only: bool,
) -> pd.DataFrame:
    """Prepare the canonical pathway-river table for every visual backend.

    ``min_prob`` is a strict lower bound. This keeps zero-weight aggregates out
    of the default view and gives Matplotlib, plotnine, and Plotly identical
    filtering and ordering semantics.
    """

    if mode not in {"outgoing", "incoming", "all"}:
        raise ValueError("`mode` must be 'outgoing', 'incoming', or 'all'.")
    if min_prob < 0:
        raise ValueError("`min_prob` must be non-negative.")
    if top_n is not None and top_n < 1:
        raise ValueError("`top_n` must be positive or None.")
    frame = compute_pathway_communication(
        result,
        significant_only=significant_only,
    )
    if pathways is not None:
        frame = frame[frame["pathway"].isin(pathways)]
    if mode == "outgoing":
        frame = frame.rename(columns={"source": "group"})
    elif mode == "incoming":
        frame = frame.rename(columns={"target": "group"})
    else:
        frame = pd.concat(
            [
                frame.rename(columns={"source": "group"}),
                frame.rename(columns={"target": "group"}),
            ],
            ignore_index=True,
        )
    if groups is not None:
        frame = frame[frame["group"].isin(groups)]
    flows = (
        frame.groupby(["group", "pathway"], observed=True)["prob"]
        .sum()
        .reset_index()
    )
    flows = flows[flows["prob"] > float(min_prob)]
    if top_n is not None:
        keep = (
            flows.groupby("pathway", observed=True)["prob"]
            .sum()
            .sort_values(ascending=False, kind="stable")
            .head(int(top_n))
            .index
        )
        flows = flows[flows["pathway"].isin(keep)]
    return flows.sort_values(
        ["prob", "group", "pathway"],
        ascending=[False, True, True],
        kind="stable",
    ).reset_index(drop=True)
