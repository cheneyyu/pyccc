"""Adapters for preserving external row-level CCC result semantics.

The adapters in this module deliberately keep the selected upstream metric as
``score`` rather than relabelling every imported quantity as a probability.
Every source column is retained with an ``upstream__`` prefix, while
``ScoreSpec`` and ``ImportProvenance`` record how the canonical columns were
constructed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .analysis import CCCResult


EXTERNAL_IMPORT_SCHEMA = "pyccc-external-row-result"
EXTERNAL_IMPORT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ScoreSpec:
    """Meaning and orientation of one selected upstream score.

    Parameters
    ----------
    value_column
        Column in the upstream table copied without transformation to the
        canonical ``score`` column.
    name
        Human-readable metric name, normally the upstream column name.
    semantics
        Short description of what the metric measures.
    higher_is_better
        Whether larger raw values indicate stronger communication support.
    scale
        Declared upstream scale, for example ``nonnegative`` or
        ``rank_[0,1]``. This is descriptive and does not imply calibration.
    pvalue_column, qvalue_column, filter_status_column
        Optional upstream statistical and filtering fields. They are copied
        to canonical columns without reinterpretation.
    pvalue_semantics, qvalue_semantics, filter_status_semantics
        Optional descriptions that distinguish method-specific statistics
        from the selected score and document upstream row inclusion.
    auxiliary_statistics
        Descriptions of additional upstream statistical columns that are
        preserved but are not inferential statistics for the selected score.
    """

    value_column: str
    name: str
    semantics: str
    higher_is_better: bool
    scale: str
    pvalue_column: str | None = None
    qvalue_column: str | None = None
    filter_status_column: str | None = None
    pvalue_semantics: str | None = None
    qvalue_semantics: str | None = None
    filter_status_semantics: str | None = None
    auxiliary_statistics: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["auxiliary_statistics"] = dict(self.auxiliary_statistics)
        return payload


@dataclass(frozen=True)
class ImportProvenance:
    """Identity and provenance of an imported row-level result."""

    upstream_method: str
    method_version: str
    upstream_resource: str
    resource_version: str | None
    result_type: str
    source_artifact: str | None = None
    source_sha256: str | None = None
    parameters: Mapping[str, object] = field(default_factory=dict)
    inputs: Mapping[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["parameters"] = dict(self.parameters)
        payload["inputs"] = dict(self.inputs)
        return payload


def import_cellchat_results(
    interaction_table: pd.DataFrame,
    *,
    lr_metadata: pd.DataFrame,
    groupby: str,
    groups: Sequence[str] | None = None,
    condition: str | None = None,
    score_spec: ScoreSpec | None = None,
    provenance: ImportProvenance | None = None,
    pvalue_cutoff: float = 0.05,
    interaction_key: str = "interaction_name",
) -> CCCResult:
    """Import an interaction-level CellChat R table without metric flattening.

    The function accepts the long table produced from ``object@net$prob`` or
    ``subsetCommunication`` and joins it to CellChat LR metadata. Source
    columns and LR-resource columns are retained as ``upstream__*`` and
    ``resource__*`` columns, respectively.
    """

    raw = _validated_frame(interaction_table, "interaction_table")
    metadata = _validated_frame(lr_metadata, "lr_metadata")
    _require_columns(raw, {"source", "target", interaction_key}, "CellChat")
    _require_columns(metadata, {interaction_key}, "CellChat LR metadata")
    if metadata[interaction_key].duplicated().any():
        duplicates = metadata.loc[
            metadata[interaction_key].duplicated(keep=False), interaction_key
        ].astype(str)
        raise ValueError(
            "CellChat LR metadata contains duplicate interaction keys: "
            + ", ".join(sorted(duplicates.unique())[:5])
        )

    spec = score_spec or ScoreSpec(
        value_column="prob",
        name="prob",
        semantics=(
            "CellChat computeCommunProb communication probability; retained "
            "on its native scale and not treated as cross-method calibrated"
        ),
        higher_is_better=True,
        scale="nonnegative",
        pvalue_column="pvalue" if "pvalue" in raw.columns else None,
    )
    prov = provenance or ImportProvenance(
        upstream_method="CellChat",
        method_version="unknown",
        upstream_resource="unknown",
        resource_version=None,
        result_type="interaction_level",
    )
    _validate_score_spec(raw, spec)

    joined = raw.merge(
        metadata,
        how="left",
        on=interaction_key,
        validate="many_to_one",
        suffixes=("", "__resource"),
        indicator=True,
    )
    if joined["_merge"].ne("both").any():
        missing = joined.loc[
            joined["_merge"].ne("both"), interaction_key
        ].astype(str)
        raise ValueError(
            "CellChat rows lack LR metadata for interaction keys: "
            + ", ".join(sorted(missing.unique())[:5])
        )
    joined = joined.drop(columns="_merge")

    canonical = pd.DataFrame(index=joined.index)
    canonical["source"] = joined["source"].astype(str)
    canonical["target"] = joined["target"].astype(str)
    canonical["ligand"] = _first_available(
        joined, ("ligand", "ligand__resource", "cellchat_ligand")
    ).astype(str)
    canonical["receptor"] = _first_available(
        joined, ("receptor", "receptor__resource", "cellchat_receptor")
    ).astype(str)
    canonical["pathway"] = _first_available(
        joined, ("pathway", "pathway_name", "pathway__resource"), default="unannotated"
    ).astype(str)
    canonical["interaction_name"] = joined[interaction_key].astype(str)
    canonical["condition"] = condition or ""
    canonical = _add_score_and_provenance(
        canonical,
        raw=raw,
        score_spec=spec,
        provenance=prov,
        upstream_row_ids=_composite_upstream_ids(
            raw,
            namespace="cellchat",
            semantic_columns=("source", "target", interaction_key),
        ),
    )
    canonical["ligand_is_complex"] = canonical["ligand"].map(_is_complex)
    canonical["receptor_is_complex"] = canonical["receptor"].map(_is_complex)

    canonical = pd.concat(
        [
            canonical,
            _prefixed_columns(raw, "upstream__"),
            _prefixed_resource_columns(joined, raw, interaction_key),
        ],
        axis=1,
    )
    return _make_result(
        canonical,
        groupby=groupby,
        groups=groups,
        condition=condition,
        score_spec=spec,
        provenance=prov,
        pvalue_cutoff=pvalue_cutoff,
        source_columns=list(raw.columns),
        column_map={
            "source": "source",
            "target": "target",
            "ligand": "LR metadata ligand",
            "receptor": "LR metadata receptor",
            "pathway": "LR metadata pathway/pathway_name",
        },
    )


def import_liana_results(
    liana_res: pd.DataFrame,
    *,
    groupby: str,
    groups: Sequence[str] | None = None,
    condition: str | None = None,
    score_spec: ScoreSpec | None = None,
    provenance: ImportProvenance | None = None,
    pvalue_cutoff: float = 0.05,
    pathway_map: pd.DataFrame | None = None,
) -> CCCResult:
    """Import a real LIANA ``adata.uns['liana_res']`` table.

    All LIANA metrics are kept under their original names with an
    ``upstream__`` prefix. The caller selects one metric through ``ScoreSpec``;
    its raw values are copied to ``score`` without inversion, normalization,
    or relabelling as a probability.
    """

    raw = _validated_frame(liana_res, "liana_res")
    _require_columns(
        raw,
        {"source", "target", "ligand_complex", "receptor_complex"},
        "LIANA",
    )
    if score_spec is None:
        if "magnitude_rank" not in raw.columns:
            raise ValueError(
                "LIANA result lacks `magnitude_rank`; pass an explicit ScoreSpec."
            )
        score_spec = ScoreSpec(
            value_column="magnitude_rank",
            name="magnitude_rank",
            semantics=(
                "LIANA robust-rank-aggregation magnitude rank; lower values "
                "indicate stronger support"
            ),
            higher_is_better=False,
            scale="rank_[0,1]",
            pvalue_column=(
                "cellphone_pvals" if "cellphone_pvals" in raw.columns else None
            ),
        )
    prov = provenance or ImportProvenance(
        upstream_method="LIANA+",
        method_version="unknown",
        upstream_resource="unknown",
        resource_version=None,
        result_type="liana_res",
    )
    _validate_score_spec(raw, score_spec)

    canonical = pd.DataFrame(index=raw.index)
    canonical["source"] = raw["source"].astype(str)
    canonical["target"] = raw["target"].astype(str)
    canonical["ligand"] = raw["ligand_complex"].astype(str)
    canonical["receptor"] = raw["receptor_complex"].astype(str)
    canonical["condition"] = condition or ""

    resource_columns = pd.DataFrame(index=raw.index)
    if pathway_map is None:
        canonical["pathway"] = (
            raw["pathway"].fillna("unannotated").astype(str)
            if "pathway" in raw.columns
            else "unannotated"
        )
    else:
        mapping = _validated_frame(pathway_map, "pathway_map")
        _require_columns(
            mapping,
            {"ligand_complex", "receptor_complex", "pathway"},
            "LIANA pathway map",
        )
        if mapping.duplicated(
            ["ligand_complex", "receptor_complex"], keep=False
        ).any():
            raise ValueError(
                "LIANA pathway_map must contain at most one pathway per pair."
            )
        joined = raw[["ligand_complex", "receptor_complex"]].merge(
            mapping,
            how="left",
            on=["ligand_complex", "receptor_complex"],
            validate="many_to_one",
        )
        canonical["pathway"] = joined["pathway"].fillna("unannotated").astype(str)
        resource_columns = _prefixed_columns(
            joined.drop(
                columns=["ligand_complex", "receptor_complex"],
                errors="ignore",
            ),
            "resource__",
        )

    canonical = _add_score_and_provenance(
        canonical,
        raw=raw,
        score_spec=score_spec,
        provenance=prov,
        upstream_row_ids=_composite_upstream_ids(
            raw,
            namespace="liana",
            semantic_columns=(
                "source",
                "target",
                "ligand_complex",
                "receptor_complex",
            ),
        ),
    )
    canonical["ligand_is_complex"] = canonical["ligand"].map(_is_complex)
    canonical["receptor_is_complex"] = canonical["receptor"].map(_is_complex)
    canonical = pd.concat(
        [canonical, _prefixed_columns(raw, "upstream__"), resource_columns],
        axis=1,
    )
    return _make_result(
        canonical,
        groupby=groupby,
        groups=groups,
        condition=condition,
        score_spec=score_spec,
        provenance=prov,
        pvalue_cutoff=pvalue_cutoff,
        source_columns=list(raw.columns),
        column_map={
            "source": "source",
            "target": "target",
            "ligand": "ligand_complex",
            "receptor": "receptor_complex",
            "pathway": "optional caller-supplied pathway_map",
        },
    )


def _add_score_and_provenance(
    canonical: pd.DataFrame,
    *,
    raw: pd.DataFrame,
    score_spec: ScoreSpec,
    provenance: ImportProvenance,
    upstream_row_ids: pd.Series,
) -> pd.DataFrame:
    canonical = canonical.copy()
    canonical["score"] = pd.to_numeric(
        raw[score_spec.value_column], errors="coerce"
    )
    canonical["score_name"] = score_spec.name
    canonical["score_semantics"] = score_spec.semantics
    canonical["higher_is_better"] = bool(score_spec.higher_is_better)
    canonical["score_scale"] = score_spec.scale
    canonical["pvalue"] = (
        pd.to_numeric(raw[score_spec.pvalue_column], errors="coerce")
        if score_spec.pvalue_column
        else pd.NA
    )
    canonical["qvalue"] = (
        pd.to_numeric(raw[score_spec.qvalue_column], errors="coerce")
        if score_spec.qvalue_column
        else pd.NA
    )
    canonical["upstream_filter_status"] = (
        raw[score_spec.filter_status_column].astype("string")
        if score_spec.filter_status_column
        else "included_in_upstream_export; explicit filter flag not provided"
    )
    canonical["pvalue_semantics"] = score_spec.pvalue_semantics or ""
    canonical["qvalue_semantics"] = score_spec.qvalue_semantics or ""
    canonical["filter_status_semantics"] = (
        score_spec.filter_status_semantics
        or (
            "row was present in the imported upstream table; no explicit "
            "per-row filter flag was supplied"
        )
    )
    canonical["upstream_row_id"] = upstream_row_ids.astype(str)
    canonical["upstream_row_id_origin"] = "generated_semantic_key_with_occurrence"
    canonical["upstream_method"] = provenance.upstream_method
    canonical["upstream_method_version"] = provenance.method_version
    canonical["upstream_resource"] = provenance.upstream_resource
    canonical["upstream_resource_version"] = provenance.resource_version or ""
    return canonical


def _make_result(
    interactions: pd.DataFrame,
    *,
    groupby: str,
    groups: Sequence[str] | None,
    condition: str | None,
    score_spec: ScoreSpec,
    provenance: ImportProvenance,
    pvalue_cutoff: float,
    source_columns: list[object],
    column_map: Mapping[str, str],
) -> CCCResult:
    if groups is None:
        groups = sorted(
            set(interactions["source"].astype(str)).union(
                interactions["target"].astype(str)
            )
        )
    metadata = {
        "external_import": {
            "schema": EXTERNAL_IMPORT_SCHEMA,
            "schema_version": EXTERNAL_IMPORT_SCHEMA_VERSION,
            "score_spec": score_spec.to_dict(),
            "provenance": provenance.to_dict(),
            "source_columns": [str(column) for column in source_columns],
            "canonical_column_map": dict(column_map),
            "raw_column_policy": (
                "Every upstream input column is retained with the "
                "`upstream__` prefix."
            ),
            "score_transform": "identity",
        },
        "score_semantics": score_spec.semantics,
        "inference_parameters": {
            "mode": "imported_row_level_result",
            "upstream_method": provenance.upstream_method,
            "method_version": provenance.method_version,
            "upstream_resource": provenance.upstream_resource,
            "resource_version": provenance.resource_version,
            "selected_metric": score_spec.to_dict(),
            "upstream_parameters": dict(provenance.parameters),
        },
    }
    provenance_inputs = dict(provenance.inputs)
    if provenance.source_artifact and provenance.source_sha256:
        provenance_inputs.setdefault(
            "upstream_result",
            {
                "artifact": provenance.source_artifact,
                "sha256": provenance.source_sha256,
                "method": provenance.upstream_method,
                "method_version": provenance.method_version,
            },
        )
    return CCCResult(
        interactions=interactions,
        groupby=groupby,
        groups=[str(group) for group in groups],
        condition=condition,
        lr_name=(
            f"{provenance.upstream_method}:{provenance.upstream_resource}"
        ),
        pvalue_cutoff=float(pvalue_cutoff),
        metadata=metadata,
        provenance={
            "inputs": provenance_inputs,
            "upstream_result": provenance.to_dict(),
        },
    )


def _composite_upstream_ids(
    frame: pd.DataFrame,
    *,
    namespace: str,
    semantic_columns: Sequence[str],
) -> pd.Series:
    _require_columns(frame, set(semantic_columns), namespace)
    payloads = frame.loc[:, list(semantic_columns)].astype("string").fillna("<NA>")
    base_ids = payloads.apply(
        lambda row: namespace
        + "-"
        + hashlib.sha256(
            json.dumps(
                row.tolist(),
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:24],
        axis=1,
    )
    occurrence = base_ids.groupby(base_ids, sort=False).cumcount()
    return base_ids + "-" + occurrence.map(lambda value: f"{int(value):08d}")


def _prefixed_columns(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    prefixed = frame.copy()
    prefixed.columns = [prefix + str(column) for column in prefixed.columns]
    return prefixed.reset_index(drop=True)


def _prefixed_resource_columns(
    joined: pd.DataFrame,
    raw: pd.DataFrame,
    interaction_key: str,
) -> pd.DataFrame:
    raw_names = {str(column) for column in raw.columns}
    columns = []
    for column in joined.columns:
        name = str(column)
        if name == interaction_key or name in raw_names:
            continue
        columns.append(column)
    return _prefixed_columns(joined.loc[:, columns], "resource__")


def _first_available(
    frame: pd.DataFrame,
    candidates: Sequence[str],
    *,
    default: str | None = None,
) -> pd.Series:
    for candidate in candidates:
        if candidate in frame.columns:
            return frame[candidate]
    if default is None:
        raise ValueError(
            "None of the required columns are available: "
            + ", ".join(candidates)
        )
    return pd.Series(default, index=frame.index, dtype="string")


def _validate_score_spec(frame: pd.DataFrame, spec: ScoreSpec) -> None:
    required = {spec.value_column}
    for optional in (
        spec.pvalue_column,
        spec.qvalue_column,
        spec.filter_status_column,
    ):
        if optional:
            required.add(optional)
    _require_columns(frame, required, "score specification")
    numeric = pd.to_numeric(frame[spec.value_column], errors="coerce")
    if numeric.notna().sum() == 0:
        raise ValueError(
            f"Selected score column {spec.value_column!r} contains no numeric values."
        )


def _validated_frame(value: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise TypeError(f"`{name}` must be a pandas DataFrame.")
    if not value.columns.is_unique:
        raise ValueError(f"`{name}` must have unique column names.")
    return value.reset_index(drop=True).copy()


def _require_columns(
    frame: pd.DataFrame,
    columns: set[str],
    context: str,
) -> None:
    missing = sorted(columns.difference(str(column) for column in frame.columns))
    if missing:
        raise ValueError(f"{context} is missing required columns: {missing}")


def _is_complex(value: Any) -> bool:
    text = str(value)
    return "_" in text or "+" in text


def artifact_sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of an imported source artifact."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
