from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import datetime as datetime_module
from functools import lru_cache
import hashlib
from importlib import metadata as importlib_metadata
import json
import os
import platform
from pathlib import Path
import tempfile
from typing import Iterable, Sequence
import unicodedata
import warnings
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse
from scipy import stats

from .database import CellChatDB, normalize_lr_table

VALID_AGGREGATES = {"mean", "clipped_mean", "gated_mean", "median", "tri_mean", "truncated_mean", "truncatedMean"}
VALID_SCORE_METHODS = {"sqrt", "cellchat"}
VALID_COMPLEX_AGGREGATES = {"auto", "min", "geometric_mean"}
VALID_DE_METHODS = {"mean", "wilcoxon"}
VALID_ARRAY_BACKENDS = {"cpu", "numpy"}
VALID_FDR_SCOPES = {"global", "source_target", "lr"}
CCC_RESULT_FORMAT = "pyccc-result"
CCC_RESULT_FORMAT_VERSION = 2
SUPPORTED_CCC_RESULT_FORMAT_VERSIONS = {1, 2}
IDENTITY_SCHEMA_VERSION = 2
CANONICALIZATION_VERSION = "pyccc-canonical-v2"
HASH_ALGORITHM = "sha256"
TRUSTED_ARCHIVE_HYDRATION_VERSION = 1
MANIFEST_STATE_SCHEMA_VERSION = 1
TRACE_ROW_ID_COLUMN = "row_id"
TRACE_BIOLOGICAL_ROW_KEY_COLUMN = "biological_row_key"
TRACE_ROW_INSTANCE_ID_COLUMN = "row_instance_id"
TRACE_ROW_CONTENT_HASH_COLUMN = "row_content_hash"
TRACE_IDENTITY_COLUMNS = frozenset(
    {
        TRACE_ROW_ID_COLUMN,
        TRACE_BIOLOGICAL_ROW_KEY_COLUMN,
        TRACE_ROW_INSTANCE_ID_COLUMN,
        TRACE_ROW_CONTENT_HASH_COLUMN,
    }
)
BIOLOGICAL_ROW_KEY_COLUMNS = (
    "dataset",
    "sample",
    "condition",
    "source",
    "target",
    "ligand",
    "receptor",
    "pathway",
)


@dataclass
class CCCResult:
    """Result of CellChat-like communication inference."""

    interactions: pd.DataFrame
    groupby: str
    groups: list[str]
    condition: str | None = None
    lr_name: str = "custom"
    pvalue_cutoff: float = 0.05
    metadata: dict[str, object] = field(default_factory=dict)
    provenance: dict[str, object] = field(default_factory=dict)
    _trace_views: dict[str, object] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )
    _identity_state_signature: str = field(
        default="",
        init=False,
        repr=False,
        compare=False,
    )
    _interaction_content_fingerprint: str = field(
        default="",
        init=False,
        repr=False,
        compare=False,
    )
    _result_fingerprint_cache: tuple[str, str] | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        original_interactions = self.interactions.copy()
        self.interactions = ensure_row_ids(
            original_interactions,
            biological_context={"condition": self.condition},
        )
        self._identity_state_signature = _result_identity_state_signature(
            self.interactions,
            condition=self.condition,
        )
        self._interaction_content_fingerprint = (
            _content_hash_multiset_fingerprint(self.interactions)
        )
        self.groups = [str(group) for group in self.groups]
        self.metadata = dict(self.metadata or {})
        self.provenance = _normalize_provenance(
            self.provenance,
            self.interactions,
            metadata=self.metadata,
        )

    def significant(self, pvalue_cutoff: float | None = None) -> pd.DataFrame:
        cutoff = self.pvalue_cutoff if pvalue_cutoff is None else pvalue_cutoff
        if "qvalue" in self.interactions.columns and self.interactions["qvalue"].notna().any():
            return self.interactions[self.interactions["qvalue"] <= cutoff].copy()
        if "pvalue" not in self.interactions.columns:
            return self.interactions.copy()
        if not self.interactions["pvalue"].notna().any():
            return self.interactions.iloc[0:0].copy()
        return self.interactions[self.interactions["pvalue"] <= cutoff].copy()

    def network(
        self,
        *,
        value: str = "prob",
        pathway: str | Iterable[str] | None = None,
        significant_only: bool = False,
        pvalue_cutoff: float | None = None,
    ) -> pd.DataFrame:
        """Return a source-by-target network matrix."""

        df = self.significant(pvalue_cutoff) if significant_only else self.interactions
        if pathway is not None:
            pathways = {pathway} if isinstance(pathway, str) else set(pathway)
            df = df[df["pathway"].isin(pathways)]
        if value == "count":
            mat = pd.crosstab(df["source"], df["target"])
        else:
            if value not in df.columns:
                raise ValueError(f"`{value}` is not available in interactions.")
            mat = df.pivot_table(index="source", columns="target", values=value, aggfunc="sum", fill_value=0.0)
        return mat.reindex(index=self.groups, columns=self.groups, fill_value=0.0)

    def pathway_summary(self, *, significant_only: bool = False) -> pd.DataFrame:
        df = self.significant() if significant_only else self.interactions
        return (
            df.groupby("pathway", observed=True)
            .agg(prob=("prob", "sum"), count=("prob", "size"), mean_prob=("prob", "mean"))
            .sort_values(["prob", "count"], ascending=False)
            .reset_index()
        )

    def lr_summary(self, *, significant_only: bool = False) -> pd.DataFrame:
        df = self.significant() if significant_only else self.interactions
        return (
            df.groupby(["ligand", "receptor", "pathway"], observed=True)
            .agg(prob=("prob", "sum"), count=("prob", "size"), mean_prob=("prob", "mean"))
            .sort_values(["prob", "count"], ascending=False)
            .reset_index()
        )

    @property
    def trace_views(self) -> tuple[object, ...]:
        """Prepared visual views registered on this result."""

        return tuple(self._trace_views.values())

    def prepare_network_edges(
        self,
        *,
        value: str = "prob",
        pathway: str | Iterable[str] | None = None,
        significant_only: bool = False,
        pvalue_cutoff: float | None = None,
    ):
        """Prepare and register a traceable source-target network view."""

        from ._plot_data import prepare_network_edges

        return prepare_network_edges(
            self,
            value=value,
            pathway=pathway,
            significant_only=significant_only,
            pvalue_cutoff=pvalue_cutoff,
        )

    def prepare_pathway_bars(
        self,
        *,
        top_n: int | None = 30,
        significant_only: bool = False,
        pvalue_cutoff: float | None = None,
    ):
        """Prepare and register a traceable pathway-ranking view."""

        from ._plot_data import prepare_pathway_bars

        return prepare_pathway_bars(
            self,
            top_n=top_n,
            significant_only=significant_only,
            pvalue_cutoff=pvalue_cutoff,
        )

    def prepare_lr_bubbles(
        self,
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
    ):
        """Prepare and register a traceable LR-bubble view."""

        from ._plot_data import prepare_lr_bubbles

        return prepare_lr_bubbles(
            self,
            sources=sources,
            targets=targets,
            pathways=pathways,
            interactions=interactions,
            top_n=top_n,
            top_pairs=top_pairs,
            compact_pairs=compact_pairs,
            size_by=size_by,
            max_pvalue=max_pvalue,
            significant_only=significant_only,
            pvalue_cutoff=pvalue_cutoff,
        )

    def trace(self, mark_id: str):
        """Resolve a registered visual mark to rows, filters and formula."""

        matches = [
            view
            for view in self._trace_views.values()
            if "mark_id" in view.marks.columns
            and view.marks["mark_id"].astype(str).eq(str(mark_id)).any()
        ]
        if not matches:
            raise KeyError(f"No registered trace view contains {mark_id!r}.")
        if len(matches) > 1:
            raise ValueError(
                f"{mark_id!r} occurs in more than one registered trace view."
            )
        return matches[0].trace(self, str(mark_id))

    def load_trace_sidecar(
        self,
        path: str | os.PathLike[str],
        *,
        verify_artifact: bool = True,
    ):
        """Register mappings from a ``*.trace.json`` sidecar."""

        from ._plot_data import load_trace_sidecar

        return load_trace_sidecar(
            path,
            result=self,
            verify_artifact=verify_artifact,
        )

    def _refresh_row_ids(self) -> None:
        """Recompute content-derived row identities after in-place edits."""

        current_signature = _result_identity_state_signature(
            self.interactions,
            condition=self.condition,
        )
        if current_signature == self._identity_state_signature:
            return
        self.interactions = ensure_row_ids(
            self.interactions,
            biological_context={"condition": self.condition},
        )
        self._identity_state_signature = _result_identity_state_signature(
            self.interactions,
            condition=self.condition,
        )
        self._interaction_content_fingerprint = (
            _content_hash_multiset_fingerprint(self.interactions)
        )
        self._result_fingerprint_cache = None

    def _register_trace_view(self, view) -> None:
        from ._plot_data import (
            _hydrate_mapping_from_result,
            _result_fingerprint,
        )

        current_fingerprint = _result_fingerprint(self)
        if str(view.result_fingerprint) != current_fingerprint:
            raise ValueError(
                "Cannot register a stale trace view: the CCCResult content "
                "or analysis context has changed."
            )
        self._trace_views = {
            view_id: registered
            for view_id, registered in self._trace_views.items()
            if getattr(registered, "result_fingerprint", None)
            == current_fingerprint
        }
        _hydrate_mapping_from_result(view, self)
        self._trace_views[str(view.view_id)] = view

    def to_file(self, path: str | os.PathLike[str]) -> Path:
        """Persist the result in a portable, non-pickle ``.pyccc`` archive.

        Version 2 stores the interaction table as streaming JSON Lines plus a
        dtype schema inside a ZIP container.  This avoids constructing one
        nested JSON object for the entire table.  Every payload is
        integrity-checked on read.  Version 1 archives remain readable.
        """

        from ._plot_data import (
            _result_fingerprint,
            write_trace_archive_payload,
        )

        current_fingerprint = _result_fingerprint(self)
        stale_views = [
            str(view.view_id)
            for view in self._trace_views.values()
            if getattr(view, "result_fingerprint", None)
            != current_fingerprint
        ]
        if stale_views:
            raise ValueError(
                "Cannot write a CCCResult archive with stale registered "
                "trace views. Re-prepare the visual views after changing "
                "the interaction table or analysis context."
            )

        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.TemporaryDirectory(
                prefix=f".{output.name}.payload.",
                dir=output.parent,
            ) as temporary_directory:
                temporary_root = Path(temporary_directory)
                table_path = temporary_root / "interactions.jsonl"
                schema_path = temporary_root / "interaction_schema.json"
                _write_dataframe_jsonl(
                    self.interactions,
                    table_path=table_path,
                    schema_path=schema_path,
                )
                storage = {
                    "format": "jsonl-record-array",
                    "table": table_path.name,
                    "table_sha256": _sha256_path(table_path),
                    "schema": schema_path.name,
                    "schema_sha256": _sha256_path(schema_path),
                    "n_rows": int(len(self.interactions)),
                    "n_columns": int(len(self.interactions.columns)),
                    "trusted_hydration": {
                        "version": TRUSTED_ARCHIVE_HYDRATION_VERSION,
                        "identity_columns_sha256": (
                            _archive_identity_columns_sha256(
                                self.interactions,
                                validate=True,
                            )
                        ),
                        "content_multiset_sha256": (
                            self._interaction_content_fingerprint
                        ),
                    },
                }
                trace_storage = None
                if self._trace_views:
                    trace_storage = write_trace_archive_payload(
                        tuple(self._trace_views.values()),
                        temporary_root,
                    )
                manifest = {
                    "format": CCC_RESULT_FORMAT,
                    "format_version": CCC_RESULT_FORMAT_VERSION,
                    "identity_contract": identity_contract(),
                    "interaction_storage": storage,
                    "result_fingerprint": current_fingerprint,
                    "result": {
                        "groupby": str(self.groupby),
                        "groups": list(self.groups),
                        "condition": self.condition,
                        "lr_name": str(self.lr_name),
                        "pvalue_cutoff": float(self.pvalue_cutoff),
                        "metadata": _json_compatible(self.metadata),
                        "provenance": _json_compatible(self.provenance),
                    },
                    "trace_storage": trace_storage,
                }
                manifest["manifest_state"] = {
                    "schema_version": MANIFEST_STATE_SCHEMA_VERSION,
                    "sha256": _manifest_state_sha256(manifest),
                }
                manifest_path = temporary_root / "manifest.json"
                manifest_path.write_text(
                    json.dumps(
                        manifest,
                        ensure_ascii=False,
                        indent=2,
                        sort_keys=True,
                        allow_nan=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                with tempfile.NamedTemporaryFile(
                    prefix=f".{output.name}.",
                    suffix=".tmp",
                    dir=output.parent,
                    delete=False,
                ) as handle:
                    temporary_path = Path(handle.name)
                with zipfile.ZipFile(
                    temporary_path,
                    mode="w",
                    compression=zipfile.ZIP_DEFLATED,
                ) as archive:
                    for payload_path in sorted(
                        temporary_root.iterdir(),
                        key=lambda path: path.name,
                    ):
                        archive.write(payload_path, payload_path.name)
            os.replace(temporary_path, output)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
        return output.resolve()

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> CCCResult:
        """Restore a :class:`CCCResult` written by :meth:`to_file`."""

        source = Path(path)
        try:
            with zipfile.ZipFile(source, mode="r") as archive:
                manifest = json.loads(archive.read("manifest.json"))
        except (KeyError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
            raise ValueError(f"{source} is not a valid pyccc result archive.") from exc

        if manifest.get("format") != CCC_RESULT_FORMAT:
            raise ValueError(f"{source} has an unsupported result format.")
        format_version = manifest.get("format_version")
        if format_version not in SUPPORTED_CCC_RESULT_FORMAT_VERSIONS:
            raise ValueError(
                f"{source} uses result format version "
                f"{format_version!r}; supported versions are "
                f"{sorted(SUPPORTED_CCC_RESULT_FORMAT_VERSIONS)}."
            )
        if format_version == 2:
            _validate_archive_identity_contract(
                manifest.get("identity_contract"),
                source=source,
            )
            _validate_manifest_state(manifest, source=source)
        if format_version == 1:
            interactions = _read_v1_interactions(source, manifest)
        else:
            interactions = _read_v2_interactions(source, manifest)
        result_data = manifest.get("result", {})
        if not isinstance(result_data, dict):
            raise ValueError(f"{source} has invalid result metadata.")
        required = {
            "groupby",
            "groups",
            "condition",
            "lr_name",
            "pvalue_cutoff",
            "metadata",
        }
        missing = required.difference(result_data)
        if missing:
            raise ValueError(
                f"{source} is missing result fields: {', '.join(sorted(missing))}."
            )
        trusted_content_fingerprint = None
        if format_version == 2:
            trusted_content_fingerprint = (
                _validate_trusted_archive_hydration(
                    interactions,
                    manifest,
                    source=source,
                )
            )
        trusted_restore = trusted_content_fingerprint is not None
        if trusted_restore:
            restored = cls._from_verified_v2_payload(
                interactions=interactions,
                result_data=result_data,
                content_fingerprint=trusted_content_fingerprint,
            )
        else:
            restored = cls(
                interactions=interactions,
                groupby=str(result_data["groupby"]),
                groups=[str(group) for group in result_data["groups"]],
                condition=result_data["condition"],
                lr_name=str(result_data["lr_name"]),
                pvalue_cutoff=float(result_data["pvalue_cutoff"]),
                metadata=dict(result_data["metadata"] or {}),
                provenance=dict(result_data.get("provenance") or {}),
            )
        from ._plot_data import (
            PreparedTraceView,
            _legacy_v1_result_fingerprint,
            _result_fingerprint,
            _result_fingerprint_from_cached_state,
            read_trace_archive_payload,
        )

        current_fingerprint = (
            _result_fingerprint_from_cached_state(restored)
            if trusted_restore
            else _result_fingerprint(restored)
        )
        if format_version == 2:
            expected_result_fingerprint = manifest.get("result_fingerprint")
            if expected_result_fingerprint != current_fingerprint:
                raise ValueError(
                    f"{source} failed result-fingerprint validation."
                )
        if format_version == 2 and manifest.get("trace_storage"):
            for view in read_trace_archive_payload(
                source,
                manifest["trace_storage"],
            ):
                if view.result_fingerprint != current_fingerprint:
                    raise ValueError(
                        f"{source} contains a trace view for another result."
                    )
                if trusted_restore:
                    restored._register_verified_archive_trace_view(
                        view,
                        result_fingerprint=current_fingerprint,
                    )
                else:
                    restored._register_trace_view(view)
        if manifest.get("trace_views"):
            legacy_row_id_map = None
            legacy_result_fingerprint = None
            if format_version == 1:
                legacy_row_id_map = _legacy_v1_row_id_map(
                    restored.interactions
                )
                legacy_result_fingerprint = _legacy_v1_result_fingerprint(
                    restored
                )
            for payload in manifest["trace_views"]:
                view = PreparedTraceView.from_sidecar_dict(
                    payload,
                    legacy_row_id_map=legacy_row_id_map,
                    result_fingerprint_override=(
                        current_fingerprint if format_version == 1 else None
                    ),
                )
                payload_fingerprint = str(
                    payload.get("result_fingerprint", "")
                )
                if (
                    format_version == 1
                    and payload_fingerprint != legacy_result_fingerprint
                ):
                    raise ValueError(
                        f"{source} contains a legacy trace view for another "
                        "result."
                    )
                if view.result_fingerprint != current_fingerprint:
                    raise ValueError(
                        f"{source} contains a trace view for another result."
                    )
                if trusted_restore:
                    restored._register_verified_archive_trace_view(
                        view,
                        result_fingerprint=current_fingerprint,
                    )
                else:
                    restored._register_trace_view(view)
        return restored

    @classmethod
    def _from_verified_v2_payload(
        cls,
        *,
        interactions: pd.DataFrame,
        result_data: dict[str, object],
        content_fingerprint: str,
    ) -> CCCResult:
        """Hydrate a checksum-validated v2 payload without rebuilding IDs.

        This path is intentionally private.  It is reachable only after the
        archive entry checksums, manifest-state digest, identity-column
        structure and redundant identity digest have all been validated.
        A fresh in-memory mutation baseline is still computed so subsequent
        in-place edits retain the ordinary fail-closed stale-view behavior.
        """

        metadata = result_data.get("metadata")
        provenance = result_data.get("provenance", {})
        groups = result_data.get("groups")
        if not isinstance(metadata, dict):
            raise ValueError("A version-2 result has invalid metadata.")
        if not isinstance(provenance, dict):
            raise ValueError("A version-2 result has invalid provenance.")
        if not isinstance(groups, list):
            raise ValueError("A version-2 result has invalid groups.")
        restored = cls.__new__(cls)
        restored.interactions = interactions
        restored.groupby = str(result_data["groupby"])
        restored.groups = [str(group) for group in groups]
        restored.condition = result_data["condition"]
        restored.lr_name = str(result_data["lr_name"])
        restored.pvalue_cutoff = float(result_data["pvalue_cutoff"])
        restored.metadata = dict(metadata)
        restored.provenance = dict(provenance)
        restored._trace_views = {}
        restored._identity_state_signature = (
            _result_identity_state_signature(
                interactions,
                condition=restored.condition,
            )
        )
        restored._interaction_content_fingerprint = str(
            content_fingerprint
        )
        restored._result_fingerprint_cache = None
        return restored

    def _register_verified_archive_trace_view(
        self,
        view,
        *,
        result_fingerprint: str,
    ) -> None:
        """Register a view already bound to a verified archive result."""

        from ._plot_data import _hydrate_mapping_from_result

        if str(view.result_fingerprint) != str(result_fingerprint):
            raise ValueError(
                "Cannot register an archive trace view for another result."
            )
        if str(view.view_id) in self._trace_views:
            raise ValueError(
                "A result archive contains duplicate trace-view identities."
            )
        _hydrate_mapping_from_result(view, self)
        self._trace_views[str(view.view_id)] = view


def ensure_row_ids(
    interactions: pd.DataFrame,
    *,
    biological_context: dict[str, object] | None = None,
) -> pd.DataFrame:
    """Attach the versioned three-level interaction-row identity contract.

    ``biological_row_key`` hashes the available semantic endpoint/context
    columns and deliberately ignores scores and arbitrary metadata.
    ``row_content_hash`` hashes every non-identity field in the current row.
    ``row_instance_id`` adds an occurrence suffix so exact duplicate records
    retain multiplicity.  The historical ``row_id`` column remains an alias
    of ``row_instance_id``.

    Row and column reordering do not change the *set* of identities.  Exact
    duplicates are indistinguishable records, so their occurrence suffixes
    identify multiplicity rather than an intrinsic ordering between copies.
    """

    if not isinstance(interactions, pd.DataFrame):
        raise TypeError("`interactions` must be a pandas DataFrame.")
    frame = interactions.drop(
        columns=[
            column
            for column in interactions.columns
            if str(column) in TRACE_IDENTITY_COLUMNS
        ],
        errors="ignore",
    ).copy()
    canonical_rows = _canonical_interaction_rows(frame)
    if not canonical_rows:
        empty = pd.Series(index=frame.index, dtype="string")
        frame[TRACE_BIOLOGICAL_ROW_KEY_COLUMN] = empty
        frame[TRACE_ROW_CONTENT_HASH_COLUMN] = empty
        frame[TRACE_ROW_INSTANCE_ID_COLUMN] = empty
        frame[TRACE_ROW_ID_COLUMN] = empty
        return frame

    biological_frame = frame
    biological_context = dict(biological_context or {})
    for column, value in biological_context.items():
        if column in BIOLOGICAL_ROW_KEY_COLUMNS and column not in frame.columns:
            biological_frame = biological_frame.assign(**{column: value})
    biological_rows = _canonical_biological_rows(biological_frame)
    content_by_digest: dict[str, str] = {}
    biological_by_digest: dict[str, str] = {}
    occurrences: dict[str, int] = {}
    biological_keys: list[str] = []
    content_hashes: list[str] = []
    row_instance_ids: list[str] = []
    for canonical_row, canonical_biological_row in zip(
        canonical_rows,
        biological_rows,
    ):
        content_digest = _sha256_text(canonical_row)
        biological_digest = _sha256_text(canonical_biological_row)
        _assert_no_hash_collision(
            content_by_digest,
            content_digest,
            canonical_row,
            identity_kind="row content",
        )
        _assert_no_hash_collision(
            biological_by_digest,
            biological_digest,
            canonical_biological_row,
            identity_kind="biological row",
        )
        occurrence = occurrences.get(content_digest, 0)
        occurrences[content_digest] = occurrence + 1
        biological_keys.append(f"bio-sha256-{biological_digest}")
        content_hashes.append(f"content-sha256-{content_digest}")
        row_instance_ids.append(
            f"row-sha256-{content_digest}-{occurrence:08d}"
        )
    frame[TRACE_BIOLOGICAL_ROW_KEY_COLUMN] = biological_keys
    frame[TRACE_ROW_CONTENT_HASH_COLUMN] = content_hashes
    frame[TRACE_ROW_INSTANCE_ID_COLUMN] = row_instance_ids
    frame[TRACE_ROW_ID_COLUMN] = row_instance_ids
    return frame


def _canonical_interaction_rows(interactions: pd.DataFrame) -> list[str]:
    """Encode complete non-identity rows independently of column order."""

    return _canonical_rows_for_columns(
        interactions,
        [
            column
            for column in interactions.columns
            if str(column) not in TRACE_IDENTITY_COLUMNS
        ],
    )


def _canonical_biological_rows(interactions: pd.DataFrame) -> list[str]:
    """Encode semantic row keys without scores or unrelated metadata."""

    by_name = {str(column): column for column in interactions.columns}
    semantic_columns = [
        by_name[name]
        for name in BIOLOGICAL_ROW_KEY_COLUMNS
        if name in by_name
    ]
    if not semantic_columns:
        raise ValueError(
            "Interaction rows require at least one biological identity "
            "column among: "
            + ", ".join(BIOLOGICAL_ROW_KEY_COLUMNS)
            + "."
        )
    return _canonical_rows_for_columns(interactions, semantic_columns)


def _canonical_rows_for_columns(
    interactions: pd.DataFrame,
    columns: Sequence[object],
) -> list[str]:
    """Encode selected cells with typed, versioned canonical scalars."""

    if not isinstance(interactions, pd.DataFrame):
        raise TypeError("`interactions` must be a pandas DataFrame.")
    if not interactions.columns.is_unique:
        raise ValueError("`interactions` must have unique column names.")

    named_columns = [
        (unicodedata.normalize("NFC", str(column)), column)
        for column in columns
    ]
    names = [name for name, _ in named_columns]
    if len(names) != len(set(names)):
        raise ValueError(
            "`interactions` column names must remain unique when converted "
            "to strings."
        )
    named_columns.sort(key=lambda item: item[0])
    ordered_columns = [column for _, column in named_columns]
    ordered_names = [name for name, _ in named_columns]

    rows: list[str] = []
    ordered = interactions.loc[:, ordered_columns]
    for values in ordered.itertuples(index=False, name=None):
        payload = {
            "canonicalization_version": CANONICALIZATION_VERSION,
            "fields": [
                {
                    "column": _canonical_scalar(name),
                    "value": _canonical_scalar(value),
                }
                for name, value in zip(ordered_names, values)
            ],
        }
        rows.append(_dump_canonical_payload(payload))
    return rows


def _canonical_scalar(value: object) -> dict[str, object]:
    """Return a typed JSON value used only for identity hashing.

    Finite floats use their IEEE-754 hexadecimal representation.  All missing
    sentinels share one explicit tag; infinities remain distinct from strings.
    Unicode strings and column names are normalized to NFC.
    """

    if value is None or value is pd.NA or value is pd.NaT:
        return {"type": "missing"}
    if isinstance(value, (pd.Timestamp, datetime_module.datetime)):
        if pd.isna(value):
            return {"type": "missing"}
        timestamp = pd.Timestamp(value)
        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert("UTC")
        return {
            "type": "timestamp",
            "value": timestamp.isoformat(),
        }
    if isinstance(value, (np.datetime64, datetime_module.date)):
        return _canonical_scalar(pd.Timestamp(value))
    if isinstance(value, (pd.Timedelta, datetime_module.timedelta)):
        if pd.isna(value):
            return {"type": "missing"}
        timedelta = pd.Timedelta(value)
        return {"type": "timedelta-ns", "value": str(timedelta.value)}
    if isinstance(value, np.generic):
        return _canonical_scalar(value.item())
    if isinstance(value, bool):
        return {"type": "bool", "value": bool(value)}
    if isinstance(value, int):
        return {"type": "int", "value": str(value)}
    if isinstance(value, float):
        if np.isnan(value):
            return {"type": "missing"}
        if np.isposinf(value):
            return {"type": "float", "value": "+inf"}
        if np.isneginf(value):
            return {"type": "float", "value": "-inf"}
        return {"type": "float", "value": float(value).hex()}
    if isinstance(value, Path):
        return {
            "type": "path",
            "value": unicodedata.normalize("NFC", str(value)),
        }
    if isinstance(value, str):
        return {
            "type": "string",
            "value": unicodedata.normalize("NFC", value),
        }
    if isinstance(value, dict):
        items = [
            {
                "key": _canonical_scalar(key),
                "value": _canonical_scalar(item),
            }
            for key, item in value.items()
        ]
        items.sort(key=_dump_canonical_payload)
        return {"type": "mapping", "items": items}
    if isinstance(value, (set, frozenset)):
        items = [_canonical_scalar(item) for item in value]
        items.sort(key=_dump_canonical_payload)
        return {"type": "set", "items": items}
    if isinstance(value, (list, tuple, np.ndarray)):
        items = value.tolist() if isinstance(value, np.ndarray) else value
        return {
            "type": "sequence",
            "items": [_canonical_scalar(item) for item in items],
        }
    try:
        if pd.isna(value):
            return {"type": "missing"}
    except (TypeError, ValueError):
        pass
    return {
        "type": f"python:{type(value).__module__}.{type(value).__qualname__}",
        "value": unicodedata.normalize("NFC", str(value)),
    }


def _dump_canonical_payload(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _assert_no_hash_collision(
    observed: dict[str, str],
    digest: str,
    payload: str,
    *,
    identity_kind: str,
) -> None:
    previous = observed.setdefault(digest, payload)
    if previous != payload:  # pragma: no cover - cryptographically remote
        raise RuntimeError(
            f"SHA-256 collision detected for {identity_kind}; refusing to "
            "construct ambiguous identities."
        )


def identity_contract() -> dict[str, object]:
    """Machine-readable row/mark identity contract persisted in artifacts."""

    return {
        "schema_version": IDENTITY_SCHEMA_VERSION,
        "canonicalization_version": CANONICALIZATION_VERSION,
        "hash_algorithm": HASH_ALGORITHM,
        "unicode_normalization": "NFC",
        "float_encoding": "IEEE-754 hexadecimal",
        "missing_value_encoding": "single explicit missing sentinel",
        "biological_row_key_columns": list(BIOLOGICAL_ROW_KEY_COLUMNS),
        "row_id_compatibility_alias": TRACE_ROW_INSTANCE_ID_COLUMN,
        "duplicate_policy": (
            "content-hash occurrence suffix; multiplicity preserved"
        ),
    }


def _validate_archive_identity_contract(
    contract: object,
    *,
    source: Path,
) -> None:
    if not isinstance(contract, dict):
        raise ValueError(f"{source} is missing its identity contract.")
    expected = identity_contract()
    for field in (
        "schema_version",
        "canonicalization_version",
        "hash_algorithm",
    ):
        if contract.get(field) != expected[field]:
            raise ValueError(
                f"{source} uses unsupported identity contract field "
                f"{field!r}: {contract.get(field)!r}."
            )


def _json_compatible(value: object):
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.generic):
        return _json_compatible(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [_json_compatible(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {
            str(key): _json_compatible(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, set):
        converted = [_json_compatible(item) for item in value]
        return sorted(
            converted,
            key=lambda item: json.dumps(
                item,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ),
        )
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, float):
        if np.isnan(value):
            return None
        if np.isposinf(value):
            return "Infinity"
        if np.isneginf(value):
            return "-Infinity"
        return value
    if isinstance(value, (str, int, bool)):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _canonical_bytes(value: object) -> bytes:
    """Canonical bytes for context, provenance and view fingerprints."""

    payload = {
        "canonicalization_version": CANONICALIZATION_VERSION,
        "value": _canonical_scalar(value),
    }
    return _dump_canonical_payload(payload).encode("utf-8")


def _fingerprint_interaction_table(frame: pd.DataFrame) -> str:
    if TRACE_ROW_CONTENT_HASH_COLUMN in frame.columns:
        return _content_hash_multiset_fingerprint(frame)
    rows = sorted(_canonical_interaction_rows(frame))
    payload = {
        "canonicalization_version": CANONICALIZATION_VERSION,
        "columns": sorted(
            unicodedata.normalize("NFC", str(column))
            for column in frame.columns
            if str(column) not in TRACE_IDENTITY_COLUMNS
        ),
        "rows": rows,
    }
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _content_hash_multiset_fingerprint(frame: pd.DataFrame) -> str:
    """Hash the row-content multiset without re-encoding every cell."""

    if TRACE_ROW_CONTENT_HASH_COLUMN not in frame.columns:
        raise ValueError("Interaction table has no row-content hashes.")
    values = np.sort(
        frame[TRACE_ROW_CONTENT_HASH_COLUMN].astype(str).to_numpy(copy=True)
    )
    digest = hashlib.sha256()
    digest.update(CANONICALIZATION_VERSION.encode("ascii"))
    digest.update(b"\0")
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _fast_dataframe_signature(frame: pd.DataFrame) -> str:
    """Fast in-process mutation detector; never persisted as identity."""

    named_columns = sorted(
        ((str(column), column) for column in frame.columns),
        key=lambda item: item[0],
    )
    ordered = frame.loc[:, [column for _, column in named_columns]]
    digest = hashlib.sha256()
    digest.update(
        _canonical_bytes(
            [
                {"name": name, "dtype": str(ordered[column].dtype)}
                for name, column in named_columns
            ]
        )
    )
    try:
        hashes = pd.util.hash_pandas_object(
            ordered,
            index=False,
            categorize=True,
        ).to_numpy(dtype=np.uint64, copy=False)
        digest.update(np.ascontiguousarray(hashes).tobytes())
    except (TypeError, ValueError):
        # Unhashable object cells are uncommon CCC fields. The canonical
        # fallback is slower but retains fail-closed mutation detection.
        for row in _canonical_interaction_rows(frame):
            digest.update(row.encode("utf-8"))
            digest.update(b"\0")
    return digest.hexdigest()


def _result_identity_state_signature(
    frame: pd.DataFrame,
    *,
    condition: object,
) -> str:
    digest = hashlib.sha256()
    digest.update(_fast_dataframe_signature(frame).encode("ascii"))
    digest.update(_canonical_bytes({"condition": condition}))
    return digest.hexdigest()


def _fingerprint_array(value: object) -> str:
    """Hash dense or sparse array state without converting sparse to dense."""

    digest = hashlib.sha256()
    if sparse.issparse(value):
        matrix = value.tocsr(copy=True)
        matrix.sort_indices()
        digest.update(b"scipy-csr-v1\0")
        digest.update(_canonical_bytes(list(matrix.shape)))
        for array in (matrix.data, matrix.indices, matrix.indptr):
            contiguous = np.ascontiguousarray(array)
            digest.update(str(contiguous.dtype).encode("ascii"))
            digest.update(b"\0")
            digest.update(contiguous.tobytes(order="C"))
    else:
        array = np.ascontiguousarray(np.asarray(value))
        digest.update(b"numpy-array-v1\0")
        digest.update(_canonical_bytes(list(array.shape)))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _fingerprint_anndata_input(
    adata,
    *,
    groupby: str,
    layer: str | None,
    use_raw: bool,
    gene_symbols_key: str | None,
    condition_key: str | None,
    permutation_block_key: str | None,
    spatial_key: str | None,
) -> dict[str, object]:
    matrix, genes = _get_matrix(
        adata,
        layer=layer,
        use_raw=use_raw,
        gene_symbols_key=gene_symbols_key,
    )
    obs_columns = [
        column
        for column in (
            groupby,
            condition_key,
            permutation_block_key,
        )
        if column is not None and column in adata.obs
    ]
    obs_payload = adata.obs.loc[:, list(dict.fromkeys(obs_columns))].copy()
    components: dict[str, object] = {
        "matrix_sha256": _fingerprint_array(matrix),
        "obs_sha256": _fingerprint_interaction_table(obs_payload)
        if len(obs_payload.columns)
        else hashlib.sha256(_canonical_bytes([])).hexdigest(),
        "gene_names_sha256": hashlib.sha256(
            _canonical_bytes([str(gene) for gene in genes])
        ).hexdigest(),
        "n_obs": int(adata.n_obs),
        "n_vars": int(len(genes)),
        "matrix_source": (
            "raw.X" if use_raw else f"layers[{layer!r}]" if layer else "X"
        ),
    }
    if spatial_key is not None and spatial_key in adata.obsm:
        components["spatial_sha256"] = _fingerprint_array(
            adata.obsm[spatial_key]
        )
        components["spatial_key"] = str(spatial_key)
    components["sha256"] = hashlib.sha256(
        _canonical_bytes(components)
    ).hexdigest()
    return components


def _software_environment() -> dict[str, object]:
    packages: dict[str, str] = {}
    for package in (
        "pyccc",
        "numpy",
        "pandas",
        "scipy",
        "anndata",
        "matplotlib",
        "plotnine",
        "plotly",
    ):
        try:
            packages[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            packages[package] = "not-installed"
    environment: dict[str, object] = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "operating_system": platform.platform(),
        "packages": packages,
    }
    environment["environment_sha256"] = hashlib.sha256(
        _canonical_bytes(environment)
    ).hexdigest()
    return environment


def _normalize_provenance(
    supplied: dict[str, object] | None,
    interactions: pd.DataFrame,
    *,
    metadata: dict[str, object],
) -> dict[str, object]:
    """Merge explicit input provenance with deterministic defaults."""

    provenance = dict(supplied or {})
    inputs = dict(provenance.get("inputs") or {})
    inputs.setdefault(
        "interaction_table",
        {
            "sha256": _fingerprint_interaction_table(interactions),
            "n_rows": int(len(interactions)),
            "n_columns": int(
                sum(
                    str(column) not in TRACE_IDENTITY_COLUMNS
                    for column in interactions.columns
                )
            ),
        },
    )
    metadata_inputs = metadata.get("input_fingerprints", {})
    if isinstance(metadata_inputs, dict):
        for name, value in metadata_inputs.items():
            inputs.setdefault(str(name), _json_compatible(value))
    inputs.setdefault("anndata", {"status": "not-recorded"})
    inputs.setdefault("lr_table", {"status": "not-recorded"})
    provenance.update(
        {
            "schema_version": 1,
            "identity_contract": identity_contract(),
            "inputs": inputs,
            "software": dict(
                provenance.get("software") or _software_environment()
            ),
        }
    )
    return _json_compatible(provenance)


def _manifest_state_sha256(manifest: dict[str, object]) -> str:
    """Digest semantic manifest state; this is integrity, not authentication."""

    state = {
        str(key): value
        for key, value in manifest.items()
        if str(key) != "manifest_state"
    }
    encoded = json.dumps(
        state,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_manifest_state(
    manifest: dict[str, object],
    *,
    source: Path,
) -> None:
    """Validate optional v2 manifest redundancy used by fast hydration.

    Early version-2 archives did not contain this field and remain readable
    through the conservative identity-rebuild path.  Once present, malformed
    or mismatched state is never silently downgraded.
    """

    state = manifest.get("manifest_state")
    if state is None:
        return
    if not isinstance(state, dict):
        raise ValueError(f"{source} has invalid manifest-state metadata.")
    if state.get("schema_version") != MANIFEST_STATE_SCHEMA_VERSION:
        raise ValueError(
            f"{source} uses an unsupported manifest-state schema."
        )
    expected = str(state.get("sha256", ""))
    if expected != _manifest_state_sha256(manifest):
        raise ValueError(f"{source} failed manifest-state validation.")


def _archive_identity_columns_sha256(
    frame: pd.DataFrame,
    *,
    validate: bool,
) -> str:
    """Hash persisted identity columns after inexpensive structural checks."""

    ordered_columns = (
        TRACE_BIOLOGICAL_ROW_KEY_COLUMN,
        TRACE_ROW_CONTENT_HASH_COLUMN,
        TRACE_ROW_INSTANCE_ID_COLUMN,
        TRACE_ROW_ID_COLUMN,
    )
    missing = set(ordered_columns).difference(frame.columns)
    if missing:
        raise ValueError(
            "Interaction table is missing persisted identity columns: "
            + ", ".join(sorted(missing))
            + "."
        )
    if validate:
        biological = frame[TRACE_BIOLOGICAL_ROW_KEY_COLUMN]
        content = frame[TRACE_ROW_CONTENT_HASH_COLUMN]
        instances = frame[TRACE_ROW_INSTANCE_ID_COLUMN]
        aliases = frame[TRACE_ROW_ID_COLUMN]
        if not biological.str.fullmatch(
            r"bio-sha256-[0-9a-f]{64}",
            na=False,
        ).all():
            raise ValueError(
                "Interaction table contains an invalid biological row key."
            )
        if not content.str.fullmatch(
            r"content-sha256-[0-9a-f]{64}",
            na=False,
        ).all():
            raise ValueError(
                "Interaction table contains an invalid row-content hash."
            )
        if not instances.str.fullmatch(
            r"row-sha256-[0-9a-f]{64}-[0-9]{8}",
            na=False,
        ).all():
            raise ValueError(
                "Interaction table contains an invalid row-instance ID."
            )
        if not aliases.equals(instances):
            raise ValueError(
                "Interaction table row_id aliases do not match "
                "row_instance_id."
            )
        content_digests = content.str.slice(
            len("content-sha256-")
        ).to_numpy(dtype=object, copy=False)
        instance_digests = instances.str.slice(
            len("row-sha256-"),
            len("row-sha256-") + 64,
        ).to_numpy(dtype=object, copy=False)
        if not np.array_equal(content_digests, instance_digests):
            raise ValueError(
                "Interaction row-instance IDs do not match their "
                "row-content hashes."
            )
        del content_digests, instance_digests
        observed_occurrences = pd.to_numeric(
            instances.str.slice(-8),
            errors="coerce",
        ).to_numpy(dtype=np.int64, copy=False)
        expected_occurrences = (
            content.groupby(content, sort=False, observed=True)
            .cumcount()
            .to_numpy(dtype=np.int64, copy=False)
        )
        if not np.array_equal(
            observed_occurrences,
            expected_occurrences,
        ):
            raise ValueError(
                "Interaction row-instance occurrence suffixes do not "
                "preserve duplicate multiplicity."
            )
        del observed_occurrences, expected_occurrences

    digest = hashlib.sha256()
    digest.update(b"pyccc-archive-identity-columns-v1\0")
    digest.update(str(len(frame)).encode("ascii"))
    arrays = {
        column: frame[column].to_numpy(dtype=object, copy=False)
        for column in ordered_columns
    }
    chunk_size = 16_384
    for column in ordered_columns:
        digest.update(b"\0column\0")
        digest.update(column.encode("ascii"))
        values = arrays[column]
        for start in range(0, len(values), chunk_size):
            block = values[start : start + chunk_size].tolist()
            try:
                encoded = "\0".join(block).encode("ascii")
            except (TypeError, UnicodeEncodeError) as exc:
                raise ValueError(
                    "Persisted interaction identities must be ASCII strings."
                ) from exc
            digest.update(b"\0block\0")
            digest.update(str(len(block)).encode("ascii"))
            digest.update(b"\0")
            digest.update(encoded)
    return digest.hexdigest()


def _validate_trusted_archive_hydration(
    interactions: pd.DataFrame,
    manifest: dict[str, object],
    *,
    source: Path,
) -> str | None:
    """Return the verified content-multiset cache for a new v2 archive."""

    storage = manifest.get("interaction_storage")
    if not isinstance(storage, dict):
        raise ValueError(f"{source} is missing interaction-storage metadata.")
    hydration = storage.get("trusted_hydration")
    if hydration is None:
        # Compatibility with the first v2 writer: rebuild all identities.
        return None
    if manifest.get("manifest_state") is None:
        # Never trust cached state without redundant manifest validation.
        return None
    if not isinstance(hydration, dict):
        raise ValueError(f"{source} has invalid hydration metadata.")
    if hydration.get("version") != TRUSTED_ARCHIVE_HYDRATION_VERSION:
        raise ValueError(
            f"{source} uses an unsupported archive hydration version."
        )
    expected_identity_digest = str(
        hydration.get("identity_columns_sha256", "")
    )
    if len(expected_identity_digest) != 64:
        raise ValueError(f"{source} has incomplete identity metadata.")
    observed_identity_digest = _archive_identity_columns_sha256(
        interactions,
        validate=True,
    )
    if observed_identity_digest != expected_identity_digest:
        raise ValueError(
            f"{source} failed persisted identity-column validation."
        )
    content_fingerprint = str(
        hydration.get("content_multiset_sha256", "")
    )
    if (
        len(content_fingerprint) != 64
        or any(character not in "0123456789abcdef"
               for character in content_fingerprint)
    ):
        raise ValueError(
            f"{source} has an invalid content-multiset fingerprint."
        )
    return content_fingerprint


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataframe_schema(frame: pd.DataFrame) -> dict[str, object]:
    columns: list[dict[str, object]] = []
    for column in frame.columns:
        series = frame[column]
        specification: dict[str, object] = {
            "name": str(column),
            "dtype": str(series.dtype),
        }
        if isinstance(series.dtype, pd.CategoricalDtype):
            specification["categories"] = [
                _json_compatible(value)
                for value in series.cat.categories.tolist()
            ]
            specification["ordered"] = bool(series.cat.ordered)
        columns.append(specification)
    return {
        "schema_version": 1,
        "serialization": "jsonl-record-array",
        "columns": columns,
    }


def _write_dataframe_jsonl(
    frame: pd.DataFrame,
    *,
    table_path: Path,
    schema_path: Path,
) -> None:
    schema_path.write_text(
        json.dumps(
            _dataframe_schema(frame),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with table_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in frame.itertuples(index=False, name=None):
            handle.write(
                json.dumps(
                    [_json_compatible(value) for value in row],
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            )
            handle.write("\n")


def _read_v1_interactions(
    source: Path,
    manifest: dict[str, object],
) -> pd.DataFrame:
    try:
        with zipfile.ZipFile(source, mode="r") as archive:
            interactions_json = archive.read("interactions.json")
    except (KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(
            f"{source} is missing its version-1 interaction table."
        ) from exc
    observed_checksum = hashlib.sha256(interactions_json).hexdigest()
    if observed_checksum != manifest.get("interactions_sha256"):
        raise ValueError(f"{source} failed the interaction-table checksum.")
    try:
        return _dataframe_from_payload(
            json.loads(interactions_json.decode("utf-8"))
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"{source} contains an invalid version-1 interaction table."
        ) from exc


def _read_v2_interactions(
    source: Path,
    manifest: dict[str, object],
) -> pd.DataFrame:
    storage = manifest.get("interaction_storage")
    if not isinstance(storage, dict):
        raise ValueError(f"{source} is missing interaction-storage metadata.")
    table_name = str(storage.get("table", ""))
    schema_name = str(storage.get("schema", ""))
    if Path(table_name).name != table_name or Path(schema_name).name != schema_name:
        raise ValueError(f"{source} contains unsafe archive entry names.")
    try:
        with zipfile.ZipFile(source, mode="r") as archive:
            schema_bytes = archive.read(schema_name)
    except (KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(f"{source} is missing a version-2 payload.") from exc
    if hashlib.sha256(schema_bytes).hexdigest() != storage.get(
        "schema_sha256"
    ):
        raise ValueError(f"{source} failed the interaction-schema checksum.")
    try:
        schema = json.loads(schema_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{source} contains an invalid table schema.") from exc
    columns = schema.get("columns", [])
    names = [str(specification["name"]) for specification in columns]
    try:
        with tempfile.TemporaryDirectory(
            prefix=".pyccc-read-",
        ) as temporary_directory:
            extracted_table = Path(temporary_directory) / "interactions.jsonl"
            digest = hashlib.sha256()
            with zipfile.ZipFile(source, mode="r") as archive:
                with archive.open(table_name, mode="r") as source_handle:
                    with extracted_table.open("wb") as target_handle:
                        for chunk in iter(
                            lambda: source_handle.read(1024 * 1024),
                            b"",
                        ):
                            digest.update(chunk)
                            target_handle.write(chunk)
            if digest.hexdigest() != storage.get("table_sha256"):
                raise ValueError(
                    f"{source} failed the interaction-table checksum."
                )
            if int(storage.get("n_rows", -1)) == 0:
                frame = pd.DataFrame(columns=names)
            else:
                chunks = pd.read_json(
                    extracted_table,
                    lines=True,
                    chunksize=100_000,
                    dtype=False,
                    precise_float=True,
                )
                frames = list(chunks)
                frame = pd.concat(frames, ignore_index=True)
                if len(frame.columns) != len(names):
                    raise ValueError(
                        f"{source} has inconsistent interaction row widths."
                    )
                frame.columns = names
    except (
        KeyError,
        UnicodeDecodeError,
        ValueError,
        zipfile.BadZipFile,
    ) as exc:
        if isinstance(exc, ValueError) and str(source) in str(exc):
            raise
        raise ValueError(f"{source} contains invalid JSON Lines.") from exc
    frame = _restore_dataframe_dtypes(frame, columns)
    if len(frame) != storage.get("n_rows") or len(frame.columns) != storage.get(
        "n_columns"
    ):
        raise ValueError(f"{source} failed interaction-table shape validation.")
    return frame


def _legacy_v1_row_id_map(frame: pd.DataFrame) -> dict[str, str]:
    legacy_ids = _legacy_v1_row_ids(frame)
    current_ids = frame[TRACE_ROW_INSTANCE_ID_COLUMN].astype(str).tolist()
    return dict(zip(legacy_ids, current_ids))


def _legacy_v1_row_ids(frame: pd.DataFrame) -> list[str]:
    canonical_rows = _legacy_v1_canonical_interaction_rows(frame)
    occurrences: dict[str, int] = {}
    identifiers: list[str] = []
    for canonical_row in canonical_rows:
        digest = _sha256_text(canonical_row)
        occurrence = occurrences.get(digest, 0)
        occurrences[digest] = occurrence + 1
        identifiers.append(f"row-{digest}-{occurrence:08d}")
    return identifiers


def _legacy_v1_canonical_interaction_rows(frame: pd.DataFrame) -> list[str]:
    content_columns = [
        column
        for column in frame.columns
        if str(column) not in TRACE_IDENTITY_COLUMNS
    ]
    named_columns = sorted(
        ((str(column), column) for column in content_columns),
        key=lambda item: item[0],
    )
    rows: list[str] = []
    for values in frame.loc[
        :,
        [column for _, column in named_columns],
    ].itertuples(index=False, name=None):
        payload = [
            {"column": name, "value": _json_compatible(value)}
            for (name, _), value in zip(named_columns, values)
        ]
        rows.append(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        )
    return rows


def _dataframe_to_payload(frame: pd.DataFrame) -> dict[str, object]:
    columns: list[dict[str, object]] = []
    for column in frame.columns:
        series = frame[column]
        specification: dict[str, object] = {
            "name": str(column),
            "dtype": str(series.dtype),
        }
        if isinstance(series.dtype, pd.CategoricalDtype):
            specification["categories"] = [
                _json_compatible(value)
                for value in series.cat.categories.tolist()
            ]
            specification["ordered"] = bool(series.cat.ordered)
        columns.append(specification)
    data = [
        [_json_compatible(value) for value in row]
        for row in frame.itertuples(index=False, name=None)
    ]
    return {"columns": columns, "data": data}


def _dataframe_from_payload(payload: dict[str, object]) -> pd.DataFrame:
    if not isinstance(payload, dict) or set(payload) != {"columns", "data"}:
        raise ValueError("Interaction table payload has an invalid schema.")
    columns = payload["columns"]
    data = payload["data"]
    if not isinstance(columns, list) or not isinstance(data, list):
        raise ValueError("Interaction table payload has an invalid schema.")
    names = [str(specification["name"]) for specification in columns]
    frame = pd.DataFrame(data, columns=names)
    return _restore_dataframe_dtypes(frame, columns)


def _restore_dataframe_dtypes(
    frame: pd.DataFrame,
    columns: Sequence[dict[str, object]],
) -> pd.DataFrame:
    for specification in columns:
        name = str(specification["name"])
        dtype = str(specification["dtype"])
        try:
            if dtype == "category":
                frame[name] = pd.Categorical(
                    frame[name],
                    categories=specification.get("categories", []),
                    ordered=bool(specification.get("ordered", False)),
                )
            elif dtype.startswith("datetime64"):
                frame[name] = pd.to_datetime(frame[name])
                if str(frame[name].dtype) != dtype:
                    frame[name] = frame[name].astype(dtype)
            elif dtype.startswith("timedelta64"):
                frame[name] = pd.to_timedelta(frame[name]).astype(dtype)
            elif dtype != "object":
                frame[name] = frame[name].astype(dtype)
        except (TypeError, ValueError):
            # The values remain usable even when a pandas extension dtype is
            # unavailable in the restoring environment.
            continue
    return frame


def compute_communication(
    adata,
    groupby: str,
    lr_table: CellChatDB | pd.DataFrame,
    *,
    condition_key: str | None = None,
    condition: str | None = None,
    layer: str | None = None,
    use_raw: bool = False,
    gene_symbols_key: str | None = None,
    min_pct: float = 0.05,
    min_expr: float = 0.0,
    n_permutations: int = 0,
    permutation_block_key: str | None = None,
    random_state: int | None = 0,
    pvalue_cutoff: float = 0.05,
    aggregate: str = "tri_mean",
    trim: float = 0.1,
    clip_quantile: float = 0.99,
    population_size: bool = False,
    spatial_key: str | None = None,
    distance_decay: float | None = None,
    cofactor_adjust: bool = False,
    cofactor_kh: float = 0.5,
    cofactor_hill: float = 1.0,
    score_method: str = "sqrt",
    complex_aggregate: str = "auto",
    n_jobs: int = 1,
    array_backend: str | None = None,
    downsample_per_group: int | None = None,
    downsample_repeats: int = 1,
    de_gate: bool = False,
    overexpressed_genes: pd.DataFrame | dict[str, Iterable[str]] | None = None,
    de_method: str = "mean",
    de_min_pct: float = 0.1,
    de_min_logfc: float = 0.1,
    de_pvalue_cutoff: float | None = None,
    lr_score_column: str | None = None,
    lr_score_power: float = 1.0,
    fdr_scope: str = "global",
    expression_scale: float | None = None,
) -> CCCResult:
    """Infer LR communication scores from an AnnData object.

    For CellChat-style scores, expression_scale fixes the divisor applied
    to LR expression in observed, permuted and downsampled data. By default
    the maximum is recomputed locally. See audit_expression_scale.

    The expression score is computed from sender ligand and receiver receptor
    expression.  ``lr_score_column`` can multiply it by a fixed LR prior, but
    the result remains a ranking score rather than a biochemical probability.
    With ``complex_aggregate="auto"``, multi-subunit complexes use the
    geometric mean for ``score_method="cellchat"`` and the minimum subunit
    expression for ``score_method="sqrt"``; detection fractions always use
    the minimum required-subunit fraction.  When permutations are requested,
    ``permutation_block_key`` restricts label shuffling within samples/donors
    and q-values are BH-adjusted according to ``fdr_scope``.
    """

    _validate_compute_options(
        layer=layer,
        use_raw=use_raw,
        min_pct=min_pct,
        min_expr=min_expr,
        n_permutations=n_permutations,
        pvalue_cutoff=pvalue_cutoff,
        aggregate=aggregate,
        trim=trim,
        clip_quantile=clip_quantile,
        distance_decay=distance_decay,
        cofactor_kh=cofactor_kh,
        cofactor_hill=cofactor_hill,
        score_method=score_method,
        complex_aggregate=complex_aggregate,
        n_jobs=n_jobs,
        array_backend=array_backend,
        downsample_per_group=downsample_per_group,
        downsample_repeats=downsample_repeats,
        de_method=de_method,
        de_min_pct=de_min_pct,
        de_min_logfc=de_min_logfc,
        de_pvalue_cutoff=de_pvalue_cutoff,
        lr_score_column=lr_score_column,
        lr_score_power=lr_score_power,
        fdr_scope=fdr_scope,
    )
    overexpressed_genes_supplied = overexpressed_genes is not None
    if groupby not in adata.obs:
        raise KeyError(f"`{groupby}` is not present in adata.obs.")
    if permutation_block_key is not None and permutation_block_key not in adata.obs:
        raise KeyError(f"`{permutation_block_key}` is not present in adata.obs.")

    obs_mask = np.ones(adata.n_obs, dtype=bool)
    if condition_key is not None:
        if condition_key not in adata.obs:
            raise KeyError(f"`{condition_key}` is not present in adata.obs.")
        if condition is not None:
            obs_mask = adata.obs[condition_key].astype(str).to_numpy() == str(condition)

    ad = adata[obs_mask].copy()
    groups = [str(x) for x in pd.Index(ad.obs[groupby].astype(str).unique()).sort_values()]
    if len(groups) < 2:
        raise ValueError("At least two cell groups are required for CCC inference.")

    lr_name = getattr(lr_table, "name", "custom")
    if isinstance(lr_table, CellChatDB):
        lr = lr_table.interactions
    else:
        lr = normalize_lr_table(lr_table)
    input_fingerprints = {
        "anndata": _fingerprint_anndata_input(
            ad,
            groupby=groupby,
            layer=layer,
            use_raw=use_raw,
            gene_symbols_key=gene_symbols_key,
            condition_key=condition_key,
            permutation_block_key=permutation_block_key,
            spatial_key=spatial_key,
        ),
        "lr_table": {
            "sha256": _fingerprint_interaction_table(lr),
            "n_rows": int(len(lr)),
            "n_columns": int(len(lr.columns)),
            "resource_name": str(lr_name),
        },
    }

    _, gene_names = _get_matrix(ad, layer=layer, use_raw=use_raw, gene_symbols_key=gene_symbols_key)
    gene_lookup = {g.upper(): g for g in gene_names.astype(str)}
    lr = _filter_lr_to_genes(lr, gene_lookup)
    if lr.empty:
        gene_source = f"adata.var[{gene_symbols_key!r}]" if gene_symbols_key is not None else "adata.var_names"
        raise ValueError(f"No ligand-receptor pairs have all required genes in {gene_source}.")

    expression_genes = _lr_expression_gene_candidates(lr, gene_lookup, include_cofactors=cofactor_adjust)
    complex_aggregate_resolved = _resolve_complex_aggregate(score_method, complex_aggregate)
    scale_expression_by_max = score_method == "cellchat"
    if expression_scale is not None:
        if score_method != "cellchat":
            raise ValueError("expression_scale requires score_method='cellchat'.")
        if (isinstance(expression_scale, (bool, np.bool_))
                or not isinstance(expression_scale, (float, int, np.integer, np.floating))
                or not np.isfinite(expression_scale) or expression_scale <= 0):
            raise ValueError("expression_scale must be a positive finite number.")
        scale_expression_by_max = float(expression_scale)
    array_backend_resolved = _resolve_array_backend(array_backend)
    oe_sets = None
    if de_gate or overexpressed_genes is not None:
        if overexpressed_genes is None:
            overexpressed_genes = identify_overexpressed_genes(
                ad,
                groupby,
                layer=layer,
                use_raw=use_raw,
                gene_symbols_key=gene_symbols_key,
                method=de_method,
                min_pct=de_min_pct,
                min_logfc=de_min_logfc,
                pvalue_cutoff=de_pvalue_cutoff,
                candidate_genes=_lr_gene_candidates(lr, gene_lookup),
            )
        oe_sets = _overexpressed_gene_sets(overexpressed_genes, groups)
    if downsample_per_group is not None and downsample_repeats > 1:
        rows = _repeated_downsample_rows(
            ad,
            groupby,
            groups,
            lr,
            layer=layer,
            use_raw=use_raw,
            downsample_per_group=downsample_per_group,
            downsample_repeats=downsample_repeats,
            random_state=random_state,
            min_pct=min_pct,
            min_expr=min_expr,
            aggregate=aggregate,
            trim=trim,
            clip_quantile=clip_quantile,
            gene_symbols_key=gene_symbols_key,
            gene_lookup=gene_lookup,
            expression_genes=expression_genes,
            scale_expression_by_max=scale_expression_by_max,
            overexpressed_genes=oe_sets,
            population_size=population_size,
            spatial_key=spatial_key,
            distance_decay=distance_decay,
            cofactor_adjust=cofactor_adjust,
            cofactor_kh=cofactor_kh,
            cofactor_hill=cofactor_hill,
            score_method=score_method,
            complex_aggregate=complex_aggregate_resolved,
            n_jobs=n_jobs,
            array_backend=array_backend_resolved,
            n_permutations=n_permutations,
            permutation_block_key=permutation_block_key,
        )
    else:
        if downsample_per_group is not None:
            ad = _downsample_adata_by_group(ad, groupby, groups, n_per_group=downsample_per_group, rng=np.random.default_rng(random_state))
        rows = _compute_rows_for_adata(
            ad,
            groupby,
            groups,
            lr,
            layer=layer,
            use_raw=use_raw,
            min_pct=min_pct,
            min_expr=min_expr,
            aggregate=aggregate,
            trim=trim,
            clip_quantile=clip_quantile,
            gene_symbols_key=gene_symbols_key,
            gene_lookup=gene_lookup,
            expression_genes=expression_genes,
            scale_expression_by_max=scale_expression_by_max,
            overexpressed_genes=oe_sets,
            population_size=population_size,
            spatial_key=spatial_key,
            distance_decay=distance_decay,
            cofactor_adjust=cofactor_adjust,
            cofactor_kh=cofactor_kh,
            cofactor_hill=cofactor_hill,
            score_method=score_method,
            complex_aggregate=complex_aggregate_resolved,
            n_jobs=n_jobs,
            array_backend=array_backend_resolved,
            n_permutations=n_permutations,
            permutation_block_key=permutation_block_key,
            random_state=random_state,
        )

    resolved_lr_score_column = _resolve_lr_score_column(lr, lr_score_column)
    rows = _apply_lr_prior_score(
        rows,
        score_column=resolved_lr_score_column,
        score_power=lr_score_power,
    )
    rows = _add_communication_qvalues(rows, scope=fdr_scope)
    rows["condition"] = condition if condition is not None else ""
    return CCCResult(
        rows.sort_values(["source", "target", "pathway", "prob"], ascending=[True, True, True, False]).reset_index(drop=True),
        groupby=groupby,
        groups=groups,
        condition=condition,
        lr_name=lr_name,
        pvalue_cutoff=pvalue_cutoff,
        metadata={
            "score_semantics": "expression_only" if resolved_lr_score_column is None else "expression_times_lr_prior",
            "lr_score_column": resolved_lr_score_column or "",
            "lr_score_power": float(lr_score_power),
            "n_permutations": int(n_permutations),
            "permutation_block_key": permutation_block_key or "",
            "fdr_scope": str(fdr_scope),
            "inference_parameters": {
                "schema_version": 1,
                "selection": {
                    "groupby": str(groupby),
                    "condition_key": condition_key,
                    "condition": condition,
                    "layer": layer,
                    "use_raw": bool(use_raw),
                    "gene_symbols_key": gene_symbols_key,
                },
                "expression": {
                    "min_pct": float(min_pct),
                    "min_expr": float(min_expr),
                    "aggregate": str(aggregate),
                    "trim": float(trim),
                    "clip_quantile": float(clip_quantile),
                    "population_size": bool(population_size),
                },
                "spatial": {
                    "spatial_key": spatial_key,
                    "distance_decay": (
                        None if distance_decay is None else float(distance_decay)
                    ),
                },
                "cofactor": {
                    "adjust": bool(cofactor_adjust),
                    "kh": float(cofactor_kh),
                    "hill": float(cofactor_hill),
                },
                "score": {
                    "method": str(score_method),
                    "expression_scale": None if expression_scale is None else float(expression_scale),
                    "complex_aggregate_requested": str(complex_aggregate),
                    "complex_aggregate_resolved": str(complex_aggregate_resolved),
                    "lr_score_column_requested": lr_score_column,
                    "lr_score_column_resolved": resolved_lr_score_column,
                    "lr_score_power": float(lr_score_power),
                    "score_semantics": (
                        "expression_only"
                        if resolved_lr_score_column is None
                        else "expression_times_lr_prior"
                    ),
                },
                "permutation_and_fdr": {
                    "n_permutations": int(n_permutations),
                    "permutation_block_key": permutation_block_key,
                    "random_state": (
                        None if random_state is None else int(random_state)
                    ),
                    "pvalue_cutoff": float(pvalue_cutoff),
                    "fdr_scope": str(fdr_scope),
                },
                "downsampling": {
                    "per_group": (
                        None
                        if downsample_per_group is None
                        else int(downsample_per_group)
                    ),
                    "repeats": int(downsample_repeats),
                },
                "differential_expression_gate": {
                    "enabled": bool(de_gate or overexpressed_genes_supplied),
                    "gene_sets": (
                        "provided"
                        if overexpressed_genes_supplied
                        else "computed"
                        if de_gate
                        else "none"
                    ),
                    "method": str(de_method),
                    "min_pct": float(de_min_pct),
                    "min_logfc": float(de_min_logfc),
                    "pvalue_cutoff": (
                        None
                        if de_pvalue_cutoff is None
                        else float(de_pvalue_cutoff)
                    ),
                },
                "execution": {
                    "n_jobs": int(n_jobs),
                    "array_backend_requested": array_backend,
                    "array_backend_resolved": str(array_backend_resolved),
                },
                "lr_resource": {
                    "name": str(lr_name),
                    "n_pairs_after_gene_filter": int(len(lr)),
                },
            },
        },
        provenance={"inputs": input_fingerprints},
    )


def _validate_compute_options(
    *,
    layer: str | None,
    use_raw: bool,
    min_pct: float,
    min_expr: float,
    n_permutations: int,
    pvalue_cutoff: float,
    aggregate: str,
    trim: float,
    clip_quantile: float,
    distance_decay: float | None,
    cofactor_kh: float,
    cofactor_hill: float,
    score_method: str,
    complex_aggregate: str,
    n_jobs: int,
    array_backend: str | None,
    downsample_per_group: int | None,
    downsample_repeats: int,
    de_method: str,
    de_min_pct: float,
    de_min_logfc: float,
    de_pvalue_cutoff: float | None,
    lr_score_column: str | None,
    lr_score_power: float,
    fdr_scope: str,
) -> None:
    if layer is not None and use_raw:
        raise ValueError("Pass either `layer` or `use_raw=True`, not both.")
    if not 0 <= min_pct <= 1:
        raise ValueError("`min_pct` must be between 0 and 1.")
    if min_expr < 0:
        raise ValueError("`min_expr` must be non-negative.")
    if n_permutations < 0:
        raise ValueError("`n_permutations` must be non-negative.")
    if not 0 <= pvalue_cutoff <= 1:
        raise ValueError("`pvalue_cutoff` must be between 0 and 1.")
    if aggregate not in VALID_AGGREGATES:
        allowed = ", ".join(sorted(VALID_AGGREGATES))
        raise ValueError(f"`aggregate` must be one of: {allowed}.")
    if not 0 <= trim < 0.5:
        raise ValueError("`trim` must be in [0, 0.5).")
    if not 0 < clip_quantile <= 1:
        raise ValueError("`clip_quantile` must be in (0, 1].")
    if distance_decay is not None and distance_decay <= 0:
        raise ValueError("`distance_decay` must be positive.")
    if cofactor_kh <= 0:
        raise ValueError("`cofactor_kh` must be positive.")
    if cofactor_hill <= 0:
        raise ValueError("`cofactor_hill` must be positive.")
    if score_method not in VALID_SCORE_METHODS:
        allowed = ", ".join(sorted(VALID_SCORE_METHODS))
        raise ValueError(f"`score_method` must be one of: {allowed}.")
    if complex_aggregate not in VALID_COMPLEX_AGGREGATES:
        allowed = ", ".join(sorted(VALID_COMPLEX_AGGREGATES))
        raise ValueError(f"`complex_aggregate` must be one of: {allowed}.")
    if array_backend is not None and str(array_backend).lower() not in VALID_ARRAY_BACKENDS:
        allowed = ", ".join(sorted(VALID_ARRAY_BACKENDS))
        raise ValueError(f"`array_backend` must be one of: {allowed}.")
    if n_jobs == 0:
        raise ValueError("`n_jobs` must be non-zero.")
    if downsample_per_group is not None and downsample_per_group < 1:
        raise ValueError("`downsample_per_group` must be positive.")
    if downsample_repeats < 1:
        raise ValueError("`downsample_repeats` must be positive.")
    if de_method not in VALID_DE_METHODS:
        allowed = ", ".join(sorted(VALID_DE_METHODS))
        raise ValueError(f"`de_method` must be one of: {allowed}.")
    if not 0 <= de_min_pct <= 1:
        raise ValueError("`de_min_pct` must be between 0 and 1.")
    if de_min_logfc < 0:
        raise ValueError("`de_min_logfc` must be non-negative.")
    if de_pvalue_cutoff is not None and not 0 <= de_pvalue_cutoff <= 1:
        raise ValueError("`de_pvalue_cutoff` must be between 0 and 1.")
    if de_pvalue_cutoff is not None and de_method != "wilcoxon":
        raise ValueError("`de_pvalue_cutoff` requires `de_method='wilcoxon'`.")
    if lr_score_column is not None and not str(lr_score_column).strip():
        raise ValueError("`lr_score_column` must be a non-empty column name, 'auto', or None.")
    if not np.isfinite(float(lr_score_power)) or float(lr_score_power) < 0:
        raise ValueError("`lr_score_power` must be a finite non-negative value.")
    if fdr_scope not in VALID_FDR_SCOPES:
        allowed = ", ".join(sorted(VALID_FDR_SCOPES))
        raise ValueError(f"`fdr_scope` must be one of: {allowed}.")


def compute_pathway_communication(result: CCCResult, *, significant_only: bool = False) -> pd.DataFrame:
    """Aggregate LR interactions into pathway-level source-target communication."""

    df = result.significant() if significant_only else result.interactions
    return (
        df.groupby(["source", "target", "pathway"], observed=True)
        .agg(prob=("prob", "sum"), count=("prob", "size"), mean_prob=("prob", "mean"))
        .sort_values("prob", ascending=False)
        .reset_index()
    )


def identify_overexpressed_genes(
    adata,
    groupby: str,
    *,
    layer: str | None = None,
    use_raw: bool = False,
    gene_symbols_key: str | None = None,
    method: str = "mean",
    min_pct: float = 0.1,
    min_logfc: float = 0.1,
    pvalue_cutoff: float | None = None,
    pseudocount: float = 1e-9,
    candidate_genes: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Identify group-enriched genes for CellChat-style LR gating.

    The default `method="mean"` is an effect-size gate intended for fast CCC
    prefiltering. `method="wilcoxon"` adds one-vs-rest Mann-Whitney p-values
    and Benjamini-Hochberg adjusted p-values.
    """

    if groupby not in adata.obs:
        raise KeyError(f"`{groupby}` is not present in adata.obs.")
    if layer is not None and use_raw:
        raise ValueError("Pass either `layer` or `use_raw=True`, not both.")
    if method not in VALID_DE_METHODS:
        allowed = ", ".join(sorted(VALID_DE_METHODS))
        raise ValueError(f"`method` must be one of: {allowed}.")
    if not 0 <= min_pct <= 1:
        raise ValueError("`min_pct` must be between 0 and 1.")
    if min_logfc < 0:
        raise ValueError("`min_logfc` must be non-negative.")
    if pvalue_cutoff is not None and not 0 <= pvalue_cutoff <= 1:
        raise ValueError("`pvalue_cutoff` must be between 0 and 1.")
    if pvalue_cutoff is not None and method != "wilcoxon":
        raise ValueError("`pvalue_cutoff` requires `method='wilcoxon'`.")

    x, var_names = _get_matrix(adata, layer=layer, use_raw=use_raw, gene_symbols_key=gene_symbols_key)
    gene_lookup = {gene.upper(): gene for gene in var_names.astype(str)}
    if candidate_genes is None:
        genes = list(var_names.astype(str))
    else:
        genes = [gene_lookup[str(gene).upper()] for gene in candidate_genes if str(gene).upper() in gene_lookup]
        genes = list(dict.fromkeys(genes))
    if not genes:
        return _empty_markers()

    groups = [str(x) for x in pd.Index(adata.obs[groupby].astype(str).unique()).sort_values()]
    labels = adata.obs[groupby].astype(str).to_numpy()
    gene_indices = [var_names.get_loc(gene) for gene in genes]
    rows = []
    for group in groups:
        in_mask = labels == group
        out_mask = ~in_mask
        if not in_mask.any() or not out_mask.any():
            continue
        for gene, idx in zip(genes, gene_indices):
            in_values = _matrix_column(x, idx, in_mask)
            out_values = _matrix_column(x, idx, out_mask)
            mean_in = float(in_values.mean()) if in_values.size else 0.0
            mean_out = float(out_values.mean()) if out_values.size else 0.0
            pct_in = float(np.mean(in_values > 0)) if in_values.size else 0.0
            pct_out = float(np.mean(out_values > 0)) if out_values.size else 0.0
            logfc = float(np.log2((mean_in + pseudocount) / (mean_out + pseudocount)))
            pvalue = np.nan
            if method == "wilcoxon":
                pvalue = _mannwhitney_greater(in_values, out_values)
            rows.append(
                {
                    "group": group,
                    "gene": gene,
                    "mean_in": mean_in,
                    "mean_out": mean_out,
                    "pct_in": pct_in,
                    "pct_out": pct_out,
                    "logfc": logfc,
                    "pvalue": pvalue,
                }
            )

    markers = pd.DataFrame(rows)
    if markers.empty:
        return _empty_markers()
    if method == "wilcoxon":
        markers["padj"] = markers.groupby("group", observed=True)["pvalue"].transform(_bh_adjust)
    else:
        markers["padj"] = np.nan
    keep = (markers["pct_in"] >= min_pct) & (markers["logfc"] >= min_logfc) & (markers["mean_in"] > markers["mean_out"])
    if pvalue_cutoff is not None:
        p_col = "padj" if method == "wilcoxon" else "pvalue"
        keep &= markers[p_col].fillna(1.0) <= pvalue_cutoff
    markers["overexpressed"] = keep
    return markers.sort_values(["group", "overexpressed", "logfc"], ascending=[True, False, False]).reset_index(drop=True)


def identify_overexpressed_interactions(
    lr_table: CellChatDB | pd.DataFrame,
    markers: pd.DataFrame | dict[str, Iterable[str]],
    groups: Iterable[str],
) -> pd.DataFrame:
    """Return source-target LR pairs passing the overexpressed gene gate."""

    lr = lr_table.interactions if isinstance(lr_table, CellChatDB) else normalize_lr_table(lr_table)
    groups = [str(group) for group in groups]
    marker_sets = _overexpressed_gene_sets(markers, groups)
    rows = []
    for row in lr.itertuples(index=False):
        ligand = str(row.ligand)
        receptor = str(row.receptor)
        for source in groups:
            if not _complex_in_gene_set(ligand, marker_sets[source]):
                continue
            for target in groups:
                if _complex_in_gene_set(receptor, marker_sets[target]):
                    rows.append(
                        {
                            "source": source,
                            "target": target,
                            "ligand": ligand,
                            "receptor": receptor,
                            "pathway": getattr(row, "pathway", "unknown"),
                            "annotation": getattr(row, "annotation", ""),
                        }
                    )
    return pd.DataFrame(rows, columns=["source", "target", "ligand", "receptor", "pathway", "annotation"])


def _empty_markers() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "group",
            "gene",
            "mean_in",
            "mean_out",
            "pct_in",
            "pct_out",
            "logfc",
            "pvalue",
            "padj",
            "overexpressed",
        ]
    )


def _matrix_column(x, idx: int, mask: np.ndarray) -> np.ndarray:
    col = x[mask, idx]
    if sparse.issparse(col):
        return np.asarray(col.toarray()).ravel()
    return np.asarray(col).ravel()


def _mannwhitney_greater(in_values: np.ndarray, out_values: np.ndarray) -> float:
    if in_values.size == 0 or out_values.size == 0:
        return 1.0
    if np.allclose(in_values, out_values[0]) and np.allclose(out_values, out_values[0]):
        return 1.0
    try:
        return float(stats.mannwhitneyu(in_values, out_values, alternative="greater").pvalue)
    except ValueError:
        return 1.0


def _bh_adjust(pvalues: pd.Series) -> np.ndarray:
    p = pd.to_numeric(pvalues, errors="coerce").to_numpy(dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    finite = np.isfinite(p)
    if not finite.any():
        return out
    finite_idx = np.flatnonzero(finite)
    values = p[finite]
    order = np.argsort(values)
    ranked = values[order]
    n = len(ranked)
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out[finite_idx[order]] = np.minimum(adjusted, 1.0)
    return out


def _resolve_lr_score_column(lr: pd.DataFrame, requested: str | None) -> str | None:
    if requested is None:
        return None
    requested = str(requested).strip()
    if requested.lower() == "auto":
        for column in ("calibrated_rank_score", "model_score"):
            if column in lr.columns:
                return column
        raise ValueError(
            "`lr_score_column='auto'` could not find `calibrated_rank_score` or `model_score` in the LR table."
        )
    if requested not in lr.columns:
        raise ValueError(f"LR score column `{requested}` is not present in the LR table.")
    return requested


def _apply_lr_prior_score(
    rows: pd.DataFrame,
    *,
    score_column: str | None,
    score_power: float,
) -> pd.DataFrame:
    """Combine expression evidence with a fixed LR prior without calling it a probability."""

    out = rows.copy()
    if score_column is None:
        return out
    if score_column not in out.columns:
        if out.empty:
            out[score_column] = pd.Series(dtype=float)
        else:  # pragma: no cover - guarded by metadata propagation
            raise ValueError(f"LR score column `{score_column}` was lost during communication scoring.")
    prior = pd.to_numeric(out[score_column], errors="coerce").to_numpy(dtype=float)
    if prior.size and (not np.isfinite(prior).all() or (prior < 0).any() or (prior > 1).any()):
        raise ValueError(f"LR score column `{score_column}` must contain finite values in [0, 1].")
    expression_score = pd.to_numeric(out["prob"], errors="coerce").to_numpy(dtype=float)
    prior_weight = np.power(prior, float(score_power))
    communication_score = expression_score * prior_weight
    out["expression_score"] = expression_score
    out["lr_prior_score"] = prior
    out["communication_score"] = communication_score
    out["prob"] = communication_score
    if "prob_std" in out.columns:
        expression_std = pd.to_numeric(out["prob_std"], errors="coerce").to_numpy(dtype=float)
        out["expression_score_std"] = expression_std
        out["prob_std"] = expression_std * prior_weight
    return out


def _add_communication_qvalues(rows: pd.DataFrame, *, scope: str) -> pd.DataFrame:
    out = rows.copy()
    if "pvalue" not in out.columns or not out["pvalue"].notna().any():
        out["qvalue"] = np.nan
        out["inference_status"] = "score_only"
        return out
    if scope == "global":
        out["qvalue"] = _bh_adjust(out["pvalue"])
    else:
        keys = ["source", "target"] if scope == "source_target" else ["ligand", "receptor"]
        out["qvalue"] = out.groupby(keys, observed=True, dropna=False)["pvalue"].transform(_bh_adjust)
    out["inference_status"] = "tested"
    return out


def _compute_rows_for_adata(
    adata,
    groupby: str,
    groups: list[str],
    lr: pd.DataFrame,
    *,
    layer: str | None,
    use_raw: bool,
    min_pct: float,
    min_expr: float,
    aggregate: str,
    trim: float,
    clip_quantile: float,
    gene_symbols_key: str | None,
    gene_lookup: dict[str, str],
    expression_genes: Iterable[str] | None,
    scale_expression_by_max: bool | float,
    overexpressed_genes: dict[str, set[str]] | None,
    population_size: bool,
    spatial_key: str | None,
    distance_decay: float | None,
    cofactor_adjust: bool,
    cofactor_kh: float,
    cofactor_hill: float,
    score_method: str,
    complex_aggregate: str,
    n_jobs: int,
    array_backend: str,
    n_permutations: int,
    permutation_block_key: str | None,
    random_state: int | None,
) -> pd.DataFrame:
    expr_mean, expr_pct = _group_expression(
        adata,
        groupby,
        groups,
        layer=layer,
        use_raw=use_raw,
        gene_symbols_key=gene_symbols_key,
        aggregate=aggregate,
        trim=trim,
        clip_quantile=clip_quantile,
        genes=expression_genes,
        scale_by_max=scale_expression_by_max,
        array_backend=array_backend,
    )
    group_weights = _group_weights(adata, groupby, groups) if population_size else None
    pair_weights = _spatial_pair_weights(adata, groupby, groups, spatial_key=spatial_key, distance_decay=distance_decay)
    rows = _score_lr_table_vectorized(
        lr,
        expr_mean,
        expr_pct,
        groups,
        min_pct=min_pct,
        min_expr=min_expr,
        gene_lookup=gene_lookup,
        overexpressed_genes=overexpressed_genes,
        score_method=score_method,
        complex_aggregate=complex_aggregate,
        group_weights=group_weights,
        pair_weights=pair_weights,
        cofactor_adjust=cofactor_adjust,
        cofactor_kh=cofactor_kh,
        cofactor_hill=cofactor_hill,
        array_backend=array_backend,
    )
    if rows.empty:
        return _empty_interactions()
    if n_permutations > 0:
        rows["pvalue"] = _permutation_pvalues(
            adata,
            groupby,
            groups,
            lr,
            rows,
            layer=layer,
            use_raw=use_raw,
            min_pct=min_pct,
            min_expr=min_expr,
            aggregate=aggregate,
            trim=trim,
            clip_quantile=clip_quantile,
            gene_symbols_key=gene_symbols_key,
            gene_lookup=gene_lookup,
            expression_genes=expression_genes,
            scale_expression_by_max=scale_expression_by_max,
            overexpressed_genes=overexpressed_genes,
            population_size=population_size,
            spatial_key=spatial_key,
            distance_decay=distance_decay,
            cofactor_adjust=cofactor_adjust,
            cofactor_kh=cofactor_kh,
            cofactor_hill=cofactor_hill,
            score_method=score_method,
            complex_aggregate=complex_aggregate,
            array_backend=array_backend,
            n_jobs=n_jobs,
            n_permutations=n_permutations,
            permutation_block_key=permutation_block_key,
            random_state=random_state,
        )
    else:
        rows["pvalue"] = np.nan
    return rows


def _repeated_downsample_rows(
    adata,
    groupby: str,
    groups: list[str],
    lr: pd.DataFrame,
    *,
    layer: str | None,
    use_raw: bool,
    downsample_per_group: int,
    downsample_repeats: int,
    random_state: int | None,
    min_pct: float,
    min_expr: float,
    aggregate: str,
    trim: float,
    clip_quantile: float,
    gene_symbols_key: str | None,
    gene_lookup: dict[str, str],
    expression_genes: Iterable[str] | None,
    scale_expression_by_max: bool | float,
    overexpressed_genes: dict[str, set[str]] | None,
    population_size: bool,
    spatial_key: str | None,
    distance_decay: float | None,
    cofactor_adjust: bool,
    cofactor_kh: float,
    cofactor_hill: float,
    score_method: str,
    complex_aggregate: str,
    n_jobs: int,
    array_backend: str,
    n_permutations: int,
    permutation_block_key: str | None,
) -> pd.DataFrame:
    if aggregate == "mean" and n_permutations == 0 and spatial_key is None and not population_size:
        try:
            return _repeated_downsample_rows_cpu_batched(
                adata,
                groupby,
                groups,
                lr,
                layer=layer,
                use_raw=use_raw,
                downsample_per_group=downsample_per_group,
                downsample_repeats=downsample_repeats,
                random_state=random_state,
                min_pct=min_pct,
                min_expr=min_expr,
                aggregate=aggregate,
                clip_quantile=clip_quantile,
                gene_symbols_key=gene_symbols_key,
                gene_lookup=gene_lookup,
                expression_genes=expression_genes,
                scale_expression_by_max=scale_expression_by_max,
                overexpressed_genes=overexpressed_genes,
                cofactor_adjust=cofactor_adjust,
                cofactor_kh=cofactor_kh,
                cofactor_hill=cofactor_hill,
                score_method=score_method,
                complex_aggregate=complex_aggregate,
            )
        except Exception as exc:
            warnings.warn(f"CPU batched sketches failed; falling back to per-sketch loop. Reason: {exc}", RuntimeWarning, stacklevel=2)

    rng = np.random.default_rng(random_state)
    sampled = []
    for repeat in range(downsample_repeats):
        sketch = _downsample_adata_by_group(adata, groupby, groups, n_per_group=downsample_per_group, rng=rng)
        rows = _compute_rows_for_adata(
            sketch,
            groupby,
            groups,
            lr,
            layer=layer,
            use_raw=use_raw,
            min_pct=min_pct,
            min_expr=min_expr,
            aggregate=aggregate,
            trim=trim,
            clip_quantile=clip_quantile,
            gene_symbols_key=gene_symbols_key,
            gene_lookup=gene_lookup,
            expression_genes=expression_genes,
            scale_expression_by_max=scale_expression_by_max,
            overexpressed_genes=overexpressed_genes,
            population_size=population_size,
            spatial_key=spatial_key,
            distance_decay=distance_decay,
            cofactor_adjust=cofactor_adjust,
            cofactor_kh=cofactor_kh,
            cofactor_hill=cofactor_hill,
            score_method=score_method,
            complex_aggregate=complex_aggregate,
            n_jobs=n_jobs,
            array_backend=array_backend,
            n_permutations=n_permutations,
            permutation_block_key=permutation_block_key,
            random_state=int(rng.integers(0, np.iinfo(np.int32).max)),
        )
        if rows.empty:
            continue
        rows = rows.copy()
        rows["_repeat"] = repeat
        sampled.append(rows)

    if not sampled:
        out = _empty_interactions()
        out["prob_std"] = pd.Series(dtype=float)
        out["stability"] = pd.Series(dtype=float)
        out["sketch_repeats"] = pd.Series(dtype=int)
        out["sketch_present"] = pd.Series(dtype=int)
        return out
    frame = pd.concat(sampled, ignore_index=True)
    return _aggregate_downsample_repeats(frame, repeats=downsample_repeats, include_pvalue=n_permutations > 0)


def _downsample_adata_by_group(adata, groupby: str, groups: list[str], *, n_per_group: int, rng: np.random.Generator):
    labels = adata.obs[groupby].astype(str).to_numpy()
    keep = []
    for group in groups:
        idx = np.flatnonzero(labels == group)
        if idx.size > n_per_group:
            idx = rng.choice(idx, size=n_per_group, replace=False)
        keep.append(idx)
    indices = np.sort(np.concatenate(keep)) if keep else np.array([], dtype=int)
    return adata[indices].copy()


def _repeated_downsample_rows_cpu_batched(
    adata,
    groupby: str,
    groups: list[str],
    lr: pd.DataFrame,
    *,
    layer: str | None,
    use_raw: bool,
    downsample_per_group: int,
    downsample_repeats: int,
    random_state: int | None,
    min_pct: float,
    min_expr: float,
    aggregate: str,
    clip_quantile: float,
    gene_symbols_key: str | None,
    gene_lookup: dict[str, str],
    expression_genes: Iterable[str] | None,
    scale_expression_by_max: bool | float,
    overexpressed_genes: dict[str, set[str]] | None,
    cofactor_adjust: bool,
    cofactor_kh: float,
    cofactor_hill: float,
    score_method: str,
    complex_aggregate: str,
) -> pd.DataFrame:
    if aggregate != "mean":  # pragma: no cover - guarded by caller
        raise NotImplementedError("CPU batched sketches currently support aggregate='mean'.")

    x, var_names = _get_matrix(adata, layer=layer, use_raw=use_raw, gene_symbols_key=gene_symbols_key)
    x, var_names = _subset_matrix_columns(x, var_names, expression_genes)
    if sparse.issparse(x):
        x_for_mean = x.tocsr().astype(float, copy=False)
        x_positive = x_for_mean.copy()
        x_positive.data = (x_positive.data > 0).astype(float, copy=False)
        x_for_max = x_for_mean
    else:
        x_for_mean = np.asarray(x, dtype=float)
        x_positive = (x_for_mean > 0).astype(float)
        x_for_max = x_for_mean

    rng = np.random.default_rng(random_state)
    labels = adata.obs[groupby].astype(str).to_numpy()
    n_obs = int(labels.size)
    n_groups = len(groups)
    row_chunks = []
    col_chunks = []
    sketch_scales = []
    for repeat in range(downsample_repeats):
        repeat_indices = []
        for group_idx, group in enumerate(groups):
            idx = np.flatnonzero(labels == group)
            if idx.size > downsample_per_group:
                idx = rng.choice(idx, size=downsample_per_group, replace=False)
            row_id = repeat * n_groups + group_idx
            row_chunks.append(np.full(idx.size, row_id, dtype=np.int32))
            col_chunks.append(idx.astype(np.int32, copy=False))
            repeat_indices.append(idx)
        if isinstance(scale_expression_by_max, float):
            sketch_scales.append(scale_expression_by_max)
        elif scale_expression_by_max:
            selected = np.concatenate(repeat_indices) if repeat_indices else np.array([], dtype=int)
            if selected.size:
                max_value = float(x_for_max[selected].max()) if sparse.issparse(x_for_max) else float(np.nanmax(x_for_max[selected]))
            else:
                max_value = 0.0
            sketch_scales.append(max_value if np.isfinite(max_value) and max_value > 0 else 1.0)
        else:
            sketch_scales.append(1.0)
        rng.integers(0, np.iinfo(np.int32).max)
    if not row_chunks:
        out = _empty_interactions()
        out["prob_std"] = pd.Series(dtype=float)
        out["stability"] = pd.Series(dtype=float)
        out["sketch_repeats"] = pd.Series(dtype=int)
        out["sketch_present"] = pd.Series(dtype=int)
        return out

    row_np = np.concatenate(row_chunks)
    col_np = np.concatenate(col_chunks)
    counts = np.bincount(row_np, minlength=downsample_repeats * n_groups).reshape(downsample_repeats, n_groups).astype(float)
    counts_safe = np.where(counts > 0, counts, 1.0)
    group_matrix = sparse.csr_matrix((np.ones(row_np.size, dtype=float), (row_np, col_np)), shape=(downsample_repeats * n_groups, n_obs))
    means_np = group_matrix @ x_for_mean
    pcts_np = group_matrix @ x_positive
    if sparse.issparse(means_np):
        means_np = means_np.toarray()
    else:
        means_np = np.asarray(means_np, dtype=float)
    if sparse.issparse(pcts_np):
        pcts_np = pcts_np.toarray()
    else:
        pcts_np = np.asarray(pcts_np, dtype=float)

    means_np = means_np.reshape(downsample_repeats, n_groups, len(var_names))
    pcts_np = pcts_np.reshape(downsample_repeats, n_groups, len(var_names))
    means_np = np.where(counts[:, :, None] > 0, means_np / counts_safe[:, :, None], 0.0)
    means_np = means_np / np.asarray(sketch_scales, dtype=float)[:, None, None]
    pcts_np = np.where(counts[:, :, None] > 0, pcts_np / counts_safe[:, :, None], 0.0)

    return _score_lr_batch_summary_frame_numpy(
        lr,
        means_np,
        pcts_np,
        groups,
        var_names=var_names,
        min_pct=min_pct,
        min_expr=min_expr,
        gene_lookup=gene_lookup,
        overexpressed_genes=overexpressed_genes,
        score_method=score_method,
        complex_aggregate=complex_aggregate,
        group_weights=None,
        cofactor_adjust=cofactor_adjust,
        cofactor_kh=cofactor_kh,
        cofactor_hill=cofactor_hill,
        repeats=downsample_repeats,
    )


def _aggregate_downsample_repeats(frame: pd.DataFrame, *, repeats: int, include_pvalue: bool) -> pd.DataFrame:
    key_cols = ["source", "target", "ligand", "receptor", "pathway"]
    group = frame.groupby(key_cols, observed=True, sort=False)
    base = group.agg(
        annotation=("annotation", "first"),
        ligand_expr=("ligand_expr", "mean"),
        receptor_expr=("receptor_expr", "mean"),
        ligand_pct=("ligand_pct", "mean"),
        receptor_pct=("receptor_pct", "mean"),
        prob_sum=("prob", "sum"),
        prob_sq_sum=("prob", lambda values: float(np.square(values).sum())),
        sketch_present=("_repeat", "nunique"),
    ).reset_index()
    base["prob"] = base["prob_sum"] / repeats
    if repeats > 1:
        variance = (base["prob_sq_sum"] - repeats * np.square(base["prob"])) / (repeats - 1)
        base["prob_std"] = np.sqrt(np.maximum(variance, 0.0))
    else:
        base["prob_std"] = 0.0
    base["stability"] = base["sketch_present"] / repeats
    base["sketch_repeats"] = repeats
    if include_pvalue and "pvalue" in frame.columns:
        pvalue_sum = group["pvalue"].sum(min_count=1).reset_index(name="pvalue_sum")
        base = base.merge(pvalue_sum, on=key_cols, how="left")
        base["pvalue"] = (base["pvalue_sum"].fillna(0.0) + (repeats - base["sketch_present"])) / repeats
    else:
        base["pvalue"] = np.nan
    base = base.drop(columns=[col for col in ("prob_sum", "prob_sq_sum", "pvalue_sum") if col in base.columns])
    for col in [col for col in frame.columns if col not in set(base.columns).union({"_repeat", "pvalue"})]:
        if col not in key_cols:
            base[col] = group[col].first().to_numpy()
    return base


def _get_matrix(adata, *, layer: str | None, use_raw: bool, gene_symbols_key: str | None = None):
    if use_raw:
        if adata.raw is None:
            raise ValueError("`use_raw=True` but adata.raw is None.")
        return adata.raw.X, _matrix_var_names(adata.raw.var, pd.Index(adata.raw.var_names), gene_symbols_key=gene_symbols_key)
    if layer is not None:
        if layer not in adata.layers:
            raise KeyError(f"`{layer}` is not present in adata.layers.")
        return adata.layers[layer], _matrix_var_names(adata.var, pd.Index(adata.var_names), gene_symbols_key=gene_symbols_key)
    return adata.X, _matrix_var_names(adata.var, pd.Index(adata.var_names), gene_symbols_key=gene_symbols_key)


def _subset_matrix_columns(x, var_names: pd.Index, genes: Iterable[str] | None):
    if genes is None:
        return x, var_names

    ordered = list(dict.fromkeys(str(gene) for gene in genes))
    if not ordered:
        return x[:, []], pd.Index([], dtype=str)

    name_strings = pd.Index(var_names.astype(str))
    if name_strings.is_unique:
        positions = name_strings.get_indexer(ordered)
    else:
        positions = np.array([np.flatnonzero(name_strings == gene)[0] for gene in ordered], dtype=int)
    if (positions < 0).any():
        missing = [gene for gene, pos in zip(ordered, positions) if pos < 0]
        raise KeyError(f"Requested genes are not present in the expression matrix: {missing[:5]}")
    if len(positions) == len(var_names) and np.array_equal(positions, np.arange(len(var_names))):
        return x, var_names
    return x[:, positions], pd.Index(ordered)


def _scale_matrix_by_max(x, scale: bool | float = True):
    # True selects the original per-input maximum. A float fixes the scale.
    if isinstance(scale, float):
        return x.multiply(1.0 / scale) if sparse.issparse(x) else np.asarray(x, dtype=float) / scale
    if sparse.issparse(x):
        max_value = float(x.max()) if x.nnz else 0.0
        if not np.isfinite(max_value) or max_value <= 0:
            return x
        return x.multiply(1.0 / max_value)
    arr = np.asarray(x, dtype=float)
    max_value = float(np.nanmax(arr)) if arr.size else 0.0
    if not np.isfinite(max_value) or max_value <= 0:
        return arr
    return arr / max_value


def _matrix_var_names(var: pd.DataFrame, fallback: pd.Index, *, gene_symbols_key: str | None) -> pd.Index:
    if gene_symbols_key is None:
        return fallback
    if gene_symbols_key not in var:
        raise KeyError(f"`gene_symbols_key={gene_symbols_key!r}` is not present in adata.var.")
    raw_names = var[gene_symbols_key].astype(object)
    names = pd.Index(raw_names.where(pd.notna(raw_names), "").astype(str))
    if (names == "").any():
        raise ValueError(f"`adata.var[{gene_symbols_key!r}]` contains empty gene names.")
    duplicated = names[names.duplicated()].unique()
    if len(duplicated):
        preview = ", ".join(duplicated[:5].astype(str))
        raise ValueError(f"`adata.var[{gene_symbols_key!r}]` contains duplicated gene names, e.g. {preview}.")
    return names


def _group_expression(
    adata,
    groupby: str,
    groups: list[str],
    *,
    layer: str | None,
    use_raw: bool,
    gene_symbols_key: str | None,
    aggregate: str,
    trim: float,
    clip_quantile: float,
    genes: Iterable[str] | None = None,
    scale_by_max: bool | float = False,
    array_backend: str = "cpu",
):
    x, var_names = _get_matrix(adata, layer=layer, use_raw=use_raw, gene_symbols_key=gene_symbols_key)
    x, var_names = _subset_matrix_columns(x, var_names, genes)
    if scale_by_max:
        x = _scale_matrix_by_max(x, scale_by_max)
    labels = adata.obs[groupby].astype(str).to_numpy()
    return _group_expression_from_labels(x, var_names, labels, groups, aggregate=aggregate, trim=trim, clip_quantile=clip_quantile, array_backend=array_backend)


def _group_expression_from_labels(
    x,
    var_names: pd.Index,
    labels: np.ndarray,
    groups: list[str],
    *,
    aggregate: str,
    trim: float,
    clip_quantile: float = 0.99,
    array_backend: str = "cpu",
):
    clip_caps = _positive_quantile_caps(x, clip_quantile) if aggregate in {"clipped_mean", "gated_mean"} else None
    means = pd.DataFrame(index=groups, columns=var_names, dtype=float)
    pcts = pd.DataFrame(index=groups, columns=var_names, dtype=float)
    for group in groups:
        mask = labels == group
        sub = x[mask]
        if sparse.issparse(sub):
            pct = np.asarray((sub > 0).mean(axis=0)).ravel()
            if aggregate == "mean":
                means.loc[group] = np.asarray(sub.mean(axis=0)).ravel()
                pcts.loc[group] = pct
                continue
            if aggregate == "tri_mean":
                means.loc[group] = _sparse_tri_mean(sub)
                pcts.loc[group] = pct
                continue
            if aggregate == "median":
                means.loc[group] = _sparse_quantiles(sub, [50.0])[0]
                pcts.loc[group] = pct
                continue
            if aggregate == "clipped_mean":
                means.loc[group] = _clipped_sparse_mean(sub, caps=clip_caps)
                pcts.loc[group] = pct
                continue
            if aggregate == "gated_mean":
                means.loc[group] = _gated_sparse_mean(sub, caps=clip_caps, pct=pct)
                pcts.loc[group] = pct
                continue
            arr = sub.toarray()
        else:
            arr = np.asarray(sub)
            pct = (arr > 0).mean(axis=0)
        if aggregate == "clipped_mean":
            means.loc[group] = np.minimum(np.asarray(arr, dtype=float), clip_caps[None, :]).mean(axis=0)
            pcts.loc[group] = pct
            continue
        if aggregate == "gated_mean":
            clipped = np.minimum(np.asarray(arr, dtype=float), clip_caps[None, :])
            means.loc[group] = _gated_mean_from_all_mean_and_pct(clipped.mean(axis=0), pct)
            pcts.loc[group] = pct
            continue
        means.loc[group] = _aggregate_matrix(arr, aggregate=aggregate, trim=trim, clip_quantile=clip_quantile)
        pcts.loc[group] = pct
    return means, pcts


def _clipped_sparse_mean(x, *, caps: np.ndarray) -> np.ndarray:
    x_csr = x.tocsr().astype(float, copy=False)
    if x_csr.shape[0] == 0:
        return np.zeros(x_csr.shape[1], dtype=float)
    clipped = x_csr.copy()
    if clipped.nnz:
        clipped.data = np.minimum(clipped.data, caps[clipped.indices])
    return np.asarray(clipped.mean(axis=0)).ravel()


def _gated_sparse_mean(x, *, caps: np.ndarray, pct: np.ndarray) -> np.ndarray:
    return _gated_mean_from_all_mean_and_pct(_clipped_sparse_mean(x, caps=caps), pct)


def _sparse_tri_mean(x) -> np.ndarray:
    q1, q2, q3 = _sparse_quantiles(x, [25.0, 50.0, 75.0])
    return np.asarray((q1 + 2 * q2 + q3) / 4).ravel()


def _sparse_quantiles(x, quantiles: Sequence[float]) -> np.ndarray:
    if x.shape[0] == 0:
        return np.zeros((len(quantiles), x.shape[1]), dtype=float)
    x_csc = x.tocsc().astype(float, copy=False)
    x_csc.eliminate_zeros()
    if x_csc.data.size and not np.isfinite(x_csc.data).all():
        return np.percentile(x.toarray(), quantiles, axis=0)
    out = np.zeros((len(quantiles), x_csc.shape[1]), dtype=float)
    n_rows = int(x_csc.shape[0])
    for col in range(x_csc.shape[1]):
        start, end = x_csc.indptr[col], x_csc.indptr[col + 1]
        values = np.sort(x_csc.data[start:end])
        zero_count = n_rows - len(values)
        negative_count = int(np.searchsorted(values, 0.0, side="left"))
        for row, quantile in enumerate(quantiles):
            position = (n_rows - 1) * float(quantile) / 100.0
            lower = int(np.floor(position))
            upper = int(np.ceil(position))
            lower_value = _sparse_sorted_value(values, lower, zero_count=zero_count, negative_count=negative_count)
            if lower == upper:
                out[row, col] = lower_value
            else:
                upper_value = _sparse_sorted_value(values, upper, zero_count=zero_count, negative_count=negative_count)
                out[row, col] = lower_value + (position - lower) * (upper_value - lower_value)
    return out


def _sparse_sorted_value(values: np.ndarray, index: int, *, zero_count: int, negative_count: int) -> float:
    if index < negative_count:
        return float(values[index])
    zero_end = negative_count + zero_count
    if index < zero_end:
        return 0.0
    return float(values[index - zero_count])


def _gated_mean_from_all_mean_and_pct(all_mean: np.ndarray, pct: np.ndarray) -> np.ndarray:
    all_mean = np.asarray(all_mean, dtype=float)
    pct = np.asarray(pct, dtype=float)
    positive_mean = np.divide(all_mean, pct, out=np.zeros_like(all_mean, dtype=float), where=pct > 0)
    return positive_mean * _tri_mean_detection_weight(pct)


def _tri_mean_detection_weight(pct: np.ndarray) -> np.ndarray:
    pct = np.asarray(pct, dtype=float)
    eps = 1e-12
    return np.select([pct > 0.75 + eps, pct > 0.5 + eps, pct > 0.25 + eps], [1.0, 0.75, 0.25], default=0.0)


def _positive_quantile_caps(x, clip_quantile: float) -> np.ndarray:
    if sparse.issparse(x):
        return _sparse_positive_quantile_caps(x.tocsr().astype(float, copy=False), clip_quantile)
    return _dense_positive_quantile_caps(np.asarray(x, dtype=float), clip_quantile)


def _sparse_positive_quantile_caps(x_csr, clip_quantile: float) -> np.ndarray:
    x_csc = x_csr.tocsc()
    caps = np.zeros(x_csc.shape[1], dtype=float)
    for col in range(x_csc.shape[1]):
        start, end = x_csc.indptr[col], x_csc.indptr[col + 1]
        values = x_csc.data[start:end]
        positive = values[values > 0]
        if positive.size:
            caps[col] = float(np.quantile(positive, clip_quantile))
    return caps


def _dense_positive_quantile_caps(arr: np.ndarray, clip_quantile: float) -> np.ndarray:
    caps = np.zeros(arr.shape[1], dtype=float)
    for col in range(arr.shape[1]):
        positive = arr[:, col][arr[:, col] > 0]
        if positive.size:
            caps[col] = float(np.quantile(positive, clip_quantile))
    return caps


def _group_weights(adata, groupby: str, groups: list[str]) -> dict[str, float]:
    return _group_weights_from_labels(adata.obs[groupby].astype(str).to_numpy(), groups)


def _group_weights_from_labels(labels: np.ndarray, groups: list[str]) -> dict[str, float]:
    counts = pd.Series(labels).value_counts(normalize=True)
    return {group: float(counts.get(group, 0.0)) for group in groups}


def _spatial_pair_weights(
    adata,
    groupby: str,
    groups: list[str],
    *,
    spatial_key: str | None,
    distance_decay: float | None,
) -> dict[tuple[str, str], float] | None:
    if spatial_key is None or distance_decay is None:
        return None
    if spatial_key not in adata.obsm:
        raise KeyError(f"`{spatial_key}` is not present in adata.obsm.")
    coords = np.asarray(adata.obsm[spatial_key])
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f"`adata.obsm[{spatial_key!r}]` must have at least two coordinate columns.")
    labels = adata.obs[groupby].astype(str).to_numpy()
    return _spatial_pair_weights_from_labels(coords, labels, groups, distance_decay=distance_decay)


def _spatial_pair_weights_from_labels(
    coords: np.ndarray,
    labels: np.ndarray,
    groups: list[str],
    *,
    distance_decay: float | None,
) -> dict[tuple[str, str], float] | None:
    if distance_decay is None:
        return None
    frame = pd.DataFrame({"group": labels, "x": coords[:, 0], "y": coords[:, 1]})
    centroids = frame.groupby("group", observed=True)[["x", "y"]].mean().reindex(groups)
    weights = {}
    for source in groups:
        for target in groups:
            if centroids.loc[[source, target]].isna().any().any():
                weights[(source, target)] = 0.0
                continue
            dist = float(np.linalg.norm(centroids.loc[source].to_numpy(dtype=float) - centroids.loc[target].to_numpy(dtype=float)))
            weights[(source, target)] = float(np.exp(-dist / distance_decay))
    return weights


def _aggregate_matrix(arr: np.ndarray, *, aggregate: str, trim: float, clip_quantile: float = 0.99) -> np.ndarray:
    if arr.size == 0:
        return np.zeros(arr.shape[1], dtype=float)
    if aggregate == "mean":
        return np.asarray(arr.mean(axis=0)).ravel()
    if aggregate == "clipped_mean":
        caps = _dense_positive_quantile_caps(np.asarray(arr, dtype=float), clip_quantile)
        return np.minimum(np.asarray(arr, dtype=float), caps[None, :]).mean(axis=0)
    if aggregate == "gated_mean":
        arr = np.asarray(arr, dtype=float)
        caps = _dense_positive_quantile_caps(arr, clip_quantile)
        clipped = np.minimum(arr, caps[None, :])
        return _gated_mean_from_all_mean_and_pct(clipped.mean(axis=0), (arr > 0).mean(axis=0))
    if aggregate == "median":
        return np.asarray(np.median(arr, axis=0)).ravel()
    if aggregate == "tri_mean":
        q1 = np.percentile(arr, 25, axis=0)
        q2 = np.percentile(arr, 50, axis=0)
        q3 = np.percentile(arr, 75, axis=0)
        return np.asarray((q1 + 2 * q2 + q3) / 4).ravel()
    if aggregate in {"truncated_mean", "truncatedMean"}:
        return _truncated_mean(arr, trim=trim)
    allowed = ", ".join(sorted(VALID_AGGREGATES))
    raise ValueError(f"`aggregate` must be one of: {allowed}.")


def _truncated_mean(arr: np.ndarray, *, trim: float) -> np.ndarray:
    if trim <= 0:
        return np.asarray(arr.mean(axis=0)).ravel()
    n = arr.shape[0]
    cut = int(np.floor(n * trim))
    if cut == 0 or n - 2 * cut <= 0:
        return np.asarray(arr.mean(axis=0)).ravel()
    ordered = np.sort(np.asarray(arr, dtype=float), axis=0)
    return np.asarray(ordered[cut : n - cut].mean(axis=0)).ravel()


def _filter_lr_to_genes(lr: pd.DataFrame, gene_lookup: dict[str, str]) -> pd.DataFrame:
    keep = []
    for row in lr.itertuples(index=False):
        ligand_genes = _complex_genes(row.ligand)
        receptor_genes = _complex_genes(row.receptor)
        genes = ligand_genes + receptor_genes
        keep.append(bool(ligand_genes) and bool(receptor_genes) and all(g.upper() in gene_lookup for g in genes))
    return lr.loc[keep].reset_index(drop=True)


def _lr_gene_candidates(lr: pd.DataFrame, gene_lookup: dict[str, str]) -> list[str]:
    return _lr_expression_gene_candidates(lr, gene_lookup, include_cofactors=False)


def _lr_expression_gene_candidates(lr: pd.DataFrame, gene_lookup: dict[str, str], *, include_cofactors: bool) -> list[str]:
    genes: list[str] = []
    cofactor_cols = ("agonist_genes", "antagonist_genes", "co_A_receptor_genes", "co_I_receptor_genes")
    for row in lr.itertuples(index=False):
        complexes = [row.ligand, row.receptor]
        if include_cofactors:
            complexes.extend(getattr(row, col, "") for col in cofactor_cols)
        for complex_name in complexes:
            for gene in _complex_genes(complex_name):
                resolved = gene_lookup.get(gene.upper())
                if resolved is not None:
                    genes.append(resolved)
    return list(dict.fromkeys(genes))


@lru_cache(maxsize=4096)
def _complex_genes(name: str) -> list[str]:
    normalized = str(name).replace("+", "_").replace("&", "_").replace(":", "_")
    return [part.strip() for part in normalized.split("_") if part.strip()]


def _overexpressed_gene_sets(markers: pd.DataFrame | dict[str, Iterable[str]], groups: Iterable[str]) -> dict[str, set[str]]:
    groups = [str(group) for group in groups]
    if isinstance(markers, dict):
        return {group: {str(gene).upper() for gene in markers.get(group, [])} for group in groups}
    required = {"group", "gene"}
    missing = required - set(markers.columns)
    if missing:
        raise ValueError(f"`markers` is missing required columns: {sorted(missing)}")
    frame = markers.copy()
    if "overexpressed" in frame.columns:
        frame = frame[frame["overexpressed"].astype(bool)]
    out = {group: set() for group in groups}
    for group, sub in frame.groupby(frame["group"].astype(str), observed=True):
        if group in out:
            out[group] = {str(gene).upper() for gene in sub["gene"]}
    return out


def _complex_in_gene_set(complex_name: str, genes: set[str]) -> bool:
    subunits = _complex_genes(complex_name)
    return bool(subunits) and all(gene.upper() in genes for gene in subunits)


def _complex_overexpressed_matrix(complexes: pd.Series, groups: list[str], markers: dict[str, set[str]]) -> np.ndarray:
    out = np.zeros((len(complexes), len(groups)), dtype=bool)
    for i, complex_name in enumerate(complexes.astype(str)):
        for j, group in enumerate(groups):
            out[i, j] = _complex_in_gene_set(complex_name, markers.get(group, set()))
    return out


def _complex_value(values: pd.Series, complex_name: str, gene_lookup: dict[str, str]) -> float:
    genes = [gene_lookup[g.upper()] for g in _complex_genes(complex_name)]
    return float(values.loc[genes].min())


def _optional_complex_values(values: pd.Series, complex_name: str, gene_lookup: dict[str, str]) -> np.ndarray:
    genes = [gene_lookup[g.upper()] for g in _complex_genes(complex_name) if g.upper() in gene_lookup]
    if not genes:
        return np.array([], dtype=float)
    return values.loc[genes].to_numpy(dtype=float)


def _cofactor_multiplier(
    lr_row,
    source_values: pd.Series,
    target_values: pd.Series,
    gene_lookup: dict[str, str],
    *,
    kh: float,
    hill: float,
) -> float:
    agonist = _optional_complex_values(source_values, getattr(lr_row, "agonist_genes", ""), gene_lookup)
    antagonist = _optional_complex_values(source_values, getattr(lr_row, "antagonist_genes", ""), gene_lookup)
    co_activation = _optional_complex_values(target_values, getattr(lr_row, "co_A_receptor_genes", ""), gene_lookup)
    co_inhibition = _optional_complex_values(target_values, getattr(lr_row, "co_I_receptor_genes", ""), gene_lookup)
    kh_pow = kh**hill

    agonist_factor = float(np.prod(1.0 + np.power(agonist, hill) / (kh_pow + np.power(agonist, hill)))) if agonist.size else 1.0
    antagonist_factor = float(np.prod(kh_pow / (kh_pow + np.power(antagonist, hill)))) if antagonist.size else 1.0
    co_activation_factor = float(np.prod(1.0 + co_activation)) if co_activation.size else 1.0
    co_inhibition_factor = float(np.prod(1.0 + co_inhibition)) if co_inhibition.size else 1.0
    return agonist_factor * antagonist_factor * co_activation_factor / co_inhibition_factor


def _resolve_complex_aggregate(score_method: str, complex_aggregate: str) -> str:
    if complex_aggregate != "auto":
        return complex_aggregate
    return "geometric_mean" if score_method == "cellchat" else "min"


def _resolve_array_backend(array_backend: str | None) -> str:
    requested = str(array_backend or "cpu").lower()
    if requested not in VALID_ARRAY_BACKENDS:
        allowed = ", ".join(sorted(VALID_ARRAY_BACKENDS))
        raise ValueError(f"`array_backend` must be one of: {allowed}.")
    return "cpu"


def _score_lr_table_vectorized(
    lr: pd.DataFrame,
    expr_mean: pd.DataFrame,
    expr_pct: pd.DataFrame,
    groups: list[str],
    *,
    min_pct: float,
    min_expr: float,
    gene_lookup: dict[str, str],
    overexpressed_genes: dict[str, set[str]] | None = None,
    score_method: str,
    complex_aggregate: str,
    group_weights: dict[str, float] | None = None,
    pair_weights: dict[tuple[str, str], float] | None = None,
    cofactor_adjust: bool = False,
    cofactor_kh: float = 0.5,
    cofactor_hill: float = 1.0,
    array_backend: str = "cpu",
) -> pd.DataFrame:
    if lr.empty:
        return _empty_interactions()

    lig_expr = _complex_matrix(expr_mean, lr["ligand"], gene_lookup, aggregate=complex_aggregate)
    rec_expr = _complex_matrix(expr_mean, lr["receptor"], gene_lookup, aggregate=complex_aggregate)
    lig_pct = _complex_matrix(expr_pct, lr["ligand"], gene_lookup, aggregate="min")
    rec_pct = _complex_matrix(expr_pct, lr["receptor"], gene_lookup, aggregate="min")
    rec_expr_for_score = rec_expr

    if cofactor_adjust and score_method == "cellchat":
        co_activation = _cellchat_coreceptor_factor_matrix(lr, expr_mean, groups, gene_lookup, "co_A_receptor_genes")
        co_inhibition = _cellchat_coreceptor_factor_matrix(lr, expr_mean, groups, gene_lookup, "co_I_receptor_genes")
        rec_expr_for_score = rec_expr_for_score * co_activation / co_inhibition

    valid = (lig_expr[:, :, None] > min_expr) & (lig_pct[:, :, None] >= min_pct) & (rec_expr_for_score[:, None, :] > min_expr) & (rec_pct[:, None, :] >= min_pct)
    if overexpressed_genes is not None:
        lig_oe = _complex_overexpressed_matrix(lr["ligand"], groups, overexpressed_genes)
        rec_oe = _complex_overexpressed_matrix(lr["receptor"], groups, overexpressed_genes)
        valid &= lig_oe[:, :, None] & rec_oe[:, None, :]
    lr_signal = lig_expr[:, :, None] * rec_expr_for_score[:, None, :]
    if score_method == "sqrt":
        prob = np.sqrt(lr_signal)
    elif score_method == "cellchat":
        kh_pow = cofactor_kh**cofactor_hill
        signal_pow = np.power(lr_signal, cofactor_hill)
        prob = signal_pow / (kh_pow + signal_pow)
    else:  # pragma: no cover - validated upstream
        raise ValueError(f"Unknown score_method: {score_method}")

    if cofactor_adjust and score_method == "cellchat":
        agonist = _cellchat_hill_cofactor_factor_matrix(lr, expr_mean, groups, gene_lookup, "agonist_genes", kh=cofactor_kh, hill=cofactor_hill, mode="agonist")
        antagonist = _cellchat_hill_cofactor_factor_matrix(lr, expr_mean, groups, gene_lookup, "antagonist_genes", kh=cofactor_kh, hill=cofactor_hill, mode="antagonist")
        prob = prob * agonist[:, :, None] * agonist[:, None, :] * antagonist[:, :, None] * antagonist[:, None, :]
    elif cofactor_adjust:
        prob = prob * _cofactor_matrix(lr, expr_mean, groups, gene_lookup, kh=cofactor_kh, hill=cofactor_hill)
    if group_weights is not None:
        weights = np.array([group_weights[group] for group in groups], dtype=float)
        pair_group_weights = weights[None, :, None] * weights[None, None, :]
        if score_method == "cellchat":
            prob = prob * pair_group_weights
        else:
            prob = prob * np.sqrt(pair_group_weights)
    if pair_weights is not None:
        pair = np.array([[pair_weights[(source, target)] for target in groups] for source in groups], dtype=float)
        prob = prob * pair[None, :, :]

    valid &= np.isfinite(prob) & (prob > 0)
    lr_idx, source_idx, target_idx = np.nonzero(valid)
    prob_np = prob
    if lr_idx.size == 0:
        return _empty_interactions()

    group_arr = np.asarray(groups, dtype=object)
    out = pd.DataFrame(
        {
            "source": group_arr[source_idx],
            "target": group_arr[target_idx],
            "ligand": lr["ligand"].to_numpy(dtype=object)[lr_idx],
            "receptor": lr["receptor"].to_numpy(dtype=object)[lr_idx],
            "pathway": lr["pathway"].to_numpy(dtype=object)[lr_idx],
            "annotation": lr["annotation"].to_numpy(dtype=object)[lr_idx] if "annotation" in lr.columns else "",
            "ligand_expr": lig_expr[lr_idx, source_idx],
            "receptor_expr": rec_expr[lr_idx, target_idx],
            "ligand_pct": lig_pct[lr_idx, source_idx],
            "receptor_pct": rec_pct[lr_idx, target_idx],
            "prob": prob_np[lr_idx, source_idx, target_idx],
        }
    )
    for col in _lr_metadata_columns(lr):
        out[col] = lr[col].to_numpy(dtype=object)[lr_idx]
    return out


def _score_lr_batch_summary_frame_numpy(
    lr: pd.DataFrame,
    means_np: np.ndarray,
    pcts_np: np.ndarray,
    groups: list[str],
    *,
    var_names: pd.Index,
    min_pct: float,
    min_expr: float,
    gene_lookup: dict[str, str],
    overexpressed_genes: dict[str, set[str]] | None,
    score_method: str,
    complex_aggregate: str,
    group_weights: dict[str, float] | None,
    cofactor_adjust: bool,
    cofactor_kh: float,
    cofactor_hill: float,
    repeats: int,
    lr_chunk_size: int = 256,
) -> pd.DataFrame:
    if overexpressed_genes is not None:
        raise NotImplementedError("CPU batched sketches do not yet support DE-gated interactions.")
    if cofactor_adjust:
        raise NotImplementedError("CPU batched sketches do not yet support cofactor adjustment.")

    frames = []
    for start in range(0, len(lr), lr_chunk_size):
        chunk = lr.iloc[start : start + lr_chunk_size]
        if chunk.empty:
            continue
        frame = _score_lr_batch_summary_chunk_numpy(
            chunk,
            means_np,
            pcts_np,
            groups,
            var_names=var_names,
            min_pct=min_pct,
            min_expr=min_expr,
            gene_lookup=gene_lookup,
            score_method=score_method,
            complex_aggregate=complex_aggregate,
            group_weights=group_weights,
            cofactor_kh=cofactor_kh,
            cofactor_hill=cofactor_hill,
            repeats=repeats,
        )
        if not frame.empty:
            frames.append(frame)
    if frames:
        return pd.concat(frames, ignore_index=True)
    out = _empty_interactions()
    out["prob_std"] = pd.Series(dtype=float)
    out["stability"] = pd.Series(dtype=float)
    out["sketch_repeats"] = pd.Series(dtype=int)
    out["sketch_present"] = pd.Series(dtype=int)
    return out


def _score_lr_batch_summary_chunk_numpy(
    lr: pd.DataFrame,
    means_np: np.ndarray,
    pcts_np: np.ndarray,
    groups: list[str],
    *,
    var_names: pd.Index,
    min_pct: float,
    min_expr: float,
    gene_lookup: dict[str, str],
    score_method: str,
    complex_aggregate: str,
    group_weights: dict[str, float] | None,
    cofactor_kh: float,
    cofactor_hill: float,
    repeats: int,
) -> pd.DataFrame:
    lig_expr = _complex_batch_matrix_numpy(means_np, lr["ligand"], gene_lookup, var_names, aggregate=complex_aggregate)
    rec_expr = _complex_batch_matrix_numpy(means_np, lr["receptor"], gene_lookup, var_names, aggregate=complex_aggregate)
    lig_pct = _complex_batch_matrix_numpy(pcts_np, lr["ligand"], gene_lookup, var_names, aggregate="min")
    rec_pct = _complex_batch_matrix_numpy(pcts_np, lr["receptor"], gene_lookup, var_names, aggregate="min")

    valid = (
        (lig_expr[:, :, :, None] > min_expr)
        & (lig_pct[:, :, :, None] >= min_pct)
        & (rec_expr[:, :, None, :] > min_expr)
        & (rec_pct[:, :, None, :] >= min_pct)
    )
    lr_signal = lig_expr[:, :, :, None] * rec_expr[:, :, None, :]
    if score_method == "sqrt":
        prob = np.sqrt(lr_signal)
    elif score_method == "cellchat":
        kh_pow = cofactor_kh**cofactor_hill
        signal_pow = np.power(lr_signal, cofactor_hill)
        prob = signal_pow / (kh_pow + signal_pow)
    else:  # pragma: no cover - validated upstream
        raise ValueError(f"Unknown score_method: {score_method}")

    if group_weights is not None:
        weights = np.array([group_weights[group] for group in groups], dtype=float)
        pair_group_weights = weights[None, None, :, None] * weights[None, None, None, :]
        prob = prob * pair_group_weights if score_method == "cellchat" else prob * np.sqrt(pair_group_weights)

    valid &= np.isfinite(prob) & (prob > 0)
    present = valid.sum(axis=0)
    keep = present > 0
    lr_idx, source_idx, target_idx = np.nonzero(keep)
    if lr_idx.size == 0:
        return _empty_interactions()

    valid_float = valid.astype(float)
    prob_present = np.where(valid, prob, 0.0)
    prob_mean = prob_present.sum(axis=0) / repeats
    prob_sq_sum = np.square(prob_present).sum(axis=0)
    if repeats > 1:
        variance = (prob_sq_sum - repeats * np.square(prob_mean)) / (repeats - 1)
        prob_std = np.sqrt(np.maximum(variance, 0.0))
    else:
        prob_std = np.zeros_like(prob_mean)

    present_safe = np.maximum(present.astype(float), 1.0)
    lig_expr_mean = (lig_expr[:, :, :, None] * valid_float).sum(axis=0) / present_safe
    rec_expr_mean = (rec_expr[:, :, None, :] * valid_float).sum(axis=0) / present_safe
    lig_pct_mean = (lig_pct[:, :, :, None] * valid_float).sum(axis=0) / present_safe
    rec_pct_mean = (rec_pct[:, :, None, :] * valid_float).sum(axis=0) / present_safe

    group_arr = np.asarray(groups, dtype=object)
    out = pd.DataFrame(
        {
            "source": group_arr[source_idx],
            "target": group_arr[target_idx],
            "ligand": lr["ligand"].to_numpy(dtype=object)[lr_idx],
            "receptor": lr["receptor"].to_numpy(dtype=object)[lr_idx],
            "pathway": lr["pathway"].to_numpy(dtype=object)[lr_idx],
            "annotation": lr["annotation"].to_numpy(dtype=object)[lr_idx] if "annotation" in lr.columns else "",
            "ligand_expr": lig_expr_mean[lr_idx, source_idx, target_idx],
            "receptor_expr": rec_expr_mean[lr_idx, source_idx, target_idx],
            "ligand_pct": lig_pct_mean[lr_idx, source_idx, target_idx],
            "receptor_pct": rec_pct_mean[lr_idx, source_idx, target_idx],
            "prob": prob_mean[lr_idx, source_idx, target_idx],
            "prob_std": prob_std[lr_idx, source_idx, target_idx],
            "stability": present[lr_idx, source_idx, target_idx] / repeats,
            "sketch_repeats": repeats,
            "sketch_present": present[lr_idx, source_idx, target_idx].astype(int),
            "pvalue": np.nan,
        }
    )
    for col in _lr_metadata_columns(lr):
        out[col] = lr[col].to_numpy(dtype=object)[lr_idx]
    return out


def _complex_batch_matrix_numpy(values_np: np.ndarray, complexes: pd.Series, gene_lookup: dict[str, str], var_names: pd.Index, *, aggregate: str) -> np.ndarray:
    var_index = {str(gene): idx for idx, gene in enumerate(var_names.astype(str))}
    unique_complexes = pd.Index(complexes.astype(str).unique())
    cache = {}
    for complex_name in unique_complexes:
        positions = [var_index[gene_lookup[gene.upper()]] for gene in _complex_genes(str(complex_name))]
        arr = values_np[:, :, positions]
        if len(positions) == 1:
            cache[str(complex_name)] = arr[:, :, 0]
        elif aggregate == "min":
            cache[str(complex_name)] = arr.min(axis=2)
        elif aggregate == "geometric_mean":
            positive = arr > 0
            keep = positive.all(axis=2)
            safe = np.where(positive, arr, 1.0)
            cache[str(complex_name)] = np.where(keep, np.exp(np.log(safe).mean(axis=2)), 0.0)
        else:  # pragma: no cover - validated upstream
            raise ValueError(f"Unknown complex aggregate: {aggregate}")
    return np.stack([cache[str(name)] for name in complexes.astype(str)], axis=1)


def _complex_matrix(values: pd.DataFrame, complexes: pd.Series, gene_lookup: dict[str, str], *, aggregate: str) -> np.ndarray:
    unique_complexes = pd.Index(complexes.astype(str).unique())
    cache: dict[str, np.ndarray] = {}
    positions = {name: i for i, name in enumerate(values.columns)}
    matrix = values.to_numpy(dtype=float)
    for complex_name in unique_complexes:
        genes = [gene_lookup[gene.upper()] for gene in _complex_genes(complex_name)]
        arr = matrix[:, [positions[g] for g in genes]]
        if arr.shape[1] == 1:
            cache[complex_name] = arr[:, 0]
        elif aggregate == "min":
            cache[complex_name] = arr.min(axis=1)
        elif aggregate == "geometric_mean":
            positive = arr > 0
            geo = np.zeros(arr.shape[0], dtype=float)
            keep = positive.all(axis=1)
            if keep.any():
                geo[keep] = np.exp(np.log(arr[keep]).mean(axis=1))
            cache[complex_name] = geo
        else:  # pragma: no cover - validated upstream
            raise ValueError(f"Unknown complex aggregate: {aggregate}")
    return np.vstack([cache[str(name)] for name in complexes.astype(str)])


def _cofactor_profiles(lr, expr_mean, groups, gene_lookup, column):
    """Resolve each distinct cofactor once across all cell types."""
    labels = lr[column].fillna("").astype(str)
    order = expr_mean.index.get_indexer(groups)
    if np.any(order < 0):
        raise KeyError("Unknown group in cofactor lookup.")
    positions = {name: i for i, name in enumerate(expr_mean.columns)}
    matrix = expr_mean.to_numpy(dtype=float)[order]
    for name, idx in labels.groupby(labels, sort=False).indices.items():
        cols = [positions[gene_lookup[g.upper()]] for g in _complex_genes(name) if g.upper() in gene_lookup]
        if cols:
            yield idx, np.ascontiguousarray(matrix[:, cols])


def _cellchat_coreceptor_factor_matrix(lr: pd.DataFrame, expr_mean: pd.DataFrame, groups: list[str], gene_lookup: dict[str, str], column: str) -> np.ndarray:
    factors = np.ones((len(lr), len(groups)), dtype=float)
    if column not in lr.columns:
        return factors
    for idx, values in _cofactor_profiles(lr, expr_mean, groups, gene_lookup, column):
        factors[idx] = np.prod(1.0 + values, axis=1)
    return factors


def _cellchat_hill_cofactor_factor_matrix(
    lr: pd.DataFrame,
    expr_mean: pd.DataFrame,
    groups: list[str],
    gene_lookup: dict[str, str],
    column: str,
    *,
    kh: float,
    hill: float,
    mode: str,
) -> np.ndarray:
    factors = np.ones((len(lr), len(groups)), dtype=float)
    if column not in lr.columns:
        return factors
    kh_pow = kh**hill
    for idx, values in _cofactor_profiles(lr, expr_mean, groups, gene_lookup, column):
        value_pow = np.power(values, hill)
        if mode == "agonist":
            factors[idx] = np.prod(1.0 + value_pow / (kh_pow + value_pow), axis=1)
        elif mode == "antagonist":
            factors[idx] = np.prod(kh_pow / (kh_pow + value_pow), axis=1)
        else:
            raise ValueError("Unknown cofactor mode.")
    return factors


def _cofactor_matrix(lr: pd.DataFrame, expr_mean: pd.DataFrame, groups: list[str], gene_lookup: dict[str, str], *, kh: float, hill: float) -> np.ndarray:
    factors = np.ones((len(lr), len(groups), len(groups)), dtype=float)
    for i, lr_row in enumerate(lr.itertuples(index=False)):
        for s, source in enumerate(groups):
            source_values = expr_mean.loc[source]
            for t, target in enumerate(groups):
                factors[i, s, t] = _cofactor_multiplier(lr_row, source_values, expr_mean.loc[target], gene_lookup, kh=kh, hill=hill)
    return factors


def _lr_metadata_columns(lr: pd.DataFrame) -> list[str]:
    core = {"ligand", "receptor", "pathway", "annotation"}
    columns = []
    for col in lr.columns:
        if col in core:
            continue
        values = lr[col].dropna().head(100)
        if values.empty or values.map(np.isscalar).all():
            columns.append(col)
    return columns


def _score_lr_table(
    lr: pd.DataFrame,
    expr_mean: pd.DataFrame,
    expr_pct: pd.DataFrame,
    groups: list[str],
    *,
    min_pct: float,
    min_expr: float,
    gene_lookup: dict[str, str],
    group_weights: dict[str, float] | None = None,
    pair_weights: dict[tuple[str, str], float] | None = None,
    cofactor_adjust: bool = False,
    cofactor_kh: float = 0.5,
    cofactor_hill: float = 1.0,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    metadata_columns = _lr_metadata_columns(lr)
    for lr_index, lr_row in enumerate(lr.itertuples(index=False)):
        for source in groups:
            ligand_expr = _complex_value(expr_mean.loc[source], lr_row.ligand, gene_lookup)
            ligand_pct = _complex_value(expr_pct.loc[source], lr_row.ligand, gene_lookup)
            if ligand_expr <= min_expr or ligand_pct < min_pct:
                continue
            for target in groups:
                receptor_expr = _complex_value(expr_mean.loc[target], lr_row.receptor, gene_lookup)
                receptor_pct = _complex_value(expr_pct.loc[target], lr_row.receptor, gene_lookup)
                if receptor_expr <= min_expr or receptor_pct < min_pct:
                    continue
                prob = float(np.sqrt(ligand_expr * receptor_expr))
                if cofactor_adjust:
                    prob *= _cofactor_multiplier(lr_row, expr_mean.loc[source], expr_mean.loc[target], gene_lookup, kh=cofactor_kh, hill=cofactor_hill)
                if group_weights is not None:
                    prob *= float(np.sqrt(group_weights[source] * group_weights[target]))
                if pair_weights is not None:
                    prob *= pair_weights[(source, target)]
                row = {
                        "source": source,
                        "target": target,
                        "ligand": lr_row.ligand,
                        "receptor": lr_row.receptor,
                        "pathway": lr_row.pathway,
                        "annotation": getattr(lr_row, "annotation", ""),
                        "ligand_expr": ligand_expr,
                        "receptor_expr": receptor_expr,
                        "ligand_pct": ligand_pct,
                        "receptor_pct": receptor_pct,
                        "prob": prob,
                    }
                for column in metadata_columns:
                    row[column] = lr.iloc[lr_index][column]
                rows.append(row)
    return pd.DataFrame(rows) if rows else _empty_interactions()


def _empty_interactions() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "source",
            "target",
            "ligand",
            "receptor",
            "pathway",
            "annotation",
            "ligand_expr",
            "receptor_expr",
            "ligand_pct",
            "receptor_pct",
            "prob",
            "pvalue",
            "qvalue",
            "inference_status",
        ]
    )


def _permutation_blocks(
    adata,
    *,
    groupby: str,
    block_key: str | None,
) -> tuple[np.ndarray, ...] | None:
    if block_key is None:
        return None
    block_labels = adata.obs[block_key].astype(str).to_numpy()
    group_labels = adata.obs[groupby].astype(str).to_numpy()
    blocks = tuple(
        np.flatnonzero(block_labels == block)
        for block in sorted(set(block_labels))
    )
    informative = [
        indices
        for indices in blocks
        if len(indices) > 1 and len(set(group_labels[indices])) > 1
    ]
    if not informative:
        raise ValueError(
            f"`permutation_block_key={block_key!r}` has no block containing at least two `{groupby}` groups; "
            "a within-block label-permutation null cannot be formed."
        )
    return blocks


def _permutation_pvalues(
    adata,
    groupby: str,
    groups: list[str],
    lr: pd.DataFrame,
    observed: pd.DataFrame,
    *,
    layer: str | None,
    use_raw: bool,
    min_pct: float,
    min_expr: float,
    aggregate: str,
    trim: float,
    clip_quantile: float,
    gene_symbols_key: str | None,
    gene_lookup: dict[str, str],
    expression_genes: Iterable[str] | None,
    scale_expression_by_max: bool | float,
    overexpressed_genes: dict[str, set[str]] | None,
    population_size: bool,
    spatial_key: str | None,
    distance_decay: float | None,
    cofactor_adjust: bool,
    cofactor_kh: float,
    cofactor_hill: float,
    score_method: str,
    complex_aggregate: str,
    array_backend: str,
    n_jobs: int,
    n_permutations: int,
    permutation_block_key: str | None,
    random_state: int | None,
) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    obs_scores = observed["prob"].to_numpy()
    key_cols = ["source", "target", "ligand", "receptor", "pathway"]
    obs_keys = pd.MultiIndex.from_frame(observed[key_cols])
    original = adata.obs[groupby].astype(str).to_numpy()
    permutation_blocks = _permutation_blocks(
        adata,
        groupby=groupby,
        block_key=permutation_block_key,
    )
    x, var_names = _get_matrix(adata, layer=layer, use_raw=use_raw, gene_symbols_key=gene_symbols_key)
    x, var_names = _subset_matrix_columns(x, var_names, expression_genes)
    if scale_expression_by_max:
        x = _scale_matrix_by_max(x, scale_expression_by_max)
    coords = None
    if spatial_key is not None and distance_decay is not None:
        coords = np.asarray(adata.obsm[spatial_key])
    static_group_weights = _group_weights_from_labels(original, groups) if population_size else None
    seeds = rng.integers(0, np.iinfo(np.int32).max, size=n_permutations, dtype=np.int64)

    # Only observed hypotheses are queried. Keep the original LR-wide
    # denominator above, including unobserved genes, before projection.
    from . import _shuffle
    summary = None
    if (aggregate == "tri_mean" and array_backend == "cpu" and coords is None
            and n_permutations >= 4 and not observed.empty and sparse.issparse(x)):
        identity = ["ligand", "receptor", "pathway"]
        used = pd.MultiIndex.from_frame(observed[identity]).unique()
        active = lr[pd.MultiIndex.from_frame(lr[identity]).isin(used)].reset_index(drop=True)
        cols = _lr_expression_gene_candidates(active, gene_lookup, include_cofactors=cofactor_adjust)
        reduced, names = _subset_matrix_columns(x, var_names, cols)
        plan = _shuffle.prepare(reduced, original, groups)
        if plan is not None:
            original, summary = plan
            x, var_names, lr = reduced, names, active
    worker_count = _resolve_n_jobs(n_jobs)
    if worker_count == 1 or n_permutations == 1:
        exceed = _permutation_exceed_chunk(
            seeds,
            x=x,
            var_names=var_names,
            original=original,
            groups=groups,
            lr=lr,
            obs_keys=obs_keys,
            obs_scores=obs_scores,
            aggregate=aggregate,
            trim=trim,
            clip_quantile=clip_quantile,
            min_pct=min_pct,
            min_expr=min_expr,
            gene_lookup=gene_lookup,
            overexpressed_genes=overexpressed_genes,
            group_weights=static_group_weights,
            coords=coords,
            distance_decay=distance_decay,
            cofactor_adjust=cofactor_adjust,
            cofactor_kh=cofactor_kh,
            cofactor_hill=cofactor_hill,
            score_method=score_method,
            complex_aggregate=complex_aggregate,
            array_backend=array_backend,
            permutation_blocks=permutation_blocks,
            summary=summary,
        )
    else:
        chunks = [chunk for chunk in np.array_split(seeds, min(worker_count, n_permutations)) if len(chunk)]
        with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
            parts = executor.map(
                lambda chunk: _permutation_exceed_chunk(
                    chunk,
                    x=x,
                    var_names=var_names,
                    original=original,
                    groups=groups,
                    lr=lr,
                    obs_keys=obs_keys,
                    obs_scores=obs_scores,
                    aggregate=aggregate,
                    trim=trim,
                    clip_quantile=clip_quantile,
                    min_pct=min_pct,
                    min_expr=min_expr,
                    gene_lookup=gene_lookup,
                    overexpressed_genes=overexpressed_genes,
                    group_weights=static_group_weights,
                    coords=coords,
                    distance_decay=distance_decay,
                    cofactor_adjust=cofactor_adjust,
                    cofactor_kh=cofactor_kh,
                    cofactor_hill=cofactor_hill,
                    score_method=score_method,
                    complex_aggregate=complex_aggregate,
                    array_backend=array_backend,
                    permutation_blocks=permutation_blocks,
                    summary=summary,
                ),
                chunks,
            )
            exceed = np.sum(list(parts), axis=0)
    return (exceed + 1) / (n_permutations + 1)


def _resolve_n_jobs(n_jobs: int) -> int:
    if n_jobs < 0:
        try:
            import os

            return max((os.cpu_count() or 1) + 1 + n_jobs, 1)
        except Exception:  # pragma: no cover - defensive
            return 1
    return max(n_jobs, 1)


def _permutation_exceed_chunk(
    seeds: np.ndarray,
    *,
    x,
    var_names: pd.Index,
    original: np.ndarray,
    groups: list[str],
    lr: pd.DataFrame,
    obs_keys: pd.MultiIndex,
    obs_scores: np.ndarray,
    aggregate: str,
    trim: float,
    clip_quantile: float,
    min_pct: float,
    min_expr: float,
    gene_lookup: dict[str, str],
    overexpressed_genes: dict[str, set[str]] | None,
    group_weights: dict[str, float] | None,
    coords: np.ndarray | None,
    distance_decay: float | None,
    cofactor_adjust: bool,
    cofactor_kh: float,
    cofactor_hill: float,
    score_method: str,
    complex_aggregate: str,
    array_backend: str,
    permutation_blocks: tuple[np.ndarray, ...] | None,
    summary=None,
) -> np.ndarray:
    exceed = np.zeros(len(obs_scores), dtype=int)
    key_cols = ["source", "target", "ligand", "receptor", "pathway"]
    for seed in seeds:
        generator = np.random.default_rng(int(seed))
        if permutation_blocks is None:
            shuffled = generator.permutation(original)
        else:
            shuffled = original.copy()
            for indices in permutation_blocks:
                shuffled[indices] = generator.permutation(original[indices])
        if summary is not None:
            expr_mean, expr_pct = summary(shuffled, var_names)
        else:
            expr_mean, expr_pct = _group_expression_from_labels(
                x,
                var_names,
                shuffled,
                groups,
                aggregate=aggregate,
                trim=trim,
                clip_quantile=clip_quantile,
                array_backend=array_backend,
            )
        pair_weights = _spatial_pair_weights_from_labels(coords, shuffled, groups, distance_decay=distance_decay) if coords is not None else None
        perm = _score_lr_table_vectorized(
            lr,
            expr_mean,
            expr_pct,
            groups,
            min_pct=min_pct,
            min_expr=min_expr,
            gene_lookup=gene_lookup,
            overexpressed_genes=overexpressed_genes,
            score_method=score_method,
            complex_aggregate=complex_aggregate,
            group_weights=group_weights,
            pair_weights=pair_weights,
            cofactor_adjust=cofactor_adjust,
            cofactor_kh=cofactor_kh,
            cofactor_hill=cofactor_hill,
            array_backend=array_backend,
        )
        if perm.empty:
            continue
        perm_scores = perm.set_index(key_cols)["prob"]
        aligned = perm_scores.reindex(obs_keys, fill_value=0.0).to_numpy()
        exceed += aligned >= obs_scores
    return exceed
