from __future__ import annotations

import argparse
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import tempfile
from typing import Callable, Iterable, Mapping
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
UNIPROT_STREAM_URL = "https://rest.uniprot.org/uniprotkb/stream"
UNIPROT_RETURN_FIELDS = (
    "accession",
    "reviewed",
    "id",
    "gene_primary",
    "gene_names",
    "organism_id",
    "sequence",
    "ft_signal",
    "ft_transmem",
    "cc_subcellular_location",
    "keyword",
    "go_c",
)

_COLUMN_ALIASES = {
    "accession": ("accession", "Entry", "uniprot_accession"),
    "reviewed": ("reviewed", "Reviewed"),
    "entry_name": ("id", "Entry Name", "entry_name"),
    "gene_primary": ("gene_primary", "Gene Names (primary)"),
    "gene_names": ("gene_names", "Gene Names"),
    "organism_id": ("organism_id", "Organism (ID)", "Organism ID"),
    "sequence": ("sequence", "Sequence"),
    "signal_peptide": ("ft_signal", "Signal peptide"),
    "transmembrane": ("ft_transmem", "Transmembrane"),
    "subcellular_location": ("cc_subcellular_location", "Subcellular location [CC]"),
    "keywords": ("keyword", "Keywords"),
    "go_cellular_component": ("go_c", "Gene Ontology (cellular component)"),
}

_SECRETED_POSITIVE_TERMS = (
    "secreted",
    "extracellular",
    "cell wall",
    "periplasm",
)
_MEMBRANE_POSITIVE_TERMS = (
    "plasma membrane",
    "cell membrane",
    "cell surface",
    "extracellular side",
)
_EXPLICIT_INTRACELLULAR_TERMS = (
    "cytoplasm",
    "cytosol",
    "nucleus",
    "nucleoplasm",
    "nucleolus",
    "mitochond",
    "chloroplast",
    "plastid",
    "peroxisom",
    "lysosom",
    "endosom",
    "endoplasmic reticulum",
    "golgi",
    "ribosom",
)


def fetch_reviewed_uniprot_tsv(
    accessions: Iterable[str],
    cache_path: str | Path,
    *,
    batch_size: int = 100,
    refresh: bool = False,
    fetcher: Callable[[str, Mapping[str, str]], str] | None = None,
) -> pd.DataFrame:
    """Fetch exact reviewed UniProtKB accessions and atomically cache raw TSV.

    The injectable ``fetcher`` keeps network behavior outside the annotation
    parser and makes tests entirely offline. Existing cache files are reused
    unless ``refresh`` is requested.
    """

    cache = Path(cache_path)
    if cache.is_file() and not refresh:
        return pd.read_csv(cache, sep="\t", dtype=str, keep_default_na=False)
    if batch_size < 1 or batch_size > 500:
        raise ValueError("`batch_size` must be between 1 and 500.")
    requested = sorted({str(value).strip() for value in accessions if str(value).strip()})
    if not requested:
        raise ValueError("At least one UniProt accession is required.")
    request_text = fetcher or _default_fetcher
    frames: list[pd.DataFrame] = []
    for start in range(0, len(requested), batch_size):
        batch = requested[start : start + batch_size]
        accession_query = " OR ".join(f"accession:{accession}" for accession in batch)
        params = {
            "query": f"reviewed:true AND ({accession_query})",
            "fields": ",".join(UNIPROT_RETURN_FIELDS),
            "format": "tsv",
            "size": str(len(batch)),
        }
        text = request_text(UNIPROT_SEARCH_URL, params)
        if not str(text).strip():
            continue
        frame = pd.read_csv(StringIO(str(text)), sep="\t", dtype=str, keep_default_na=False)
        if not frame.empty:
            frames.append(frame)
    if frames:
        table = pd.concat(frames, ignore_index=True)
        accession_column = _find_column(table, _COLUMN_ALIASES["accession"])
        table = table.drop_duplicates(accession_column, keep="first").reset_index(drop=True)
    else:
        table = pd.DataFrame(columns=["Entry", "Reviewed"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".tsv",
        prefix=f".{cache.name}.",
        dir=cache.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        table.to_csv(handle, sep="\t", index=False)
    temporary.replace(cache)
    return table


def parse_species_taxon(values: Iterable[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for raw in values:
        text = str(raw).strip()
        if "=" not in text:
            raise ValueError(f"Invalid species/taxon mapping `{text}`; expected species=taxon.")
        species, taxon = (part.strip() for part in text.split("=", 1))
        if not species or not taxon.isdigit() or int(taxon) < 1:
            raise ValueError(f"Invalid species/taxon mapping `{text}`; taxon must be a positive integer.")
        if species in mapping and mapping[species] != taxon:
            raise ValueError(f"Species `{species}` was assigned multiple taxonomy IDs.")
        mapping[species] = taxon
    if not mapping:
        raise ValueError("At least one species=taxon mapping is required for organism bulk mode.")
    return mapping


def organism_cache_path(cache_dir: str | Path, species: str, taxon: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(species).strip()).strip("._") or "species"
    return Path(cache_dir) / f"{slug}.taxon_{taxon}.reviewed_uniprot.tsv"


def fetch_reviewed_organism_caches(
    species_to_taxon: Mapping[str, str],
    cache_dir: str | Path,
    *,
    refresh: bool = False,
    fetcher: Callable[[str, Mapping[str, str]], str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Fetch one canonical reviewed UniProtKB TSV cache per organism taxon."""

    if not species_to_taxon:
        raise ValueError("At least one species/taxon mapping is required.")
    tables: dict[str, pd.DataFrame] = {}
    for species, raw_taxon in sorted(species_to_taxon.items()):
        taxon = str(raw_taxon).strip()
        if not taxon.isdigit() or int(taxon) < 1:
            raise ValueError(f"Invalid taxonomy ID for `{species}`: {raw_taxon}")
        cache = organism_cache_path(cache_dir, species, taxon)
        if cache.is_file() and not refresh:
            tables[str(species)] = pd.read_csv(cache, sep="\t", dtype=str, keep_default_na=False)
            continue
        params = {
            "query": f"reviewed:true AND organism_id:{taxon}",
            "fields": ",".join(UNIPROT_RETURN_FIELDS),
            "format": "tsv",
            "compressed": "false",
        }
        if fetcher is None:
            table = _default_paginated_search_table(params)
        else:
            text = fetcher(UNIPROT_STREAM_URL, params)
            if not str(text).strip():
                raise ValueError(f"UniProt returned an empty reviewed-organism response for `{species}` ({taxon}).")
            table = pd.read_csv(StringIO(str(text)), sep="\t", dtype=str, keep_default_na=False)
        if table.empty or any(
            str(value).startswith("Error encountered")
            for value in table.iloc[:, 0].astype(str).head(3)
        ):
            raise ValueError(f"UniProt returned an invalid reviewed-organism response for `{species}` ({taxon}).")
        _find_column(table, _COLUMN_ALIASES["sequence"])
        normalized = normalize_uniprot_rest_table(table)
        if not normalized["reviewed"].map(_is_reviewed).all():
            raise ValueError(f"UniProt organism cache for `{species}` contains unreviewed entries.")
        returned_taxa = {str(value).strip() for value in normalized["organism_id"] if str(value).strip()}
        if returned_taxa and returned_taxa != {taxon}:
            raise ValueError(
                f"UniProt organism cache for `{species}` returned unexpected taxonomy IDs: {sorted(returned_taxa)}"
            )
        _write_tsv_atomic(table, cache)
        tables[str(species)] = table
    return tables


def resolve_targets_against_organism_caches(
    targets: pd.DataFrame,
    uniprot_by_species: Mapping[str, pd.DataFrame],
    *,
    sequence_column: str = "protein_sequence",
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Resolve proteins by exact full sequence, then unique reviewed primary gene.

    Any exact-sequence match to multiple accessions or primary-gene match to
    multiple accessions is retained as an explicit ambiguity and not resolved.
    """

    target = targets.copy()
    _validate_bulk_targets(target, sequence_column=sequence_column)
    if "uniprot_accession" in target:
        target = target.rename(columns={"uniprot_accession": "input_uniprot_accession"})
    resolved_rows: list[dict[str, object]] = []
    for species, sub in target.groupby("species", sort=True):
        species_name = str(species)
        raw_table = uniprot_by_species.get(species_name)
        if raw_table is None:
            for row in sub.to_dict(orient="records"):
                resolved_rows.append(
                    _mapping_row(
                        row,
                        accession="",
                        method="none",
                        status="species_cache_missing",
                        candidates=[],
                        sequence_column=sequence_column,
                    )
                )
            continue
        entries = normalize_uniprot_rest_table(raw_table)
        entries = entries.loc[entries["reviewed"].map(_is_reviewed)].copy().reset_index(drop=True)
        duplicated_accessions = entries["accession"].duplicated(keep=False)
        if duplicated_accessions.any():
            shown = ", ".join(entries.loc[duplicated_accessions, "accession"].drop_duplicates().head(5))
            raise ValueError(f"Organism cache for `{species_name}` contains duplicate accessions: {shown}")
        sequence_index: dict[str, list[int]] = {}
        gene_index: dict[str, list[int]] = {}
        for index, entry in entries.iterrows():
            sequence = _normalize_protein_sequence(entry["sequence"])
            if sequence:
                sequence_index.setdefault(_sequence_sha256(sequence), []).append(int(index))
            gene = str(entry["gene_primary"]).strip().casefold()
            if gene:
                gene_index.setdefault(gene, []).append(int(index))
        for row in sub.to_dict(orient="records"):
            sequence = _normalize_protein_sequence(row.get(sequence_column, ""))
            sequence_candidates: list[int] = []
            if sequence:
                sequence_candidates = [
                    index
                    for index in sequence_index.get(_sequence_sha256(sequence), [])
                    if _normalize_protein_sequence(entries.iloc[index]["sequence"]) == sequence
                ]
            if len(sequence_candidates) == 1:
                accession = str(entries.iloc[sequence_candidates[0]]["accession"])
                resolved_rows.append(
                    _mapping_row(
                        row,
                        accession=accession,
                        method="sequence_exact",
                        status="matched_sequence_exact",
                        candidates=[accession],
                        sequence_column=sequence_column,
                    )
                )
                continue
            if len(sequence_candidates) > 1:
                candidates = sorted({str(entries.iloc[index]["accession"]) for index in sequence_candidates})
                resolved_rows.append(
                    _mapping_row(
                        row,
                        accession="",
                        method="none",
                        status="ambiguous_exact_sequence",
                        candidates=candidates,
                        sequence_column=sequence_column,
                    )
                )
                continue
            gene_candidates = gene_index.get(str(row["gene_id"]).strip().casefold(), [])
            unique_gene_accessions = sorted({str(entries.iloc[index]["accession"]) for index in gene_candidates})
            if len(unique_gene_accessions) == 1:
                resolved_rows.append(
                    _mapping_row(
                        row,
                        accession=unique_gene_accessions[0],
                        method="primary_gene_unique",
                        status="matched_primary_gene_unique",
                        candidates=unique_gene_accessions,
                        sequence_column=sequence_column,
                    )
                )
            elif len(unique_gene_accessions) > 1:
                resolved_rows.append(
                    _mapping_row(
                        row,
                        accession="",
                        method="none",
                        status="ambiguous_primary_gene",
                        candidates=unique_gene_accessions,
                        sequence_column=sequence_column,
                    )
                )
            else:
                resolved_rows.append(
                    _mapping_row(
                        row,
                        accession="",
                        method="none",
                        status="no_sequence_or_unique_primary_gene_match",
                        candidates=[],
                        sequence_column=sequence_column,
                    )
                )
    resolved = pd.DataFrame(resolved_rows).sort_values(["species", "gene_id"], kind="mergesort").reset_index(drop=True)
    status_counts = resolved["uniprot_mapping_status"].value_counts().sort_index()
    audit = {
        "n_targets": int(len(resolved)),
        "mapping_priority": ["full_sequence_exact_unique", "reviewed_primary_gene_unique"],
        "ambiguous_matches_are_unknown": True,
        "status_counts": {str(key): int(value) for key, value in status_counts.items()},
    }
    return resolved, audit


def prepare_bulk_localization_labels(
    targets: pd.DataFrame,
    uniprot_by_species: Mapping[str, pd.DataFrame],
    *,
    sequence_column: str = "protein_sequence",
) -> tuple[pd.DataFrame, dict[str, object]]:
    resolved, mapping_audit = resolve_targets_against_organism_caches(
        targets,
        uniprot_by_species,
        sequence_column=sequence_column,
    )
    combined = pd.concat(
        [table.assign(_cache_species=str(species)) for species, table in sorted(uniprot_by_species.items())],
        ignore_index=True,
    ) if uniprot_by_species else pd.DataFrame(columns=["Entry", "Reviewed"])
    labels, summary = prepare_localization_labels(resolved, combined)
    summary["mapping"] = mapping_audit
    return labels, summary


def prepare_localization_labels(
    targets: pd.DataFrame,
    uniprot_table: pd.DataFrame,
    *,
    accession_column: str = "uniprot_accession",
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Derive conservative tri-state labels from reviewed UniProt evidence.

    Missing entries, unreviewed entries, signal-peptide absence, and absent
    localization annotations remain unknown (``pd.NA``). Negatives require an
    explicit mutually exclusive localization statement; they are never inferred
    merely from a missing feature.
    """

    target = targets.copy()
    _validate_targets(target, accession_column=accession_column)
    normalized = normalize_uniprot_rest_table(uniprot_table)
    duplicated = normalized["accession"].duplicated(keep=False)
    if duplicated.any():
        shown = ", ".join(normalized.loc[duplicated, "accession"].drop_duplicates().head(5))
        raise ValueError(f"UniProt table contains duplicate accessions: {shown}")
    target[accession_column] = target[accession_column].fillna("").astype(str).str.strip()
    merged = target.merge(
        normalized,
        left_on=accession_column,
        right_on="accession",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    label_rows = []
    for row in merged.to_dict(orient="records"):
        matched = row.get("_merge") == "both"
        reviewed = _is_reviewed(row.get("reviewed")) if matched else False
        if not matched:
            labels = _unknown_labels("no_reviewed_uniprot_match")
            match_status = "no_reviewed_uniprot_match"
        elif not reviewed:
            labels = _unknown_labels("unreviewed_entry_excluded")
            match_status = "unreviewed_entry_excluded"
        else:
            labels = classify_localization_evidence(
                signal_peptide=row.get("signal_peptide", ""),
                transmembrane=row.get("transmembrane", ""),
                subcellular_location=row.get("subcellular_location", ""),
                keywords=row.get("keywords", ""),
                go_cellular_component=row.get("go_cellular_component", ""),
            )
            match_status = "reviewed_match"
        label_rows.append(
            {
                "species": str(row["species"]),
                "gene_id": str(row["gene_id"]),
                "uniprot_accession": _output_text(row.get("accession"))
                or _output_text(row.get(accession_column)),
                "uniprot_reviewed": bool(reviewed),
                "uniprot_match_status": match_status,
                "uniprot_entry_name": _output_text(row.get("entry_name")),
                "uniprot_gene_primary": _output_text(row.get("gene_primary")),
                "uniprot_gene_names": _output_text(row.get("gene_names")),
                "uniprot_organism_id": _output_text(row.get("organism_id")),
                "uniprot_signal_peptide": _output_text(row.get("signal_peptide")),
                "uniprot_transmembrane": _output_text(row.get("transmembrane")),
                "uniprot_subcellular_location": _output_text(row.get("subcellular_location")),
                "uniprot_keywords": _output_text(row.get("keywords")),
                "uniprot_go_cellular_component": _output_text(row.get("go_cellular_component")),
                "uniprot_match_method": _output_text(row.get("uniprot_match_method")) or "direct_accession",
                "uniprot_mapping_status": _output_text(row.get("uniprot_mapping_status")) or match_status,
                "uniprot_candidate_count": _output_int(row.get("uniprot_candidate_count"), default=int(matched)),
                "uniprot_candidate_accessions": _output_text(row.get("uniprot_candidate_accessions"))
                or (_output_text(row.get("accession")) if matched else ""),
                "target_sequence_sha256": _output_text(row.get("target_sequence_sha256")),
                "localization_evidence_independent": bool(reviewed),
                **labels,
            }
        )
    output = pd.DataFrame(label_rows)
    for column in ("secreted_label", "membrane_label"):
        output[column] = pd.Series(output[column], dtype="Int8")
    summary = localization_label_summary(output)
    return output, summary


def normalize_uniprot_rest_table(table: pd.DataFrame) -> pd.DataFrame:
    """Normalize official REST field keys or the human-readable TSV headers."""

    source = table.copy()
    source.columns = [str(column).lstrip("\ufeff").strip() for column in source.columns]
    normalized: dict[str, pd.Series] = {}
    for canonical, aliases in _COLUMN_ALIASES.items():
        column = _find_column(source, aliases, required=canonical in {"accession", "reviewed"})
        normalized[canonical] = (
            source[column].fillna("").astype(str) if column is not None else pd.Series("", index=source.index)
        )
    frame = pd.DataFrame(normalized)
    frame["accession"] = frame["accession"].astype(str).str.strip()
    frame = frame.loc[frame["accession"].ne("")].reset_index(drop=True)
    return frame


def classify_localization_evidence(
    *,
    signal_peptide: object,
    transmembrane: object,
    subcellular_location: object,
    keywords: object,
    go_cellular_component: object,
) -> dict[str, object]:
    """Classify explicit localization evidence without absence-as-negative rules."""

    signal = _clean_text(signal_peptide)
    transmem = _clean_text(transmembrane)
    location = _clean_text(subcellular_location)
    keyword_text = _clean_text(keywords)
    go_text = _clean_text(go_cellular_component)
    localization_text = " ".join(value for value in (location, keyword_text, go_text) if value)

    secreted_term = _first_term(localization_text, _SECRETED_POSITIVE_TERMS)
    membrane_term = _first_term(localization_text, _MEMBRANE_POSITIVE_TERMS)
    intracellular_term = _first_term(localization_text, _EXPLICIT_INTRACELLULAR_TERMS)
    signal_present = bool(signal)
    transmembrane_present = bool(transmem) or "transmembrane" in keyword_text
    secreted_positive = secreted_term is not None
    membrane_positive = membrane_term is not None

    if secreted_positive:
        secreted_label: object = 1
        secreted_code = f"explicit_secreted_localization:{secreted_term}"
        secreted_reason = "explicit_positive_localization"
    elif intracellular_term is not None:
        secreted_label = 0
        secreted_code = f"explicit_nonsecreted_localization:{intracellular_term}"
        secreted_reason = "explicit_negative_localization"
    elif membrane_term is not None and transmembrane_present:
        secreted_label = 0
        secreted_code = f"explicit_membrane_anchored_localization:{membrane_term}"
        secreted_reason = "explicit_negative_localization"
    else:
        secreted_label = pd.NA
        secreted_code = ""
        secreted_reason = "unknown_no_explicit_secreted_or_nonsecreted_localization"

    if membrane_positive:
        membrane_label: object = 1
        membrane_code = f"explicit_cell_surface_localization:{membrane_term}"
        membrane_reason = "explicit_positive_localization"
    elif secreted_positive or intracellular_term is not None:
        membrane_label = 0
        negative_term = secreted_term or intracellular_term
        membrane_code = f"explicit_nonmembrane_localization:{negative_term}"
        membrane_reason = "explicit_negative_localization"
    else:
        membrane_label = pd.NA
        membrane_code = ""
        membrane_reason = "unknown_no_explicit_cell_surface_or_non_surface_localization"

    return {
        "secreted_label": secreted_label,
        "membrane_label": membrane_label,
        "secreted_evidence_source": "UniProtKB_reviewed" if not pd.isna(secreted_label) else "",
        "secreted_evidence_code": secreted_code,
        "secreted_label_reason": secreted_reason,
        "membrane_evidence_source": "UniProtKB_reviewed" if not pd.isna(membrane_label) else "",
        "membrane_evidence_code": membrane_code,
        "membrane_label_reason": membrane_reason,
        "signal_peptide_present": signal_present,
        "transmembrane_feature_present": transmembrane_present,
    }


def localization_label_summary(labels: pd.DataFrame) -> dict[str, object]:
    tasks: dict[str, object] = {}
    for task in ("secreted", "membrane"):
        column = f"{task}_label"
        values = labels[column]
        tasks[task] = {
            "n_positive": int(values.eq(1).sum()),
            "n_negative": int(values.eq(0).sum()),
            "n_unknown": int(values.isna().sum()),
        }
    return {
        "n_targets": int(len(labels)),
        "n_reviewed_matches": int(labels["uniprot_reviewed"].sum()),
        "n_without_reviewed_match": int((~labels["uniprot_reviewed"]).sum()),
        "absence_as_negative": False,
        "label_source": "reviewed UniProtKB secreted and cell-surface localization comments/keywords/GO plus supporting features",
        "tasks": tasks,
    }


def _unknown_labels(reason: str) -> dict[str, object]:
    return {
        "secreted_label": pd.NA,
        "membrane_label": pd.NA,
        "secreted_evidence_source": "",
        "secreted_evidence_code": "",
        "secreted_label_reason": reason,
        "membrane_evidence_source": "",
        "membrane_evidence_code": "",
        "membrane_label_reason": reason,
        "signal_peptide_present": False,
        "transmembrane_feature_present": False,
    }


def _validate_targets(targets: pd.DataFrame, *, accession_column: str) -> None:
    missing = sorted({"species", "gene_id", accession_column} - set(targets.columns))
    if missing:
        raise ValueError(f"Target table is missing required columns: {missing}")
    for column in ("species", "gene_id"):
        values = targets[column].fillna("").astype(str).str.strip()
        if values.eq("").any():
            raise ValueError(f"Target table contains empty `{column}` values.")
        targets[column] = values
    duplicated = targets.duplicated(["species", "gene_id"], keep=False)
    if duplicated.any():
        examples = ", ".join(
            f"{row.species}::{row.gene_id}"
            for row in targets.loc[duplicated, ["species", "gene_id"]].drop_duplicates().head(5).itertuples(index=False)
        )
        raise ValueError(f"Target table has duplicate species-scoped identities: {examples}")


def _validate_bulk_targets(targets: pd.DataFrame, *, sequence_column: str) -> None:
    missing = sorted({"species", "gene_id", sequence_column} - set(targets.columns))
    if missing:
        raise ValueError(f"Bulk-mapping target table is missing required columns: {missing}")
    for column in ("species", "gene_id"):
        values = targets[column].fillna("").astype(str).str.strip()
        if values.eq("").any():
            raise ValueError(f"Bulk-mapping target table contains empty `{column}` values.")
        targets[column] = values
    duplicated = targets.duplicated(["species", "gene_id"], keep=False)
    if duplicated.any():
        examples = ", ".join(
            f"{row.species}::{row.gene_id}"
            for row in targets.loc[duplicated, ["species", "gene_id"]].drop_duplicates().head(5).itertuples(index=False)
        )
        raise ValueError(f"Bulk-mapping target table has duplicate species-scoped identities: {examples}")


def _mapping_row(
    row: Mapping[str, object],
    *,
    accession: str,
    method: str,
    status: str,
    candidates: Iterable[str],
    sequence_column: str,
) -> dict[str, object]:
    output = dict(row)
    sequence = _normalize_protein_sequence(row.get(sequence_column, ""))
    accessions = sorted({str(value).strip() for value in candidates if str(value).strip()})
    output.update(
        {
            "uniprot_accession": str(accession).strip(),
            "uniprot_match_method": method,
            "uniprot_mapping_status": status,
            "uniprot_candidate_count": int(len(accessions)),
            "uniprot_candidate_accessions": ";".join(accessions),
            "target_sequence_sha256": _sequence_sha256(sequence) if sequence else "",
        }
    )
    return output


def _normalize_protein_sequence(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return "".join(str(value).split()).upper().rstrip("*")


def _sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(str(sequence).encode("ascii")).hexdigest()


def _write_tsv_atomic(table: pd.DataFrame, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".tsv",
        prefix=f".{destination.name}.",
        dir=destination.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        table.to_csv(handle, sep="\t", index=False)
    temporary.replace(destination)


def _find_column(
    frame: pd.DataFrame,
    aliases: Iterable[str],
    *,
    required: bool = True,
) -> str | None:
    exact = {str(column): str(column) for column in frame.columns}
    folded = {str(column).casefold(): str(column) for column in frame.columns}
    for alias in aliases:
        if alias in exact:
            return exact[alias]
        if str(alias).casefold() in folded:
            return folded[str(alias).casefold()]
    if required:
        raise ValueError(f"UniProt table is missing required field; expected one of {tuple(aliases)}")
    return None


def _is_reviewed(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"reviewed", "true", "1", "yes", "swiss-prot", "swissprot"}


def _clean_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).strip().lower().split())


def _output_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _output_int(value: object, *, default: int = 0) -> int:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return int(default)
    return int(value)


def _first_term(text: str, terms: Iterable[str]) -> str | None:
    return next((term for term in terms if term in text), None)


def _default_fetcher(url: str, params: Mapping[str, str]) -> str:
    request = Request(
        f"{url}?{urlencode(dict(params))}",
        headers={"Accept": "text/plain; format=tsv", "User-Agent": "pyccc-localization-v1/1"},
    )
    with urlopen(request, timeout=300) as response:  # noqa: S310 - fixed official UniProt endpoint
        return response.read().decode("utf-8")


def _default_paginated_search_table(params: Mapping[str, str]) -> pd.DataFrame:
    """Fetch all UniProt search pages while preserving the response headers.

    UniProt's bulk stream endpoint can return a HTTP-200 error row during
    transient backend failures.  The paginated search endpoint exposes the
    same reviewed records and a standard ``Link: rel=next`` cursor, which lets
    us validate every page before committing the cache.
    """

    query = dict(params)
    query.pop("compressed", None)
    query["size"] = "500"
    url = f"{UNIPROT_SEARCH_URL}?{urlencode(query)}"
    frames: list[pd.DataFrame] = []
    seen_urls: set[str] = set()
    while url:
        if url in seen_urls:
            raise ValueError("UniProt pagination returned a repeated cursor URL.")
        seen_urls.add(url)
        request = Request(
            url,
            headers={"Accept": "text/tab-separated-values", "User-Agent": "pyccc-localization-v1/1"},
        )
        with urlopen(request, timeout=300) as response:  # noqa: S310 - fixed official UniProt endpoint
            text = response.read().decode("utf-8")
            link = response.headers.get("Link", "")
        if not text.strip():
            raise ValueError("UniProt paginated search returned an empty page.")
        page = pd.read_csv(StringIO(text), sep="\t", dtype=str, keep_default_na=False)
        if page.empty or str(page.iloc[0, 0]).startswith("Error encountered"):
            raise ValueError("UniProt paginated search returned an error page.")
        frames.append(page)
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else ""
    if not frames:
        raise ValueError("UniProt paginated search returned no records.")
    return pd.concat(frames, ignore_index=True)


def _read_table(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if source.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(source)
    if source.suffix.lower() == ".csv":
        return pd.read_csv(source)
    return pd.read_csv(source, sep="\t")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch/cache reviewed UniProtKB fields and prepare conservative tri-state "
            "secreted/membrane localization labels."
        )
    )
    parser.add_argument(
        "--targets",
        required=True,
        help="Table with species/gene_id plus accession, or protein_sequence for organism-bulk mapping.",
    )
    cache_mode = parser.add_mutually_exclusive_group(required=True)
    cache_mode.add_argument("--cache-tsv", help="Raw exact-accession UniProt REST TSV cache.")
    cache_mode.add_argument("--bulk-cache-dir", help="Directory containing one reviewed UniProt cache per organism.")
    parser.add_argument("--output", required=True, help="Output localization-label TSV.")
    parser.add_argument("--summary-json")
    parser.add_argument("--accession-column", default="uniprot_accession")
    parser.add_argument("--sequence-column", default="protein_sequence")
    parser.add_argument(
        "--organism-taxon",
        action="append",
        default=[],
        metavar="SPECIES=TAXON",
        help="Species label to NCBI taxonomy ID; repeat for organism-bulk mode.",
    )
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--offline", action="store_true", help="Require an existing cache; never use the network.")
    parser.add_argument("--refresh", action="store_true", help="Refresh the cache from UniProt.")
    args = parser.parse_args()

    targets = _read_table(args.targets)
    if args.offline and args.refresh:
        parser.error("--offline and --refresh cannot be used together.")
    if args.bulk_cache_dir:
        try:
            species_to_taxon = parse_species_taxon(args.organism_taxon)
        except ValueError as exc:
            parser.error(str(exc))
        target_species = set(targets.get("species", pd.Series(dtype=str)).astype(str))
        missing_taxa = sorted(target_species - set(species_to_taxon))
        if missing_taxa:
            parser.error("Missing --organism-taxon mappings for: " + ", ".join(missing_taxa))
        if args.offline:
            organism_tables = {}
            for species, taxon in species_to_taxon.items():
                path = organism_cache_path(args.bulk_cache_dir, species, taxon)
                if not path.is_file():
                    parser.error(f"Offline organism cache does not exist: {path}")
                organism_tables[species] = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        else:
            organism_tables = fetch_reviewed_organism_caches(
                species_to_taxon,
                args.bulk_cache_dir,
                refresh=args.refresh,
            )
        labels, summary = prepare_bulk_localization_labels(
            targets,
            organism_tables,
            sequence_column=args.sequence_column,
        )
    else:
        cache = Path(args.cache_tsv)
        if args.offline:
            if not cache.is_file():
                parser.error(f"Offline cache does not exist: {cache}")
            uniprot = pd.read_csv(cache, sep="\t", dtype=str, keep_default_na=False)
        else:
            if args.accession_column not in targets:
                parser.error(f"Target table is missing `{args.accession_column}`.")
            uniprot = fetch_reviewed_uniprot_tsv(
                targets[args.accession_column],
                cache,
                batch_size=args.batch_size,
                refresh=args.refresh,
            )
        labels, summary = prepare_localization_labels(
            targets,
            uniprot,
            accession_column=args.accession_column,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(output, sep="\t", index=False)
    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), **summary}, indent=2))


if __name__ == "__main__":
    main()
