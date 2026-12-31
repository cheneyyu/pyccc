from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd


DEFAULT_RESOURCES = (
    "cellphonedb",
    "celltalkdb",
    "connectomedb2020",
    "guide2pharma",
    "hpmr",
)
SPECIES = "human"
TAXON_ID = 9606
CLADE = "animal"
UNIPROT_ACCESSION = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-[0-9]+)?$"
)
SMALL_MOLECULE_PREFIXES = (
    "CHEBI:",
    "DRUGBANK:",
    "HMDB:",
    "PUBCHEM:",
)


class ScientificGateError(RuntimeError):
    """Raised when an output would not support the declared v1 evaluation."""


@dataclass(frozen=True)
class PreparedArtifacts:
    interactions: pd.DataFrame
    proteins: pd.DataFrame
    excluded: pd.DataFrame
    holdout_summary: pd.DataFrame
    exclusive_pairs: pd.DataFrame
    audit: dict[str, object]


def locate_liana_resource_bundle() -> tuple[Path, str]:
    """Locate LIANA's installed, versioned resource bundle without network I/O."""

    try:
        from liana.resource import select_resource
    except ImportError as exc:  # pragma: no cover - depends on optional installation
        raise RuntimeError(
            "LIANA is required unless `--resource-bundle` is supplied. Install the `liana` extra."
        ) from exc
    path = Path(inspect.getfile(select_resource)).resolve().parent / "omni_resource.csv"
    if not path.is_file():
        raise FileNotFoundError(f"LIANA resource bundle was not found: {path}")
    return path, importlib.metadata.version("liana")


def read_resource_bundle(path: str | Path, resources: Iterable[str]) -> pd.DataFrame:
    """Read selected resources from LIANA's raw table, retaining endpoint types."""

    selected = _normalize_resource_names(resources)
    frame = pd.read_csv(path, dtype=str).fillna("")
    required = {
        "source",
        "target",
        "source_genesymbol",
        "target_genesymbol",
        "resource",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Resource bundle is missing required columns: {missing}")
    ordered_columns = [
        "source",
        "target",
        "source_genesymbol",
        "target_genesymbol",
        "resource",
    ]
    frame = frame[ordered_columns].copy()
    for column in frame.columns:
        frame[column] = frame[column].astype(str).str.strip()
    frame["resource"] = frame["resource"].str.lower()
    available = set(frame["resource"])
    absent = sorted(set(selected) - available)
    if absent:
        raise ValueError(f"Requested LIANA resources are absent from the bundle: {absent}")
    output = frame.loc[frame["resource"].isin(selected)].copy()
    output = output.rename(
        columns={
            "source": "ligand_entity_id",
            "target": "receptor_entity_id",
            "source_genesymbol": "ligand_gene",
            "target_genesymbol": "receptor_gene",
        }
    )
    return output.sort_values(
        ["resource", "ligand_gene", "receptor_gene", "ligand_entity_id", "receptor_entity_id"]
    ).reset_index(drop=True)


def prepare_human_multiresource_training(
    resource_rows: pd.DataFrame,
    proteins: pd.DataFrame,
    *,
    resources: Iterable[str],
    embedding_keys: pd.DataFrame | None = None,
    min_exclusive_pairs_per_resource: int = 10,
    max_missing_sequence_fraction: float = 0.05,
) -> PreparedArtifacts:
    """Build sequence-resolved, species-scoped human LR positives.

    Complexes and non-protein endpoints are retained in the exclusion audit and
    are never decomposed into apparent single-protein positives.
    """

    selected = _normalize_resource_names(resources)
    if len(selected) < 3:
        raise ScientificGateError("At least three distinct human LR resources are required.")
    if min_exclusive_pairs_per_resource < 1:
        raise ValueError("`min_exclusive_pairs_per_resource` must be at least 1.")
    if not 0.0 <= float(max_missing_sequence_fraction) <= 1.0:
        raise ValueError("`max_missing_sequence_fraction` must be in [0, 1].")
    rows = _validate_resource_rows(resource_rows, selected)
    protein_lookup = _prepare_protein_lookup(proteins)
    embedding_entities = _prepare_embedding_entities(embedding_keys)

    rows["ligand_entity_type"] = rows["ligand_entity_id"].map(classify_entity_id)
    rows["receptor_entity_type"] = rows["receptor_entity_id"].map(classify_entity_id)
    rows["interaction_entity_class"] = [
        _interaction_entity_class(ligand, receptor)
        for ligand, receptor in zip(
            rows["ligand_entity_type"], rows["receptor_entity_type"], strict=True
        )
    ]
    rows["species"] = SPECIES
    rows["taxon_id"] = TAXON_ID
    rows["clade"] = CLADE

    protein_rows = rows.loc[rows["interaction_entity_class"].eq("protein_pair")].copy()
    nonprotein_rows = rows.loc[~rows["interaction_entity_class"].eq("protein_pair")].copy()
    nonprotein_rows["exclusion_reason"] = nonprotein_rows["interaction_entity_class"].map(
        {
            "complex_endpoint": "excluded_complex_endpoint",
            "small_molecule_endpoint": "excluded_small_molecule_endpoint",
            "unresolved_nonprotein_endpoint": "excluded_unresolved_nonprotein_endpoint",
        }
    )

    ligand_lookup = protein_lookup.add_prefix("ligand_")
    receptor_lookup = protein_lookup.add_prefix("receptor_")
    protein_rows = protein_rows.merge(
        ligand_lookup,
        left_on="ligand_gene",
        right_on="ligand_gene_id",
        how="left",
        validate="many_to_one",
    ).drop(columns="ligand_gene_id")
    protein_rows = protein_rows.merge(
        receptor_lookup,
        left_on="receptor_gene",
        right_on="receptor_gene_id",
        how="left",
        validate="many_to_one",
    ).drop(columns="receptor_gene_id")
    ligand_missing = protein_rows["ligand_protein_sequence"].isna()
    receptor_missing = protein_rows["receptor_protein_sequence"].isna()
    missing_sequence = ligand_missing | receptor_missing
    missing_rows = protein_rows.loc[missing_sequence].copy()
    missing_rows["exclusion_reason"] = [
        _missing_sequence_reason(ligand, receptor)
        for ligand, receptor in zip(
            ligand_missing.loc[missing_sequence],
            receptor_missing.loc[missing_sequence],
            strict=True,
        )
    ]
    eligible = protein_rows.loc[~missing_sequence].copy()

    embedding_known = embedding_entities is not None
    if embedding_known:
        eligible["ligand_embedding_available"] = eligible["ligand_gene"].isin(embedding_entities)
        eligible["receptor_embedding_available"] = eligible["receptor_gene"].isin(embedding_entities)
    else:
        eligible["ligand_embedding_available"] = False
        eligible["receptor_embedding_available"] = False
    eligible["pair_embedding_available"] = (
        eligible["ligand_embedding_available"] & eligible["receptor_embedding_available"]
    )

    interactions = _aggregate_protein_pairs(eligible)
    endpoint_genes = set(interactions["ligand_gene"]) | set(interactions["receptor_gene"])
    protein_output = protein_lookup.loc[protein_lookup["gene_id"].isin(endpoint_genes)].copy()
    protein_output["species"] = SPECIES
    protein_output["taxon_id"] = TAXON_ID
    protein_output["entity_key"] = protein_output["gene_id"].map(lambda value: f"{SPECIES}::{value}")
    protein_output["embedding_available"] = (
        protein_output["gene_id"].isin(embedding_entities) if embedding_known else False
    )
    protein_output = protein_output[
        [
            "species",
            "taxon_id",
            "entity_key",
            "gene_id",
            "protein_id",
            "protein_sequence",
            "embedding_available",
        ]
    ].sort_values(["species", "gene_id"]).reset_index(drop=True)

    excluded = pd.concat([nonprotein_rows, missing_rows], ignore_index=True, sort=False)
    excluded = _finalize_exclusions(excluded)
    holdout_summary, exclusive_pairs = _resource_holdout_tables(
        rows,
        protein_rows,
        eligible,
        interactions,
        resources=selected,
    )
    resource_clade_confounded = _resource_clade_perfectly_confounded(interactions)
    missing_fraction = (
        float(len(missing_rows) / len(protein_rows)) if len(protein_rows) else 1.0
    )
    failures = []
    if interactions.empty:
        failures.append("no sequence-resolved single-protein pairs")
    if resource_clade_confounded:
        failures.append("resource and clade remain perfectly confounded")
    if missing_fraction > float(max_missing_sequence_fraction):
        failures.append(
            f"missing-sequence fraction {missing_fraction:.4f} exceeds {max_missing_sequence_fraction:.4f}"
        )
    insufficient = holdout_summary.loc[
        holdout_summary["exclusive_sequence_resolved_pairs"].lt(min_exclusive_pairs_per_resource),
        ["resource", "exclusive_sequence_resolved_pairs"],
    ]
    if not insufficient.empty:
        detail = ", ".join(
            f"{row.resource}={int(row.exclusive_sequence_resolved_pairs)}"
            for row in insufficient.itertuples(index=False)
        )
        failures.append(
            f"exclusive held-out pairs below {min_exclusive_pairs_per_resource}: {detail}"
        )
    audit = {
        "schema_version": 1,
        "species": SPECIES,
        "taxon_id": TAXON_ID,
        "clade": CLADE,
        "selected_resources": list(selected),
        "n_selected_resources": int(len(selected)),
        "n_resource_rows": int(len(rows)),
        "n_single_protein_resource_rows": int(len(protein_rows)),
        "n_sequence_resolved_resource_rows": int(len(eligible)),
        "n_training_pairs": int(len(interactions)),
        "n_training_proteins": int(len(protein_output)),
        "n_excluded_rows": int(len(excluded)),
        "n_complex_rows_excluded": int(
            excluded["exclusion_reason"].eq("excluded_complex_endpoint").sum()
        ),
        "n_small_molecule_rows_excluded": int(
            excluded["exclusion_reason"].eq("excluded_small_molecule_endpoint").sum()
        ),
        "n_unresolved_nonprotein_rows_excluded": int(
            excluded["exclusion_reason"].eq("excluded_unresolved_nonprotein_endpoint").sum()
        ),
        "n_missing_sequence_rows_excluded": int(
            excluded["exclusion_reason"].str.startswith("excluded_missing_").sum()
        ),
        "missing_sequence_fraction_among_single_protein_rows": missing_fraction,
        "n_pairs_with_existing_embeddings": int(interactions["pair_embedding_available"].sum()),
        "existing_embedding_pair_fraction": (
            float(interactions["pair_embedding_available"].mean()) if len(interactions) else 0.0
        ),
        "resource_clade_perfectly_confounded": resource_clade_confounded,
        "entity_identity": "species_scoped_gene_symbol",
        "complex_policy": "exclude_whole_interaction_no_subunit_decomposition",
        "nonprotein_policy": "exclude_and_audit",
        "sequence_policy": "unique_valid_selected_human_isoform_required",
        "quality_gate": {
            "passed": not failures,
            "min_resources": 3,
            "min_exclusive_pairs_per_resource": int(min_exclusive_pairs_per_resource),
            "max_missing_sequence_fraction": float(max_missing_sequence_fraction),
            "failures": failures,
        },
    }
    if failures:
        raise ScientificGateError("V1 multi-resource data gate failed: " + "; ".join(failures))
    return PreparedArtifacts(
        interactions=interactions,
        proteins=protein_output,
        excluded=excluded,
        holdout_summary=holdout_summary,
        exclusive_pairs=exclusive_pairs,
        audit=audit,
    )


def classify_entity_id(value: object) -> str:
    text = str(value).strip().upper()
    if text.startswith("COMPLEX:"):
        return "protein_complex"
    if text.startswith(SMALL_MOLECULE_PREFIXES):
        return "small_molecule"
    if UNIPROT_ACCESSION.fullmatch(text):
        return "protein"
    return "unresolved_nonprotein"


def write_prepared_artifacts(
    artifacts: PreparedArtifacts,
    output_dir: str | Path,
    *,
    input_metadata: Mapping[str, object],
) -> Path:
    """Write deterministic TSVs and a checksum manifest, with the manifest last."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    filenames = {
        "interactions": "human_multiresource_training_interactions.tsv",
        "proteins": "human_multiresource_training_proteins.tsv",
        "excluded": "human_multiresource_excluded_interactions.tsv",
        "holdout_summary": "human_multiresource_holdout_summary.tsv",
        "exclusive_pairs": "human_multiresource_exclusive_pairs.tsv",
    }
    with tempfile.TemporaryDirectory(prefix=".pyccc-v1-data-", dir=output) as temporary:
        temporary_path = Path(temporary)
        for key, filename in filenames.items():
            frame = getattr(artifacts, key)
            frame.to_csv(temporary_path / filename, sep="\t", index=False, lineterminator="\n")
        output_files = {}
        for key, filename in filenames.items():
            path = temporary_path / filename
            output_files[key] = {
                "path": filename,
                "sha256": sha256_file(path),
                "rows": int(len(getattr(artifacts, key))),
            }
        manifest = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "generator": "scripts/prepare_dbfree_v1_training_data.py",
            "python_version": platform.python_version(),
            "input": dict(input_metadata),
            "audit": artifacts.audit,
            "outputs": output_files,
        }
        manifest_path = temporary_path / "human_multiresource_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for filename in filenames.values():
            os.replace(temporary_path / filename, output / filename)
        os.replace(manifest_path, output / manifest_path.name)
    return output / "human_multiresource_manifest.json"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_frame_sha256(frame: pd.DataFrame) -> str:
    ordered = frame.sort_values(list(frame.columns)).reset_index(drop=True)
    payload = ordered.to_csv(sep="\t", index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _normalize_resource_names(resources: Iterable[str]) -> tuple[str, ...]:
    selected = tuple(sorted({str(value).strip().lower() for value in resources if str(value).strip()}))
    if not selected:
        raise ValueError("At least one resource name is required.")
    return selected


def _validate_resource_rows(frame: pd.DataFrame, resources: tuple[str, ...]) -> pd.DataFrame:
    required = {
        "resource",
        "ligand_entity_id",
        "receptor_entity_id",
        "ligand_gene",
        "receptor_gene",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Resource rows are missing required columns: {missing}")
    ordered_columns = [
        "resource",
        "ligand_entity_id",
        "receptor_entity_id",
        "ligand_gene",
        "receptor_gene",
    ]
    rows = frame[ordered_columns].copy().fillna("")
    for column in rows.columns:
        rows[column] = rows[column].astype(str).str.strip()
    rows["resource"] = rows["resource"].str.lower()
    rows = rows.loc[rows["resource"].isin(resources)].copy()
    missing_resources = sorted(set(resources) - set(rows["resource"]))
    if missing_resources:
        raise ScientificGateError(f"Selected resources contain no rows: {missing_resources}")
    empty_endpoint = rows[["ligand_entity_id", "receptor_entity_id", "ligand_gene", "receptor_gene"]].eq("").any(axis=1)
    if empty_endpoint.any():
        examples = rows.loc[empty_endpoint].head(5).to_dict("records")
        raise ValueError(f"Resource rows contain empty endpoint identifiers: {examples}")
    return rows.sort_values(
        ["resource", "ligand_gene", "receptor_gene", "ligand_entity_id", "receptor_entity_id"]
    ).reset_index(drop=True)


def _prepare_protein_lookup(proteins: pd.DataFrame) -> pd.DataFrame:
    frame = proteins.copy()
    if "protein_sequence" not in frame and "sequence" in frame:
        frame["protein_sequence"] = frame["sequence"]
    required = {"species", "gene_id", "protein_sequence"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Protein table is missing required columns: {missing}")
    if "protein_id" not in frame:
        frame["protein_id"] = frame["gene_id"]
    frame["species"] = frame["species"].fillna("").astype(str).str.strip().str.lower()
    frame = frame.loc[frame["species"].eq(SPECIES)].copy()
    if "selected_isoform" in frame:
        frame = frame.loc[_as_boolean(frame["selected_isoform"], "selected_isoform")].copy()
    if "valid_translation" in frame:
        frame = frame.loc[_as_boolean(frame["valid_translation"], "valid_translation")].copy()
    frame = frame[["gene_id", "protein_id", "protein_sequence"]].copy()
    for column in frame.columns:
        frame[column] = frame[column].fillna("").astype(str).str.strip()
    frame["protein_sequence"] = frame["protein_sequence"].str.upper().str.removesuffix("*")
    frame = frame.loc[frame["gene_id"].ne("") & frame["protein_id"].ne("") & frame["protein_sequence"].ne("")].copy()
    invalid = ~frame["protein_sequence"].str.fullmatch(r"[A-Z]+")
    # Invalid translations are not repaired or used. If an LR endpoint maps
    # only to one of them, the interaction is emitted in the missing-sequence
    # exclusion audit below rather than silently becoming a positive.
    frame = frame.loc[~invalid].copy()
    frame = frame.drop_duplicates().copy()
    duplicated = frame.duplicated("gene_id", keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, ["gene_id", "protein_id"]].head(10).to_dict("records")
        raise ValueError(
            "Human protein mapping is ambiguous after selected/valid isoform filtering: " + str(examples)
        )
    if frame.empty:
        raise ValueError("Protein table contains no valid selected human proteins.")
    return frame.sort_values("gene_id").reset_index(drop=True)


def _prepare_embedding_entities(embedding_keys: pd.DataFrame | None) -> set[str] | None:
    if embedding_keys is None:
        return None
    required = {"species", "gene_id"}
    missing = sorted(required - set(embedding_keys.columns))
    if missing:
        raise ValueError(f"Embedding key table is missing required columns: {missing}")
    frame = embedding_keys[["species", "gene_id"]].copy().fillna("")
    frame["species"] = frame["species"].astype(str).str.strip().str.lower()
    frame["gene_id"] = frame["gene_id"].astype(str).str.strip()
    frame = frame.loc[frame["species"].eq(SPECIES) & frame["gene_id"].ne("")]
    if frame.duplicated(["species", "gene_id"]).any():
        raise ValueError("Embedding entity keys must be unique within species.")
    return set(frame["gene_id"])


def _as_boolean(series: pd.Series, column: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    normalized = series.fillna("").astype(str).str.strip().str.lower()
    allowed = {"true", "false", "1", "0", "yes", "no"}
    unexpected = sorted(set(normalized) - allowed)
    if unexpected:
        raise ValueError(f"`{column}` contains non-boolean values: {unexpected[:5]}")
    return normalized.isin({"true", "1", "yes"})


def _interaction_entity_class(ligand_type: str, receptor_type: str) -> str:
    types = {ligand_type, receptor_type}
    if "protein_complex" in types:
        return "complex_endpoint"
    if "small_molecule" in types:
        return "small_molecule_endpoint"
    if "unresolved_nonprotein" in types:
        return "unresolved_nonprotein_endpoint"
    return "protein_pair"


def _missing_sequence_reason(ligand_missing: bool, receptor_missing: bool) -> str:
    if ligand_missing and receptor_missing:
        return "excluded_missing_both_sequences"
    if ligand_missing:
        return "excluded_missing_ligand_sequence"
    return "excluded_missing_receptor_sequence"


def _aggregate_protein_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "species",
                "ligand_gene",
                "receptor_gene",
                "resource",
                "support_resources",
            ]
        )
    rows = []
    group_columns = ["species", "taxon_id", "clade", "ligand_gene", "receptor_gene"]
    for key, sub in frame.groupby(group_columns, sort=True, dropna=False):
        resources = _sorted_join(sub["resource"])
        ligand_sequences = set(sub["ligand_protein_sequence"].astype(str))
        receptor_sequences = set(sub["receptor_protein_sequence"].astype(str))
        ligand_proteins = set(sub["ligand_protein_id"].astype(str))
        receptor_proteins = set(sub["receptor_protein_id"].astype(str))
        if any(len(values) != 1 for values in (ligand_sequences, receptor_sequences, ligand_proteins, receptor_proteins)):
            raise AssertionError("A species-scoped gene mapped to inconsistent protein records.")
        species, taxon_id, clade, ligand_gene, receptor_gene = key
        pair_payload = f"{species}\x1f{ligand_gene}\x1f{receptor_gene}".encode("utf-8")
        rows.append(
            {
                "pair_id": "lr_" + hashlib.sha256(pair_payload).hexdigest()[:20],
                "species": species,
                "taxon_id": int(taxon_id),
                "clade": clade,
                "ligand_entity_key": f"{species}::{ligand_gene}",
                "receptor_entity_key": f"{species}::{receptor_gene}",
                "ligand_gene": ligand_gene,
                "receptor_gene": receptor_gene,
                "ligand_protein_id": next(iter(ligand_proteins)),
                "receptor_protein_id": next(iter(receptor_proteins)),
                "ligand_sequence": next(iter(ligand_sequences)),
                "receptor_sequence": next(iter(receptor_sequences)),
                "resource": resources,
                "support_resources": resources,
                "support_count": int(sub["resource"].nunique()),
                "evidence_count": int(len(sub)),
                "ligand_resource_entity_ids": _sorted_join(sub["ligand_entity_id"]),
                "receptor_resource_entity_ids": _sorted_join(sub["receptor_entity_id"]),
                "evidence_type": "curated_resource_presence",
                "directed": True,
                "interaction_entity_class": "protein_pair",
                "trainability_status": "sequence_resolved_single_protein_pair",
                "ligand_embedding_available": bool(sub["ligand_embedding_available"].all()),
                "receptor_embedding_available": bool(sub["receptor_embedding_available"].all()),
                "pair_embedding_available": bool(sub["pair_embedding_available"].all()),
                "is_positive_label": True,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["species", "ligand_gene", "receptor_gene"]
    ).reset_index(drop=True)


def _finalize_exclusions(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "resource",
        "species",
        "taxon_id",
        "clade",
        "ligand_gene",
        "receptor_gene",
        "ligand_entity_id",
        "receptor_entity_id",
        "ligand_entity_type",
        "receptor_entity_type",
        "interaction_entity_class",
        "exclusion_reason",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    for column in columns:
        if column not in frame:
            frame[column] = ""
    return frame[columns].sort_values(
        ["exclusion_reason", "resource", "ligand_gene", "receptor_gene"]
    ).reset_index(drop=True)


def _resource_holdout_tables(
    source_rows: pd.DataFrame,
    protein_rows: pd.DataFrame,
    eligible_rows: pd.DataFrame,
    interactions: pd.DataFrame,
    *,
    resources: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    memberships = {
        resource: interactions["support_resources"].map(
            lambda value: resource in str(value).split(";")
        )
        for resource in resources
    }
    summary = []
    exclusive_frames = []
    for resource in resources:
        supported = memberships[resource]
        exclusive = supported & interactions["support_count"].eq(1)
        shared = supported & interactions["support_count"].gt(1)
        exclusive_frame = interactions.loc[exclusive].copy()
        exclusive_frame.insert(0, "held_out_resource", resource)
        exclusive_frames.append(exclusive_frame)
        summary.append(
            {
                "resource": resource,
                "raw_rows": int(source_rows["resource"].eq(resource).sum()),
                "single_protein_rows": int(protein_rows["resource"].eq(resource).sum()),
                "sequence_resolved_rows": int(eligible_rows["resource"].eq(resource).sum()),
                "supported_sequence_resolved_pairs": int(supported.sum()),
                "exclusive_sequence_resolved_pairs": int(exclusive.sum()),
                "shared_sequence_resolved_pairs": int(shared.sum()),
                "training_pairs_after_holding_out_all_supported_pairs": int((~supported).sum()),
                "exclusive_fraction_of_supported_pairs": (
                    float(exclusive.sum() / supported.sum()) if supported.sum() else 0.0
                ),
            }
        )
    exclusive_pairs = pd.concat(exclusive_frames, ignore_index=True) if exclusive_frames else pd.DataFrame()
    if not exclusive_pairs.empty:
        exclusive_pairs = exclusive_pairs.sort_values(
            ["held_out_resource", "species", "ligand_gene", "receptor_gene"]
        ).reset_index(drop=True)
    return pd.DataFrame(summary).sort_values("resource").reset_index(drop=True), exclusive_pairs


def _resource_clade_perfectly_confounded(interactions: pd.DataFrame) -> bool:
    if interactions.empty:
        return True
    memberships = []
    for row in interactions[["clade", "support_resources"]].itertuples(index=False):
        memberships.extend((resource, str(row.clade)) for resource in str(row.support_resources).split(";"))
    frame = pd.DataFrame(memberships, columns=["resource", "clade"]).drop_duplicates()
    return bool(
        frame.groupby("resource")["clade"].nunique().le(1).all()
        and frame.groupby("clade")["resource"].nunique().le(1).all()
    )


def _sorted_join(values: Iterable[object]) -> str:
    return ";".join(sorted({str(value).strip() for value in values if str(value).strip()}))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a fail-closed, human multi-resource LR positive table from LIANA's local resource bundle."
        )
    )
    parser.add_argument("--resource", action="append", default=[], help="LIANA resource name; repeatable.")
    parser.add_argument(
        "--resource-bundle",
        help="Optional local LIANA-format omni_resource.csv; defaults to the installed LIANA bundle.",
    )
    parser.add_argument("--protein-table", default="data/lr_training/training_proteins.tsv")
    parser.add_argument(
        "--embedding-table",
        default="data/lr_training/training_embeddings_esmc300m.tsv",
        help="Existing embedding TSV used only to audit current coverage; pass an empty string to disable.",
    )
    parser.add_argument("--output-dir", default="data/lr_training_v1")
    parser.add_argument("--min-exclusive-pairs-per-resource", type=int, default=10)
    parser.add_argument("--max-missing-sequence-fraction", type=float, default=0.05)
    args = parser.parse_args()

    resources = tuple(args.resource) if args.resource else DEFAULT_RESOURCES
    if args.resource_bundle:
        bundle_path = Path(args.resource_bundle).resolve()
        liana_version = "external_bundle"
    else:
        bundle_path, liana_version = locate_liana_resource_bundle()
    protein_path = Path(args.protein_table)
    embedding_path = Path(args.embedding_table) if args.embedding_table else None
    resource_rows = read_resource_bundle(bundle_path, resources)
    proteins = pd.read_csv(protein_path, sep="\t")
    embedding_keys = (
        pd.read_csv(embedding_path, sep="\t", usecols=["species", "gene_id"])
        if embedding_path is not None
        else None
    )
    artifacts = prepare_human_multiresource_training(
        resource_rows,
        proteins,
        resources=resources,
        embedding_keys=embedding_keys,
        min_exclusive_pairs_per_resource=args.min_exclusive_pairs_per_resource,
        max_missing_sequence_fraction=args.max_missing_sequence_fraction,
    )
    per_resource_sha = {
        resource: canonical_frame_sha256(resource_rows.loc[resource_rows["resource"].eq(resource)])
        for resource in _normalize_resource_names(resources)
    }
    input_metadata = {
        "resource_provider": "LIANA local bundled resources",
        "liana_version": liana_version,
        "resource_bundle": {
            "path": str(bundle_path),
            "sha256": sha256_file(bundle_path),
        },
        "selected_resource_content_sha256": per_resource_sha,
        "protein_table": {
            "path": str(protein_path),
            "sha256": sha256_file(protein_path),
        },
        "embedding_table": (
            {"path": str(embedding_path), "sha256": sha256_file(embedding_path)}
            if embedding_path is not None
            else None
        ),
    }
    manifest_path = write_prepared_artifacts(
        artifacts,
        args.output_dir,
        input_metadata=input_metadata,
    )
    print(json.dumps({"manifest": str(manifest_path), "audit": artifacts.audit}, indent=2))


if __name__ == "__main__":
    main()
