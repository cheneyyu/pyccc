from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd


ANIMAL_SPECIES = ("human", "mouse")
ENTITY_KEY = ("species", "gene_id")
PAIR_KEY = ("species", "ligand_gene", "receptor_gene")
OUTPUT_FILENAMES = {
    "interactions": "animal_v1_training_interactions.tsv",
    "proteins": "animal_v1_training_proteins.tsv",
    "localization_proteins": "animal_v1_localization_proteins.tsv",
    "embeddings": "animal_v1_embeddings_esmc300m.tsv",
    "manifest": "animal_v1_manifest.json",
}
RICH_EMBEDDING_COLUMNS = (
    "gene_id",
    "protein_id",
    "sequence_hash",
    "embedding",
    "model_name",
    "model_revision",
    "requested_model_revision",
    "model_revision_status",
    "embedding_backend",
    "pooling",
    "sequence_length",
    "embedded_length",
    "is_truncated",
    "species",
)
SHARED_EMBEDDING_METADATA = (
    "protein_id",
    "sequence_hash",
    "model_name",
    "model_revision",
    "embedding_backend",
    "pooling",
    "sequence_length",
)


class CorpusGateError(RuntimeError):
    """Raised when a corpus cannot be assembled without mixing provenance."""


@dataclass(frozen=True)
class AnimalCorpus:
    interactions: pd.DataFrame
    proteins: pd.DataFrame
    localization_proteins: pd.DataFrame
    source_embeddings: pd.DataFrame | None
    audit: dict[str, object]


def assemble_animal_corpus(
    old_interactions: pd.DataFrame,
    old_proteins: pd.DataFrame,
    old_embeddings: pd.DataFrame,
    human_interactions: pd.DataFrame,
    human_proteins: pd.DataFrame,
    human_embeddings: pd.DataFrame,
) -> AnimalCorpus:
    """Merge human multi-resource positives with the legacy human/mouse corpus.

    Proteins and embeddings are species-scoped.  Only proteins used by at least
    one retained LR positive are emitted.  Source embeddings are returned only
    when every overlapping vector and every shared provenance field is exactly
    equal after parsing.
    """

    old_pairs = _positive_interaction_rows(old_interactions, source="legacy")
    old_species_counts_all = _string_column(old_pairs, "species").value_counts().to_dict()
    old_pairs = old_pairs.loc[old_pairs["species"].isin(ANIMAL_SPECIES)].copy()
    human_pairs = _positive_interaction_rows(human_interactions, source="human_multiresource_v1")
    unexpected = sorted(set(human_pairs["species"]) - {"human"})
    if unexpected:
        raise ValueError(f"The human multi-resource table contains non-human species: {unexpected}")

    interactions, interaction_audit = _merge_interactions(old_pairs, human_pairs)
    endpoint_keys = _interaction_endpoint_keys(interactions)
    proteins, localization_proteins, protein_audit = _merge_proteins(
        old_proteins,
        human_proteins,
        endpoint_keys=endpoint_keys,
    )
    interactions = _attach_endpoint_metadata(interactions, proteins)
    source_embeddings, embedding_audit = _merge_source_embeddings(
        old_embeddings,
        human_embeddings,
        proteins=proteins,
    )
    audit = {
        "pair_endpoint_universe_policy": "only_species_scoped_endpoints_in_retained_lr_positives",
        "localization_background_universe_policy": (
            "legacy_human_mouse_background_plus_human_multiresource_endpoints"
        ),
        "retained_species": list(ANIMAL_SPECIES),
        "excluded_species": sorted(set(old_species_counts_all) - set(ANIMAL_SPECIES)),
        "excluded_positive_rows_by_species": {
            str(species): int(count)
            for species, count in sorted(old_species_counts_all.items())
            if species not in ANIMAL_SPECIES
        },
        "interactions": interaction_audit,
        "proteins": protein_audit,
        "source_embeddings": embedding_audit,
    }
    return AnimalCorpus(interactions, proteins, localization_proteins, source_embeddings, audit)


def validate_reembedded_embeddings(
    embeddings: pd.DataFrame,
    proteins: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Validate a single-pass replacement embedding table for final release."""

    missing = sorted(set(RICH_EMBEDDING_COLUMNS) - set(embeddings.columns))
    if missing:
        raise CorpusGateError(
            "Re-embedded table is missing required provenance/truncation columns: "
            f"{missing}"
        )
    frame = _normalize_embedding_table(embeddings, source="reembedded", require_rich=True)
    protein_keys = set(zip(proteins["species"], proteins["gene_id"], strict=True))
    embedding_keys = set(zip(frame["species"], frame["gene_id"], strict=True))
    missing_keys = sorted(protein_keys - embedding_keys)
    extra_keys = sorted(embedding_keys - protein_keys)
    if missing_keys or extra_keys:
        raise CorpusGateError(
            "Re-embedded entity universe must exactly equal the endpoint-only protein universe; "
            f"missing={len(missing_keys)}, extra={len(extra_keys)}, "
            f"examples_missing={missing_keys[:5]}, examples_extra={extra_keys[:5]}."
        )
    frame = frame.merge(
        proteins[["species", "gene_id", "protein_id", "sequence_sha256", "protein_length"]],
        on=["species", "gene_id"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_protein"),
    )
    errors: list[str] = []
    for column, reference in (
        ("protein_id", "protein_id_protein"),
        ("sequence_hash", "sequence_sha256"),
        ("sequence_length", "protein_length"),
    ):
        mismatch = frame[column].map(_scalar_text).ne(frame[reference].map(_scalar_text))
        if mismatch.any():
            examples = frame.loc[mismatch, ["species", "gene_id"]].head(5).to_dict("records")
            errors.append(f"{column} mismatch for {int(mismatch.sum())} entities, e.g. {examples}")
    if errors:
        raise CorpusGateError("Re-embedded protein provenance mismatch: " + "; ".join(errors))
    frame["sequence_length"] = pd.to_numeric(frame["sequence_length"], errors="raise").astype(int)
    frame["embedded_length"] = pd.to_numeric(frame["embedded_length"], errors="raise").astype(int)
    truncated = frame["is_truncated"].map(_strict_bool)
    invalid_length = (
        frame["embedded_length"].le(0)
        | frame["embedded_length"].gt(frame["sequence_length"])
    )
    if invalid_length.any():
        raise CorpusGateError(
            f"Re-embedded table has {int(invalid_length.sum())} invalid embedded lengths."
        )
    expected_truncated = frame["embedded_length"].lt(frame["sequence_length"])
    mismatch_truncated = truncated.ne(expected_truncated)
    if mismatch_truncated.any():
        raise CorpusGateError(
            "`is_truncated` must equal embedded_length < sequence_length; "
            f"mismatches={int(mismatch_truncated.sum())}."
        )
    frame["is_truncated"] = truncated.map({True: "True", False: "False"})
    dimensions = frame["_embedding_array"].map(len)
    if dimensions.nunique() != 1:
        raise CorpusGateError(f"Re-embedded vectors have inconsistent dimensions: {sorted(dimensions.unique())}")
    output = _serialized_embedding_output(frame)
    audit = {
        "n_embeddings": int(len(output)),
        "n_endpoint_proteins": int(len(proteins)),
        "coverage_fraction": 1.0,
        "embedding_dimension": int(dimensions.iloc[0]),
        "n_truncated": int(truncated.sum()),
        "model_name": sorted(_nonempty_values(output["model_name"])),
        "model_revision": sorted(_nonempty_values(output["model_revision"])),
        "requested_model_revision": sorted(_nonempty_values(output["requested_model_revision"])),
        "model_revision_status": sorted(_nonempty_values(output["model_revision_status"])),
        "embedding_backend": sorted(_nonempty_values(output["embedding_backend"])),
        "pooling": sorted(_nonempty_values(output["pooling"])),
    }
    return output, audit


def write_animal_corpus(
    corpus: AnimalCorpus,
    output_dir: str | Path,
    *,
    input_metadata: Mapping[str, object],
    prepare_for_reembedding: bool = False,
    reembedded_embeddings: pd.DataFrame | None = None,
    overwrite: bool = False,
) -> Path:
    """Atomically write a preparation-stage or release-ready corpus."""

    if prepare_for_reembedding and reembedded_embeddings is not None:
        raise ValueError("Preparation mode and replacement embeddings are mutually exclusive.")
    final_embeddings: pd.DataFrame | None
    final_embedding_audit: dict[str, object] | None
    if prepare_for_reembedding:
        final_embeddings = None
        final_embedding_audit = None
        status = "requires_reembedding"
    elif reembedded_embeddings is not None:
        final_embeddings, final_embedding_audit = validate_reembedded_embeddings(
            reembedded_embeddings,
            corpus.proteins,
        )
        status = "ready"
    else:
        if corpus.source_embeddings is None:
            conflicts = corpus.audit["source_embeddings"]["n_conflicting_overlap_entities"]
            raise CorpusGateError(
                "Source embedding overlap is not exactly reproducible "
                f"({conflicts} conflicting entities). Use --prepare-for-reembedding, then "
                "embed the combined endpoint protein table once and pass --reembedded-embeddings."
            )
        final_embeddings = corpus.source_embeddings
        final_embedding_audit = {
            "n_embeddings": int(len(final_embeddings)),
            "n_endpoint_proteins": int(len(corpus.proteins)),
            "coverage_fraction": 1.0,
            "embedding_dimension": int(
                len(_parse_embedding(final_embeddings["embedding"].iloc[0]))
            ),
            "source": "strictly_identical_source_merge",
        }
        status = "ready"

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    target_names = ["interactions", "proteins", "localization_proteins", "manifest"]
    if final_embeddings is not None:
        target_names.append("embeddings")
    targets = {name: output / OUTPUT_FILENAMES[name] for name in target_names}
    embedding_target = output / OUTPUT_FILENAMES["embeddings"]
    existing = [path for path in targets.values() if path.exists()]
    if prepare_for_reembedding and embedding_target.exists():
        existing.append(embedding_target)
    if existing and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing animal-v1 outputs: {existing}")

    staging = Path(tempfile.mkdtemp(prefix=".animal-v1-staging-", dir=output))
    try:
        staged_interactions = staging / OUTPUT_FILENAMES["interactions"]
        staged_proteins = staging / OUTPUT_FILENAMES["proteins"]
        staged_localization_proteins = staging / OUTPUT_FILENAMES["localization_proteins"]
        corpus.interactions.to_csv(staged_interactions, sep="\t", index=False)
        corpus.proteins.to_csv(staged_proteins, sep="\t", index=False)
        corpus.localization_proteins.to_csv(staged_localization_proteins, sep="\t", index=False)
        outputs: dict[str, object] = {
            "interactions": _file_record(staged_interactions),
            "proteins": _file_record(staged_proteins),
            "localization_proteins": _file_record(staged_localization_proteins),
            "embeddings": None,
        }
        staged_embeddings = None
        if final_embeddings is not None:
            staged_embeddings = staging / OUTPUT_FILENAMES["embeddings"]
            final_embeddings.to_csv(staged_embeddings, sep="\t", index=False)
            outputs["embeddings"] = _file_record(staged_embeddings)
        manifest = {
            "schema_version": 1,
            "corpus_name": "pyccc_dbfree_animal_v1",
            "status": status,
            "pair_endpoint_universe_policy": "only_species_scoped_endpoints_in_retained_lr_positives",
            "localization_background_universe_policy": (
                "legacy_human_mouse_background_plus_human_multiresource_endpoints"
            ),
            "species_scoped_entity_key": list(ENTITY_KEY),
            "species_scoped_pair_key": list(PAIR_KEY),
            "inputs": dict(input_metadata),
            "outputs": outputs,
            "audit": corpus.audit,
            "final_embeddings": final_embedding_audit,
        }
        staged_manifest = staging / OUTPUT_FILENAMES["manifest"]
        staged_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        if prepare_for_reembedding and embedding_target.exists():
            embedding_target.unlink()
        staged_interactions.replace(output / OUTPUT_FILENAMES["interactions"])
        staged_proteins.replace(output / OUTPUT_FILENAMES["proteins"])
        staged_localization_proteins.replace(output / OUTPUT_FILENAMES["localization_proteins"])
        if staged_embeddings is not None:
            staged_embeddings.replace(embedding_target)
        staged_manifest.replace(output / OUTPUT_FILENAMES["manifest"])
    finally:
        for child in staging.glob("*"):
            child.unlink(missing_ok=True)
        staging.rmdir()
    return output / OUTPUT_FILENAMES["manifest"]


def _positive_interaction_rows(frame: pd.DataFrame, *, source: str) -> pd.DataFrame:
    required = set(PAIR_KEY) | {"resource"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{source} interaction table is missing columns: {missing}")
    output = frame.copy()
    for column in PAIR_KEY:
        output[column] = _string_column(output, column)
        if output[column].eq("").any():
            raise ValueError(f"{source} interaction table contains empty `{column}` values.")
    if "is_positive_label" in output:
        positive = output["is_positive_label"].map(_strict_bool)
        output = output.loc[positive].copy()
    if output.empty:
        raise ValueError(f"{source} interaction table contains no positive rows.")
    output["_source_corpus"] = source
    output["_resources"] = [
        _resource_memberships(resource, support)
        for resource, support in zip(
            output["resource"],
            output.get("support_resources", output["resource"]),
            strict=True,
        )
    ]
    if output["_resources"].map(len).eq(0).any():
        raise ValueError(f"{source} contains positive interactions without resource provenance.")
    return output


def _merge_interactions(
    old: pd.DataFrame,
    human: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    legacy_human = set(
        zip(
            old.loc[old["species"].eq("human"), "ligand_gene"],
            old.loc[old["species"].eq("human"), "receptor_gene"],
            strict=True,
        )
    )
    new_human = set(zip(human["ligand_gene"], human["receptor_gene"], strict=True))
    combined = pd.concat([old, human], ignore_index=True, sort=False)
    rows: list[dict[str, object]] = []
    for identity, sub in combined.groupby(list(PAIR_KEY), sort=True, dropna=False):
        species, ligand, receptor = (str(value) for value in identity)
        resources = sorted({value for values in sub["_resources"] for value in values})
        sources = sorted(set(sub["_source_corpus"].astype(str)))
        evidence_count = 0
        for value in sub.get("evidence_count", pd.Series(1, index=sub.index)):
            try:
                evidence_count += int(float(value))
            except (TypeError, ValueError):
                evidence_count += 1
        rows.append(
            {
                "pair_id": _stable_identifier("lr", species, ligand, receptor),
                "species": species,
                "taxon_id": 9606 if species == "human" else 10090,
                "clade": "animal",
                "ligand_entity_key": f"{species}::{ligand}",
                "receptor_entity_key": f"{species}::{receptor}",
                "ligand_gene": ligand,
                "receptor_gene": receptor,
                "resource": ";".join(resources),
                "support_resources": ";".join(resources),
                "support_count": len(resources),
                "evidence_count": int(evidence_count),
                "source_corpora": ";".join(sources),
                "legacy_pair_present": "legacy" in sources,
                "human_multiresource_pair_present": "human_multiresource_v1" in sources,
                "evidence_type": "curated_resource_presence",
                "directed": True,
                "interaction_entity_class": "protein_pair",
                "trainability_status": "sequence_resolved_single_protein_pair",
                "is_positive_label": True,
            }
        )
    output = pd.DataFrame(rows).sort_values(list(PAIR_KEY), kind="mergesort").reset_index(drop=True)
    resource_counts: dict[str, int] = {}
    for value in output["resource"]:
        for resource in _split_memberships(value):
            resource_counts[resource] = resource_counts.get(resource, 0) + 1
    audit = {
        "n_positive_pairs": int(len(output)),
        "species_pair_counts": {
            str(key): int(value) for key, value in output["species"].value_counts().sort_index().items()
        },
        "resource_pair_counts": dict(sorted(resource_counts.items())),
        "n_resources": int(len(resource_counts)),
        "legacy_human_unique_pairs": int(len(legacy_human)),
        "human_multiresource_unique_pairs": int(len(new_human)),
        "human_pair_overlap": int(len(legacy_human & new_human)),
        "human_pair_union": int(len(legacy_human | new_human)),
        "species_scoped_pair_duplicates": int(output.duplicated(list(PAIR_KEY)).sum()),
    }
    return output, audit


def _merge_proteins(
    old: pd.DataFrame,
    human: pd.DataFrame,
    *,
    endpoint_keys: set[tuple[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    old = _normalize_protein_table(old, source="legacy")
    old = old.loc[old["species"].isin(ANIMAL_SPECIES)].copy()
    human = _normalize_protein_table(human, source="human_multiresource_v1")
    unexpected = sorted(set(human["species"]) - {"human"})
    if unexpected:
        raise ValueError(f"The human protein table contains non-human species: {unexpected}")
    old_keys = set(zip(old["species"], old["gene_id"], strict=True))
    human_keys = set(zip(human["species"], human["gene_id"], strict=True))
    overlap = old.merge(
        human,
        on=list(ENTITY_KEY),
        how="inner",
        suffixes=("_old", "_human"),
        validate="one_to_one",
    )
    conflict_mask = (
        overlap["protein_id_old"].ne(overlap["protein_id_human"])
        | overlap["protein_sequence_old"].ne(overlap["protein_sequence_human"])
    )
    if conflict_mask.any():
        examples = overlap.loc[conflict_mask, list(ENTITY_KEY)].head(10).to_dict("records")
        raise CorpusGateError(
            "Overlapping protein identities have conflicting protein IDs or sequences: "
            f"n={int(conflict_mask.sum())}, examples={examples}."
        )
    combined = pd.concat([old, human], ignore_index=True, sort=False)
    rows: list[dict[str, object]] = []
    for (species, gene), sub in combined.groupby(list(ENTITY_KEY), sort=True):
        protein_ids = sorted(_nonempty_values(sub["protein_id"]))
        sequences = sorted(_nonempty_values(sub["protein_sequence"]))
        if len(protein_ids) != 1 or len(sequences) != 1:
            raise CorpusGateError(f"Conflicting protein records for {(species, gene)}.")
        sequence = sequences[0]
        sources = sorted(set(sub["_source_corpus"]))
        rows.append(
            {
                "species": str(species),
                "taxon_id": 9606 if species == "human" else 10090,
                "entity_key": f"{species}::{gene}",
                "gene_id": str(gene),
                "protein_id": protein_ids[0],
                "protein_sequence": sequence,
                "sequence_sha256": hashlib.sha256(sequence.encode("utf-8")).hexdigest(),
                "protein_length": len(sequence),
                "source_corpora": ";".join(sources),
            }
        )
    localization_output = (
        pd.DataFrame(rows)
        .sort_values(list(ENTITY_KEY), kind="mergesort")
        .reset_index(drop=True)
    )
    available = set(
        zip(localization_output["species"], localization_output["gene_id"], strict=True)
    )
    missing = sorted(endpoint_keys - available)
    if missing:
        raise CorpusGateError(
            f"Retained LR positives have {len(missing)} endpoints without protein sequences: {missing[:10]}"
        )
    output = localization_output.loc[
        [
            (species, gene) in endpoint_keys
            for species, gene in zip(
                localization_output["species"], localization_output["gene_id"], strict=True
            )
        ]
    ].sort_values(list(ENTITY_KEY), kind="mergesort").reset_index(drop=True)
    audit = {
        "n_endpoint_proteins": int(len(output)),
        "n_localization_background_proteins": int(len(localization_output)),
        "species_protein_counts": {
            str(key): int(value) for key, value in output["species"].value_counts().sort_index().items()
        },
        "localization_species_protein_counts": {
            str(key): int(value)
            for key, value in localization_output["species"].value_counts().sort_index().items()
        },
        "legacy_human_multiresource_overlap": int(len(old_keys & human_keys)),
        "overlap_sequence_conflicts": 0,
        "endpoint_sequence_coverage_fraction": 1.0,
        "background_proteins_excluded": int(len(available - endpoint_keys)),
        "species_scoped_entity_duplicates": int(output.duplicated(list(ENTITY_KEY)).sum()),
    }
    return output, localization_output, audit


def _merge_source_embeddings(
    old: pd.DataFrame,
    human: pd.DataFrame,
    *,
    proteins: pd.DataFrame,
) -> tuple[pd.DataFrame | None, dict[str, object]]:
    old = _normalize_embedding_table(old, source="legacy", require_rich=False)
    old = old.loc[old["species"].isin(ANIMAL_SPECIES)].copy()
    human = _normalize_embedding_table(human, source="human_multiresource_v1", require_rich=False)
    protein_keys = set(zip(proteins["species"], proteins["gene_id"], strict=True))
    old = old.loc[
        [(species, gene) in protein_keys for species, gene in zip(old["species"], old["gene_id"], strict=True)]
    ].copy()
    human = human.loc[
        [(species, gene) in protein_keys for species, gene in zip(human["species"], human["gene_id"], strict=True)]
    ].copy()
    _validate_embedding_against_proteins(old, proteins, source="legacy")
    _validate_embedding_against_proteins(human, proteins, source="human_multiresource_v1")
    old_keys = set(zip(old["species"], old["gene_id"], strict=True))
    human_keys = set(zip(human["species"], human["gene_id"], strict=True))
    overlap_keys = sorted(old_keys & human_keys)
    old_lookup = old.set_index(list(ENTITY_KEY), drop=False)
    human_lookup = human.set_index(list(ENTITY_KEY), drop=False)
    vector_conflicts: list[tuple[str, str]] = []
    metadata_conflicts: dict[str, list[tuple[str, str]]] = {
        column: [] for column in SHARED_EMBEDDING_METADATA
    }
    for key in overlap_keys:
        old_row = old_lookup.loc[key]
        human_row = human_lookup.loc[key]
        if not np.array_equal(old_row["_embedding_array"], human_row["_embedding_array"]):
            vector_conflicts.append(key)
        for column in SHARED_EMBEDDING_METADATA:
            if _scalar_text(old_row[column]) != _scalar_text(human_row[column]):
                metadata_conflicts[column].append(key)
    metadata_conflicts = {key: value for key, value in metadata_conflicts.items() if value}
    conflicting_keys = set(vector_conflicts)
    for keys in metadata_conflicts.values():
        conflicting_keys.update(keys)
    union_keys = old_keys | human_keys
    missing = sorted(protein_keys - union_keys)
    dimensions = sorted(set(old["_embedding_array"].map(len)) | set(human["_embedding_array"].map(len)))
    audit = {
        "n_legacy_endpoint_embeddings": int(len(old)),
        "n_human_multiresource_endpoint_embeddings": int(len(human)),
        "n_overlap_entities": int(len(overlap_keys)),
        "n_exact_overlap_entities": int(len(overlap_keys) - len(conflicting_keys)),
        "n_conflicting_overlap_entities": int(len(conflicting_keys)),
        "n_vector_conflicts": int(len(vector_conflicts)),
        "metadata_conflict_counts": {
            column: int(len(keys)) for column, keys in sorted(metadata_conflicts.items())
        },
        "conflict_examples": [list(key) for key in sorted(conflicting_keys)[:20]],
        "n_endpoint_entities_without_source_embedding": int(len(missing)),
        "missing_endpoint_examples": [list(key) for key in missing[:20]],
        "source_union_coverage_fraction": float(len(protein_keys & union_keys) / len(protein_keys)),
        "embedding_dimensions": dimensions,
        "strict_source_merge_ready": bool(not conflicting_keys and not missing and len(dimensions) == 1),
    }
    if conflicting_keys or missing or len(dimensions) != 1:
        return None, audit
    # Prefer the richer human row only after proving exact shared provenance.
    combined = pd.concat(
        [old.loc[~old.set_index(list(ENTITY_KEY)).index.isin(human_keys)], human],
        ignore_index=True,
        sort=False,
    )
    combined = combined.sort_values(list(ENTITY_KEY), kind="mergesort").reset_index(drop=True)
    return _serialized_embedding_output(combined), audit


def _normalize_protein_table(frame: pd.DataFrame, *, source: str) -> pd.DataFrame:
    required = {"species", "gene_id", "protein_id", "protein_sequence"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{source} protein table is missing columns: {missing}")
    output = frame[list(required)].copy()
    for column in required:
        output[column] = _string_column(output, column)
        if output[column].eq("").any():
            raise ValueError(f"{source} protein table contains empty `{column}` values.")
    if output.duplicated(list(ENTITY_KEY), keep=False).any():
        examples = output.loc[output.duplicated(list(ENTITY_KEY), keep=False), list(ENTITY_KEY)].head(10)
        raise ValueError(f"{source} protein identities are not unique: {examples.to_dict('records')}")
    output["_source_corpus"] = source
    return output


def _normalize_embedding_table(
    frame: pd.DataFrame,
    *,
    source: str,
    require_rich: bool,
) -> pd.DataFrame:
    required = {"species", "gene_id", "protein_id", "sequence_hash", "embedding"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{source} embedding table is missing columns: {missing}")
    output = frame.copy()
    for column in RICH_EMBEDDING_COLUMNS:
        if column not in output:
            output[column] = ""
    for column in ("species", "gene_id", "protein_id", "sequence_hash"):
        output[column] = _string_column(output, column)
        if output[column].eq("").any():
            raise ValueError(f"{source} embedding table contains empty `{column}` values.")
    if output.duplicated(list(ENTITY_KEY), keep=False).any():
        examples = output.loc[output.duplicated(list(ENTITY_KEY), keep=False), list(ENTITY_KEY)].head(10)
        raise CorpusGateError(f"{source} embedding identities are not unique: {examples.to_dict('records')}")
    output["_embedding_array"] = output["embedding"].map(_parse_embedding)
    dimensions = output["_embedding_array"].map(len)
    if dimensions.nunique() != 1:
        raise CorpusGateError(f"{source} embeddings have inconsistent dimensions: {sorted(dimensions.unique())}")
    if require_rich:
        for column in ("model_name", "model_revision_status", "embedding_backend", "pooling"):
            if _string_column(output, column).eq("").any():
                raise CorpusGateError(f"Re-embedded table contains empty `{column}` provenance.")
    return output


def _validate_embedding_against_proteins(
    embeddings: pd.DataFrame,
    proteins: pd.DataFrame,
    *,
    source: str,
) -> None:
    if embeddings.empty:
        return
    merged = embeddings.merge(
        proteins[["species", "gene_id", "protein_id", "sequence_sha256", "protein_length"]],
        on=list(ENTITY_KEY),
        how="left",
        validate="one_to_one",
        suffixes=("", "_protein"),
    )
    for column, reference in (
        ("protein_id", "protein_id_protein"),
        ("sequence_hash", "sequence_sha256"),
        ("sequence_length", "protein_length"),
    ):
        mismatch = merged[column].map(_scalar_text).ne(merged[reference].map(_scalar_text))
        if mismatch.any():
            examples = merged.loc[mismatch, ["species", "gene_id"]].head(5).to_dict("records")
            raise CorpusGateError(
                f"{source} embedding `{column}` conflicts with the protein table for "
                f"{int(mismatch.sum())} entities, e.g. {examples}."
            )


def _attach_endpoint_metadata(interactions: pd.DataFrame, proteins: pd.DataFrame) -> pd.DataFrame:
    output = interactions.copy()
    for role in ("ligand", "receptor"):
        lookup = proteins[["species", "gene_id", "protein_id", "protein_sequence"]].rename(
            columns={
                "gene_id": f"{role}_gene",
                "protein_id": f"{role}_protein_id",
                "protein_sequence": f"{role}_sequence",
            }
        )
        output = output.merge(lookup, on=["species", f"{role}_gene"], how="left", validate="many_to_one")
    preferred = [
        "pair_id", "species", "taxon_id", "clade", "ligand_entity_key", "receptor_entity_key",
        "ligand_gene", "receptor_gene", "ligand_protein_id", "receptor_protein_id",
        "ligand_sequence", "receptor_sequence", "resource", "support_resources", "support_count",
        "evidence_count", "source_corpora", "legacy_pair_present", "human_multiresource_pair_present",
        "evidence_type", "directed", "interaction_entity_class", "trainability_status", "is_positive_label",
    ]
    return output[preferred]


def _serialized_embedding_output(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    output["embedding"] = output["_embedding_array"].map(_serialize_embedding)
    for column in RICH_EMBEDDING_COLUMNS:
        if column not in output:
            output[column] = ""
    return output[list(RICH_EMBEDDING_COLUMNS)].sort_values(list(ENTITY_KEY), kind="mergesort").reset_index(drop=True)


def _interaction_endpoint_keys(interactions: pd.DataFrame) -> set[tuple[str, str]]:
    return {
        (str(row.species), str(gene))
        for row in interactions.itertuples(index=False)
        for gene in (row.ligand_gene, row.receptor_gene)
    }


def _parse_embedding(value: object) -> np.ndarray:
    if isinstance(value, np.ndarray):
        array = np.asarray(value, dtype=np.float32)
    elif isinstance(value, (list, tuple)):
        array = np.asarray(value, dtype=np.float32)
    else:
        text = str(value).strip()
        if not text:
            raise CorpusGateError("Embedding value is empty.")
        items = text.split(",")
        if any(not item.strip() for item in items):
            raise CorpusGateError("Embedding serialization contains an empty component.")
        try:
            array = np.asarray([float(item) for item in items], dtype=np.float32)
        except ValueError as exc:
            raise CorpusGateError("Embedding serialization contains a non-numeric component.") from exc
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise CorpusGateError("Embedding must be a non-empty finite one-dimensional vector.")
    return array


def _serialize_embedding(value: object) -> str:
    array = _parse_embedding(value)
    # Nine significant digits are sufficient for exact float32 round trips.
    return ",".join(format(float(item), ".9g") for item in array)


def _strict_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in {0, 1}:
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise ValueError(f"Expected a strict boolean value, received {value!r}.")


def _resource_memberships(*values: object) -> list[str]:
    memberships: set[str] = set()
    for value in values:
        memberships.update(_split_memberships(value))
    return sorted(memberships)


def _split_memberships(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return sorted({part.strip() for part in str(value).replace("|", ";").split(";") if part.strip()})


def _nonempty_values(values: Iterable[object]) -> set[str]:
    return {text for value in values if (text := _scalar_text(value))}


def _string_column(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].map(_scalar_text)


def _scalar_text(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def _stable_identifier(prefix: str, *values: object) -> str:
    payload = "\x1f".join(str(value) for value in values).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(payload).hexdigest()[:20]}"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, object]:
    return {"filename": path.name, "sha256": sha256_file(path), "bytes": int(path.stat().st_size)}


def _read_tsv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def _input_record(path: str | Path) -> dict[str, object]:
    path = Path(path)
    return {"path": str(path), "sha256": sha256_file(path), "bytes": int(path.stat().st_size)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Assemble the endpoint-only, human/mouse DB-free v1 LR ranker corpus."
    )
    parser.add_argument("--old-interactions", default="data/lr_training/training_interactions.tsv")
    parser.add_argument("--old-proteins", default="data/lr_training/training_proteins_model.tsv")
    parser.add_argument("--old-embeddings", default="data/lr_training/training_embeddings_esmc300m.tsv")
    parser.add_argument(
        "--human-interactions",
        default="data/lr_training_v1/human_multiresource_training_interactions.tsv",
    )
    parser.add_argument(
        "--human-proteins",
        default="data/lr_training_v1/human_multiresource_training_proteins.tsv",
    )
    parser.add_argument(
        "--human-embeddings",
        default="data/lr_training_v1/human_multiresource_embeddings_esmc300m.tsv",
    )
    parser.add_argument("--output-dir", default="data/lr_training_v1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-for-reembedding", action="store_true")
    mode.add_argument("--reembedded-embeddings")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source_paths = {
        "old_interactions": args.old_interactions,
        "old_proteins": args.old_proteins,
        "old_embeddings": args.old_embeddings,
        "human_interactions": args.human_interactions,
        "human_proteins": args.human_proteins,
        "human_embeddings": args.human_embeddings,
    }
    corpus = assemble_animal_corpus(
        _read_tsv(args.old_interactions),
        _read_tsv(args.old_proteins),
        _read_tsv(args.old_embeddings),
        _read_tsv(args.human_interactions),
        _read_tsv(args.human_proteins),
        _read_tsv(args.human_embeddings),
    )
    reembedded = _read_tsv(args.reembedded_embeddings) if args.reembedded_embeddings else None
    input_metadata: dict[str, object] = {
        key: _input_record(path) for key, path in source_paths.items()
    }
    if args.reembedded_embeddings:
        input_metadata["reembedded_embeddings"] = _input_record(args.reembedded_embeddings)
    manifest = write_animal_corpus(
        corpus,
        args.output_dir,
        input_metadata=input_metadata,
        prepare_for_reembedding=args.prepare_for_reembedding,
        reembedded_embeddings=reembedded,
        overwrite=args.overwrite,
    )
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    print(json.dumps({"manifest": str(manifest), "status": payload["status"], "audit": corpus.audit}, indent=2))


if __name__ == "__main__":
    main()
