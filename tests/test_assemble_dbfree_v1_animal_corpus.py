from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _load_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "assemble_dbfree_v1_animal_corpus.py"
    spec = importlib.util.spec_from_file_location("assemble_dbfree_v1_animal_corpus", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MODULE = _load_module()


SEQUENCES = {
    ("human", "L1"): "MAAA",
    ("human", "R1"): "MBBB",
    ("human", "L2"): "MCCCCC",
    ("human", "R2"): "MDDD",
    ("human", "BACKGROUND"): "MEEEE",
    ("mouse", "ML"): "MFFFF",
    ("mouse", "MR"): "MGGG",
    ("plant", "PL"): "MHHH",
    ("plant", "PR"): "MIII",
}


def _interactions():
    old = pd.DataFrame(
        [
            {
                "species": "human",
                "ligand_gene": "L1",
                "receptor_gene": "R1",
                "resource": "OldDB",
                "support_resources": "OldDB",
                "is_positive_label": True,
            },
            {
                "species": "mouse",
                "ligand_gene": "ML",
                "receptor_gene": "MR",
                "resource": "MouseDB",
                "support_resources": "MouseDB",
                "is_positive_label": True,
            },
            {
                "species": "plant",
                "ligand_gene": "PL",
                "receptor_gene": "PR",
                "resource": "PlantDB",
                "support_resources": "PlantDB",
                "is_positive_label": True,
            },
        ]
    )
    human = pd.DataFrame(
        [
            {
                "species": "human",
                "ligand_gene": "L1",
                "receptor_gene": "R1",
                "resource": "NewDB1;NewDB2",
                "support_resources": "NewDB1;NewDB2",
                "evidence_count": 2,
                "is_positive_label": True,
            },
            {
                "species": "human",
                "ligand_gene": "L2",
                "receptor_gene": "R2",
                "resource": "NewDB2",
                "support_resources": "NewDB2",
                "evidence_count": 1,
                "is_positive_label": True,
            },
        ]
    )
    return old, human


def _protein_frame(keys):
    return pd.DataFrame(
        [
            {
                "species": species,
                "gene_id": gene,
                "protein_id": f"{species}-{gene}",
                "protein_sequence": SEQUENCES[(species, gene)],
            }
            for species, gene in keys
        ]
    )


def _embedding_frame(keys, *, rich: bool, vector_override=None):
    rows = []
    vector_override = vector_override or {}
    for index, (species, gene) in enumerate(keys):
        sequence = SEQUENCES[(species, gene)]
        vector = vector_override.get((species, gene), [index + 0.25, index + 0.5, index + 0.75])
        row = {
            "species": species,
            "gene_id": gene,
            "protein_id": f"{species}-{gene}",
            "sequence_hash": hashlib.sha256(sequence.encode()).hexdigest(),
            "embedding": ",".join(str(value) for value in vector),
            "model_name": "fixture-model",
            "model_revision": "rev1",
            "embedding_backend": "fixture",
            "pooling": "mean",
            "sequence_length": len(sequence),
        }
        if rich:
            row.update(
                {
                    "requested_model_revision": "rev1",
                    "model_revision_status": "resolved_or_not_requested",
                    "embedded_length": len(sequence),
                    "is_truncated": False,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _fixtures(*, conflict_embedding=False, conflict_protein=False):
    old_interactions, human_interactions = _interactions()
    old_keys = [
        ("human", "L1"),
        ("human", "R1"),
        ("human", "BACKGROUND"),
        ("mouse", "ML"),
        ("mouse", "MR"),
        ("plant", "PL"),
        ("plant", "PR"),
    ]
    human_keys = [("human", "L1"), ("human", "R1"), ("human", "L2"), ("human", "R2")]
    old_proteins = _protein_frame(old_keys)
    human_proteins = _protein_frame(human_keys)
    if conflict_protein:
        human_proteins.loc[human_proteins["gene_id"].eq("L1"), "protein_sequence"] = "MZZZ"

    old_vectors = {
        key: [position + 0.25, position + 0.5, position + 0.75]
        for position, key in enumerate(old_keys)
    }
    # Overlapping vectors must be byte-identical after float32 parsing.
    human_vectors = {
        ("human", "L1"): old_vectors[("human", "L1")],
        ("human", "R1"): old_vectors[("human", "R1")],
        ("human", "L2"): [10.25, 10.5, 10.75],
        ("human", "R2"): [11.25, 11.5, 11.75],
    }
    if conflict_embedding:
        human_vectors[("human", "L1")] = [99.0, 99.5, 100.0]
    old_embeddings = _embedding_frame(old_keys, rich=False, vector_override=old_vectors)
    human_embeddings = _embedding_frame(human_keys, rich=True, vector_override=human_vectors)
    return (
        old_interactions,
        old_proteins,
        old_embeddings,
        human_interactions,
        human_proteins,
        human_embeddings,
    )


def _reembedded(proteins: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for index, row in enumerate(proteins.itertuples(index=False)):
        embedded_length = row.protein_length - 2 if row.gene_id == "L2" else row.protein_length
        rows.append(
            {
                "species": row.species,
                "gene_id": row.gene_id,
                "protein_id": row.protein_id,
                "sequence_hash": row.sequence_sha256,
                "embedding": f"{index + 0.123456789},{index + 1.25},{index + 2.5}",
                "model_name": "one-pass-model",
                "model_revision": "resolved-sha",
                "requested_model_revision": "resolved-sha",
                "model_revision_status": "resolved_or_not_requested",
                "embedding_backend": "fixture",
                "pooling": "mean",
                "sequence_length": row.protein_length,
                "embedded_length": embedded_length,
                "is_truncated": embedded_length < row.protein_length,
            }
        )
    return pd.DataFrame(rows)


def test_endpoint_only_merge_aggregates_resources_and_roundtrips_embeddings(tmp_path):
    corpus = MODULE.assemble_animal_corpus(*_fixtures())

    assert corpus.audit["excluded_species"] == ["plant"]
    assert corpus.audit["interactions"]["species_pair_counts"] == {"human": 2, "mouse": 1}
    assert corpus.audit["interactions"]["human_pair_overlap"] == 1
    assert corpus.audit["proteins"]["n_endpoint_proteins"] == 6
    assert corpus.audit["proteins"]["n_localization_background_proteins"] == 7
    assert corpus.audit["proteins"]["background_proteins_excluded"] == 1
    assert "BACKGROUND" not in set(corpus.proteins["gene_id"])
    assert "BACKGROUND" in set(corpus.localization_proteins["gene_id"])
    assert "PL" not in set(corpus.localization_proteins["gene_id"])
    merged_pair = corpus.interactions.loc[
        corpus.interactions["ligand_gene"].eq("L1") & corpus.interactions["receptor_gene"].eq("R1")
    ].iloc[0]
    assert merged_pair["resource"] == "NewDB1;NewDB2;OldDB"
    assert corpus.source_embeddings is not None
    assert corpus.audit["source_embeddings"]["strict_source_merge_ready"] is True

    manifest_path = MODULE.write_animal_corpus(corpus, tmp_path, input_metadata={})
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "ready"
    assert manifest["outputs"]["localization_proteins"]["sha256"]
    embeddings = pd.read_csv(tmp_path / MODULE.OUTPUT_FILENAMES["embeddings"], sep="\t")
    original = corpus.source_embeddings.set_index(["species", "gene_id"])
    rewritten = embeddings.set_index(["species", "gene_id"])
    for key in original.index:
        assert np.array_equal(
            MODULE._parse_embedding(original.loc[key, "embedding"]),
            MODULE._parse_embedding(rewritten.loc[key, "embedding"]),
        )
    human_l1 = rewritten.loc[("human", "L1")]
    assert human_l1["model_revision_status"] == "resolved_or_not_requested"
    assert bool(human_l1["is_truncated"]) is False


def test_overlapping_protein_sequence_conflict_is_rejected():
    with pytest.raises(MODULE.CorpusGateError, match="conflicting protein IDs or sequences"):
        MODULE.assemble_animal_corpus(*_fixtures(conflict_protein=True))


def test_embedding_conflict_fails_default_but_preparation_emits_no_embedding(tmp_path):
    corpus = MODULE.assemble_animal_corpus(*_fixtures(conflict_embedding=True))
    assert corpus.source_embeddings is None
    assert corpus.audit["source_embeddings"]["n_conflicting_overlap_entities"] == 1
    assert corpus.audit["source_embeddings"]["n_vector_conflicts"] == 1

    default_output = tmp_path / "default"
    with pytest.raises(MODULE.CorpusGateError, match="not exactly reproducible"):
        MODULE.write_animal_corpus(corpus, default_output, input_metadata={})
    assert not default_output.exists()

    prepared_output = tmp_path / "prepared"
    manifest_path = MODULE.write_animal_corpus(
        corpus,
        prepared_output,
        input_metadata={},
        prepare_for_reembedding=True,
    )
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "requires_reembedding"
    assert manifest["outputs"]["embeddings"] is None
    assert not (prepared_output / MODULE.OUTPUT_FILENAMES["embeddings"]).exists()
    assert (prepared_output / MODULE.OUTPUT_FILENAMES["interactions"]).exists()
    assert (prepared_output / MODULE.OUTPUT_FILENAMES["proteins"]).exists()
    assert (prepared_output / MODULE.OUTPUT_FILENAMES["localization_proteins"]).exists()


def test_overlapping_embedding_metadata_conflict_is_fail_closed():
    fixtures = list(_fixtures())
    human_embeddings = fixtures[-1].copy()
    human_embeddings.loc[human_embeddings["gene_id"].eq("L1"), "model_name"] = "other-model"
    fixtures[-1] = human_embeddings

    corpus = MODULE.assemble_animal_corpus(*fixtures)
    assert corpus.source_embeddings is None
    assert corpus.audit["source_embeddings"]["n_conflicting_overlap_entities"] == 1
    assert corpus.audit["source_embeddings"]["metadata_conflict_counts"] == {"model_name": 1}


def test_reembedded_table_requires_exact_coverage_and_writes_ready_corpus(tmp_path):
    corpus = MODULE.assemble_animal_corpus(*_fixtures(conflict_embedding=True))
    replacement = _reembedded(corpus.proteins)
    with pytest.raises(MODULE.CorpusGateError, match="exactly equal"):
        MODULE.validate_reembedded_embeddings(replacement.iloc[:-1], corpus.proteins)

    output = tmp_path / "final"
    manifest_path = MODULE.write_animal_corpus(
        corpus,
        output,
        input_metadata={},
        reembedded_embeddings=replacement,
    )
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "ready"
    assert manifest["pair_endpoint_universe_policy"].startswith("only_species_scoped_endpoints")
    assert manifest["localization_background_universe_policy"].startswith("legacy_human_mouse")
    assert manifest["final_embeddings"]["coverage_fraction"] == 1.0
    assert manifest["final_embeddings"]["n_truncated"] == 1
    written = pd.read_csv(output / MODULE.OUTPUT_FILENAMES["embeddings"], sep="\t")
    l2 = written.loc[written["gene_id"].eq("L2")].iloc[0]
    assert bool(l2["is_truncated"]) is True
    expected = replacement.loc[replacement["gene_id"].eq("L2"), "embedding"].iloc[0]
    assert np.array_equal(MODULE._parse_embedding(l2["embedding"]), MODULE._parse_embedding(expected))


def test_reembedded_truncation_marker_must_match_lengths():
    corpus = MODULE.assemble_animal_corpus(*_fixtures())
    replacement = _reembedded(corpus.proteins)
    replacement.loc[replacement["gene_id"].eq("L2"), "is_truncated"] = False
    with pytest.raises(MODULE.CorpusGateError, match="is_truncated"):
        MODULE.validate_reembedded_embeddings(replacement, corpus.proteins)
