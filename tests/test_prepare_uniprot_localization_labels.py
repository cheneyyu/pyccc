from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def _module():
    path = Path(__file__).parents[1] / "scripts" / "prepare_uniprot_localization_labels.py"
    spec = importlib.util.spec_from_file_location("prepare_uniprot_localization_labels", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _trainer_module():
    path = Path(__file__).parents[1] / "scripts" / "train_protein_localization_v1.py"
    spec = importlib.util.spec_from_file_location("train_protein_localization_v1_for_uniprot_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _targets():
    accessions = ("PSEC", "PMEM", "PNUC", "PSIG", "PUNR", "PMISS")
    return pd.DataFrame(
        {
            "species": ["human"] * len(accessions),
            "gene_id": [f"gene_{accession}" for accession in accessions],
            "uniprot_accession": list(accessions),
        }
    )


def _uniprot_table():
    return pd.DataFrame(
        [
            {
                "Entry": "PSEC",
                "Reviewed": "reviewed",
                "Entry Name": "SECRETED_HUMAN",
                "Gene Names (primary)": "SEC",
                "Signal peptide": "SIGNAL 1..20",
                "Transmembrane": "",
                "Subcellular location [CC]": "SUBCELLULAR LOCATION: Secreted; Extracellular matrix.",
                "Keywords": "Secreted",
                "Gene Ontology (cellular component)": "extracellular region [GO:0005576]",
            },
            {
                "Entry": "PMEM",
                "Reviewed": "reviewed",
                "Entry Name": "MEMBRANE_HUMAN",
                "Gene Names (primary)": "MEM",
                "Signal peptide": "SIGNAL 1..18",
                "Transmembrane": "TRANSMEM 22..44",
                "Subcellular location [CC]": "SUBCELLULAR LOCATION: Cell membrane; Single-pass membrane protein.",
                "Keywords": "Transmembrane",
                "Gene Ontology (cellular component)": "plasma membrane [GO:0005886]",
            },
            {
                "Entry": "PNUC",
                "Reviewed": "reviewed",
                "Entry Name": "NUCLEAR_HUMAN",
                "Gene Names (primary)": "NUC",
                "Signal peptide": "",
                "Transmembrane": "",
                "Subcellular location [CC]": "SUBCELLULAR LOCATION: Nucleus; Nucleoplasm.",
                "Keywords": "Nucleus",
                "Gene Ontology (cellular component)": "nucleus [GO:0005634]",
            },
            {
                "Entry": "PSIG",
                "Reviewed": "reviewed",
                "Entry Name": "SIGNAL_ONLY_HUMAN",
                "Gene Names (primary)": "SIG",
                "Signal peptide": "SIGNAL 1..25",
                "Transmembrane": "",
                "Subcellular location [CC]": "",
                "Keywords": "Signal",
                "Gene Ontology (cellular component)": "",
            },
            {
                "Entry": "PUNR",
                "Reviewed": "unreviewed",
                "Entry Name": "UNREVIEWED_HUMAN",
                "Gene Names (primary)": "UNR",
                "Signal peptide": "SIGNAL 1..20",
                "Transmembrane": "",
                "Subcellular location [CC]": "SUBCELLULAR LOCATION: Secreted.",
                "Keywords": "Secreted",
                "Gene Ontology (cellular component)": "extracellular region [GO:0005576]",
            },
        ]
    )


def test_reviewed_uniprot_parser_preserves_explicit_positive_negative_and_unknown():
    module = _module()
    labels, summary = module.prepare_localization_labels(_targets(), _uniprot_table())
    indexed = labels.set_index("uniprot_accession")

    assert indexed.loc["PSEC", "secreted_label"] == 1
    assert indexed.loc["PSEC", "membrane_label"] == 0
    assert indexed.loc["PMEM", "secreted_label"] == 0
    assert indexed.loc["PMEM", "membrane_label"] == 1
    assert indexed.loc["PNUC", "secreted_label"] == 0
    assert indexed.loc["PNUC", "membrane_label"] == 0
    assert pd.isna(indexed.loc["PSIG", "secreted_label"])
    assert pd.isna(indexed.loc["PSIG", "membrane_label"])
    assert pd.isna(indexed.loc["PUNR", "secreted_label"])
    assert pd.isna(indexed.loc["PMISS", "secreted_label"])
    assert indexed.loc["PMISS", "uniprot_match_status"] == "no_reviewed_uniprot_match"
    assert indexed.loc["PSEC", "secreted_evidence_source"] == "UniProtKB_reviewed"
    assert indexed.loc["PMEM", "membrane_evidence_code"] == "explicit_cell_surface_localization:plasma membrane"
    assert indexed.loc["PMISS", "secreted_evidence_source"] == ""
    assert summary["absence_as_negative"] is False
    assert summary["tasks"]["secreted"] == {"n_positive": 1, "n_negative": 2, "n_unknown": 3}
    assert summary["tasks"]["membrane"] == {"n_positive": 1, "n_negative": 2, "n_unknown": 3}


def test_signal_peptide_or_missing_annotation_alone_never_becomes_negative():
    module = _module()
    signal_only = module.classify_localization_evidence(
        signal_peptide="SIGNAL 1..20",
        transmembrane="",
        subcellular_location="",
        keywords="",
        go_cellular_component="",
    )
    no_annotation = module.classify_localization_evidence(
        signal_peptide="",
        transmembrane="",
        subcellular_location="",
        keywords="",
        go_cellular_component="",
    )
    transmembrane_only = module.classify_localization_evidence(
        signal_peptide="",
        transmembrane="TRANSMEM 20..40",
        subcellular_location="",
        keywords="Transmembrane",
        go_cellular_component="",
    )
    er_membrane = module.classify_localization_evidence(
        signal_peptide="",
        transmembrane="TRANSMEM 20..40",
        subcellular_location="SUBCELLULAR LOCATION: Endoplasmic reticulum membrane.",
        keywords="Transmembrane",
        go_cellular_component="endoplasmic reticulum membrane [GO:0005789]",
    )
    assert pd.isna(signal_only["secreted_label"])
    assert pd.isna(signal_only["membrane_label"])
    assert pd.isna(no_annotation["secreted_label"])
    assert pd.isna(no_annotation["membrane_label"])
    assert pd.isna(transmembrane_only["secreted_label"])
    assert pd.isna(transmembrane_only["membrane_label"])
    assert er_membrane["secreted_label"] == 0
    assert er_membrane["membrane_label"] == 0


def test_reviewed_fetch_is_mocked_batched_and_cache_reused(tmp_path):
    module = _module()
    cache = tmp_path / "uniprot_reviewed.tsv"
    calls = []

    def fake_fetcher(url, params):
        calls.append((url, dict(params)))
        accession = "P1" if "P1" in params["query"] else "P2"
        return (
            "Entry\tReviewed\tSignal peptide\tTransmembrane\tSubcellular location [CC]\tKeywords\tGene Ontology (cellular component)\n"
            f"{accession}\treviewed\t\t\tSUBCELLULAR LOCATION: Nucleus.\tNucleus\tnucleus [GO:0005634]\n"
        )

    first = module.fetch_reviewed_uniprot_tsv(
        ["P2", "P1"],
        cache,
        batch_size=1,
        fetcher=fake_fetcher,
    )
    assert cache.is_file()
    assert len(calls) == 2
    assert set(first["Entry"]) == {"P1", "P2"}
    assert all(call[0] == module.UNIPROT_SEARCH_URL for call in calls)
    assert all("reviewed:true" in call[1]["query"] for call in calls)
    assert all(call[1]["format"] == "tsv" for call in calls)
    assert "cc_subcellular_location" in calls[0][1]["fields"]

    def should_not_fetch(url, params):
        raise AssertionError("existing cache should be reused")

    second = module.fetch_reviewed_uniprot_tsv(
        ["P1", "P2"],
        cache,
        fetcher=should_not_fetch,
    )
    pd.testing.assert_frame_equal(first, second)


def test_prepared_uniprot_labels_are_accepted_by_independent_trainer():
    helper = _module()
    trainer = _trainer_module()
    labels, _ = helper.prepare_localization_labels(_targets(), _uniprot_table())
    embeddings = labels[["species", "gene_id"]].copy()
    embeddings["embedding"] = [
        np.asarray([float(index), 1.0, 0.5], dtype=np.float32) for index in range(len(embeddings))
    ]
    families = labels[["species", "gene_id"]].copy()
    families["family_id"] = [f"family_{index}" for index in range(len(families))]
    prepared, audit = trainer.prepare_localization_inputs(
        labels,
        embeddings,
        family_table=families,
    )
    assert len(prepared) == len(labels)
    assert audit["localization_labels_independent"] is True
    assert audit["lr_endpoint_labels_used"] is False
    assert audit["labels"]["secreted"]["n_unknown_excluded"] == 3


def _bulk_uniprot_human():
    rows = [
        ("S1", "SEQGENE", "MAAA", "SUBCELLULAR LOCATION: Secreted.", "", "Secreted"),
        ("G1", "GENEMATCH", "MCCC", "SUBCELLULAR LOCATION: Plasma membrane.", "TRANSMEM 2..4", "Transmembrane"),
        ("D1", "DUP1", "MDUP", "SUBCELLULAR LOCATION: Nucleus.", "", "Nucleus"),
        ("D2", "DUP2", "MDUP", "SUBCELLULAR LOCATION: Cytoplasm.", "", "Cytoplasm"),
        ("A1", "AMBIG", "MONE", "SUBCELLULAR LOCATION: Nucleus.", "", "Nucleus"),
        ("A2", "AMBIG", "MTWO", "SUBCELLULAR LOCATION: Cytoplasm.", "", "Cytoplasm"),
    ]
    return pd.DataFrame(
        [
            {
                "Entry": accession,
                "Reviewed": "reviewed",
                "Gene Names (primary)": gene,
                "Sequence": sequence,
                "Signal peptide": "",
                "Transmembrane": transmembrane,
                "Subcellular location [CC]": location,
                "Keywords": keywords,
                "Gene Ontology (cellular component)": "",
            }
            for accession, gene, sequence, location, transmembrane, keywords in rows
        ]
    )


def test_bulk_mapping_prefers_unique_exact_sequence_then_unique_primary_gene():
    module = _module()
    targets = pd.DataFrame(
        [
            {"species": "human", "gene_id": "WRONG_GENE", "protein_sequence": " m a a a *"},
            {"species": "human", "gene_id": "GENEMATCH", "protein_sequence": "MNO_MATCH"},
            {"species": "human", "gene_id": "ANY", "protein_sequence": "MDUP"},
            {"species": "human", "gene_id": "AMBIG", "protein_sequence": "MNO_MATCH"},
            {"species": "human", "gene_id": "NONE", "protein_sequence": "MISSING"},
        ]
    )
    labels, summary = module.prepare_bulk_localization_labels(
        targets,
        {"human": _bulk_uniprot_human()},
    )
    indexed = labels.set_index("gene_id")

    assert indexed.loc["WRONG_GENE", "uniprot_accession"] == "S1"
    assert indexed.loc["WRONG_GENE", "uniprot_match_method"] == "sequence_exact"
    assert indexed.loc["WRONG_GENE", "uniprot_mapping_status"] == "matched_sequence_exact"
    assert indexed.loc["WRONG_GENE", "secreted_label"] == 1
    assert len(indexed.loc["WRONG_GENE", "target_sequence_sha256"]) == 64

    assert indexed.loc["GENEMATCH", "uniprot_accession"] == "G1"
    assert indexed.loc["GENEMATCH", "uniprot_match_method"] == "primary_gene_unique"
    assert indexed.loc["GENEMATCH", "membrane_label"] == 1

    assert indexed.loc["ANY", "uniprot_mapping_status"] == "ambiguous_exact_sequence"
    assert indexed.loc["ANY", "uniprot_candidate_accessions"] == "D1;D2"
    assert indexed.loc["ANY", "uniprot_candidate_count"] == 2
    assert pd.isna(indexed.loc["ANY", "secreted_label"])
    assert pd.isna(indexed.loc["ANY", "membrane_label"])

    assert indexed.loc["AMBIG", "uniprot_mapping_status"] == "ambiguous_primary_gene"
    assert indexed.loc["AMBIG", "uniprot_candidate_accessions"] == "A1;A2"
    assert pd.isna(indexed.loc["AMBIG", "secreted_label"])
    assert indexed.loc["NONE", "uniprot_mapping_status"] == "no_sequence_or_unique_primary_gene_match"
    assert pd.isna(indexed.loc["NONE", "membrane_label"])
    assert summary["mapping"]["ambiguous_matches_are_unknown"] is True
    assert summary["mapping"]["mapping_priority"] == [
        "full_sequence_exact_unique",
        "reviewed_primary_gene_unique",
    ]


def test_bulk_mapping_is_species_scoped():
    module = _module()
    human = _bulk_uniprot_human()
    mouse = pd.DataFrame(
        [
            {
                "Entry": "MOUSE1",
                "Reviewed": "reviewed",
                "Gene Names (primary)": "GENEMATCH",
                "Sequence": "MMOUSE",
                "Signal peptide": "",
                "Transmembrane": "",
                "Subcellular location [CC]": "SUBCELLULAR LOCATION: Nucleus.",
                "Keywords": "Nucleus",
                "Gene Ontology (cellular component)": "",
            }
        ]
    )
    targets = pd.DataFrame(
        [
            {"species": "human", "gene_id": "GENEMATCH", "protein_sequence": "MISMATCH"},
            {"species": "mouse", "gene_id": "GENEMATCH", "protein_sequence": "MISMATCH"},
        ]
    )
    resolved, _ = module.resolve_targets_against_organism_caches(
        targets,
        {"human": human, "mouse": mouse},
    )
    indexed = resolved.set_index("species")
    assert indexed.loc["human", "uniprot_accession"] == "G1"
    assert indexed.loc["mouse", "uniprot_accession"] == "MOUSE1"


def test_reviewed_organism_bulk_fetch_is_mocked_and_cached_per_taxon(tmp_path):
    module = _module()
    calls = []

    def fake_fetcher(url, params):
        calls.append((url, dict(params)))
        taxon = "9606" if "9606" in params["query"] else "10090"
        accession = "H1" if taxon == "9606" else "M1"
        gene = "HGENE" if taxon == "9606" else "MGENE"
        return (
            "Entry\tReviewed\tGene Names (primary)\tSequence\tSignal peptide\tTransmembrane\tSubcellular location [CC]\tKeywords\tGene Ontology (cellular component)\n"
            f"{accession}\treviewed\t{gene}\tMAAA\t\t\tSUBCELLULAR LOCATION: Nucleus.\tNucleus\t\n"
        )

    mapping = module.parse_species_taxon(["human=9606", "mouse=10090"])
    first = module.fetch_reviewed_organism_caches(mapping, tmp_path, fetcher=fake_fetcher)
    assert set(first) == {"human", "mouse"}
    assert len(calls) == 2
    assert all(url == module.UNIPROT_STREAM_URL for url, _ in calls)
    assert {params["query"] for _, params in calls} == {
        "reviewed:true AND organism_id:9606",
        "reviewed:true AND organism_id:10090",
    }
    assert all("sequence" in params["fields"] for _, params in calls)
    assert module.organism_cache_path(tmp_path, "human", "9606").is_file()
    assert module.organism_cache_path(tmp_path, "mouse", "10090").is_file()

    def should_not_fetch(url, params):
        raise AssertionError("organism cache should be reused")

    second = module.fetch_reviewed_organism_caches(mapping, tmp_path, fetcher=should_not_fetch)
    pd.testing.assert_frame_equal(first["human"], second["human"])
    pd.testing.assert_frame_equal(first["mouse"], second["mouse"])
