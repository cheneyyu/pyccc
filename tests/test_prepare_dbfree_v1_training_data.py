import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


def _load_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_dbfree_v1_training_data.py"
    spec = importlib.util.spec_from_file_location("prepare_dbfree_v1_training_data", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


MODULE = _load_module()


def _resource_rows() -> pd.DataFrame:
    rows = []
    for index, resource in enumerate(("r1", "r2", "r3"), start=1):
        rows.extend(
            [
                {
                    "resource": resource,
                    "ligand_entity_id": "P00001",
                    "receptor_entity_id": "Q00001",
                    "ligand_gene": "LS",
                    "receptor_gene": "RS",
                },
                {
                    "resource": resource,
                    "ligand_entity_id": f"P0000{index + 1}",
                    "receptor_entity_id": f"Q0000{index + 1}",
                    "ligand_gene": f"L{index}",
                    "receptor_gene": f"R{index}",
                },
            ]
        )
    rows.extend(
        [
            {
                "resource": "r1",
                "ligand_entity_id": "P00001",
                "receptor_entity_id": "COMPLEX:Q00001_Q00002",
                "ligand_gene": "LS",
                "receptor_gene": "RS_RX",
            },
            {
                "resource": "r2",
                "ligand_entity_id": "CHEBI:1",
                "receptor_entity_id": "Q00001",
                "ligand_gene": "MOLECULE",
                "receptor_gene": "RS",
            },
            {
                "resource": "r3",
                "ligand_entity_id": "RNA:1",
                "receptor_entity_id": "Q00001",
                "ligand_gene": "RNA1",
                "receptor_gene": "RS",
            },
            {
                "resource": "r3",
                "ligand_entity_id": "P00009",
                "receptor_entity_id": "Q00009",
                "ligand_gene": "MISSING_L",
                "receptor_gene": "MISSING_R",
            },
        ]
    )
    return pd.DataFrame(rows)


def _proteins() -> pd.DataFrame:
    genes = ["LS", "RS", "L1", "R1", "L2", "R2", "L3", "R3"]
    return pd.DataFrame(
        {
            "species": ["human"] * len(genes),
            "gene_id": genes,
            "protein_id": [f"protein-{gene}" for gene in genes],
            "protein_sequence": [f"M{'A' * (index + 2)}" for index in range(len(genes))],
            "selected_isoform": [True] * len(genes),
            "valid_translation": [True] * len(genes),
        }
    )


def test_multiresource_builder_aggregates_evidence_and_audits_nonproteins():
    embeddings = pd.DataFrame(
        {
            "species": ["human", "human", "human", "human"],
            "gene_id": ["LS", "RS", "L1", "R1"],
        }
    )

    artifacts = MODULE.prepare_human_multiresource_training(
        _resource_rows(),
        _proteins(),
        resources=["r1", "r2", "r3"],
        embedding_keys=embeddings,
        min_exclusive_pairs_per_resource=1,
        max_missing_sequence_fraction=1.0,
    )

    interactions = artifacts.interactions
    assert interactions.shape[0] == 4
    shared = interactions.loc[
        interactions["ligand_gene"].eq("LS") & interactions["receptor_gene"].eq("RS")
    ].iloc[0]
    assert shared["support_resources"] == "r1;r2;r3"
    assert shared["support_count"] == 3
    assert shared["evidence_count"] == 3
    assert shared["ligand_entity_key"] == "human::LS"
    assert bool(shared["pair_embedding_available"])
    assert set(interactions["interaction_entity_class"]) == {"protein_pair"}
    assert not interactions["ligand_gene"].str.contains("MOLECULE|RNA1|MISSING", regex=True).any()

    reasons = artifacts.excluded["exclusion_reason"].value_counts().to_dict()
    assert reasons == {
        "excluded_complex_endpoint": 1,
        "excluded_small_molecule_endpoint": 1,
        "excluded_unresolved_nonprotein_endpoint": 1,
        "excluded_missing_both_sequences": 1,
    }
    assert artifacts.exclusive_pairs.shape[0] == 3
    assert set(artifacts.exclusive_pairs["held_out_resource"]) == {"r1", "r2", "r3"}
    assert artifacts.holdout_summary.set_index("resource")[
        "exclusive_sequence_resolved_pairs"
    ].to_dict() == {"r1": 1, "r2": 1, "r3": 1}
    assert artifacts.audit["resource_clade_perfectly_confounded"] is False
    assert artifacts.audit["quality_gate"]["passed"] is True


def test_multiresource_builder_requires_three_resources():
    with pytest.raises(MODULE.ScientificGateError, match="At least three"):
        MODULE.prepare_human_multiresource_training(
            _resource_rows(),
            _proteins(),
            resources=["r1", "r2"],
        )


def test_multiresource_builder_fails_without_exclusive_holdout_positives():
    rows = _resource_rows()
    rows = rows.loc[
        rows["ligand_gene"].eq("LS") & rows["receptor_gene"].eq("RS")
    ].copy()

    with pytest.raises(MODULE.ScientificGateError, match="exclusive held-out pairs"):
        MODULE.prepare_human_multiresource_training(
            rows,
            _proteins(),
            resources=["r1", "r2", "r3"],
            min_exclusive_pairs_per_resource=1,
        )


def test_multiresource_builder_rejects_ambiguous_human_isoforms():
    proteins = pd.concat(
        [
            _proteins(),
            pd.DataFrame(
                [
                    {
                        "species": "human",
                        "gene_id": "LS",
                        "protein_id": "other-LS",
                        "protein_sequence": "MCCCC",
                        "selected_isoform": True,
                        "valid_translation": True,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="ambiguous"):
        MODULE.prepare_human_multiresource_training(
            _resource_rows(),
            proteins,
            resources=["r1", "r2", "r3"],
            min_exclusive_pairs_per_resource=1,
            max_missing_sequence_fraction=1.0,
        )


def test_entity_classification_is_identifier_based():
    assert MODULE.classify_entity_id("P12345") == "protein"
    assert MODULE.classify_entity_id("A0A123ABC4") == "protein"
    assert MODULE.classify_entity_id("COMPLEX:P12345_Q12345") == "protein_complex"
    assert MODULE.classify_entity_id("CHEBI:123") == "small_molecule"
    assert MODULE.classify_entity_id("NOT_A_PROTEIN") == "unresolved_nonprotein"


def test_cli_writes_checksum_manifest_from_local_fixture(tmp_path):
    root = Path(__file__).resolve().parents[1]
    bundle = tmp_path / "omni_resource.csv"
    resource_rows = _resource_rows().loc[
        ~_resource_rows()["ligand_gene"].isin(["MOLECULE", "RNA1", "MISSING_L"])
    ].copy()
    resource_rows = resource_rows.rename(
        columns={
            "ligand_entity_id": "source",
            "receptor_entity_id": "target",
            "ligand_gene": "source_genesymbol",
            "receptor_gene": "target_genesymbol",
        }
    )
    resource_rows.to_csv(bundle, index=False)
    protein_path = tmp_path / "proteins.tsv"
    _proteins().to_csv(protein_path, sep="\t", index=False)
    output = tmp_path / "output"

    subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "prepare_dbfree_v1_training_data.py"),
            "--resource-bundle",
            str(bundle),
            "--resource",
            "r1",
            "--resource",
            "r2",
            "--resource",
            "r3",
            "--protein-table",
            str(protein_path),
            "--embedding-table",
            "",
            "--output-dir",
            str(output),
            "--min-exclusive-pairs-per-resource",
            "1",
        ],
        check=True,
        cwd=root,
    )

    manifest = json.loads(
        (output / "human_multiresource_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["input"]["liana_version"] == "external_bundle"
    assert manifest["audit"]["n_selected_resources"] == 3
    assert manifest["audit"]["quality_gate"]["passed"] is True
    for metadata in manifest["outputs"].values():
        path = output / metadata["path"]
        assert path.is_file()
        assert MODULE.sha256_file(path) == metadata["sha256"]


def test_canonical_resource_checksum_is_row_order_independent():
    frame = _resource_rows().iloc[:5].copy()
    assert MODULE.canonical_frame_sha256(frame) == MODULE.canonical_frame_sha256(
        frame.sample(frac=1.0, random_state=4)
    )
