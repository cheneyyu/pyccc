import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

import pyccc as pc
from pyccc.lr_prediction import _validate_dbfree_prediction_stack


def test_dbfree_toy_prediction_runs_through_compute_communication(tmp_path):
    fasta = tmp_path / "proteins.fa"
    fasta.write_text(
        ">pL gene=L1\nMCCCCCC\n"
        ">pR gene=R1\nMAVVVVVVVVVVVVV\n"
        ">pX gene=X1\nMAAAAA\n"
        ">pY gene=Y1\nMYYYYY\n",
        encoding="utf-8",
    )
    adata = AnnData(
        np.array([[4, 0, 1, 2], [5, 0, 1, 2], [0, 3, 1, 2], [0, 4, 1, 2]], dtype=float),
        obs=pd.DataFrame({"cell_type": ["A", "A", "B", "B"]}, index=[f"c{i}" for i in range(4)]),
        var=pd.DataFrame({"gene_id": ["L1", "R1", "X1", "EONLY"]}, index=["L1", "R1", "X1", "EONLY"]),
    )

    predicted = pc.predict_lr_dbfree(
        adata,
        protein_fasta=fasta,
        gene_id_key="gene_id",
        species_name="toy",
        model="heuristic",
        role_model="heuristic",
        embedding_backend="hash",
        allow_fixture_models=True,
        density_prior=1.0,
        min_score=0.0,
        max_pairs=3,
        max_pairs_per_ligand=1,
        max_pairs_per_receptor=1,
        allow_low_score_density_fill=True,
        expression_min_fraction=0.0,
    )
    result = pc.compute_communication(adata, "cell_type", predicted, gene_symbols_key="gene_id", min_pct=0.0, score_method="cellchat")

    assert not predicted.interactions.empty
    assert {"model_score", "density_rank", "evidence_type", "warning", "nearest_reference_ligand"}.issubset(predicted.interactions.columns)
    assert {"ligand_secreted_like_score", "receptor_membrane_like_score"}.issubset(predicted.interactions.columns)
    warnings = ";".join(predicted.interactions["warning"].astype(str))
    assert "heuristic_pair_ranker" in warnings
    assert "heuristic_role_model" in warnings
    assert "hash_embedding_backend" in warnings
    assert "unmatched_expression_genes" in warnings
    assert "unmatched_protein_genes" in warnings
    assert "prediction_summary" in predicted.metadata
    assert "scored_pairs" not in predicted.metadata
    assert "candidate_generation" in predicted.metadata
    assert "gene_match" in predicted.metadata
    assert predicted.metadata["gene_match_summary"] == {
        "n_expression_genes": 4,
        "n_protein_genes": 4,
        "n_matched_genes": 3,
        "n_expression_only_genes": 1,
        "n_protein_only_genes": 1,
    }
    assert predicted.metadata["dbfree_model_stack"]["allow_fixture_models"]
    assert predicted.metadata["dbfree_model_stack"]["embedding_backend"] == "hash"
    assert "esmc300m" in pc.DBFREE_STACK_NAME
    assert "role_classifiers" in pc.DBFREE_STACK_NAME
    assert "pair_ranker" in pc.DBFREE_STACK_NAME
    assert "clade_density" in pc.DBFREE_STACK_NAME
    summary = predicted.metadata["prediction_summary"]
    assert summary.loc[0, "model_stack"] == pc.DBFREE_STACK_NAME
    assert "heuristic_role_model" in str(summary.loc[0, "warning"])
    assert summary.loc[0, "n_matched_genes"] == 3
    assert summary.loc[0, "n_expression_only_genes"] == 1
    assert summary.loc[0, "n_protein_only_genes"] == 1
    assert summary.loc[0, "min_score"] == 0.0
    assert summary.loc[0, "max_pairs_per_ligand"] == 1
    assert summary.loc[0, "max_pairs_per_receptor"] == 1
    assert bool(summary.loc[0, "allow_low_score_density_fill"])
    assert not result.interactions.empty


def test_dbfree_prediction_can_read_protein_sequences_from_var():
    adata = AnnData(
        np.array([[4, 0, 1, 2], [5, 0, 1, 2], [0, 3, 1, 2], [0, 4, 1, 2]], dtype=float),
        obs=pd.DataFrame({"cell_type": ["A", "A", "B", "B"]}, index=[f"c{i}" for i in range(4)]),
        var=pd.DataFrame(
            {
                "gene_id": ["L1", "R1", "X1", "EONLY"],
                "aa": ["MCCCCCC", "MAVVVVVVVVVVVVV", "MAAAAA", ""],
                "protein_id": ["pL", "pR", "pX", ""],
            },
            index=["L1", "R1", "X1", "EONLY"],
        ),
    )

    predicted = pc.predict_lr_dbfree(
        adata,
        protein_sequence_key="aa",
        protein_id_key="protein_id",
        gene_id_key="gene_id",
        species_name="toy",
        model="heuristic",
        role_model="heuristic",
        embedding_backend="hash",
        allow_fixture_models=True,
        density_prior=1.0,
        min_score=0.0,
        max_pairs=3,
        max_pairs_per_ligand=1,
        max_pairs_per_receptor=1,
        allow_low_score_density_fill=True,
        expression_min_fraction=0.0,
    )

    proteins = predicted.metadata["proteins"]
    assert set(proteins["gene_id"]) == {"L1", "R1", "X1"}
    assert predicted.metadata["dbfree_model_stack"]["sequence_source"] == "adata.var:aa"
    assert predicted.metadata["gene_match_summary"]["n_expression_only_genes"] == 1
    assert predicted.metadata["prediction_summary"].loc[0, "sequence_source"] == "adata.var:aa"
    assert not predicted.interactions.empty


def test_dbfree_prediction_can_translate_cds_sequences_from_var():
    adata = AnnData(
        np.array([[4, 0, 1], [5, 0, 1], [0, 3, 1], [0, 4, 1]], dtype=float),
        obs=pd.DataFrame({"cell_type": ["A", "A", "B", "B"]}, index=[f"c{i}" for i in range(4)]),
        var=pd.DataFrame(
            {
                "gene_id": ["L1", "R1", "X1"],
                "cds": [
                    "ATGTGCTGCTGCTGCTGCTAA",
                    "ATGGCGGTGGTGGTGGTGTAA",
                    "ATGGCGGCGGCGTAA",
                ],
            },
            index=["L1", "R1", "X1"],
        ),
    )

    predicted = pc.predict_lr_dbfree(
        adata,
        cds_sequence_key="cds",
        gene_id_key="gene_id",
        species_name="toy",
        model="heuristic",
        role_model="heuristic",
        embedding_backend="hash",
        allow_fixture_models=True,
        density_prior=1.0,
        min_score=0.0,
        max_pairs=3,
        max_pairs_per_ligand=1,
        max_pairs_per_receptor=1,
        allow_low_score_density_fill=True,
        expression_min_fraction=0.0,
    )

    proteins = predicted.metadata["proteins"]
    assert set(proteins["gene_id"]) == {"L1", "R1", "X1"}
    assert proteins["protein_sequence"].str.startswith("M").all()
    assert (proteins["cds_length"] > 0).all()
    assert predicted.metadata["dbfree_model_stack"]["sequence_source"] == "adata.var:cds"
    assert not predicted.interactions.empty


def test_dbfree_communication_shortcut_reads_cds_from_var():
    adata = AnnData(
        np.array([[4, 0], [5, 0], [0, 3], [0, 4]], dtype=float),
        obs=pd.DataFrame({"cell_type": ["A", "A", "B", "B"]}, index=[f"c{i}" for i in range(4)]),
        var=pd.DataFrame(
            {
                "gene_id": ["L1", "R1"],
                "cds": [
                    "ATGTGCTGCTGCTGCTGCTAA",
                    "ATGGCGGTGGTGGTGGTGTAA",
                ],
            },
            index=["ligand_row", "receptor_row"],
        ),
    )

    result, predicted = pc.compute_dbfree_communication(
        adata,
        groupby="cell_type",
        cds_sequence_key="cds",
        gene_id_key="gene_id",
        species_name="toy",
        model="heuristic",
        role_model=None,
        ligand_candidates=["L1"],
        receptor_candidates=["R1"],
        embedding_backend="hash",
        allow_fixture_models=True,
        density_prior=1.0,
        min_score=0.0,
        max_pairs=1,
        allow_low_score_density_fill=True,
        expression_min_fraction=0.0,
        min_pct=0.0,
        return_lr_table=True,
    )

    assert not predicted.interactions.empty
    assert not result.interactions.empty
    assert result.metadata["dbfree_lr_table"] is predicted
    assert result.metadata["dbfree_model_stack"]["sequence_source"] == "adata.var:cds"
    assert result.metadata["dbfree_prediction_summary"].loc[0, "sequence_source"] == "adata.var:cds"


def test_dbfree_production_stack_rejects_implicit_fixture_models(tmp_path):
    fasta = tmp_path / "proteins.fa"
    fasta.write_text(">pL gene=L1\nMCCCCCC\n>pR gene=R1\nMAVVVVV\n", encoding="utf-8")
    adata = AnnData(
        np.ones((2, 2), dtype=float),
        obs=pd.DataFrame({"cell_type": ["A", "B"]}, index=["c1", "c2"]),
        var=pd.DataFrame({"gene_id": ["L1", "R1"]}, index=["L1", "R1"]),
    )

    try:
        pc.predict_lr_dbfree(
            adata,
            protein_fasta=fasta,
            gene_id_key="gene_id",
            model="heuristic",
            role_model="heuristic",
            embedding_backend="hash",
            density_prior=1.0,
        )
    except ValueError as exc:
        message = str(exc)
    else:  # pragma: no cover
        raise AssertionError("fixture DB-free stack should require explicit opt-in")

    assert "ESMC-300M embeddings" in message
    assert "LightGBM protein role classifiers" in message
    assert "LightGBM pair ranker" in message
    assert "clade-aware density" in message
    assert "allow_fixture_models=True" in message


def test_bundled_animal_v1_stack_is_production_gated_by_clade():
    status = _validate_dbfree_prediction_stack(
        model=pc.DEFAULT_DBFREE_PAIR_MODEL,
        role_model=pc.DEFAULT_DBFREE_ROLE_MODEL,
        role_model_bypassed=False,
        density_prior="auto",
        species_hint="animal",
        embedding_backend="auto",
        embedding_model_name=pc.ESMC_300M_MODEL_NAME,
        allow_fixture_models=False,
    )
    assert status == {
        "resolved_clade": "animal",
        "supported_clades": ["animal"],
        "density_match_mode": "clade_exact",
        "embedding_model_weight_sha256": "323dff9fbf3fef297a74f4f18b6528e6f2e599b0bcf72b6927516804015becea",
    }

    for unsupported in ("unknown", "plant"):
        with pytest.raises(ValueError, match="supported clade|does not support"):
            _validate_dbfree_prediction_stack(
                model=pc.DEFAULT_DBFREE_PAIR_MODEL,
                role_model=pc.DEFAULT_DBFREE_ROLE_MODEL,
                role_model_bypassed=False,
                density_prior="auto",
                species_hint=unsupported,
                embedding_backend="auto",
                embedding_model_name=pc.ESMC_300M_MODEL_NAME,
                allow_fixture_models=False,
            )


def test_dbfree_production_stack_rejects_legacy_or_endpoint_proxy_artifacts(tmp_path):
    role_dir = tmp_path / "role"
    pair_dir = tmp_path / "pair"
    role_dir.mkdir()
    pair_dir.mkdir()
    (role_dir / "role_model.joblib").write_bytes(b"fixture")
    (pair_dir / "lr_link_model.joblib").write_bytes(b"fixture")
    (pair_dir / "density_prior.tsv").write_text("clade\tdensity_prior\nanimal\t0.01\n", encoding="utf-8")
    (role_dir / "model_card.json").write_text(
        '{"artifact_status":"legacy_retraining_required","quality_gate_passed":false,'
        '"classifier":"lightgbm","localization_labels_independent":false,'
        '"role_label_source":"lr_endpoint_proxy"}',
        encoding="utf-8",
    )
    (pair_dir / "model_card.json").write_text(
        '{"artifact_status":"legacy_retraining_required","quality_gate_passed":false,"model_type":"lightgbm"}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as error:
        _validate_dbfree_prediction_stack(
            model=pair_dir,
            role_model=role_dir,
            role_model_bypassed=False,
            density_prior="auto",
            species_hint="animal",
            embedding_backend="auto",
            embedding_model_name=pc.ESMC_300M_MODEL_NAME,
            allow_fixture_models=False,
        )

    message = str(error.value)
    assert "artifact_status=validated" in message
    assert "independent localization labels" in message
    assert "pass every required quality gate" in message


def test_dbfree_production_stack_accepts_only_release_gated_v1_cards(tmp_path):
    role_dir = tmp_path / "role"
    pair_dir = tmp_path / "pair"
    role_dir.mkdir()
    pair_dir.mkdir()
    (role_dir / "role_model.joblib").write_bytes(b"fixture")
    (pair_dir / "lr_link_model.joblib").write_bytes(b"fixture")
    (pair_dir / "density_prior.tsv").write_text("clade\tdensity_prior\nanimal\t0.01\n", encoding="utf-8")
    (role_dir / "model_card.json").write_text(
        '{"artifact_status":"validated","quality_gate_passed":true,'
        '"classifier":"lightgbm","localization_labels_independent":true,'
        '"role_label_source":"independent_localization_evidence",'
        '"supported_clades":["animal"],"out_of_domain_policy":"fail_closed",'
        '"embedding_model":{"model_revision":["snapshot-a"],'
        '"model_weight_sha256":["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]}}',
        encoding="utf-8",
    )
    (pair_dir / "model_card.json").write_text(
        '{"artifact_status":"validated","quality_gate_passed":true,"model_type":"lightgbm",'
        '"supported_clades":["animal"],"out_of_domain_policy":"fail_closed",'
        '"embedding_model":{"model_revision":["snapshot-a"],'
        '"model_weight_sha256":["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]}}',
        encoding="utf-8",
    )

    status = _validate_dbfree_prediction_stack(
        model=pair_dir,
        role_model=role_dir,
        role_model_bypassed=False,
        density_prior="auto",
        species_hint="animal",
        embedding_backend="auto",
        embedding_model_name=pc.ESMC_300M_MODEL_NAME,
        allow_fixture_models=False,
    )
    assert status == {
        "resolved_clade": "animal",
        "supported_clades": ["animal"],
        "density_match_mode": "clade_exact",
        "embedding_model_weight_sha256": "a" * 64,
    }

    for unsupported in ("", "unknown", "plant"):
        with pytest.raises(ValueError, match="supported clade|does not support"):
            _validate_dbfree_prediction_stack(
                model=pair_dir,
                role_model=role_dir,
                role_model_bypassed=False,
                density_prior="auto",
                species_hint=unsupported,
                embedding_backend="auto",
                embedding_model_name=pc.ESMC_300M_MODEL_NAME,
                allow_fixture_models=False,
            )

    with pytest.raises(ValueError, match="no exact row"):
        _validate_dbfree_prediction_stack(
            model=pair_dir,
            role_model=role_dir,
            role_model_bypassed=False,
            density_prior=pd.DataFrame({"clade": ["plant"], "density_prior": [0.01]}),
            species_hint="animal",
            embedding_backend="auto",
            embedding_model_name=pc.ESMC_300M_MODEL_NAME,
            allow_fixture_models=False,
        )


def test_dbfree_wrapper_can_bypass_role_model_with_explicit_candidates(tmp_path):
    fasta = tmp_path / "proteins.fa"
    fasta.write_text(">pL gene=L1\nMCCCCCC\n>pR gene=R1\nMAVVVVV\n>pX gene=X1\nMAAAAA\n", encoding="utf-8")
    adata = AnnData(
        np.array([[4, 0, 1], [5, 0, 1], [0, 3, 1], [0, 4, 1]], dtype=float),
        obs=pd.DataFrame({"cell_type": ["A", "A", "B", "B"]}, index=[f"c{i}" for i in range(4)]),
        var=pd.DataFrame({"gene_id": ["L1", "R1", "X1"]}, index=["L1", "R1", "X1"]),
    )

    predicted = pc.predict_lr_dbfree(
        adata,
        protein_fasta=fasta,
        gene_id_key="gene_id",
        model="heuristic",
        role_model=None,
        ligand_candidates=["L1"],
        receptor_candidates=["R1"],
        embedding_backend="hash",
        density_prior=1.0,
        min_score=0.0,
        max_pairs=1,
        allow_fixture_models=True,
        expression_min_fraction=0.0,
    )

    warnings = ";".join(predicted.interactions["warning"].astype(str))
    summary = predicted.metadata["prediction_summary"]
    assert predicted.interactions[["ligand", "receptor"]].iloc[0].tolist() == ["L1", "R1"]
    assert "explicit_candidate_role_bypass" in warnings
    assert predicted.metadata["dbfree_model_stack"]["role_model"] == "explicit_candidates"
    assert predicted.metadata["dbfree_model_stack"]["role_model_bypassed"]
    assert summary.loc[0, "role_model"] == "explicit_candidates"
    assert bool(summary.loc[0, "role_model_bypassed"])

    with pytest.raises(ValueError, match="requires both"):
        pc.predict_lr_dbfree(
            adata,
            protein_fasta=fasta,
            gene_id_key="gene_id",
            model="heuristic",
            role_model=None,
            ligand_candidates=["L1"],
            embedding_backend="hash",
            density_prior=1.0,
            allow_fixture_models=True,
        )
