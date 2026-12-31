"""Bridge tests: metric scoring -> native CCC without double counting."""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from pyccc.analysis import CCCResult, compute_communication
from pyccc.lr_metric import PairMetricConfig, ProteinPairRanker
from pyccc.lr_metric_workflow import (
    compute_metric_communication,
    score_metric_candidates,
)


def _toy_embeddings(seed=0):
    rng = np.random.default_rng(seed)
    genes = ["L1", "R1", "L2", "R2"]
    return pd.DataFrame(
        {
            "species": ["sp"] * len(genes),
            "gene_id": genes,
            "embedding": [rng.normal(size=8).astype(np.float32) for _ in genes],
        }
    )


def _toy_training_pairs():
    return pd.DataFrame(
        {
            "species": ["sp"] * 8,
            "ligand_gene": ["L1", "L1", "L2", "L2", "L1", "L2", "L1", "L2"],
            "receptor_gene": ["R1", "R2", "R1", "R2", "R1", "R1", "R2", "R2"],
            "label": [1, 1, 1, 1, 0, 0, 0, 0],
        }
    )


def _fit_tree(**overrides):
    cfg = dict(architecture="tree", trees=10, pca_components=4, seed=0)
    cfg.update(overrides)
    model = ProteinPairRanker(PairMetricConfig(**cfg))
    model.fit(_toy_training_pairs(), _toy_embeddings())
    return model


def _toy_adata():
    x = np.array(
        [
            [4.0, 0.0, 4.0, 0.0],
            [4.0, 0.0, 4.0, 0.0],
            [0.0, 4.0, 0.0, 4.0],
            [0.0, 4.0, 0.0, 4.0],
        ]
    )
    return AnnData(
        x,
        obs=pd.DataFrame({"cell_type": ["A", "A", "B", "B"]}),
        var=pd.DataFrame(index=["L1", "R1", "L2", "R2"]),
    )


@pytest.mark.predict
def test_score_tree_row_order_alias_and_object_vs_path(tmp_path):
    pytest.importorskip("lightgbm")
    model = _fit_tree()
    path = tmp_path / "tree_ranker.joblib"
    model.save(path)

    # Input uses CCC aliases without pathway; order is L2 first on purpose.
    candidates = pd.DataFrame(
        {
            "ligand": ["L2", "L1"],
            "receptor": ["R2", "R1"],
            "note": ["second_gene", "first_gene"],
        }
    )
    via_object = score_metric_candidates(
        candidates, _toy_embeddings(), model=model, species="sp"
    )
    via_path = score_metric_candidates(
        candidates, _toy_embeddings(), model=path, species="sp"
    )

    for scored in (via_object, via_path):
        assert list(scored["ligand"]) == ["L2", "L1"]
        assert list(scored["receptor"]) == ["R2", "R1"]
        assert list(scored["pathway"]) == ["MLP candidate", "MLP candidate"]
        assert list(scored["note"]) == ["second_gene", "first_gene"]
        assert {"model_score", "direction_score", "model_name", "feature_encoder"}.issubset(
            scored.columns
        )
        assert np.isfinite(scored["model_score"].to_numpy()).all()
        assert scored["model_name"].astype(str).str.len().gt(0).all()
        assert scored["feature_encoder"].astype(str).str.len().gt(0).all()
        # Gene-level identities are materialized for traceability.
        assert list(scored["ligand_gene"]) == ["L2", "L1"]
        assert list(scored["species"]) == ["sp", "sp"]
    # Passing the loaded object avoids a second load and matches path scores.
    np.testing.assert_allclose(
        via_object["model_score"].to_numpy(),
        via_path["model_score"].to_numpy(),
        rtol=1e-6,
        atol=1e-8,
    )


def test_score_nan_direction_is_legal_for_unsupervised_head():
    pytest.importorskip("torch")
    pairs, embeddings = _toy_training_pairs(), _toy_embeddings()
    model = ProteinPairRanker(
        PairMetricConfig(
            architecture="mlp", hidden_dim=8, epochs=2, direction_weight=0.0, seed=0
        )
    )
    model.fit(pairs, embeddings, device="cpu")
    candidates = pd.DataFrame(
        {
            "species": ["sp", "sp"],
            "ligand_gene": ["L1", "L2"],
            "receptor_gene": ["R1", "R2"],
        }
    )
    scored = score_metric_candidates(candidates, embeddings, model=model, device="cpu")
    assert np.isfinite(scored["model_score"].to_numpy()).all()
    assert scored["direction_score"].isna().all()


@pytest.mark.predict
def test_missing_species_ambiguity_is_explicit():
    pytest.importorskip("lightgbm")
    model = _fit_tree()
    embeddings = _toy_embeddings()
    no_species = pd.DataFrame({"ligand": ["L1"], "receptor": ["R1"]})
    with pytest.raises(ValueError, match="species"):
        score_metric_candidates(no_species, embeddings, model=model)
    # Explicit fill resolves the ambiguity.
    filled = score_metric_candidates(no_species, embeddings, model=model, species="sp")
    assert list(filled["species"]) == ["sp"]

    partial = pd.DataFrame(
        {"species": ["sp", None], "ligand_gene": ["L1", "L2"], "receptor_gene": ["R1", "R2"]}
    )
    with pytest.raises(ValueError, match="species"):
        score_metric_candidates(partial, embeddings, model=model)
    refilled = score_metric_candidates(partial, embeddings, model=model, species="sp")
    assert list(refilled["species"]) == ["sp", "sp"]

    # Species/gene identities must match the embedding table exactly.
    bad_gene = pd.DataFrame(
        {"species": ["sp"], "ligand_gene": ["NOT_A_GENE"], "receptor_gene": ["R1"]}
    )
    with pytest.raises(ValueError, match="embedding"):
        score_metric_candidates(bad_gene, embeddings, model=model)


def test_metric_communication_applies_prior_exactly_once():
    adata = _toy_adata()
    scored = pd.DataFrame(
        {
            "ligand": ["L1", "L2"],
            "receptor": ["R1", "R2"],
            "pathway": ["MLP candidate", "MLP candidate"],
            "model_score": [0.2, 0.8],
        }
    )
    result = compute_metric_communication(
        adata, "cell_type", scored, min_pct=0.0, aggregate="mean"
    )
    assert isinstance(result, CCCResult)
    edges = result.interactions.query("source == 'A' and target == 'B'").set_index("ligand")
    assert {"expression_score", "lr_prior_score", "communication_score"}.issubset(edges.columns)
    # Single multiplication, no double counting.
    np.testing.assert_allclose(
        edges["prob"].to_numpy(), edges["communication_score"].to_numpy(), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        edges["communication_score"].to_numpy(),
        (edges["expression_score"] * edges["lr_prior_score"]).to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    assert edges.loc["L2", "communication_score"] == pytest.approx(
        4 * edges.loc["L1", "communication_score"]
    )
    # Expression evidence is unchanged by the prior: matches native expression-only run.
    native = compute_communication(
        adata,
        "cell_type",
        scored[["ligand", "receptor", "pathway"]],
        min_pct=0.0,
        aggregate="mean",
    )
    native_edges = native.interactions.query("source == 'A' and target == 'B'").set_index("ligand")
    for ligand in ("L1", "L2"):
        assert edges.loc[ligand, "expression_score"] == pytest.approx(
            native_edges.loc[ligand, "prob"]
        )
    # Untested rank scores must not fabricate p-values (native n_permutations=0 is NaN).
    assert result.interactions["pvalue"].isna().all()
    assert result.interactions["qvalue"].isna().all()
    assert set(result.interactions["inference_status"]) == {"score_only"}
    assert result.metadata["metric_lr_score_column"] == "model_score"
    assert "rank" in result.metadata["metric_score_semantics"]
    assert result.metadata["score_semantics"] == "expression_times_lr_prior"


@pytest.mark.predict
def test_metric_communication_topn_dedup_save_load_and_reject(tmp_path):
    pytest.importorskip("lightgbm")
    adata = _toy_adata()
    model = _fit_tree()
    candidates = pd.DataFrame(
        {
            "species": ["sp", "sp", "sp"],
            "ligand_gene": ["L1", "L2", "L1"],
            "receptor_gene": ["R1", "R2", "R1"],
            "pathway": ["MLP candidate"] * 3,
        }
    )
    scored = score_metric_candidates(candidates, _toy_embeddings(), model=model)
    # Force distinct ranks plus a duplicate identity; highest must win.
    scored["model_score"] = [0.2, 0.9, 0.5]
    top1 = compute_metric_communication(
        adata, "cell_type", scored, max_pairs=1, min_pct=0.0, aggregate="mean"
    )
    kept = top1.interactions[["ligand", "receptor"]].drop_duplicates()
    assert len(kept) == 1
    assert kept.iloc[0]["ligand"] == "L2"
    assert top1.metadata["metric_selection"]["max_pairs"] == 1

    full = compute_metric_communication(
        adata, "cell_type", scored, min_pct=0.0, aggregate="mean"
    )
    # Duplicate (L1,R1) identity is deduplicated to the max model_score (0.5).
    dup_scores = full.interactions.query("ligand == 'L1' and receptor == 'R1'")[
        "lr_prior_score"
    ].unique()
    assert len(dup_scores) == 1
    assert dup_scores[0] == pytest.approx(0.5)

    archive = tmp_path / "metric_result.pyccc"
    full.to_file(archive)
    restored = CCCResult.from_file(archive)
    pd.testing.assert_frame_equal(
        restored.interactions, full.interactions, check_dtype=False
    )
    assert restored.metadata["metric_model_name"] == full.metadata["metric_model_name"]

    with pytest.raises(ValueError, match="lr_score_column"):
        compute_metric_communication(
            adata,
            "cell_type",
            scored,
            min_pct=0.0,
            aggregate="mean",
            lr_score_column="model_score",
        )
