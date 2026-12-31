"""Small inference and serialization checks for sequence-only pair heads."""

import numpy as np
import pandas as pd
import pytest

from pyccc.lr_metric import PairMetricConfig, ProteinPairRanker


def _toy_tables(n_genes=10, dim=8, n_pairs=60, seed=0):
    rng = np.random.default_rng(seed)
    genes = [f"G{i}" for i in range(n_genes)]
    embeddings = pd.DataFrame(
        {
            "species": ["sp"] * n_genes,
            "gene_id": genes,
            "embedding": [rng.normal(size=dim).astype(np.float32) for _ in genes],
        }
    )
    pairs = pd.DataFrame(
        {
            "species": ["sp"] * n_pairs,
            "ligand_gene": rng.choice(genes, n_pairs).tolist(),
            "receptor_gene": rng.choice(genes, n_pairs).tolist(),
            "label": [1] * (n_pairs // 2) + [0] * (n_pairs - n_pairs // 2),
        }
    )
    return pairs, embeddings


@pytest.mark.predict
def test_tree_fit_predict_save_load_roundtrip(tmp_path):
    pytest.importorskip("lightgbm")
    pairs, embeddings = _toy_tables()
    model = ProteinPairRanker(
        PairMetricConfig(architecture="tree", trees=10, seed=0)
    )
    model.fit(pairs, embeddings)
    before = model.predict(pairs, embeddings)
    assert {"model_score", "direction_score"}.issubset(before.columns)
    assert np.isfinite(before["model_score"].to_numpy()).all()

    path = tmp_path / "tree_ranker.joblib"
    model.save(path)
    reloaded = ProteinPairRanker.load(path)
    after = reloaded.predict(pairs, embeddings)

    np.testing.assert_allclose(after["model_score"].to_numpy(), before["model_score"].to_numpy(), rtol=1e-6, atol=1e-8)
    # direction may be NaN when direction_weight == 0; here it is trained, keep NaN-aware check
    np.testing.assert_allclose(
        after["direction_score"].fillna(-1).to_numpy(),
        before["direction_score"].fillna(-1).to_numpy(),
        rtol=1e-6,
        atol=1e-8,
    )


@pytest.mark.parametrize("architecture", ["bilinear", "mlp"])
def test_neural_row_order_and_batch_identity(tmp_path, architecture):
    pytest.importorskip("torch")
    pairs, embeddings = _toy_tables()
    model = ProteinPairRanker(
        PairMetricConfig(architecture=architecture, hidden_dim=8, epochs=2, seed=0)
    )
    model.fit(pairs, embeddings, device="cpu")
    base = model.predict(pairs, embeddings, device="cpu", batch_size=4096)
    path = tmp_path / "neural.joblib"
    model.save(path)
    model = ProteinPairRanker.load(path)

    keyed = pairs.reset_index(drop=True).copy()
    keyed["__row_id"] = np.arange(len(keyed))
    shuffled = keyed.sample(frac=1, random_state=1).reset_index(drop=True)
    rerun = model.predict(shuffled, embeddings, device="cpu", batch_size=3)

    aligned = rerun.sort_values("__row_id").reset_index(drop=True)
    # predict() preserves input row order; identity holds up to float tolerance.
    np.testing.assert_allclose(
        aligned["model_score"].to_numpy(),
        base["model_score"].to_numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(aligned.direction_score, base.direction_score, rtol=1e-5, atol=1e-6)


def test_reverse_expanded_blacklist_cannot_silently_disable_direction_training():
    pairs, embeddings = _toy_tables()
    observed = set(pairs.loc[pairs.label.eq(1), ["species", "ligand_gene", "receptor_gene"]].itertuples(index=False, name=None))
    blacklist = observed | {(s, r, l) for s, l, r in observed}
    model = ProteinPairRanker(PairMetricConfig(epochs=2))
    with pytest.raises(ValueError, match="reverse-expanded blacklist"):
        model.fit(pairs, embeddings, known_positive_keys=blacklist)


@pytest.mark.predict
def test_missing_and_duplicate_embeddings_are_explicit_errors():
    pytest.importorskip("lightgbm")
    pairs, embeddings = _toy_tables()
    model = ProteinPairRanker(
        PairMetricConfig(architecture="tree", trees=10, pca_components=4, seed=0)
    )

    duplicated = pd.concat([embeddings, embeddings.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        model.fit(pairs, duplicated)

    model.fit(pairs, embeddings)
    dropped = embeddings.iloc[1:].reset_index(drop=True)
    # The dropped gene (G0) is referenced by random pairs; lookup has no fallback.
    with pytest.raises((KeyError, ValueError)):
        model.fit(pairs, dropped)
    with pytest.raises((KeyError, ValueError)):
        model.predict(pairs, dropped)
