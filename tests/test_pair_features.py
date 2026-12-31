import numpy as np
import pandas as pd
import pytest

import pyccc as pc
from pyccc import embeddings as embedding_module


def test_hash_embeddings_are_cached_and_pair_features_are_deterministic(tmp_path):
    proteins = pd.DataFrame(
        {
            "gene_id": ["L1", "R1"],
            "protein_id": ["pL1", "pR1"],
            "protein_sequence": ["MCCCC", "MAVVVVVVVV"],
        }
    )
    first = pc.embed_proteins_esmc(proteins, backend="hash", cache_dir=tmp_path)
    second = pc.embed_proteins_esmc(proteins, backend="hash", cache_dir=tmp_path)
    pairs = pd.DataFrame({"ligand_gene": ["L1"], "receptor_gene": ["R1"], "ligand_role_score": [0.8], "receptor_role_score": [0.7]})

    features_a = pc.make_lr_pair_features(pairs, first)
    features_b = pc.make_lr_pair_features(pairs, second)

    assert first.loc[0, "model_name"] == pc.ESMC_300M_MODEL_NAME
    assert first["embedding_backend"].eq("hash").all()
    np.testing.assert_allclose(first.loc[0, "embedding"], second.loc[0, "embedding"])
    np.testing.assert_allclose(features_a.X, features_b.X)
    assert "cosine" in features_a.feature_names


def test_embedding_cache_preserves_input_order_and_hash_dimension(tmp_path):
    proteins = pd.DataFrame(
        {
            "gene_id": ["A", "B", "C"],
            "protein_id": ["pA", "pB", "pC"],
            "protein_sequence": ["MAAAA", "MBBBB", "MCCCC"],
        }
    )
    pc.embed_proteins_esmc(proteins.iloc[[1]], backend="hash", cache_dir=tmp_path, fake_dim=4)

    mixed = pc.embed_proteins_esmc(proteins, backend="hash", cache_dir=tmp_path, fake_dim=4)
    resized = pc.embed_proteins_esmc(proteins, backend="hash", cache_dir=tmp_path, fake_dim=7)

    assert mixed["gene_id"].tolist() == ["A", "B", "C"]
    assert {len(value) for value in mixed["embedding"]} == {4}
    assert {len(value) for value in resized["embedding"]} == {7}


def test_esmc_package_embedding_records_immutable_snapshot(monkeypatch):
    monkeypatch.setattr(
        embedding_module,
        "_esmc_package_revision",
        lambda: ("snapshot-commit", "resolved_package_snapshot", "weights.pth"),
    )
    monkeypatch.setattr(embedding_module, "_esmc_package_weight_sha256", lambda: "weight-sha")
    row = type(
        "Protein",
        (),
        {"gene_id": "G", "protein_id": "P", "protein_sequence": "MAAA", "species": "animal"},
    )()

    output = embedding_module._embedding_row(
        row,
        "sequence-sha",
        np.ones(3, dtype=np.float32),
        model_name=pc.ESMC_300M_MODEL_NAME,
        model_revision="main",
        pooling="mean",
        backend="esmc",
        max_sequence_length=2048,
    )

    assert output["model_revision"] == "snapshot-commit"
    assert output["requested_model_revision"] == "main"
    assert output["model_revision_status"] == "resolved_package_snapshot"
    assert output["model_weight_file"] == "weights.pth"
    assert output["model_weight_sha256"] == "weight-sha"


def test_esmc_cache_is_invalidated_when_resolved_weights_change(tmp_path, monkeypatch):
    monkeypatch.setattr(
        embedding_module,
        "_esmc_package_revision",
        lambda: ("snapshot-commit", "resolved_package_snapshot", "weights.pth"),
    )
    monkeypatch.setattr(embedding_module, "_esmc_package_weight_sha256", lambda: "a" * 64)
    kwargs = {
        "model_name": pc.ESMC_300M_MODEL_NAME,
        "model_revision": "snapshot-commit",
        "pooling": "mean",
        "backend": "esmc",
        "max_sequence_length": 2048,
        "fake_dim": 32,
    }
    embedding_module._write_cached_embedding(
        tmp_path,
        "sequence-sha",
        np.ones(3, dtype=np.float32),
        **kwargs,
    )
    cached = embedding_module._read_cached_embedding(tmp_path, "sequence-sha", **kwargs)
    np.testing.assert_allclose(cached, np.ones(3, dtype=np.float32))

    monkeypatch.setattr(embedding_module, "_esmc_package_weight_sha256", lambda: "b" * 64)
    assert embedding_module._read_cached_embedding(tmp_path, "sequence-sha", **kwargs) is None


def test_huggingface_snapshot_parser_does_not_follow_blob_symlink(tmp_path):
    blob = tmp_path / "models--org--model" / "blobs" / "weight-sha"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"weights")
    weight = (
        tmp_path
        / "models--org--model"
        / "snapshots"
        / "snapshot-commit"
        / "data"
        / "weights"
        / "weights.pth"
    )
    weight.parent.mkdir(parents=True)
    weight.symlink_to(blob)

    assert weight.resolve() == blob
    assert embedding_module._huggingface_snapshot_from_path(weight) == "snapshot-commit"


def test_pair_features_use_species_scoped_embedding_identity():
    embeddings = pd.DataFrame(
        {
            "species": ["species_a", "species_a", "species_b", "species_b"],
            "gene_id": ["L", "R", "L", "R"],
            "embedding": [
                np.array([1.0, 0.0], dtype=np.float32),
                np.array([0.0, 1.0], dtype=np.float32),
                np.array([2.0, 0.0], dtype=np.float32),
                np.array([0.0, 3.0], dtype=np.float32),
            ],
        }
    )
    pairs = pd.DataFrame(
        {
            "species": ["species_a", "species_b"],
            "ligand_gene": ["L", "L"],
            "receptor_gene": ["R", "R"],
        }
    )

    features = pc.make_lr_pair_features(pairs, embeddings)

    assert not np.array_equal(features.X[0], features.X[1])


def test_pair_features_reject_ambiguous_gene_only_embeddings():
    embeddings = pd.DataFrame(
        {
            "gene_id": ["L", "L", "R"],
            "embedding": [np.ones(2), np.zeros(2), np.ones(2)],
        }
    )
    pairs = pd.DataFrame({"ligand_gene": ["L"], "receptor_gene": ["R"]})

    with pytest.raises(ValueError, match="ambiguous"):
        pc.make_lr_pair_features(pairs, embeddings)


def test_pair_feature_pca_fits_unique_training_endpoints_not_pair_degree():
    embeddings = pd.DataFrame(
        {
            "gene_id": ["L1", "L2", "R1", "R2"],
            "embedding": [
                np.array([3.0, 0.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 2.0, 0.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0, 4.0], dtype=np.float32),
            ],
        }
    )
    pairs = pd.DataFrame(
        {
            "ligand_gene": ["L1", "L2"],
            "receptor_gene": ["R1", "R2"],
        }
    )
    degree_weighted = pd.concat([pairs, pd.concat([pairs.iloc[[0]]] * 20)], ignore_index=True)

    unique_fit = pc.make_lr_pair_features(pairs, embeddings, fit_pca=True, pca_components=2)
    repeated_fit = pc.make_lr_pair_features(degree_weighted, embeddings, fit_pca=True, pca_components=2)

    np.testing.assert_allclose(unique_fit.pca_model.mean_, repeated_fit.pca_model.mean_)
    np.testing.assert_allclose(unique_fit.pca_model.components_, repeated_fit.pca_model.components_)
