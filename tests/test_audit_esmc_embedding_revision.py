from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def _module():
    path = Path(__file__).parents[1] / "scripts" / "audit_esmc_embedding_revision.py"
    spec = importlib.util.spec_from_file_location("audit_esmc_embedding_revision", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _inputs():
    proteins = pd.DataFrame(
        {
            "species": ["human", "mouse"],
            "gene_id": ["A", "B"],
            "protein_id": ["pA", "pB"],
            "protein_sequence": ["MAAA", "MBBB"],
        }
    )
    embeddings = pd.DataFrame(
        {
            "species": ["human", "mouse"],
            "gene_id": ["A", "B"],
            "embedding": ["1,0", "0,1"],
            "model_revision": ["snapshot-a", "snapshot-a"],
            "model_revision_status": ["resolved_package_snapshot"] * 2,
            "model_weight_file": ["weights.pth"] * 2,
            "model_weight_sha256": ["a" * 64] * 2,
        }
    )
    return proteins, embeddings


def test_embedding_revision_audit_requires_vectors_and_stored_metadata(monkeypatch):
    module = _module()
    proteins, embeddings = _inputs()

    def fake_embed(frame, **_kwargs):
        vectors = {"A": np.array([1.0, 0.0]), "B": np.array([0.0, 1.0])}
        out = frame[["species", "gene_id"]].copy()
        out["embedding"] = out["gene_id"].map(vectors)
        out["model_revision"] = "snapshot-a"
        out["model_revision_status"] = "resolved_package_snapshot"
        out["model_weight_file"] = "weights.pth"
        return out

    monkeypatch.setattr(module, "embed_proteins_esmc", fake_embed)
    monkeypatch.setattr(module, "_esmc_package_weight_sha256", lambda: "a" * 64)
    report = module.audit_embedding_revision(
        proteins,
        embeddings,
        sample_size=2,
        device="cpu",
        batch_size=2,
        max_sequence_length=2048,
        min_cosine=0.9999,
        max_abs_diff=0.005,
    )
    assert report["status"] == "passed"
    assert report["stored_metadata"]["matches_recomputed_snapshot"] is True

    embeddings["model_revision"] = "wrong-snapshot"
    rejected = module.audit_embedding_revision(
        proteins,
        embeddings,
        sample_size=2,
        device="cpu",
        batch_size=2,
        max_sequence_length=2048,
        min_cosine=0.9999,
        max_abs_diff=0.005,
    )
    assert rejected["status"] == "failed"
    assert rejected["stored_metadata"]["matches_recomputed_snapshot"] is False
