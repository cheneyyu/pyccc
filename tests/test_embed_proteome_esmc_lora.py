from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

from joblib import load
import numpy as np
import pandas as pd


ROOT = Path(__file__).parents[1]


def _module():
    name = "embed_proteome_esmc_lora"
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_sequence_validation_strips_terminal_stop_and_rejects_internal_stop():
    module = _module()
    valid = pd.DataFrame(
        {
            "gene_id": ["g1"],
            "protein_id": ["p1"],
            "protein_sequence": ["ACDX*"],
        }
    )
    observed = module._validate_sequences(valid)
    assert observed.loc[0, "protein_sequence"] == "ACDX"

    invalid = valid.assign(protein_sequence="AC*DX")
    try:
        module._validate_sequences(invalid)
    except ValueError as exc:
        assert "outside the ESMC amino-acid vocabulary" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("Expected internal stop to fail closed.")


def test_embedding_writer_supports_joblib_and_tsv(tmp_path):
    module = _module()
    frame = pd.DataFrame(
        {
            "species": ["toy"],
            "gene_id": ["g1"],
            "embedding": [np.asarray([1.0, 2.5], dtype=np.float32)],
        }
    )
    joblib_path = tmp_path / "embedding.joblib"
    tsv_path = tmp_path / "embedding.tsv"

    assert module._write_embeddings(frame, joblib_path) == "joblib_dataframe_v1"
    assert module._write_embeddings(frame, tsv_path) == "tsv_comma_vector_v1"
    np.testing.assert_allclose(
        load(joblib_path).loc[0, "embedding"],
        [1.0, 2.5],
    )
    assert pd.read_csv(tsv_path, sep="\t").loc[0, "embedding"] == "1,2.5"
