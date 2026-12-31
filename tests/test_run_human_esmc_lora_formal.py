from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).parents[1]


def _module():
    name = "run_human_esmc_lora_formal"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_formal_matrix_is_exactly_three_seeds_by_nine_folds():
    module = _module()
    rows = [
        (split, fold_index, held_out, seed)
        for split, folds in module.EXPECTED_FOLDS.items()
        for fold_index, held_out, _, _ in folds
        for seed in module.MODEL_SEEDS
    ]

    assert len(rows) == 27
    assert {row[0] for row in rows} == {"family", "resource"}
    assert {row[3] for row in rows} == {0, 1, 2}
    assert len({(split, fold, seed) for split, fold, _, seed in rows}) == 27


def test_formal_command_freezes_sampling_and_optimized_checkpointed_batching(tmp_path):
    module = _module()
    command = module._command(
        tmp_path / "run",
        split="resource",
        fold_index=4,
        model_seed=2,
    )
    joined = " ".join(command)

    assert "--sampling-seed 0" in joined
    assert "--model-seed 2" in joined
    assert "--batch-size 8" in joined
    assert "--gradient-accumulation 1" in joined
    assert "--inference-batch-size 8" in joined
    assert "--length-bucketed-batches" in command
    assert "--no-checkpoint-blocks" not in command
    assert "--max-train-positives" not in command
    assert "--max-test-positives" not in command


def test_campaign_contract_binds_all_implementation_and_input_hashes(tmp_path, monkeypatch):
    module = _module()
    # The contract hashes its input files without requiring the full training corpus.
    inputs = {
        "interactions": "ligand_gene\treceptor_gene\nL1\tR1\n",
        "proteins": "gene_id\tprotein_sequence\nL1\tMASS\nR1\tMATT\n",
        "families": "gene_id\tfamily_id\nL1\tF1\nR1\tF2\n",
    }
    for key, contents in inputs.items():
        path = tmp_path / f"{key}.tsv"
        path.write_bytes(contents.encode("utf-8"))
        monkeypatch.setattr(module, key.upper(), path)
    contract = module._campaign_contract()
    for key, contents in inputs.items():
        assert contract["implementation"][key]["sha256"] == hashlib.sha256(contents.encode("utf-8")).hexdigest()

    assert contract["expected_run_count"] == 27
    assert contract["train_config"]["checkpoint_blocks"] is True
    assert contract["train_config"]["length_bucketed_batches"] is True
    assert contract["execution"]["thermal_guard"]["pause_c"] == 84
    assert contract["execution"]["thermal_guard"]["resume_c"] == 78
    assert set(contract["implementation"]) == {
        "runner",
        "trainer",
        "summarizer",
        "esmc_lora",
        "train_lr_pair_ranker_v1",
        "pair_features",
        "uv_lock",
        "interactions",
        "proteins",
        "families",
    }
    assert all(len(item["sha256"]) == 64 for item in contract["implementation"].values())
