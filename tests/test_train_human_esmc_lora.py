from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pandas as pd
import pytest


ROOT = Path(__file__).parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _module():
    if "train_lr_pair_ranker_v1" not in sys.modules:
        _load("train_lr_pair_ranker_v1", ROOT / "scripts" / "train_lr_pair_ranker_v1.py")
    return _load("train_human_esmc_lora", ROOT / "scripts" / "train_human_esmc_lora.py")


def test_prepare_human_positives_filters_species_and_attaches_families():
    module = _module()
    interactions = pd.DataFrame(
        [
            {"species": "human", "ligand_gene": "L1", "receptor_gene": "R1", "resource": "a", "is_positive_label": True},
            {"species": "human", "ligand_gene": "L2", "receptor_gene": "R2", "resource": "b", "is_positive_label": True},
            {"species": "mouse", "ligand_gene": "ML", "receptor_gene": "MR", "resource": "a", "is_positive_label": True},
        ]
    )
    proteins = pd.DataFrame(
        [
            {"species": "human", "gene_id": gene, "protein_id": f"p-{gene}", "protein_sequence": "MAAA"}
            for gene in ("L1", "R1", "L2", "R2")
        ]
    )
    families = pd.DataFrame(
        [
            {"species": "human", "gene_id": gene, "family_id": f"f-{gene}"}
            for gene in ("L1", "R1", "L2", "R2")
        ]
    )

    positives, sequences = module.prepare_human_positives(interactions, proteins, families)

    assert len(positives) == 2
    assert set(positives["species"]) == {"human"}
    assert set(sequences) == {"L1", "R1", "L2", "R2"}
    assert positives[["ligand_family", "receptor_family"]].notna().all().all()


def test_pairwise_epoch_uses_every_negative_and_cycles_positives():
    module = _module()
    frame = pd.DataFrame({"label": [1, 1, 0, 0, 0, 0, 0, 0]})

    pairs = module._epoch_pair_indices(frame, epoch=0, random_state=3)

    assert len(pairs) == 6
    assert {negative for _, negative in pairs} == {2, 3, 4, 5, 6, 7}
    assert {positive for positive, _ in pairs} == {0, 1}


def test_length_bucketed_batches_preserve_pairs_and_group_similar_lengths():
    module = _module()
    frame = pd.DataFrame(
        {
            "ligand_sequence": ["A" * length for length in (5, 50, 6, 60, 7, 70, 8, 80)],
            "receptor_sequence": ["AA"] * 8,
        }
    )
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]

    batches = module._pair_batches(
        frame,
        pairs,
        batch_size=2,
        max_sequence_length=2048,
        epoch=0,
        random_state=3,
        length_bucketed=True,
    )

    assert sorted(item for batch in batches for item in batch) == sorted(pairs)
    batch_maxima = sorted(
        max(len(frame.iloc[index].ligand_sequence) for pair in batch for index in pair)
        for batch in batches
    )
    assert batch_maxima == [60, 80]


def test_directional_pair_head_returns_one_logit_per_pair():
    torch = pytest.importorskip("torch")
    module = _module()
    head = module.make_directional_pair_head(embedding_dim=8, projection_dim=4, hidden_dim=6)
    values = torch.randn(3, 8)
    assert head(values, values.flip(0)).shape == (3,)


def test_frozen_lora_head_requires_trained_frozen_head_initialization():
    module = _module()

    with pytest.raises(ValueError, match="frozen_trained"):
        module.TrainConfig(
            freeze_lora_head=True,
            lora_head_init="matched_initial",
        ).validate()

    module.TrainConfig(
        freeze_lora_head=True,
        lora_head_init="frozen_trained",
    ).validate()
