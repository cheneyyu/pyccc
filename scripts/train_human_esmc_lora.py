from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

import pyccc.esmc_lora as esmc_lora_module
import pyccc.pair_features as pair_features_module
from pyccc.embeddings import (
    ESMC_300M_MODEL_NAME,
    _esmc_package_revision,
    _esmc_package_weight_sha256,
)
from pyccc.esmc_lora import (
    ESMCLoRAConfig,
    esmc_mean_pool,
    esmc_mean_pool_from_prefix,
    esmc_prefix_hidden,
    inject_esmc_lora,
    lora_named_parameters,
    lora_parameter_count,
    make_directional_pair_head,
    save_directional_pair_head,
    save_esmc_lora_adapter,
)

import train_lr_pair_ranker_v1 as v1


DEFAULT_INTERACTIONS = "data/lr_training_v1/animal_v1_training_interactions_with_localization.tsv"
DEFAULT_PROTEINS = "data/lr_training_v1/animal_v1_training_proteins.tsv"
DEFAULT_FAMILIES = "data/lr_training_v1/animal_v1_homology_families_mmseqs.tsv"


@dataclass(frozen=True)
class TrainConfig:
    split: str = "family"
    negative_ratio: int = 5
    family_folds: int = 3
    epochs: int = 3
    batch_size: int = 1
    gradient_accumulation: int = 8
    inference_batch_size: int = 8
    max_sequence_length: int = 2048
    projection_dim: int = 128
    head_hidden_dim: int = 256
    lora_learning_rate: float = 1e-4
    head_learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    gradient_clip: float = 1.0
    sampling_seed: int = 0
    model_seed: int = 0
    lora_head_init: str = "matched_initial"
    freeze_lora_head: bool = False
    checkpoint_blocks: bool = True
    length_bucketed_batches: bool = False
    max_train_positives: int | None = None
    max_test_positives: int | None = None

    def validate(self) -> None:
        if self.split not in {"family", "resource", "full"}:
            raise ValueError("split must be family, resource, or full.")
        for name in (
            "negative_ratio",
            "epochs",
            "batch_size",
            "gradient_accumulation",
            "inference_batch_size",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive.")
        if self.max_sequence_length < 1:
            raise ValueError("max_sequence_length must be positive.")
        if self.lora_head_init not in {"matched_initial", "frozen_trained"}:
            raise ValueError("lora_head_init must be matched_initial or frozen_trained.")
        if self.freeze_lora_head and self.lora_head_init != "frozen_trained":
            raise ValueError("freeze_lora_head requires lora_head_init=frozen_trained.")


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Human ESMC LoRA training requires pyccc[predict].") from exc
    return torch


def prepare_human_positives(
    interactions: pd.DataFrame,
    proteins: pd.DataFrame,
    families: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, str]]:
    required = {"species", "ligand_gene", "receptor_gene", "resource"}
    missing = sorted(required - set(interactions))
    if missing:
        raise ValueError(f"Interaction table is missing columns: {missing}")
    frame = interactions.loc[interactions["species"].astype(str).eq("human")].copy()
    if "is_positive_label" in frame:
        frame = frame.loc[frame["is_positive_label"].fillna(False).astype(bool)].copy()
    if frame.empty:
        raise ValueError("No human positive LR interactions were found.")
    frame = v1._attach_family_table(frame, families)
    positives = v1._collapse_positive_identities(frame)
    positives["label"] = 1
    for column in ("ligand_family", "receptor_family"):
        if positives[column].fillna("").astype(str).str.strip().eq("").any():
            raise ValueError(f"Human positives have missing {column} assignments.")
    protein_frame = proteins.loc[proteins["species"].astype(str).eq("human")].copy()
    protein_frame["gene_id"] = protein_frame["gene_id"].astype(str)
    protein_frame["protein_sequence"] = protein_frame["protein_sequence"].fillna("").astype(str).str.strip()
    invalid_sequence = (
        protein_frame["protein_sequence"].eq("")
        | ~protein_frame["protein_sequence"].str.fullmatch(r"[A-Z*]+")
        | protein_frame["protein_sequence"].str.rstrip("*").eq("")
    )
    if invalid_sequence.any():
        shown = protein_frame.loc[invalid_sequence, "gene_id"].head(5).tolist()
        raise ValueError(f"Human protein table contains invalid or empty sequences: {shown}")
    if protein_frame.duplicated("gene_id", keep=False).any():
        shown = protein_frame.loc[protein_frame.duplicated("gene_id", keep=False), "gene_id"].drop_duplicates().head(5)
        raise ValueError(f"Human protein gene IDs are not unique: {shown.tolist()}")
    sequences = dict(zip(protein_frame["gene_id"], protein_frame["protein_sequence"].astype(str), strict=True))
    endpoints = set(positives["ligand_gene"].astype(str)) | set(positives["receptor_gene"].astype(str))
    absent = sorted(endpoints - set(sequences))
    if absent:
        raise ValueError(f"Missing sequences for {len(absent)} human LR endpoints: {absent[:5]}")
    return positives.reset_index(drop=True), sequences


def build_outer_folds(positives: pd.DataFrame, config: TrainConfig):
    if config.split == "family":
        return v1._leave_endpoint_family_folds(
            positives,
            n_splits=config.family_folds,
            min_fold_positives=10,
        )
    return v1._leave_membership_folds(
        positives,
        column="resource",
        split="leave_resource_out",
        min_fold_positives=10,
        semicolon_membership=True,
    )


def _limit_pair_table(
    frame: pd.DataFrame,
    *,
    max_positives: int | None,
    negative_ratio: int,
    random_state: int,
) -> pd.DataFrame:
    if max_positives is None or int(frame["label"].eq(1).sum()) <= int(max_positives):
        return frame.reset_index(drop=True)
    positive = frame.loc[frame["label"].eq(1)].sample(n=int(max_positives), random_state=random_state)
    negative_target = min(int(max_positives) * int(negative_ratio), int(frame["label"].eq(0).sum()))
    negative = frame.loc[frame["label"].eq(0)].sample(n=negative_target, random_state=random_state + 1)
    return pd.concat([positive, negative], ignore_index=True).sample(frac=1.0, random_state=random_state + 2).reset_index(drop=True)


def attach_pair_sequences(frame: pd.DataFrame, sequences: dict[str, str]) -> pd.DataFrame:
    output = frame.copy()
    output["ligand_sequence"] = output["ligand_gene"].astype(str).map(sequences)
    output["receptor_sequence"] = output["receptor_gene"].astype(str).map(sequences)
    missing = output[["ligand_sequence", "receptor_sequence"]].isna().any(axis=1)
    if missing.any():
        shown = output.loc[missing, ["ligand_gene", "receptor_gene"]].head(5).to_dict("records")
        raise ValueError(f"Pair table has endpoints without human sequences: {shown}")
    return output


def _row_identity_sha256(frame: pd.DataFrame) -> str:
    columns = ["species", "ligand_gene", "receptor_gene", "label"]
    rows = frame[columns].copy().sort_values(columns, kind="stable")
    digest = hashlib.sha256()
    for row in rows.itertuples(index=False, name=None):
        digest.update("\x1f".join(map(str, row)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def observed_subset_audit(train: pd.DataFrame, test: pd.DataFrame, *, fold) -> dict[str, object]:
    pair_columns = ["species", "ligand_gene", "receptor_gene"]
    train_pairs = set(map(tuple, train[pair_columns].astype(str).to_numpy()))
    test_pairs = set(map(tuple, test[pair_columns].astype(str).to_numpy()))
    train_families = set(train["ligand_family"].astype(str)) | set(train["receptor_family"].astype(str))
    test_families = set(test["ligand_family"].astype(str)) | set(test["receptor_family"].astype(str))
    held_out_resource_present = None
    if fold.split == "leave_resource_out":
        held_out_resource_present = any(
            fold.held_out in v1._split_memberships(value)
            for value in train.loc[train["label"].eq(1), "resource"]
        )
    return {
        "train_row_identity_sha256": _row_identity_sha256(train),
        "test_row_identity_sha256": _row_identity_sha256(test),
        "train_test_pair_identity_overlap": int(len(train_pairs & test_pairs)),
        "train_test_family_overlap": int(len(train_families & test_families)),
        "held_out_resource_present_in_train_positive": held_out_resource_present,
        "train_positive": int(train["label"].eq(1).sum()),
        "train_negative": int(train["label"].eq(0).sum()),
        "test_positive": int(test["label"].eq(1).sum()),
        "test_negative": int(test["label"].eq(0).sum()),
    }


def _autocast(device: str):
    torch = _torch()
    if str(device).startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _encode_pair_rows(
    rows: pd.DataFrame,
    *,
    encode_sequences: Callable[[Sequence[str]], object],
):
    torch = _torch()
    identities: list[tuple[str, str]] = []
    for row in rows.itertuples(index=False):
        identities.extend(
            [
                (str(row.ligand_gene), str(row.ligand_sequence)),
                (str(row.receptor_gene), str(row.receptor_sequence)),
            ]
        )
    unique: dict[str, str] = {}
    for gene, sequence in identities:
        previous = unique.setdefault(gene, sequence)
        if previous != sequence:
            raise ValueError(f"Gene {gene} has conflicting protein sequences within a batch.")
    genes = list(unique)
    encoded = encode_sequences([unique[gene] for gene in genes])
    lookup = {gene: index for index, gene in enumerate(genes)}
    ligand_index = torch.as_tensor([lookup[str(gene)] for gene in rows["ligand_gene"]], device=encoded.device)
    receptor_index = torch.as_tensor([lookup[str(gene)] for gene in rows["receptor_gene"]], device=encoded.device)
    return encoded[ligand_index], encoded[receptor_index]


def _unique_pair_sequences(frame: pd.DataFrame) -> dict[str, str]:
    unique: dict[str, str] = {}
    for row in frame.itertuples(index=False):
        for gene, sequence in (
            (str(row.ligand_gene), str(row.ligand_sequence)),
            (str(row.receptor_gene), str(row.receptor_sequence)),
        ):
            previous = unique.setdefault(gene, sequence)
            if previous != sequence:
                raise ValueError(f"Gene {gene} has conflicting protein sequences.")
    return unique


def precompute_esmc_prefix_cache(
    model,
    frame: pd.DataFrame,
    *,
    stop_layer: int,
    max_sequence_length: int,
    device: str,
    batch_size: int,
) -> tuple[dict[str, object], dict[str, object]]:
    torch = _torch()
    unique = _unique_pair_sequences(frame)
    genes = sorted(unique, key=lambda gene: min(len(unique[gene]), max_sequence_length))
    prefix_modules = [model.embed, *list(model.transformer.blocks[:stop_layer])]
    stochastic = [
        type(module).__name__
        for root in prefix_modules
        for module in root.modules()
        if isinstance(module, torch.nn.Dropout) and float(module.p) > 0
    ]
    if stochastic:
        raise RuntimeError(f"Frozen ESMC prefix contains stochastic dropout modules: {stochastic[:5]}")
    lookup: dict[str, object] = {}
    sequence_digest = hashlib.sha256()
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(genes), batch_size):
            selected = genes[start : start + batch_size]
            sequences = [unique[gene] for gene in selected]
            with _autocast(device):
                values, mask = esmc_prefix_hidden(
                    model,
                    sequences,
                    stop_layer=stop_layer,
                    max_sequence_length=max_sequence_length,
                )
            lengths = mask.sum(dim=1).tolist()
            for gene, sequence, row, length in zip(
                selected,
                sequences,
                values,
                lengths,
                strict=True,
            ):
                lookup[gene] = row[: int(length)].detach().clone()
                sequence_digest.update(gene.encode("utf-8"))
                sequence_digest.update(b"\x1f")
                sequence_digest.update(sequence[:max_sequence_length].encode("utf-8"))
                sequence_digest.update(b"\n")
    token_count = int(sum(int(value.shape[0]) for value in lookup.values()))
    element_count = int(sum(int(value.numel()) for value in lookup.values()))
    element_size = int(next(iter(lookup.values())).element_size()) if lookup else 0
    audit = {
        "policy": "deterministic_frozen_prefix_per_residue_gpu_cache_v1",
        "stop_layer_exclusive": int(stop_layer),
        "n_proteins": int(len(lookup)),
        "n_tokens_including_bos_eos": token_count,
        "cache_bytes": int(element_count * element_size),
        "sequence_contract_sha256": sequence_digest.hexdigest(),
        "max_sequence_length": int(max_sequence_length),
        "batch_size": int(batch_size),
        "device": str(device),
    }
    return lookup, audit


def _pool_prefix_genes(
    model,
    genes: Sequence[str],
    prefix_lookup: dict[str, object],
    *,
    start_layer: int,
    checkpoint_blocks: bool,
):
    torch = _torch()
    tensors = [prefix_lookup[str(gene)] for gene in genes]
    if not tensors:
        raise ValueError("At least one cached prefix tensor is required.")
    width = max(int(value.shape[0]) for value in tensors)
    values = tensors[0].new_zeros((len(tensors), width, int(tensors[0].shape[-1])))
    mask = torch.zeros((len(tensors), width), dtype=torch.bool, device=values.device)
    for row, value in enumerate(tensors):
        length = int(value.shape[0])
        values[row, :length] = value
        mask[row, :length] = True
    return esmc_mean_pool_from_prefix(
        model,
        values,
        mask,
        start_layer=start_layer,
        checkpoint_blocks=checkpoint_blocks,
    )


def _prefix_row_encoder(
    model,
    prefix_lookup: dict[str, object],
    *,
    start_layer: int,
    checkpoint_blocks: bool,
):
    torch = _torch()

    def encode(rows: pd.DataFrame):
        identities: list[str] = []
        for row in rows.itertuples(index=False):
            identities.extend([str(row.ligand_gene), str(row.receptor_gene)])
        genes = list(dict.fromkeys(identities))
        pooled = _pool_prefix_genes(
            model,
            genes,
            prefix_lookup,
            start_layer=start_layer,
            checkpoint_blocks=checkpoint_blocks,
        )
        lookup = {gene: index for index, gene in enumerate(genes)}
        ligand_index = torch.as_tensor(
            [lookup[str(gene)] for gene in rows["ligand_gene"]],
            device=pooled.device,
        )
        receptor_index = torch.as_tensor(
            [lookup[str(gene)] for gene in rows["receptor_gene"]],
            device=pooled.device,
        )
        return pooled[ligand_index], pooled[receptor_index]

    return encode


def precompute_embeddings_from_prefix(
    model,
    prefix_lookup: dict[str, object],
    *,
    start_layer: int,
    batch_size: int,
    device: str,
) -> dict[str, object]:
    genes = sorted(prefix_lookup, key=lambda gene: int(prefix_lookup[gene].shape[0]))
    lookup: dict[str, object] = {}
    model.eval()
    with _torch().inference_mode():
        for start in range(0, len(genes), batch_size):
            selected = genes[start : start + batch_size]
            with _autocast(device):
                values = _pool_prefix_genes(
                    model,
                    selected,
                    prefix_lookup,
                    start_layer=start_layer,
                    checkpoint_blocks=False,
                )
            for gene, value in zip(selected, values, strict=True):
                lookup[gene] = value.detach().cpu()
    return lookup


def _epoch_pair_indices(frame: pd.DataFrame, *, epoch: int, random_state: int) -> list[tuple[int, int]]:
    positive = np.flatnonzero(frame["label"].to_numpy(dtype=int) == 1)
    negative = np.flatnonzero(frame["label"].to_numpy(dtype=int) == 0)
    if not len(positive) or not len(negative):
        raise ValueError("Pairwise ranking requires both positive and pseudo-negative rows.")
    rng = np.random.default_rng(random_state + epoch * 1009)
    positive = rng.permutation(positive)
    negative = rng.permutation(negative)
    n_pairs = max(len(positive), len(negative))
    positive = np.resize(positive, n_pairs)
    negative = np.resize(negative, n_pairs)
    return list(zip(positive.tolist(), negative.tolist(), strict=True))


def _pair_batches(
    frame: pd.DataFrame,
    pairs: list[tuple[int, int]],
    *,
    batch_size: int,
    max_sequence_length: int,
    epoch: int,
    random_state: int,
    length_bucketed: bool,
) -> list[list[tuple[int, int]]]:
    ordered = list(pairs)
    if length_bucketed:
        required = {"ligand_sequence", "receptor_sequence"}
        missing = sorted(required - set(frame))
        if missing:
            raise ValueError(f"Length-bucketed pair training is missing sequence columns: {missing}")
        ligand_length = frame["ligand_sequence"].astype(str).str.len().clip(upper=max_sequence_length)
        receptor_length = frame["receptor_sequence"].astype(str).str.len().clip(upper=max_sequence_length)
        row_length = np.maximum(ligand_length.to_numpy(dtype=int), receptor_length.to_numpy(dtype=int))
        comparison_length = np.asarray(
            [max(row_length[positive], row_length[negative]) for positive, negative in ordered],
            dtype=int,
        )
        order = np.argsort(comparison_length, kind="stable")
        ordered = [ordered[index] for index in order]
    batches = [ordered[start : start + batch_size] for start in range(0, len(ordered), batch_size)]
    if length_bucketed and len(batches) > 1:
        rng = np.random.default_rng(random_state + epoch * 1009 + 7919)
        batches = [batches[index] for index in rng.permutation(len(batches))]
    return batches


def _batch_plan_sha256(batches: list[list[tuple[int, int]]]) -> str:
    digest = hashlib.sha256()
    for batch in batches:
        for positive, negative in batch:
            digest.update(f"{positive}:{negative},".encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def train_pairwise(
    frame: pd.DataFrame,
    *,
    head,
    encode_rows: Callable[[pd.DataFrame], tuple[object, object]],
    parameter_groups: list[dict[str, object]],
    config: TrainConfig,
    device: str,
    stage_name: str,
    train_head: bool = True,
) -> list[dict[str, object]]:
    torch = _torch()
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=config.weight_decay)
    history: list[dict[str, object]] = []
    for epoch in range(config.epochs):
        epoch_started = time.time()
        head.train(train_head)
        pairs = _epoch_pair_indices(frame, epoch=epoch, random_state=config.sampling_seed)
        batches = _pair_batches(
            frame,
            pairs,
            batch_size=config.batch_size,
            max_sequence_length=config.max_sequence_length,
            epoch=epoch,
            random_state=config.sampling_seed,
            length_bucketed=config.length_bucketed_batches,
        )
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        loss_count = 0
        for window_start in range(0, len(batches), config.gradient_accumulation):
            window = batches[window_start : window_start + config.gradient_accumulation]
            comparisons_in_window = sum(len(selected) for selected in window)
            optimizer.zero_grad(set_to_none=True)
            for selected in window:
                order = [index for item in selected for index in item]
                batch = frame.iloc[order].reset_index(drop=True)
                with _autocast(device):
                    ligand, receptor = encode_rows(batch)
                    logits = head(ligand, receptor)
                    positive_logits = logits[0::2]
                    negative_logits = logits[1::2]
                    loss = torch.nn.functional.softplus(negative_logits - positive_logits).mean()
                (loss * (len(selected) / comparisons_in_window)).backward()
                loss_sum += loss.detach().float() * len(selected)
                loss_count += len(selected)
            trainable = [parameter for group in parameter_groups for parameter in group["params"]]
            torch.nn.utils.clip_grad_norm_(trainable, config.gradient_clip)
            optimizer.step()
        record: dict[str, object] = {
            "stage": stage_name,
            "epoch": float(epoch + 1),
            "loss": float((loss_sum / loss_count).cpu()),
            "n_comparison_batches": int(len(batches)),
            "batch_plan_sha256": _batch_plan_sha256(batches),
            "elapsed_seconds": float(time.time() - epoch_started),
        }
        history.append(record)
        print(json.dumps({"event": "train_epoch_complete", **record}), flush=True)
    return history


def evaluate_pairs(
    frame: pd.DataFrame,
    *,
    head,
    encode_rows: Callable[[pd.DataFrame], tuple[object, object]],
    batch_size: int,
    device: str,
) -> tuple[dict[str, float], np.ndarray]:
    torch = _torch()
    head.eval()
    scores: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(frame), batch_size):
            batch = frame.iloc[start : start + batch_size].reset_index(drop=True)
            with _autocast(device):
                ligand, receptor = encode_rows(batch)
                value = torch.sigmoid(head(ligand, receptor))
            scores.append(value.float().cpu().numpy())
    score = np.concatenate(scores) if scores else np.asarray([], dtype=float)
    label = frame["label"].to_numpy(dtype=int)
    return _classification_metrics(label, score), score


def _classification_metrics(label: np.ndarray, score: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    label = np.asarray(label, dtype=int)
    score = np.asarray(score, dtype=float)
    if not len(label) or len(np.unique(label)) < 2:
        return {
            "pr_auc": float("nan"),
            "roc_auc": float("nan"),
            "precision_at_100": float("nan"),
            "precision_at_500": float("nan"),
        }
    order = np.argsort(-score, kind="stable")
    metrics: dict[str, float] = {
        "pr_auc": float(average_precision_score(label, score)),
        "roc_auc": float(roc_auc_score(label, score)),
    }
    for requested in (100, 500):
        k = min(requested, len(order))
        metrics[f"precision_at_{requested}"] = float(label[order[:k]].mean()) if k else float("nan")
    return metrics


def _resource_stratum_metrics(
    test: pd.DataFrame,
    *,
    held_out: str,
    scores: dict[str, np.ndarray],
) -> dict[str, object]:
    label = test["label"].to_numpy(dtype=int)
    memberships = test["resource"].map(v1._split_memberships)
    positive = label == 1
    exclusive = positive & memberships.map(lambda values: set(values) == {held_out}).to_numpy()
    consensus = positive & memberships.map(lambda values: held_out in values and len(values) > 1).to_numpy()
    negative = label == 0
    output: dict[str, object] = {}
    for name, positive_mask in (("exclusive", exclusive), ("consensus", consensus)):
        mask = negative | positive_mask
        output[name] = {
            "n_positive": int(positive_mask.sum()),
            "n_negative": int(negative.sum()),
            "metrics": {
                strategy: _classification_metrics(label[mask], values[mask])
                for strategy, values in scores.items()
            },
        }
    return output


def precompute_frozen_embeddings(
    model,
    frame: pd.DataFrame,
    *,
    max_sequence_length: int,
    device: str,
    batch_size: int = 8,
) -> dict[str, object]:
    torch = _torch()
    unique: dict[str, str] = {}
    for row in frame.itertuples(index=False):
        unique.setdefault(str(row.ligand_gene), str(row.ligand_sequence))
        unique.setdefault(str(row.receptor_gene), str(row.receptor_sequence))
    genes = sorted(unique, key=lambda gene: min(len(unique[gene]), max_sequence_length))
    lookup: dict[str, object] = {}
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(genes), batch_size):
            selected = genes[start : start + batch_size]
            with _autocast(device):
                values = esmc_mean_pool(
                    model,
                    [unique[gene] for gene in selected],
                    max_sequence_length=max_sequence_length,
                    checkpoint_blocks=False,
                )
            for gene, value in zip(selected, values, strict=True):
                lookup[gene] = value.detach().cpu()
    return lookup


def _frozen_row_encoder(lookup: dict[str, object], device: str):
    torch = _torch()

    def encode(rows: pd.DataFrame):
        ligand = torch.stack([lookup[str(gene)] for gene in rows["ligand_gene"]]).to(device)
        receptor = torch.stack([lookup[str(gene)] for gene in rows["receptor_gene"]]).to(device)
        return ligand, receptor

    return encode


def _frozen_embedding_table(lookup: dict[str, object], sequences: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "species": "human",
                "gene_id": gene,
                "embedding": value.detach().float().cpu().numpy(),
                "sequence_length": len(sequences[gene]),
            }
            for gene, value in lookup.items()
        ]
    )


def _load_esmc(device: str):
    torch = _torch()
    from esm.models.esmc import ESMC

    resolved = torch.device(device)
    model = ESMC.from_pretrained("esmc_300m", device=resolved)
    if getattr(model, "_use_flash_attn", False):
        raise RuntimeError("This LoRA trainer requires ESMC loaded without flash attention.")
    return model


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def _seed_everything(seed: int) -> None:
    torch = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_fold(
    positives: pd.DataFrame,
    sequences: dict[str, str],
    fold,
    *,
    output_dir: Path,
    train_config: TrainConfig,
    lora_config: ESMCLoRAConfig,
    device: str,
    input_paths: dict[str, str],
    command_argv: Sequence[str],
) -> dict[str, object]:
    torch = _torch()
    _seed_everything(train_config.model_seed)
    train, test, sampling_audit = v1.build_fold_pair_tables(
        positives,
        fold,
        negative_ratio=train_config.negative_ratio,
        random_state=train_config.sampling_seed,
    )
    train = _limit_pair_table(
        train,
        max_positives=train_config.max_train_positives,
        negative_ratio=train_config.negative_ratio,
        random_state=train_config.sampling_seed,
    )
    test = _limit_pair_table(
        test,
        max_positives=train_config.max_test_positives,
        negative_ratio=train_config.negative_ratio,
        random_state=train_config.sampling_seed + 101,
    )
    subset_audit = observed_subset_audit(train, test, fold=fold)
    if int(subset_audit["train_test_pair_identity_overlap"]) != 0:
        raise AssertionError("Observed LoRA smoke subset leaked an exact pair identity across train/test.")
    if fold.split == "leave_family_out" and int(subset_audit["train_test_family_overlap"]) != 0:
        raise AssertionError("Observed LoRA smoke subset leaked an endpoint family across train/test.")
    if fold.split == "leave_resource_out" and subset_audit["held_out_resource_present_in_train_positive"]:
        raise AssertionError("Observed LoRA smoke subset contains the held-out resource in training positives.")
    train = attach_pair_sequences(train, sequences)
    test = attach_pair_sequences(test, sequences)
    combined = pd.concat([train, test], ignore_index=True)
    model = _load_esmc(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    embedding_dim = int(model.embed.embedding_dim)
    prefix_stop_layer = max(0, len(model.transformer.blocks) - lora_config.last_n_layers)
    prefix_started = time.time()
    prefix_lookup, prefix_cache_audit = precompute_esmc_prefix_cache(
        model,
        combined,
        stop_layer=prefix_stop_layer,
        max_sequence_length=train_config.max_sequence_length,
        device=device,
        batch_size=train_config.inference_batch_size,
    )
    prefix_cache_audit["elapsed_seconds"] = float(time.time() - prefix_started)
    print(json.dumps({"event": "prefix_cache_complete", **prefix_cache_audit}), flush=True)

    frozen_lookup = precompute_embeddings_from_prefix(
        model,
        prefix_lookup,
        start_layer=prefix_stop_layer,
        batch_size=train_config.inference_batch_size,
        device=device,
    )
    lgbm_report, lgbm_predictions = v1._evaluate_fold(
        train,
        test,
        _frozen_embedding_table(frozen_lookup, sequences),
        model="lightgbm",
        feature_encoder="pca128_absdiff_hadamard_v1",
        random_state=train_config.model_seed,
    )
    _seed_everything(train_config.model_seed + 23)
    frozen_head = make_directional_pair_head(
        embedding_dim,
        train_config.projection_dim,
        train_config.head_hidden_dim,
    ).to(device)
    frozen_encoder = _frozen_row_encoder(frozen_lookup, device)
    frozen_history = train_pairwise(
        train,
        head=frozen_head,
        encode_rows=frozen_encoder,
        parameter_groups=[{"params": list(frozen_head.parameters()), "lr": train_config.head_learning_rate}],
        config=train_config,
        device=device,
        stage_name="B_frozen_neural_head",
    )
    frozen_metrics, frozen_scores = evaluate_pairs(
        test,
        head=frozen_head,
        encode_rows=frozen_encoder,
        batch_size=max(1, train_config.inference_batch_size * 32),
        device=device,
    )
    del frozen_lookup
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    _seed_everything(train_config.model_seed + 17)
    injected = inject_esmc_lora(model, lora_config)
    model.train()
    _seed_everything(train_config.model_seed + 23)
    lora_head = make_directional_pair_head(
        embedding_dim,
        train_config.projection_dim,
        train_config.head_hidden_dim,
    ).to(device)
    if train_config.lora_head_init == "frozen_trained":
        lora_head.load_state_dict(frozen_head.state_dict())
    if train_config.freeze_lora_head:
        for parameter in lora_head.parameters():
            parameter.requires_grad_(False)

    lora_encoder = _prefix_row_encoder(
        model,
        prefix_lookup,
        start_layer=prefix_stop_layer,
        checkpoint_blocks=train_config.checkpoint_blocks,
    )

    lora_parameters = [parameter for _, parameter in lora_named_parameters(model)]
    lora_parameter_groups: list[dict[str, object]] = [
        {"params": lora_parameters, "lr": train_config.lora_learning_rate}
    ]
    if not train_config.freeze_lora_head:
        lora_parameter_groups.append(
            {
                "params": list(lora_head.parameters()),
                "lr": train_config.head_learning_rate,
            }
        )
    lora_history = train_pairwise(
        train,
        head=lora_head,
        encode_rows=lora_encoder,
        parameter_groups=lora_parameter_groups,
        config=train_config,
        device=device,
        stage_name=(
            "C_lora_frozen_trained_head_frozen"
            if train_config.freeze_lora_head
            else (
                "C_lora_frozen_trained_head_joint"
                if train_config.lora_head_init == "frozen_trained"
                else "C_lora_neural_head"
            )
        ),
        train_head=not train_config.freeze_lora_head,
    )
    frozen_batch_plans = [str(item["batch_plan_sha256"]) for item in frozen_history]
    lora_batch_plans = [str(item["batch_plan_sha256"]) for item in lora_history]
    if frozen_batch_plans != lora_batch_plans:
        raise AssertionError("Frozen and LoRA heads did not use identical pair-comparison batches.")
    del lora_encoder
    model.eval()
    adapted_lookup = precompute_embeddings_from_prefix(
        model,
        prefix_lookup,
        start_layer=prefix_stop_layer,
        batch_size=train_config.inference_batch_size,
        device=device,
    )
    del prefix_lookup
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    adapted_encoder = _frozen_row_encoder(adapted_lookup, device)
    lora_metrics, lora_scores = evaluate_pairs(
        test,
        head=lora_head,
        encode_rows=adapted_encoder,
        batch_size=max(1, train_config.inference_batch_size * 32),
        device=device,
    )
    delta = {key: float(lora_metrics[key] - frozen_metrics[key]) for key in frozen_metrics}
    lora_lgbm_report, lora_lgbm_predictions = v1._evaluate_fold(
        train,
        test,
        _frozen_embedding_table(adapted_lookup, sequences),
        model="lightgbm",
        feature_encoder="pca128_absdiff_hadamard_v1",
        random_state=train_config.model_seed,
    )
    del adapted_lookup
    resource_metrics = None
    if fold.split == "leave_resource_out":
        resource_metrics = _resource_stratum_metrics(
            test,
            held_out=fold.held_out,
            scores={
                "frozen_pca_lgbm": lgbm_predictions["raw_score"].to_numpy(dtype=float),
                "frozen_neural_head": frozen_scores,
                "lora_neural_head": lora_scores,
                "lora_pca_lgbm": lora_lgbm_predictions["raw_score"].to_numpy(dtype=float),
            },
        )

    output_dir.mkdir(parents=True, exist_ok=False)
    test_output = test.drop(columns=["ligand_sequence", "receptor_sequence"]).copy()
    test_output["frozen_pca_lgbm_score"] = lgbm_predictions["raw_score"].to_numpy(dtype=float)
    test_output["frozen_score"] = frozen_scores
    test_output["lora_score"] = lora_scores
    test_output["lora_pca_lgbm_score"] = lora_lgbm_predictions["raw_score"].to_numpy(dtype=float)
    predictions_path = output_dir / "test_predictions.tsv"
    test_output.to_csv(predictions_path, sep="\t", index=False)
    revision, revision_status, weight_file = _esmc_package_revision()
    adapter = save_esmc_lora_adapter(
        model,
        output_dir,
        config=lora_config,
        base_model=ESMC_300M_MODEL_NAME,
        base_revision=revision,
        base_weight_sha256=_esmc_package_weight_sha256(),
        metadata={
            "artifact_status": "evaluation_only_not_for_production",
            "training_species": ["human"],
            "split": fold.split,
            "held_out": fold.held_out,
        },
    )
    head_bundle = save_directional_pair_head(
        lora_head,
        output_dir,
        embedding_dim=embedding_dim,
        projection_dim=train_config.projection_dim,
        hidden_dim=train_config.head_hidden_dim,
        dropout=0.1,
        adapter_contract_sha256=str(adapter["adapter_contract_sha256"]),
    )
    head_path = output_dir / "pair_head.pt"
    manifest: dict[str, object] = {
        "artifact_status": "evaluation_only_not_for_production",
        "training_species": ["human"],
        "base_model": ESMC_300M_MODEL_NAME,
        "base_revision": revision,
        "base_revision_status": revision_status,
        "base_weight_file": weight_file,
        "base_weight_sha256": _esmc_package_weight_sha256(),
        "adapter_sha256": adapter["adapter_sha256"],
        "adapter_contract_sha256": adapter["adapter_contract_sha256"],
        "pair_head_sha256": head_bundle["pair_head_sha256"],
        "pair_head_contract_sha256": head_bundle["pair_head_contract_sha256"],
        "train_config": asdict(train_config),
        "lora_config": asdict(lora_config),
        "injected_modules": injected,
        "lora_parameter_count": lora_parameter_count(model),
        "prefix_cache_contract": prefix_cache_audit,
        "batching_contract": {
            "policy": (
                "length_bucketed_stable_sort_then_seeded_batch_shuffle"
                if train_config.length_bucketed_batches
                else "epoch_seeded_pair_shuffle"
            ),
            "comparison_batch_size": int(train_config.batch_size),
            "gradient_accumulation": int(train_config.gradient_accumulation),
            "comparisons_per_full_optimizer_step": int(
                train_config.batch_size * train_config.gradient_accumulation
            ),
            "frozen_and_lora_batch_plan_sha256": frozen_batch_plans,
        },
        "fold": {"split": fold.split, "held_out": fold.held_out, **fold.audit},
        "full_fold_sampling_audit": sampling_audit,
        "observed_subset_audit": subset_audit,
        "observed_rows": {
            "train_positive": int(train["label"].eq(1).sum()),
            "train_negative": int(train["label"].eq(0).sum()),
            "test_positive": int(test["label"].eq(1).sum()),
            "test_negative": int(test["label"].eq(0).sum()),
        },
        "frozen_history": frozen_history,
        "lora_history": lora_history,
        "baseline_a_embedding_scope": "on_the_fly_base_esmc_same_sequences_and_max_length_as_b_and_c",
        "frozen_pca_lgbm_report": lgbm_report,
        "lora_pca_lgbm_report": lora_lgbm_report,
        "frozen_metrics": frozen_metrics,
        "lora_metrics": lora_metrics,
        "delta_lora_vs_frozen": delta,
        "delta_lora_vs_frozen_pca_lgbm_pr_auc": float(lora_metrics["pr_auc"] - lgbm_report["pr_auc"]),
        "delta_lora_pca_lgbm_vs_frozen_pca_lgbm_pr_auc": float(
            lora_lgbm_report["pr_auc"] - lgbm_report["pr_auc"]
        ),
        "metric_interpretation": {
            "lora_neural_vs_frozen_neural": "LoRA encoder contribution under an otherwise matched neural head.",
            "lora_pca_lgbm_vs_frozen_pca_lgbm": "Adapted-embedding contribution under matched PCA and LightGBM architecture.",
            "lora_neural_vs_frozen_pca_lgbm": "Difference between complete methods; not a pure embedding effect.",
        },
        "resource_stratum_metrics": resource_metrics,
        "inputs": {
            key: {"path": value, "sha256": _sha256(value)} for key, value in input_paths.items()
        },
        "scientific_scope": (
            "Human-supervised pair-ranking experiment with fold-local pseudo-negatives; "
            "not an interaction-probability model and not evidence of cross-species transfer."
        ),
        "provenance": {
            "trainer_path": str(Path(__file__).resolve()),
            "trainer_sha256": _sha256(__file__),
            "implementation_sha256": {
                "trainer": _sha256(__file__),
                "esmc_lora": _sha256(esmc_lora_module.__file__),
                "train_lr_pair_ranker_v1": _sha256(v1.__file__),
                "pair_features": _sha256(pair_features_module.__file__),
            },
            "command_argv": list(command_argv),
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "esm_version": _package_version("esm"),
            "cuda_version": str(torch.version.cuda or ""),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(torch.device(device)) if str(device).startswith("cuda") else "",
            "pair_head_sha256": _sha256(head_path),
            "pair_head_config_sha256": _sha256(output_dir / "pair_head_config.json"),
            "test_predictions_sha256": _sha256(predictions_path),
            "adapter_config_sha256": _sha256(output_dir / "adapter_config.json"),
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train an experimental human-only ESMC-300M attention LoRA for LR pair ranking."
    )
    parser.add_argument("--interactions", default=DEFAULT_INTERACTIONS)
    parser.add_argument("--proteins", default=DEFAULT_PROTEINS)
    parser.add_argument("--families", default=DEFAULT_FAMILIES)
    parser.add_argument("--output-dir")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--split", choices=("family", "resource"), default="family")
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--negative-ratio", type=int, default=5)
    parser.add_argument("--family-folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--inference-batch-size", type=int, default=8)
    parser.add_argument("--max-sequence-length", type=int, default=2048)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--head-hidden-dim", type=int, default=256)
    parser.add_argument("--lora-learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--last-n-layers", type=int, default=8)
    parser.add_argument("--max-train-positives", type=int)
    parser.add_argument("--max-test-positives", type=int)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument(
        "--lora-head-init",
        choices=("matched_initial", "frozen_trained"),
        default="matched_initial",
        help="Initialize the LoRA-stage head from the matched initial state or trained frozen head.",
    )
    parser.add_argument(
        "--freeze-lora-head",
        action="store_true",
        help="Freeze a trained frozen-embedding head so only LoRA parameters update.",
    )
    parser.add_argument("--random-state", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-checkpoint-blocks", action="store_true")
    parser.add_argument(
        "--length-bucketed-batches",
        action="store_true",
        help="Group pair comparisons by maximum sequence length before batching.",
    )
    args = parser.parse_args()

    torch = _torch()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    train_config = TrainConfig(
        split=args.split,
        negative_ratio=args.negative_ratio,
        family_folds=args.family_folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        inference_batch_size=args.inference_batch_size,
        max_sequence_length=args.max_sequence_length,
        projection_dim=args.projection_dim,
        head_hidden_dim=args.head_hidden_dim,
        lora_learning_rate=args.lora_learning_rate,
        head_learning_rate=args.head_learning_rate,
        weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip,
        sampling_seed=args.random_state if args.random_state is not None else args.sampling_seed,
        model_seed=args.random_state if args.random_state is not None else args.model_seed,
        lora_head_init=args.lora_head_init,
        freeze_lora_head=args.freeze_lora_head,
        checkpoint_blocks=not args.no_checkpoint_blocks,
        length_bucketed_batches=args.length_bucketed_batches,
        max_train_positives=args.max_train_positives,
        max_test_positives=args.max_test_positives,
    )
    train_config.validate()
    lora_config = ESMCLoRAConfig(
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        last_n_layers=args.last_n_layers,
    )
    lora_config.validate()
    interactions = pd.read_csv(args.interactions, sep="\t")
    proteins = pd.read_csv(args.proteins, sep="\t")
    families = pd.read_csv(args.families, sep="\t")
    positives, sequences = prepare_human_positives(interactions, proteins, families)
    folds = build_outer_folds(positives, train_config)
    if args.preflight_only:
        lengths = np.asarray([len(sequence) for sequence in sequences.values()], dtype=int)
        print(
            json.dumps(
                {
                    "training_species": ["human"],
                    "n_positive_pairs": int(len(positives)),
                    "n_proteins": int(len(sequences)),
                    "n_endpoint_families": int(
                        len(set(positives["ligand_family"].astype(str)) | set(positives["receptor_family"].astype(str)))
                    ),
                    "resources": sorted(v1._membership_values(positives["resource"])),
                    "split": args.split,
                    "n_folds": int(len(folds)),
                    "folds": [
                        {"fold_index": index, "held_out": fold.held_out, **fold.audit}
                        for index, fold in enumerate(folds)
                    ],
                    "max_sequence_length": int(train_config.max_sequence_length),
                    "n_sequences_truncated": int((lengths > train_config.max_sequence_length).sum()),
                },
                indent=2,
            )
        )
        return
    if not args.output_dir:
        parser.error("--output-dir is required unless --preflight-only is used.")
    if not 0 <= args.fold_index < len(folds):
        parser.error(f"--fold-index must be in [0, {len(folds) - 1}] for split {args.split}.")
    started = time.time()
    manifest = run_fold(
        positives,
        sequences,
        folds[args.fold_index],
        output_dir=Path(args.output_dir),
        train_config=train_config,
        lora_config=lora_config,
        device=device,
        input_paths={
            "interactions": args.interactions,
            "proteins": args.proteins,
            "families": args.families,
        },
        command_argv=[sys.executable, *sys.argv],
    )
    print(
        json.dumps(
            {
                "output_dir": args.output_dir,
                "artifact_status": manifest["artifact_status"],
                "frozen_pca_lgbm_pr_auc": manifest["frozen_pca_lgbm_report"]["pr_auc"],
                "frozen_neural_head_pr_auc": manifest["frozen_metrics"]["pr_auc"],
                "lora_pr_auc": manifest["lora_metrics"]["pr_auc"],
                "lora_pca_lgbm_pr_auc": manifest["lora_pca_lgbm_report"]["pr_auc"],
                "delta_lora_vs_frozen_neural_head_pr_auc": manifest["delta_lora_vs_frozen"]["pr_auc"],
                "delta_lora_vs_frozen_pca_lgbm_pr_auc": manifest["delta_lora_vs_frozen_pca_lgbm_pr_auc"],
                "delta_lora_pca_lgbm_vs_frozen_pca_lgbm_pr_auc": manifest[
                    "delta_lora_pca_lgbm_vs_frozen_pca_lgbm_pr_auc"
                ],
                "elapsed_seconds": time.time() - started,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
