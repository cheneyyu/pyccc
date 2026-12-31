from __future__ import annotations

import argparse
import contextlib
import json

import pandas as pd

from pyccc.esmc_lora import (
    ESMCLoRAConfig,
    esmc_mean_pool,
    esmc_mean_pool_from_prefix,
    esmc_prefix_hidden,
    inject_esmc_lora,
    make_directional_pair_head,
)


def _autocast(torch, device: str):
    if device.startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _selected_sequences(path: str, n_sequences: int) -> list[str]:
    frame = pd.read_csv(path, sep="\t")
    human = frame.loc[frame["species"].astype(str).eq("human")].copy()
    human["protein_sequence"] = human["protein_sequence"].fillna("").astype(str)
    human = human.loc[human["protein_sequence"].str.fullmatch(r"[A-Z*]+")].copy()
    human["sequence_length"] = human["protein_sequence"].str.len()
    human = human.sort_values(["sequence_length", "gene_id"], kind="stable").reset_index(drop=True)
    if len(human) < n_sequences:
        raise ValueError(f"Need {n_sequences} valid human proteins, observed {len(human)}.")
    positions = [round(index * (len(human) - 1) / (n_sequences - 1)) for index in range(n_sequences)]
    return human.iloc[positions]["protein_sequence"].tolist()


def _gradient_snapshot(model, head) -> dict[str, object]:
    output = {
        f"model.{name}": parameter.grad.detach().float().cpu()
        for name, parameter in model.named_parameters()
        if name.endswith((".lora_A", ".lora_B")) and parameter.grad is not None
    }
    output.update(
        {
            f"head.{name}": parameter.grad.detach().float().cpu()
            for name, parameter in head.named_parameters()
            if parameter.grad is not None
        }
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Check full-path versus frozen-prefix ESMC LoRA equivalence.")
    parser.add_argument(
        "--protein-table",
        default="data/lr_training_v1/animal_v1_training_proteins.tsv",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-sequence-length", type=int, default=2048)
    parser.add_argument("--last-n-layers", type=int, default=8)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--base-atol", type=float, default=2e-3)
    parser.add_argument("--loss-atol", type=float, default=2e-4)
    parser.add_argument("--gradient-atol", type=float, default=2e-3)
    args = parser.parse_args()

    import torch
    from esm.models.esmc import ESMC

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    sequences = _selected_sequences(args.protein_table, 4)
    model = ESMC.from_pretrained("esmc_300m", device=torch.device(device))
    if getattr(model, "_use_flash_attn", False):
        raise RuntimeError("Prefix equivalence requires the non-flash ESMC path used by the trainer.")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    stop_layer = max(0, len(model.transformer.blocks) - args.last_n_layers)
    model.eval()
    with torch.inference_mode(), _autocast(torch, device):
        base_full = esmc_mean_pool(
            model,
            sequences,
            max_sequence_length=args.max_sequence_length,
        )
        prefix, mask = esmc_prefix_hidden(
            model,
            sequences,
            stop_layer=stop_layer,
            max_sequence_length=args.max_sequence_length,
        )
        base_cached = esmc_mean_pool_from_prefix(
            model,
            prefix,
            mask,
            start_layer=stop_layer,
        )
    base_max_abs = float((base_full.float() - base_cached.float()).abs().max().cpu())
    lengths = mask.sum(dim=1).tolist()
    cached_rows = [
        prefix[row, : int(length)].detach().clone()
        for row, length in enumerate(lengths)
    ]
    cached_width = max(int(value.shape[0]) for value in cached_rows)
    cached_prefix = cached_rows[0].new_zeros(
        (len(cached_rows), cached_width, int(cached_rows[0].shape[-1]))
    )
    cached_mask = torch.zeros(
        (len(cached_rows), cached_width),
        dtype=torch.bool,
        device=cached_prefix.device,
    )
    for row, value in enumerate(cached_rows):
        cached_prefix[row, : int(value.shape[0])] = value
        cached_mask[row, : int(value.shape[0])] = True

    inject_esmc_lora(
        model,
        ESMCLoRAConfig(
            rank=args.rank,
            alpha=args.alpha,
            dropout=args.dropout,
            last_n_layers=args.last_n_layers,
        ),
    )
    torch.manual_seed(23)
    head = make_directional_pair_head(int(model.embed.embedding_dim), 128, 256).to(device)

    def run(*, cached: bool):
        model.train()
        head.train()
        model.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        torch.manual_seed(101)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(101)
        with _autocast(torch, device):
            embeddings = (
                esmc_mean_pool_from_prefix(
                    model,
                    cached_prefix,
                    cached_mask,
                    start_layer=stop_layer,
                    checkpoint_blocks=True,
                )
                if cached
                else esmc_mean_pool(
                    model,
                    sequences,
                    max_sequence_length=args.max_sequence_length,
                    checkpoint_blocks=True,
                )
            )
            logits = head(embeddings[:2], embeddings[2:])
            loss = torch.nn.functional.softplus(logits[1] - logits[0])
        loss.backward()
        return float(loss.detach().cpu()), _gradient_snapshot(model, head)

    full_loss, full_gradients = run(cached=False)
    cached_loss, cached_gradients = run(cached=True)
    if set(full_gradients) != set(cached_gradients):
        raise AssertionError("Full and cached paths produced different gradient parameter sets.")
    gradient_max_abs = max(
        float((full_gradients[name] - cached_gradients[name]).abs().max())
        for name in full_gradients
    )
    report = {
        "status": "passed",
        "device": device,
        "sequence_lengths": [len(sequence) for sequence in sequences],
        "max_sequence_length": int(args.max_sequence_length),
        "prefix_stop_layer": int(stop_layer),
        "base_embedding_max_abs": base_max_abs,
        "full_loss": full_loss,
        "cached_loss": cached_loss,
        "loss_abs_difference": abs(full_loss - cached_loss),
        "gradient_max_abs_difference": gradient_max_abs,
        "thresholds": {
            "base_atol": float(args.base_atol),
            "loss_atol": float(args.loss_atol),
            "gradient_atol": float(args.gradient_atol),
        },
    }
    if base_max_abs > args.base_atol:
        report["status"] = "failed"
    if abs(full_loss - cached_loss) > args.loss_atol:
        report["status"] = "failed"
    if gradient_max_abs > args.gradient_atol:
        report["status"] = "failed"
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
