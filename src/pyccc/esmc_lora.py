from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class ESMCLoRAConfig:
    """LoRA settings for the attention projections of an ESMC encoder."""

    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    last_n_layers: int = 8
    target_qkv: bool = True
    target_output: bool = True

    def validate(self) -> None:
        if self.rank < 1:
            raise ValueError("LoRA rank must be positive.")
        if self.alpha <= 0:
            raise ValueError("LoRA alpha must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("LoRA dropout must be in [0, 1).")
        if self.last_n_layers < 1:
            raise ValueError("LoRA last_n_layers must be positive.")
        if not (self.target_qkv or self.target_output):
            raise ValueError("At least one ESMC attention projection must be targeted.")


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional prediction dependency
        raise ImportError("ESMC LoRA requires PyTorch; install pyccc[predict].") from exc
    return torch


def make_lora_linear(linear, *, rank: int, alpha: float, dropout: float):
    """Wrap a frozen ``nn.Linear`` with an additive low-rank update."""

    torch = _torch()
    nn = torch.nn

    class LoRALinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = linear
            for parameter in self.base.parameters():
                parameter.requires_grad_(False)
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scale = self.alpha / self.rank
            self.dropout = nn.Dropout(float(dropout))
            # Keep master adapter weights and Adam moments in FP32 even though
            # the official CUDA ESMC checkpoint is BF16.
            factory = {"device": linear.weight.device, "dtype": torch.float32}
            self.lora_A = nn.Parameter(torch.empty(self.rank, linear.in_features, **factory))
            self.lora_B = nn.Parameter(torch.zeros(linear.out_features, self.rank, **factory))
            nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

        @property
        def in_features(self) -> int:
            return int(self.base.in_features)

        @property
        def out_features(self) -> int:
            return int(self.base.out_features)

        def forward(self, values):
            base = self.base(values)
            update = torch.nn.functional.linear(self.dropout(values).float(), self.lora_A)
            update = torch.nn.functional.linear(update, self.lora_B)
            return base + (update * self.scale).to(base.dtype)

    return LoRALinear()


def inject_esmc_lora(model, config: ESMCLoRAConfig) -> list[str]:
    """Freeze ESMC and add LoRA to the last attention blocks.

    The official ESMC implementation uses one fused QKV projection at
    ``attn.layernorm_qkv[1]`` and one output projection at ``attn.out_proj``.
    """

    config.validate()
    torch = _torch()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    blocks = getattr(getattr(model, "transformer", None), "blocks", None)
    if blocks is None:
        raise TypeError("Expected an ESMC-like model with transformer.blocks.")
    n_layers = len(blocks)
    start = max(0, n_layers - int(config.last_n_layers))
    replaced: list[str] = []
    for index in range(start, n_layers):
        attention = getattr(blocks[index], "attn", None)
        if attention is None:
            raise TypeError(f"ESMC block {index} has no attention module.")
        if config.target_qkv:
            sequence = getattr(attention, "layernorm_qkv", None)
            if sequence is None or len(sequence) < 2 or not isinstance(sequence[1], torch.nn.Linear):
                raise TypeError(f"ESMC block {index} has no supported fused QKV projection.")
            sequence[1] = make_lora_linear(
                sequence[1], rank=config.rank, alpha=config.alpha, dropout=config.dropout
            )
            replaced.append(f"transformer.blocks.{index}.attn.layernorm_qkv.1")
        if config.target_output:
            output = getattr(attention, "out_proj", None)
            if not isinstance(output, torch.nn.Linear):
                raise TypeError(f"ESMC block {index} has no supported output projection.")
            attention.out_proj = make_lora_linear(
                output, rank=config.rank, alpha=config.alpha, dropout=config.dropout
            )
            replaced.append(f"transformer.blocks.{index}.attn.out_proj")
    model._pyccc_trainable_block_flags = tuple(
        any(parameter.requires_grad for parameter in block.parameters())
        for block in blocks
    )
    return replaced


def lora_named_parameters(model) -> Iterable[tuple[str, object]]:
    for name, parameter in model.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            yield name, parameter


def lora_parameter_count(model) -> int:
    return int(sum(parameter.numel() for _, parameter in lora_named_parameters(model)))


def make_directional_pair_head(
    embedding_dim: int,
    projection_dim: int,
    hidden_dim: int,
    *,
    dropout: float = 0.1,
):
    """Build the directional neural head evaluated with the LoRA encoder."""

    torch = _torch()

    class DirectionalPairHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ligand_projection = torch.nn.Sequential(
                torch.nn.LayerNorm(embedding_dim),
                torch.nn.Linear(embedding_dim, projection_dim),
                torch.nn.GELU(),
            )
            self.receptor_projection = torch.nn.Sequential(
                torch.nn.LayerNorm(embedding_dim),
                torch.nn.Linear(embedding_dim, projection_dim),
                torch.nn.GELU(),
            )
            self.classifier = torch.nn.Sequential(
                torch.nn.Linear(projection_dim * 4 + 1, hidden_dim),
                torch.nn.GELU(),
                torch.nn.Dropout(float(dropout)),
                torch.nn.Linear(hidden_dim, 1),
            )

        def forward(self, ligand, receptor):
            ligand = self.ligand_projection(ligand.float())
            receptor = self.receptor_projection(receptor.float())
            cosine = torch.nn.functional.cosine_similarity(ligand, receptor, dim=-1).unsqueeze(-1)
            features = torch.cat(
                [ligand, receptor, torch.abs(ligand - receptor), ligand * receptor, cosine],
                dim=-1,
            )
            return self.classifier(features).squeeze(-1)

    return DirectionalPairHead()


def _adapter_state(model) -> dict[str, object]:
    return {name: parameter.detach().cpu() for name, parameter in lora_named_parameters(model)}


def save_esmc_lora_adapter(
    model,
    output_dir: str | Path,
    *,
    config: ESMCLoRAConfig,
    base_model: str,
    base_revision: str = "",
    base_weight_sha256: str = "",
    metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    """Write adapter-only weights plus an auditable JSON contract."""

    torch = _torch()
    _validate_base_contract(base_model, base_revision, base_weight_sha256)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    state = _adapter_state(model)
    weights = output / "adapter.pt"
    torch.save(state, weights)
    payload: dict[str, object] = {
        "format": "pyccc_esmc_attention_lora_v1",
        "base_model": str(base_model),
        "base_revision": str(base_revision),
        "base_weight_sha256": str(base_weight_sha256),
        "lora": asdict(config),
        "parameter_names": sorted(state),
        "trainable_lora_parameters": int(sum(value.numel() for value in state.values())),
        "adapter_sha256": _sha256(weights),
    }
    payload["adapter_contract_sha256"] = _adapter_contract_sha256(payload)
    if metadata:
        payload["metadata"] = metadata
    (output / "adapter_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_esmc_lora_adapter(
    model,
    adapter_dir: str | Path,
    *,
    strict: bool = True,
    expected_base_model: str | None = None,
    expected_base_revision: str | None = None,
    expected_base_weight_sha256: str | None = None,
) -> dict[str, object]:
    """Inject and load a previously saved pyccc ESMC LoRA adapter."""

    torch = _torch()
    root = Path(adapter_dir)
    payload = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    if payload.get("format") != "pyccc_esmc_attention_lora_v1":
        raise ValueError("Unsupported ESMC LoRA adapter format.")
    _validate_base_contract(
        str(payload.get("base_model", "")),
        str(payload.get("base_revision", "")),
        str(payload.get("base_weight_sha256", "")),
    )
    if payload.get("adapter_contract_sha256") != _adapter_contract_sha256(payload):
        raise ValueError("ESMC LoRA adapter contract checksum mismatch.")
    expected_contract = {
        "base_model": expected_base_model,
        "base_revision": expected_base_revision,
        "base_weight_sha256": expected_base_weight_sha256,
    }
    for key, expected in expected_contract.items():
        if expected is not None and str(payload.get(key, "")) != str(expected):
            raise ValueError(f"ESMC LoRA {key} mismatch: expected {expected}, observed {payload.get(key)}.")
    weights = root / "adapter.pt"
    if payload.get("adapter_sha256") != _sha256(weights):
        raise ValueError("ESMC LoRA adapter checksum mismatch.")
    config = ESMCLoRAConfig(**payload["lora"])
    replaced = inject_esmc_lora(model, config)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    current = dict(model.named_parameters())
    expected_names = {name for name in current if name.endswith((".lora_A", ".lora_B"))}
    state_names = set(state)
    declared_names = set(map(str, payload.get("parameter_names", [])))
    missing = sorted(expected_names - state_names)
    extra = sorted(state_names - expected_names)
    declaration_mismatch = sorted(state_names ^ declared_names)
    invalid_tensors = []
    for name in sorted(state_names & expected_names):
        value = state[name]
        if not isinstance(value, torch.Tensor):
            invalid_tensors.append(f"{name}:not_tensor")
        elif tuple(value.shape) != tuple(current[name].shape):
            invalid_tensors.append(f"{name}:shape")
        elif not torch.isfinite(value).all():
            invalid_tensors.append(f"{name}:nonfinite")
    if strict and (missing or extra or declaration_mismatch or invalid_tensors):
        raise ValueError(
            "Adapter parameter mismatch; "
            f"missing={missing}, extra={extra}, declaration_mismatch={declaration_mismatch}, "
            f"invalid={invalid_tensors}."
        )
    with torch.no_grad():
        for name in sorted(state_names & expected_names):
            value = state[name]
            if isinstance(value, torch.Tensor) and tuple(value.shape) == tuple(current[name].shape):
                current[name].copy_(value.to(device=current[name].device, dtype=current[name].dtype))
    return {**payload, "injected_modules": replaced}


def save_directional_pair_head(
    head,
    output_dir: str | Path,
    *,
    embedding_dim: int,
    projection_dim: int,
    hidden_dim: int,
    dropout: float,
    adapter_contract_sha256: str,
) -> dict[str, object]:
    torch = _torch()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    weights = output / "pair_head.pt"
    torch.save(head.state_dict(), weights)
    payload = {
        "format": "pyccc_esmc_lora_directional_pair_head_v1",
        "embedding_dim": int(embedding_dim),
        "projection_dim": int(projection_dim),
        "hidden_dim": int(hidden_dim),
        "dropout": float(dropout),
        "adapter_contract_sha256": str(adapter_contract_sha256),
        "pair_head_sha256": _sha256(weights),
    }
    payload["pair_head_contract_sha256"] = _canonical_sha256(payload)
    (output / "pair_head_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_directional_pair_head(
    output_dir: str | Path,
    *,
    expected_adapter_contract_sha256: str,
    device: str = "cpu",
):
    torch = _torch()
    output = Path(output_dir)
    payload = json.loads((output / "pair_head_config.json").read_text(encoding="utf-8"))
    if payload.get("format") != "pyccc_esmc_lora_directional_pair_head_v1":
        raise ValueError("Unsupported ESMC LoRA pair-head format.")
    if payload.get("pair_head_contract_sha256") != _canonical_sha256(
        {key: value for key, value in payload.items() if key != "pair_head_contract_sha256"}
    ):
        raise ValueError("ESMC LoRA pair-head contract checksum mismatch.")
    if payload.get("adapter_contract_sha256") != expected_adapter_contract_sha256:
        raise ValueError("ESMC LoRA pair head is bound to a different adapter contract.")
    weights = output / "pair_head.pt"
    if payload.get("pair_head_sha256") != _sha256(weights):
        raise ValueError("ESMC LoRA pair-head checksum mismatch.")
    head = make_directional_pair_head(
        int(payload["embedding_dim"]),
        int(payload["projection_dim"]),
        int(payload["hidden_dim"]),
        dropout=float(payload["dropout"]),
    ).to(device)
    head.load_state_dict(torch.load(weights, map_location=device, weights_only=True), strict=True)
    return head, payload


def esmc_mean_pool(
    model,
    sequences: Sequence[str],
    *,
    max_sequence_length: int = 2048,
    checkpoint_blocks: bool = False,
):
    """Differentiably mean-pool final ESMC residues without stacking hidden states.

    This intentionally bypasses ``ESMC.logits`` (which is inference-only) and
    ``ESMC.forward`` (which materializes every layer's hidden state).
    """

    if not sequences:
        raise ValueError("At least one protein sequence is required.")
    if max_sequence_length < 1:
        raise ValueError("max_sequence_length must be positive.")
    torch = _torch()
    values, mask = esmc_prefix_hidden(
        model,
        sequences,
        stop_layer=0,
        max_sequence_length=max_sequence_length,
    )
    return esmc_mean_pool_from_prefix(
        model,
        values,
        mask,
        start_layer=0,
        checkpoint_blocks=checkpoint_blocks,
    )


def esmc_prefix_hidden(
    model,
    sequences: Sequence[str],
    *,
    stop_layer: int,
    max_sequence_length: int = 2048,
):
    """Encode through a deterministic frozen ESMC prefix and retain tokens."""

    if not sequences:
        raise ValueError("At least one protein sequence is required.")
    if max_sequence_length < 1:
        raise ValueError("max_sequence_length must be positive.")
    clipped = _validate_sequences(sequences, max_sequence_length=max_sequence_length)
    tokens = model._tokenize(clipped)
    mask = tokens.ne(model.tokenizer.pad_token_id)
    values = model.embed(tokens)
    blocks = model.transformer.blocks
    if not 0 <= stop_layer <= len(blocks):
        raise ValueError(f"stop_layer must be in [0, {len(blocks)}].")
    if getattr(model, "_use_flash_attn", False):
        raise RuntimeError("Differentiable pyccc ESMC LoRA training currently requires non-flash attention.")
    for index, block in enumerate(blocks[:stop_layer]):
        if any(parameter.requires_grad for parameter in block.parameters()):
            raise ValueError(f"ESMC prefix block {index} contains trainable parameters and cannot be cached.")
        values = block(values, mask, None, None, None)
    return values, mask


def esmc_mean_pool_from_prefix(
    model,
    values,
    mask,
    *,
    start_layer: int,
    checkpoint_blocks: bool = False,
):
    """Run the ESMC suffix from cached per-token hidden states and mean-pool."""

    torch = _torch()
    blocks = model.transformer.blocks
    if not 0 <= start_layer <= len(blocks):
        raise ValueError(f"start_layer must be in [0, {len(blocks)}].")
    if values.ndim != 3 or mask.ndim != 2 or tuple(values.shape[:2]) != tuple(mask.shape):
        raise ValueError("Cached ESMC prefix values and mask have incompatible shapes.")
    if getattr(model, "_use_flash_attn", False):
        raise RuntimeError("Differentiable pyccc ESMC LoRA training currently requires non-flash attention.")
    trainable_flags = getattr(model, "_pyccc_trainable_block_flags", None)
    if trainable_flags is None or len(trainable_flags) != len(blocks):
        trainable_flags = tuple(
            any(parameter.requires_grad for parameter in block.parameters())
            for block in blocks
        )
        model._pyccc_trainable_block_flags = trainable_flags
    for block, has_trainable in zip(
        blocks[start_layer:],
        trainable_flags[start_layer:],
        strict=True,
    ):
        if checkpoint_blocks and has_trainable:
            values = torch.utils.checkpoint.checkpoint(
                lambda x, m, module=block: module(x, m, None, None, None),
                values,
                mask,
                use_reentrant=False,
            )
        else:
            values = block(values, mask, None, None, None)
    values = model.transformer.norm(values)
    residue_mask = mask.clone()
    residue_mask[:, 0] = False
    lengths = mask.sum(dim=1)
    rows = torch.arange(residue_mask.shape[0], device=residue_mask.device)
    residue_mask[rows, (lengths - 1).clamp_min(0)] = False
    weights = residue_mask.to(values.dtype).unsqueeze(-1)
    denominator = weights.sum(dim=1).clamp_min(1.0)
    return (values * weights).sum(dim=1) / denominator


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _validate_sequences(sequences: Sequence[str], *, max_sequence_length: int) -> list[str]:
    clipped = []
    for index, raw in enumerate(sequences):
        if raw is None:
            raise ValueError(f"Protein sequence {index} is missing.")
        sequence = str(raw).strip()
        if not sequence or sequence.lower() == "nan":
            raise ValueError(f"Protein sequence {index} is empty.")
        if re.fullmatch(r"[A-Z*]+", sequence) is None:
            raise ValueError(f"Protein sequence {index} contains unsupported characters.")
        value = sequence[: int(max_sequence_length)]
        if not value.rstrip("*"):
            raise ValueError(f"Protein sequence {index} has no amino-acid residues.")
        clipped.append(value)
    return clipped


def _validate_base_contract(base_model: str, base_revision: str, base_weight_sha256: str) -> None:
    if not str(base_model).strip():
        raise ValueError("ESMC LoRA base_model must be non-empty.")
    if not str(base_revision).strip():
        raise ValueError("ESMC LoRA base_revision must be resolved and non-empty.")
    if re.fullmatch(r"[0-9a-f]{64}", str(base_weight_sha256).lower()) is None:
        raise ValueError("ESMC LoRA base_weight_sha256 must be a 64-character hex digest.")


def _canonical_sha256(payload: dict[str, object]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _adapter_contract_sha256(payload: dict[str, object]) -> str:
    keys = (
        "format",
        "base_model",
        "base_revision",
        "base_weight_sha256",
        "lora",
        "parameter_names",
        "trainable_lora_parameters",
        "adapter_sha256",
    )
    return _canonical_sha256({key: payload.get(key) for key in keys})
