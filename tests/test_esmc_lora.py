from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from pyccc.esmc_lora import (
    ESMCLoRAConfig,
    esmc_mean_pool,
    esmc_mean_pool_from_prefix,
    esmc_prefix_hidden,
    inject_esmc_lora,
    load_directional_pair_head,
    load_esmc_lora_adapter,
    lora_parameter_count,
    make_directional_pair_head,
    save_directional_pair_head,
    save_esmc_lora_adapter,
)


class _ToyAttention(torch.nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.layernorm_qkv = torch.nn.Sequential(
            torch.nn.LayerNorm(dimension),
            torch.nn.Linear(dimension, dimension * 3, bias=False),
        )
        self.out_proj = torch.nn.Linear(dimension, dimension, bias=False)

    def forward(self, values):
        query, _, _ = self.layernorm_qkv(values).chunk(3, dim=-1)
        return self.out_proj(query)


class _ToyBlock(torch.nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.attn = _ToyAttention(dimension)

    def forward(self, values, sequence_id, frames, frames_mask, chain_id):
        del sequence_id, frames, frames_mask, chain_id
        return values + self.attn(values)


class _ToyESMC(torch.nn.Module):
    def __init__(self, *, layers: int = 3, dimension: int = 8):
        super().__init__()
        self.embed = torch.nn.Embedding(32, dimension)
        self.transformer = torch.nn.Module()
        self.transformer.blocks = torch.nn.ModuleList([_ToyBlock(dimension) for _ in range(layers)])
        self.transformer.norm = torch.nn.LayerNorm(dimension)
        self.tokenizer = SimpleNamespace(pad_token_id=0)
        self._use_flash_attn = False

    def _tokenize(self, sequences):
        rows = []
        width = max(len(sequence) for sequence in sequences) + 2
        for sequence in sequences:
            values = [1, *([2] * len(sequence)), 3]
            rows.append(values + [0] * (width - len(values)))
        return torch.tensor(rows, dtype=torch.long)


def test_inject_esmc_lora_targets_only_last_attention_blocks():
    torch.manual_seed(0)
    model = _ToyESMC(layers=3, dimension=8)
    before = esmc_mean_pool(model, ["AAAA", "AA"])
    modules = inject_esmc_lora(
        model,
        ESMCLoRAConfig(rank=2, alpha=4.0, dropout=0.0, last_n_layers=2),
    )
    after = esmc_mean_pool(model, ["AAAA", "AA"])

    assert len(modules) == 4
    assert all("blocks.0" not in name for name in modules)
    assert lora_parameter_count(model) == 2 * (8 * 2 + 24 * 2 + 8 * 2 + 8 * 2)
    assert torch.allclose(before, after)
    assert all(
        parameter.requires_grad == name.endswith((".lora_A", ".lora_B"))
        for name, parameter in model.named_parameters()
    )


def test_esmc_lora_adapter_round_trip(tmp_path):
    torch.manual_seed(1)
    config = ESMCLoRAConfig(rank=2, alpha=4.0, dropout=0.0, last_n_layers=1)
    source = _ToyESMC(layers=2, dimension=8)
    inject_esmc_lora(source, config)
    with torch.no_grad():
        for name, parameter in source.named_parameters():
            if name.endswith(".lora_B"):
                parameter.fill_(0.25)
    payload = save_esmc_lora_adapter(
        source,
        tmp_path,
        config=config,
        base_model="toy",
        base_revision="revision-1",
        base_weight_sha256="a" * 64,
    )

    target = _ToyESMC(layers=2, dimension=8)
    loaded = load_esmc_lora_adapter(target, tmp_path)

    assert payload["adapter_sha256"] == loaded["adapter_sha256"]
    source_state = {
        name: value.detach().cpu()
        for name, value in source.named_parameters()
        if name.endswith((".lora_A", ".lora_B"))
    }
    target_state = {
        name: value.detach().cpu()
        for name, value in target.named_parameters()
        if name.endswith((".lora_A", ".lora_B"))
    }
    assert source_state.keys() == target_state.keys()
    assert all(torch.equal(source_state[name], target_state[name]) for name in source_state)


def test_adapter_loader_rejects_non_lora_state_key(tmp_path):
    config = ESMCLoRAConfig(rank=2, alpha=4.0, dropout=0.0, last_n_layers=1)
    source = _ToyESMC(layers=2, dimension=8)
    inject_esmc_lora(source, config)
    save_esmc_lora_adapter(
        source,
        tmp_path,
        config=config,
        base_model="toy",
        base_revision="revision-1",
        base_weight_sha256="b" * 64,
    )
    state = torch.load(tmp_path / "adapter.pt", weights_only=True)
    state["embed.weight"] = source.embed.weight.detach().cpu()
    torch.save(state, tmp_path / "adapter.pt")
    config_payload = json.loads((tmp_path / "adapter_config.json").read_text())
    config_payload["adapter_sha256"] = hashlib.sha256((tmp_path / "adapter.pt").read_bytes()).hexdigest()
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
    canonical = {key: config_payload.get(key) for key in keys}
    config_payload["adapter_contract_sha256"] = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    (tmp_path / "adapter_config.json").write_text(json.dumps(config_payload))

    with pytest.raises(ValueError, match="extra=.*embed.weight"):
        load_esmc_lora_adapter(_ToyESMC(layers=2, dimension=8), tmp_path)


def test_bfloat_base_keeps_lora_master_parameters_float32():
    model = _ToyESMC(layers=2, dimension=8).to(torch.bfloat16)
    inject_esmc_lora(model, ESMCLoRAConfig(rank=2, alpha=4.0, dropout=0.0, last_n_layers=1))
    lora = [parameter for name, parameter in model.named_parameters() if name.endswith((".lora_A", ".lora_B"))]
    assert lora
    assert {parameter.dtype for parameter in lora} == {torch.float32}


def test_pair_head_is_bound_to_adapter_contract(tmp_path):
    head = make_directional_pair_head(8, 4, 6, dropout=0.1)
    payload = save_directional_pair_head(
        head,
        tmp_path,
        embedding_dim=8,
        projection_dim=4,
        hidden_dim=6,
        dropout=0.1,
        adapter_contract_sha256="c" * 64,
    )
    loaded, observed = load_directional_pair_head(
        tmp_path,
        expected_adapter_contract_sha256="c" * 64,
    )
    assert observed["pair_head_sha256"] == payload["pair_head_sha256"]
    values = torch.randn(3, 8)
    head.eval()
    loaded.eval()
    assert torch.allclose(head(values, values), loaded(values, values))


def test_checkpointed_training_reaches_lora_a_after_b_moves():
    torch.manual_seed(4)
    model = _ToyESMC(layers=3, dimension=8)
    inject_esmc_lora(model, ESMCLoRAConfig(rank=2, alpha=4.0, dropout=0.0, last_n_layers=2))
    base_before = model.embed.weight.detach().clone()
    parameters = [parameter for name, parameter in model.named_parameters() if name.endswith((".lora_A", ".lora_B"))]
    optimizer = torch.optim.SGD(parameters, lr=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        esmc_mean_pool(model, ["AAAA", "AAA"], checkpoint_blocks=True).square().mean().backward()
        optimizer.step()
    a_gradients = [
        parameter.grad
        for name, parameter in model.named_parameters()
        if name.endswith(".lora_A")
    ]
    assert all(gradient is not None and torch.count_nonzero(gradient) > 0 for gradient in a_gradients)
    assert torch.equal(model.embed.weight, base_before)


def test_cached_frozen_prefix_matches_full_path_outputs_and_lora_gradients():
    torch.manual_seed(8)
    model = _ToyESMC(layers=3, dimension=8)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    sequences = ["AAAA", "AA"]
    prefix, mask = esmc_prefix_hidden(model, sequences, stop_layer=2)
    inject_esmc_lora(
        model,
        ESMCLoRAConfig(rank=2, alpha=4.0, dropout=0.0, last_n_layers=1),
    )
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".lora_B"):
                parameter.fill_(0.1)

    full = esmc_mean_pool(model, sequences, checkpoint_blocks=True)
    cached = esmc_mean_pool_from_prefix(
        model,
        prefix.detach(),
        mask,
        start_layer=2,
        checkpoint_blocks=True,
    )
    assert torch.allclose(full, cached, atol=1e-6, rtol=1e-6)

    lora = {
        name: parameter
        for name, parameter in model.named_parameters()
        if name.endswith((".lora_A", ".lora_B"))
    }
    full.square().sum().backward()
    full_gradients = {name: parameter.grad.detach().clone() for name, parameter in lora.items()}
    model.zero_grad(set_to_none=True)
    cached = esmc_mean_pool_from_prefix(
        model,
        prefix.detach(),
        mask,
        start_layer=2,
        checkpoint_blocks=True,
    )
    cached.square().sum().backward()
    assert all(
        torch.allclose(full_gradients[name], parameter.grad, atol=1e-6, rtol=1e-6)
        for name, parameter in lora.items()
    )


def test_adapter_save_requires_immutable_base_identity(tmp_path):
    model = _ToyESMC(layers=2, dimension=8)
    config = ESMCLoRAConfig(rank=2, alpha=4.0, dropout=0.0, last_n_layers=1)
    inject_esmc_lora(model, config)
    with pytest.raises(ValueError, match="base_revision"):
        save_esmc_lora_adapter(
            model,
            tmp_path,
            config=config,
            base_model="toy",
            base_revision="",
            base_weight_sha256="d" * 64,
        )
