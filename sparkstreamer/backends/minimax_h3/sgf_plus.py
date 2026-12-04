# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import functools
import types
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

H3_SGF_PLUS_VERSION = "h3-sgf-plus.v1"
CONTEXT_ADAPTER = "context"
DENOISER_ADAPTER = "default"
CONDITION_ROLES = ("per_role", "context", "denoiser")


@dataclass(frozen=True)
class SparkARSGFPlusConfig:
    enabled: bool = False
    split_rola: bool = True
    condition_role: str = "per_role"

    def __post_init__(self) -> None:
        for name in ("enabled", "split_rola"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"model.sgf_plus.{name} must be a boolean")
        if self.condition_role not in CONDITION_ROLES:
            raise ValueError(f"model.sgf_plus.condition_role must be one of {list(CONDITION_ROLES)}")

    @classmethod
    def from_mapping(cls, values: Any) -> SparkARSGFPlusConfig:
        if not isinstance(values, Mapping):
            raise ValueError("model.sgf_plus must be a mapping")
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown model.sgf_plus keys {sorted(unknown)}")
        if "enabled" not in values:
            raise ValueError("model.sgf_plus.enabled must be set explicitly (true or false)")
        return cls(**dict(values))

    def as_dict(self) -> dict[str, Any]:
        return {"split_rola": self.split_rola, "condition_role": self.condition_role}


def sgf_plus_config(model_cfg: Mapping[str, Any] | None) -> SparkARSGFPlusConfig | None:
    values = (model_cfg or {}).get("sgf_plus")
    if values is None:
        return None
    config = SparkARSGFPlusConfig.from_mapping(values)
    return config if config.enabled else None


class SparkARLoraRoles:

    __slots__ = ("mask", "uniform", "_weights")

    def __init__(self, mask: Any = None, uniform: bool | None = None) -> None:
        if (mask is None) == (uniform is None):
            raise ValueError("SparkARLoraRoles takes either a mask or a uniform role")
        self.mask = mask
        self.uniform = uniform
        self._weights: dict[Any, tuple[Any, Any]] = {}

    def weights(self, dtype: Any) -> tuple[Any, Any]:
        if dtype not in self._weights:
            writer = self.mask.to(dtype=dtype).unsqueeze(-1)
            self._weights[dtype] = (writer, 1 - writer)
        return self._weights[dtype]


def local_roles(global_mask: Any, *, sp_enabled: bool) -> SparkARLoraRoles:
    mask = global_mask
    if sp_enabled:
        from .distributed import contiguous_packed_bounds, get_sp_rank, get_sp_size

        start, stop = contiguous_packed_bounds(int(mask.shape[0]), sp_size=get_sp_size(), sp_rank=get_sp_rank())
        mask = mask[start:stop]
    writers = int(mask.sum())
    if writers == int(mask.numel()):
        return SparkARLoraRoles(uniform=True)
    if writers == 0:
        return SparkARLoraRoles(uniform=False)
    return SparkARLoraRoles(mask=mask.contiguous())


def condition_copy_rows(control: Any) -> int:
    import torch

    from .sgf_attention_av import SparkARSGFAttentionAV

    layout = control.layout
    parts = [layout.condition_indices] if isinstance(control, SparkARSGFAttentionAV) else [
        layout.condition_indices,
        layout.audio_indices,
    ]
    rows = torch.cat([torch.as_tensor(part, dtype=torch.long).flatten().cpu() for part in parts])
    if not torch.equal(rows.sort().values, torch.arange(rows.numel())):
        raise ValueError("SGF+ per_role needs the prefix rows at the start of the document")
    return int(rows.numel())


def refiner_writes(config: SparkARSGFPlusConfig, control: Any) -> bool:
    if config.condition_role == "per_role":
        return bool(control.commit_cache) if control.mode == "rollout" else True
    return config.condition_role == "context"


def sgf_plus_row_roles(control: Any, total_rows: int, *, condition_role: str, device: Any) -> Any:
    import torch

    from .sgf_attention_av import SparkARSGFAttentionAV

    if condition_role not in CONDITION_ROLES:
        raise ValueError(f"unknown SGF+ condition_role {condition_role!r}")
    layout = control.layout
    base = int(layout.position_ids.shape[0])
    copy = int(getattr(control, "condition_copy", 0))
    if base + copy != int(total_rows):
        raise ValueError("SGF+ roles: the SGF control's layout differs from the packed sequence")
    if copy and (condition_role != "per_role" or control.mode != "replay"):
        raise ValueError("SGF+ roles: only a per_role replay carries a condition copy")
    audio_chunked = isinstance(control, SparkARSGFAttentionAV)

    def put(roles: Any, indices: Any, value: bool) -> None:
        index = torch.as_tensor(indices, dtype=torch.long, device=device)
        if index.numel():
            roles[index] = value

    if control.mode == "rollout":
        writes = bool(control.commit_cache)
        if condition_role == "per_role":
            return torch.full((int(total_rows),), writes, dtype=torch.bool, device=device)
        roles = torch.full((int(total_rows),), condition_role == "context", dtype=torch.bool, device=device)
        put(roles, layout.noisy_video_indices, writes)
        if audio_chunked:
            put(roles, layout.audio_indices, writes)
        return roles
    if control.mode != "replay":
        raise ValueError(f"SGF+ roles: unknown SGF mode {control.mode!r}")
    roles = torch.full((int(total_rows),), condition_role != "denoiser", dtype=torch.bool, device=device)
    put(roles, layout.clean_video_indices, True)
    put(roles, layout.noisy_video_indices, False)
    if audio_chunked:
        put(roles, layout.clean_audio_indices, True)
        put(roles, layout.noisy_audio_indices, False)
    if copy:
        roles[base:] = False
    return roles


def writer_chunk(control: Any, noisy: bool) -> bool:
    if control.mode == "replay":
        return not noisy
    return bool(control.commit_cache)


_ROLE_STACK: list[Any] = []


@contextmanager
def role_scope(roles: Any) -> Iterator[None]:
    _ROLE_STACK.append(roles)
    try:
        yield
    finally:
        _ROLE_STACK.pop()


def current_roles() -> Any:
    return _ROLE_STACK[-1] if _ROLE_STACK else None


def _role_lora_forward(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
    import torch

    roles = current_roles()
    if roles is None:
        raise RuntimeError("SGF+ LoRA layer ran outside an SGF forward (no row roles)")
    if self.disable_adapters or self.merged:
        raise RuntimeError("SGF+ needs both role adapters active and unmerged")
    result = self.base_layer(x, *args, **kwargs)
    result_dtype = result.dtype
    uniform = roles if isinstance(roles, bool) else roles.uniform
    if uniform is not None:
        name, other = (CONTEXT_ADAPTER, DENOISER_ADAPTER) if uniform else (DENOISER_ADAPTER, CONTEXT_ADAPTER)
        lora_A, lora_B = self.lora_A[name], self.lora_B[name]
        x = self._cast_input_dtype(x, lora_A.weight.dtype)
        result = result + lora_B(lora_A(self.lora_dropout[name](x))) * self.scaling[name]
        unused = (self.lora_A[other].weight, self.lora_B[other].weight)
        if torch.is_grad_enabled() and any(p.requires_grad for p in unused):
            result = result + (unused[0].sum() + unused[1].sum()).to(result.dtype) * 0
        return result.to(result_dtype)
    if x.shape[-2] != roles.mask.shape[0]:
        raise RuntimeError(
            f"SGF+ row roles cover {roles.mask.shape[0]} rows, the LoRA input has {x.shape[-2]}"
        )
    x = self._cast_input_dtype(x, self.lora_A[DENOISER_ADAPTER].weight.dtype)
    writer, denoiser = roles.weights(x.dtype)
    for name, weight in ((DENOISER_ADAPTER, denoiser), (CONTEXT_ADAPTER, writer)):
        hidden = self.lora_A[name](self.lora_dropout[name](x)) * weight
        result = result + self.lora_B[name](hidden) * self.scaling[name]
    return result.to(result_dtype)


def _wrap_block_forward(block: Any) -> None:
    if "forward" in vars(block):
        raise ValueError("SGF+ expects transformer blocks without an instance forward")
    original = block.forward

    @functools.wraps(original)
    def forward(*args: Any, **kwargs: Any) -> Any:
        control = args[4] if len(args) > 4 else kwargs.get("attention_mask")
        roles = getattr(control, "lora_roles", None)
        if roles is None:
            raise RuntimeError("SGF+ transformer block received no row roles")
        if _ROLE_STACK:
            raise RuntimeError("SGF+ role scopes must not nest across transformer blocks")
        with role_scope(roles):
            return original(*args, **kwargs)

    block.forward = forward


def _scoped_call(module: Any, writes: bool, hidden: Any) -> Any:
    with role_scope(bool(writes)):
        return module(hidden)


def run_token_refiner(refiner: Any, hidden: Any, writes: bool) -> Any:
    import torch

    for block in refiner.refiner_blocks:
        call = functools.partial(_scoped_call, block, writes)
        if torch.is_grad_enabled() and getattr(refiner, "gradient_checkpointing", False):
            hidden = refiner._gradient_checkpointing_func(call, hidden)
        else:
            hidden = call(hidden)
    return refiner.final_norm(hidden)


def attach_context_rola(transformer: Any) -> list[Any]:
    import copy

    modules = []
    for block in transformer.transformer_blocks:
        attn = block.attn
        rola = getattr(attn, "rola", None)
        if rola is None:
            raise ValueError("model.sgf_plus.split_rola needs RoLA attached first")
        if getattr(attn, "rola_context", None) is not None:
            raise ValueError("SGF+ writer RoLA is already attached")
        attn.rola_context = copy.deepcopy(rola)
        modules.append(attn.rola_context)
    return modules


def _key_by_parameter(lora: Any) -> dict[int, str]:
    return {id(parameter): key for key, parameter in lora.parameter_by_key.items()}


def _context_key(key: str) -> str:
    for leaf in ("lora_A", "lora_B"):
        suffix = f".{leaf}.weight"
        if key.endswith(suffix):
            return key[: -len(suffix)] + f".{leaf}.{CONTEXT_ADAPTER}.weight"
    raise ValueError(f"SGF+ cannot derive a writer key from {key!r}")


def _add_writer_adapters(lora: Any, keys: Mapping[int, str], pairs: dict, added: dict) -> None:
    import torch
    from peft.tuners.lora.layer import Linear as PeftLinear

    for target in lora.targets:
        layer = lora.model.get_submodule(f"base_model.model.{target}")
        if not isinstance(layer, PeftLinear) or set(layer.lora_A) != {DENOISER_ADAPTER}:
            raise ValueError(f"SGF+ expects one plain PEFT LoRA adapter at {target!r}")
        if getattr(layer, "lora_variant", {}) or "forward" in vars(layer):
            raise ValueError(f"SGF+ cannot route a LoRA variant or a patched forward at {target!r}")
        layer.update_layer(CONTEXT_ADAPTER, r=lora.rank, lora_alpha=lora.alpha, config=lora.peft_config)
        for leaf in ("lora_A", "lora_B"):
            source = getattr(layer, leaf)[DENOISER_ADAPTER].weight
            writer = getattr(layer, leaf)[CONTEXT_ADAPTER].weight
            with torch.no_grad():
                writer.data = source.detach().clone()
            writer.requires_grad_(True)
            key = keys[id(source)]
            writer_key = _context_key(key)
            pairs[writer_key] = key
            added[writer_key] = writer
        if layer.scaling[CONTEXT_ADAPTER] != layer.scaling[DENOISER_ADAPTER]:
            raise AssertionError("SGF+ writer and denoiser LoRA scalings differ")
        layer.forward = types.MethodType(_role_lora_forward, layer)


def enable_h3_sgf_plus(lora: Any, transformer: Any, config: SparkARSGFPlusConfig) -> None:
    import torch

    if getattr(lora, "sgf_plus", None) is not None:
        raise ValueError("SGF+ is already enabled on this LoRA runtime")
    if getattr(transformer, "_h3_sgf_plus", None) is not None:
        raise ValueError("SGF+ is already enabled on this transformer")
    keys = _key_by_parameter(lora)
    pairs: OrderedDict[str, str] = OrderedDict()
    added: OrderedDict[str, Any] = OrderedDict()
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() and torch.cuda.is_initialized() else []
    with torch.random.fork_rng(devices=devices):
        _add_writer_adapters(lora, keys, pairs, added)
    rola_writer_keys: list[str] = []
    if config.split_rola:
        rola_keys = set(getattr(lora, "rola_keys", ()))
        if not rola_keys:
            raise ValueError("model.sgf_plus.split_rola needs a registered model.rola")
        for block in transformer.transformer_blocks:
            attn = block.attn
            writer_rola = getattr(attn, "rola_context", None)
            if writer_rola is None:
                raise ValueError("model.sgf_plus.split_rola needs attn.rola_context (attach_context_rola)")
            for name, parameter in attn.rola.named_parameters():
                key = keys[id(parameter)]
                if key not in rola_keys or ".attn.rola." not in key:
                    raise ValueError(f"SGF+ found an unregistered RoLA parameter {key!r}")
                writer = writer_rola.get_parameter(name)
                with torch.no_grad():
                    writer.copy_(parameter.detach())
                writer.requires_grad_(True)
                writer_key = key.replace(".attn.rola.", ".attn.rola_context.")
                pairs[writer_key] = key
                added[writer_key] = writer
                rola_writer_keys.append(writer_key)
    clash = set(added) & set(lora.parameter_by_key)
    if clash:
        raise ValueError(f"SGF+ writer keys collide with existing keys: {sorted(clash)[:4]}")
    for key, parameter in added.items():
        lora.parameter_by_key[key] = parameter
    lora.rola_keys = tuple(sorted((*lora.rola_keys, *rola_writer_keys)))
    lora.context_pairs = pairs
    lora.sgf_plus = {
        "schema": "sparkstreamer.minimax-h3-sgf-plus.v1",
        "version": H3_SGF_PLUS_VERSION,
        "config": config.as_dict(),
        "writer_parameters": sum(int(parameter.numel()) for parameter in added.values()),
    }
    for block in transformer.transformer_blocks:
        _wrap_block_forward(block)
    transformer._h3_sgf_plus = config


def split_context_initialization(
    expected: Mapping[str, Any], translated: Mapping[str, Any], pairs: Mapping[str, str]
) -> tuple[dict[str, Any], dict[str, str]]:
    if not pairs or set(pairs) & set(translated):
        return dict(expected), {}
    return {key: value for key, value in expected.items() if key not in pairs}, dict(pairs)


__all__ = [
    "CONDITION_ROLES",
    "CONTEXT_ADAPTER",
    "DENOISER_ADAPTER",
    "H3_SGF_PLUS_VERSION",
    "SparkARLoraRoles",
    "SparkARSGFPlusConfig",
    "attach_context_rola",
    "condition_copy_rows",
    "current_roles",
    "enable_h3_sgf_plus",
    "local_roles",
    "refiner_writes",
    "role_scope",
    "run_token_refiner",
    "sgf_plus_config",
    "sgf_plus_row_roles",
    "split_context_initialization",
    "writer_chunk",
]
