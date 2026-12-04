# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

import json
import re
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from sparkstreamer.errors import BackendContractError

H3_LORA_TARGET_COUNT = 312
H3_LORA_TRAINABLE_PARAMETERS = 2_075_394_048
H3_LORA_RANK = 384
H3_STAGE1R_SMOKE_LORA_RANK = 64
H3_LORA_PARAMETERS_PER_RANK = H3_LORA_TRAINABLE_PARAMETERS // H3_LORA_RANK
H3_LORA_SUFFIXES = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)


def _indexed_prefixes(
    modules: Mapping[str, Any], pattern: str, expected: int, label: str
) -> tuple[str, ...]:
    expression = re.compile(pattern)
    found: dict[int, str] = {}
    for name in modules:
        match = expression.fullmatch(name)
        if match:
            index = int(match.group(1))
            if index in found:
                raise BackendContractError(f"duplicate {label} block index {index}")
            found[index] = name
    required = set(range(expected))
    if set(found) != required:
        raise BackendContractError(
            f"{label} topology differs: missing={sorted(required - set(found))} "
            f"extra={sorted(set(found) - required)}"
        )
    return tuple(found[index] for index in range(expected))


def discover_h3_lora_targets(model: Any) -> tuple[str, ...]:

    try:
        import torch
    except ImportError as exc:
        raise BackendContractError("PyTorch is required for H3 LoRA discovery") from exc
    modules = dict(model.named_modules())
    main = _indexed_prefixes(
        modules,
        r"(?:.*\.)?transformer_blocks\.(\d+)",
        50,
        "MiniMax-H3 main transformer",
    )
    refiner = _indexed_prefixes(
        modules,
        r"(?:.*\.)?token_refiner\.refiner_blocks\.(\d+)",
        2,
        "MiniMax-H3 token refiner",
    )
    blocks = main + refiner
    for block in blocks:
        attention = modules.get(f"{block}.attn")
        if attention is None or getattr(attention, "fused_projections", None) is not False:
            raise BackendContractError(f"H3 LoRA requires split Q/K/V projections at {block!r}")
    targets = tuple(sorted(f"{block}.{suffix}" for block in blocks for suffix in H3_LORA_SUFFIXES))
    if len(targets) != H3_LORA_TARGET_COUNT or len(set(targets)) != len(targets):
        raise AssertionError("internal H3 LoRA target-count error")
    invalid = [
        name
        for name in targets
        if name not in modules or not isinstance(modules[name], torch.nn.Linear)
    ]
    if invalid:
        raise BackendContractError(
            f"H3 LoRA expected nn.Linear targets; first invalid={invalid[:8]}"
        )
    return targets


@dataclass
class SparkARLoRARuntime:
    model: Any
    targets: tuple[str, ...]
    parameter_by_key: OrderedDict[str, Any]
    peft_config: Any
    peft_module: Any
    base_identity: Mapping[str, Any]
    rank: int
    alpha: int
    rola: dict[str, Any] | None = None
    rola_keys: tuple[str, ...] = field(default=())
    sgf_plus: dict[str, Any] | None = None
    context_pairs: OrderedDict[str, str] = field(default_factory=OrderedDict)

    @property
    def lora_keys(self) -> tuple[str, ...]:
        return tuple(key for key in self.parameter_by_key if key not in set(self.rola_keys))

    @property
    def parameters(self) -> tuple[Any, ...]:
        return tuple(self.parameter_by_key.values())

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters)

    def state_dict(self) -> OrderedDict[str, Any]:
        return OrderedDict(
            (key, parameter.detach()) for key, parameter in self.parameter_by_key.items()
        )

    def load_state_dict(self, values: Mapping[str, Any], *, broadcast: bool = True) -> None:
        import torch
        import torch.distributed as dist

        if set(values) != set(self.parameter_by_key):
            raise BackendContractError(
                "H3 LoRA checkpoint keys differ: "
                f"missing={sorted(set(self.parameter_by_key) - set(values))[:8]} "
                f"extra={sorted(set(values) - set(self.parameter_by_key))[:8]}"
            )
        with torch.no_grad():
            for key, parameter in self.parameter_by_key.items():
                value = values[key]
                if tuple(value.shape) != tuple(parameter.shape):
                    raise BackendContractError(f"H3 LoRA shape differs for {key!r}")
                if value.dtype != parameter.dtype:
                    raise BackendContractError(f"H3 LoRA dtype differs for {key!r}")
                parameter.copy_(value.to(device=parameter.device))
                if broadcast and dist.is_available() and dist.is_initialized():
                    dist.broadcast(parameter, src=0)

    def metadata(self) -> dict[str, Any]:
        values = {
            "schema": "sparkstreamer.minimax-h3-lora.v1",
            "peft_version": str(self.peft_module.__version__),
            "rank": self.rank,
            "alpha": self.alpha,
            "target_count": len(self.targets),
            "target_modules": list(self.targets),
            "state_keys": list(self.parameter_by_key),
            "state_shapes": {
                key: list(parameter.shape) for key, parameter in self.parameter_by_key.items()
            },
            "state_dtypes": {
                key: str(parameter.dtype).removeprefix("torch.")
                for key, parameter in self.parameter_by_key.items()
            },
            "trainable_parameters": self.parameter_count,
            "base_identity": json.loads(json.dumps(dict(self.base_identity), sort_keys=True)),
        }
        if self.rola is not None:
            values["rola"] = json.loads(json.dumps(self.rola, sort_keys=True))
        if self.sgf_plus is not None:
            values["sgf_plus"] = json.loads(json.dumps(self.sgf_plus, sort_keys=True))
        return values


def inject_h3_lora(
    model: Any,
    adapter_cfg: Mapping[str, Any],
    *,
    base_identity: Mapping[str, Any],
) -> tuple[Any, SparkARLoRARuntime]:

    try:
        import peft
        import torch
        import torch.distributed.tensor
    except ImportError as exc:
        raise BackendContractError("H3 LoRA requires peft==0.20.0") from exc

    rank = int(adapter_cfg.get("rank", 0))
    alpha = int(adapter_cfg.get("alpha", 0))
    if rank not in {H3_LORA_RANK, H3_STAGE1R_SMOKE_LORA_RANK} or alpha != rank:
        raise BackendContractError("H3 adapter requires rank=alpha=384 (or 64 for Stage1-R smoke)")
    targets = discover_h3_lora_targets(model)
    configuration = peft.LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=float(adapter_cfg.get("dropout", 0.0)),
        target_modules=list(targets),
        bias="none",
        init_lora_weights=True,
    )
    wrapped = peft.get_peft_model(
        model,
        configuration,
        adapter_name="default",
        autocast_adapter_dtype=False,
    )
    realized = tuple(sorted(str(name) for name in wrapped.base_model.targeted_module_names))
    if realized != targets:
        raise BackendContractError(
            "PEFT realized a different H3 topology: "
            f"missing={sorted(set(targets) - set(realized))[:8]} "
            f"extra={sorted(set(realized) - set(targets))[:8]}"
        )
    wrapped.peft_config["default"].target_modules = set(targets)
    for parameter in wrapped.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.to(torch.bfloat16)
    keep_vars = wrapped.state_dict(keep_vars=True)
    standard = peft.get_peft_model_state_dict(
        wrapped,
        state_dict=keep_vars,
        adapter_name="default",
        save_embedding_layers=False,
    )
    parameter_by_key: OrderedDict[str, Any] = OrderedDict()
    for key in sorted(standard):
        value = standard[key]
        if not isinstance(value, torch.nn.Parameter):
            raise BackendContractError(f"PEFT state {key!r} is not a Parameter")
        parameter_by_key[key] = value
    trainable = tuple(parameter for parameter in wrapped.parameters() if parameter.requires_grad)
    if {id(value) for value in trainable} != {id(value) for value in parameter_by_key.values()}:
        raise BackendContractError("all and only H3 LoRA parameters must be trainable")
    if len(parameter_by_key) != 2 * H3_LORA_TARGET_COUNT:
        raise BackendContractError("H3 LoRA must expose one A/B tensor pair per target")
    runtime = SparkARLoRARuntime(
        model=wrapped,
        targets=targets,
        parameter_by_key=parameter_by_key,
        peft_config=wrapped.peft_config["default"],
        peft_module=peft,
        base_identity=dict(base_identity),
        rank=rank,
        alpha=alpha,
    )
    expected = int(adapter_cfg.get("expected_trainable_parameters", H3_LORA_TRAINABLE_PARAMETERS))
    if runtime.parameter_count != expected:
        raise BackendContractError(
            f"H3 LoRA trainable parameters={runtime.parameter_count:,}, expected={expected:,}"
        )
    if any(parameter.dtype != torch.bfloat16 for parameter in runtime.parameters):
        raise BackendContractError("all H3 LoRA parameters must remain BF16")
    return wrapped, runtime


def register_h3_rola(runtime: SparkARLoRARuntime, rola_config: Mapping[str, Any], version: str) -> None:
    if runtime.rola is not None:
        raise BackendContractError("H3 RoLA is already registered")
    named = [(name, parameter) for name, parameter in runtime.model.named_parameters() if ".attn.rola." in name]
    names = [name for name, _ in named]
    expected = {
        f"transformer_blocks.{index}.attn.rola.{leaf}"
        for index in range(50)
        for leaf in ("proj_q.weight", "proj_k.weight", "gate_proj.weight", "gate_bias")
    }
    realized = {name.split("base_model.model.", 1)[-1] for name in names}
    if realized != expected or len(names) != len(expected):
        raise BackendContractError(
            "H3 RoLA topology differs: "
            f"missing={sorted(expected - realized)[:4]} extra={sorted(realized - expected)[:4]}"
        )
    if set(names) & set(runtime.parameter_by_key):
        raise BackendContractError("H3 RoLA keys collide with LoRA keys")
    for name, parameter in sorted(named):
        parameter.requires_grad_(True)
        runtime.parameter_by_key[name] = parameter
    runtime.rola_keys = tuple(sorted(names))
    runtime.rola = {
        "schema": "sparkstreamer.minimax-h3-rola.v1",
        "version": str(version),
        "config": dict(rola_config),
        "trainable_parameters": sum(int(parameter.numel()) for _, parameter in named),
    }


__all__ = [
    "H3_LORA_PARAMETERS_PER_RANK",
    "H3_LORA_RANK",
    "H3_LORA_SUFFIXES",
    "H3_STAGE1R_SMOKE_LORA_RANK",
    "H3_LORA_TARGET_COUNT",
    "H3_LORA_TRAINABLE_PARAMETERS",
    "SparkARLoRARuntime",
    "discover_h3_lora_targets",
    "inject_h3_lora",
    "register_h3_rola",
]
