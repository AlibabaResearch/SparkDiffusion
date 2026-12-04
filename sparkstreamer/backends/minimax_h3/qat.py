# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import contextlib
import re
import types
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any

from .lora import H3_LORA_SUFFIXES

H3_QAT_VERSION = "h3-qat.v1"
H3_QAT_WEIGHT_FORMATS = ("int8", "fp8_e4m3", "int4", "mxfp8")
H3_QAT_ACTIVATION_FORMATS = ("int8", "fp8_e4m3", "mxfp8")
_INT_QMAX = {"int8": 127, "int4": 7}
_FP8_E4M3_MAX = 448.0
_MX_BLOCK = 32
_ACTIVATION_PAIRS = {
    "int8": (None, "int8"),
    "fp8_e4m3": (None, "fp8_e4m3"),
    "int4": (None, "int8", "fp8_e4m3"),
    "mxfp8": (None, "mxfp8"),
}
_MAIN_BLOCKS = 50
_REFINER_BLOCKS = 2
_ROW_CHUNK_ELEMENTS = 1 << 24
_FORMAT_KEYS = ("weight_format", "weight_granularity", "weight_group_size", "activation_format")


def _default_granularity(weight_format: Any) -> str:
    return {"mxfp8": "block32", "int4": "group"}.get(weight_format, "channel")


@dataclass(frozen=True)
class SparkARQATConfig:

    weight_format: str
    weight_granularity: str = "channel"
    weight_group_size: int = 128
    activation_format: str | None = None
    modules: tuple[str, ...] = H3_LORA_SUFFIXES
    skip_blocks: tuple[int, ...] = ()
    include_refiner: bool = False
    overrides: tuple[tuple[str, tuple[tuple[str, Any], ...]], ...] = ()

    def __post_init__(self) -> None:
        if self.weight_format not in H3_QAT_WEIGHT_FORMATS:
            raise ValueError(f"train.qat.weight_format must be one of {list(H3_QAT_WEIGHT_FORMATS)}")
        if self.activation_format not in _ACTIVATION_PAIRS[self.weight_format]:
            raise ValueError(
                f"train.qat.activation_format for {self.weight_format} weights must be one of "
                f"{list(_ACTIVATION_PAIRS[self.weight_format])}"
            )
        granularities = {"mxfp8": ("block32",)}.get(self.weight_format, ("channel", "group"))
        if self.weight_granularity not in granularities:
            raise ValueError(
                f"train.qat.weight_granularity for {self.weight_format} must be one of {list(granularities)}"
            )
        size = self.weight_group_size
        if isinstance(size, bool) or not isinstance(size, int) or size < 16 or size & (size - 1):
            raise ValueError("train.qat.weight_group_size must be a power of two >= 16")
        if not self.modules or not set(self.modules) <= set(H3_LORA_SUFFIXES) or len(set(self.modules)) != len(self.modules):
            raise ValueError(f"train.qat.modules must be distinct entries of {list(H3_LORA_SUFFIXES)}")
        skip = self.skip_blocks
        if any(isinstance(index, bool) or not isinstance(index, int) for index in skip) or not set(skip) <= set(
            range(_MAIN_BLOCKS)
        ) or len(set(skip)) != len(skip):
            raise ValueError(f"train.qat.skip_blocks must be distinct block indices in [0, {_MAIN_BLOCKS})")
        if not isinstance(self.include_refiner, bool):
            raise ValueError("train.qat.include_refiner must be a boolean")
        for suffix, override in self.overrides:
            if suffix not in self.modules:
                raise ValueError(f"train.qat.overrides.{suffix} names a module outside train.qat.modules")
            keys = [key for key, _ in override]
            if not keys or not set(keys) <= set(_FORMAT_KEYS):
                raise ValueError(f"train.qat.overrides.{suffix} may set only {list(_FORMAT_KEYS)}")
            self.format_for(suffix)

    @classmethod
    def from_mapping(cls, values: Any) -> SparkARQATConfig:
        if not isinstance(values, Mapping):
            raise ValueError("train.qat must be a mapping")
        values = dict(values)
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown train.qat keys {sorted(unknown)}")
        if "weight_format" not in values:
            raise ValueError("train.qat.weight_format is required")
        if values.get("weight_format") in ("mxfp8", "int4"):
            values.setdefault("weight_granularity", _default_granularity(values["weight_format"]))
        if "overrides" in values:
            overrides = values["overrides"]
            if not isinstance(overrides, Mapping) or not all(isinstance(v, Mapping) for v in overrides.values()):
                raise ValueError("train.qat.overrides must map module suffixes to format mappings")
            values["overrides"] = tuple(
                (str(suffix), tuple(sorted(dict(override).items()))) for suffix, override in sorted(overrides.items())
            )
        for key in ("modules", "skip_blocks"):
            if key in values:
                if isinstance(values[key], (str, bytes)) or not hasattr(values[key], "__iter__"):
                    raise ValueError(f"train.qat.{key} must be a list")
                values[key] = tuple(values[key])
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        values = {name: getattr(self, name) for name in self.__dataclass_fields__}
        values["modules"] = list(self.modules)
        values["skip_blocks"] = list(self.skip_blocks)
        values.pop("overrides")
        if self.overrides:
            values["overrides"] = {suffix: dict(override) for suffix, override in self.overrides}
        return values

    def format_for(self, name: str) -> SparkARQATConfig:
        match = re.fullmatch(r"(?:.*\.)?(?:transformer_blocks|token_refiner\.refiner_blocks)\.\d+\.(.+)", name)
        suffix = match.group(1) if match else name
        override = dict(dict(self.overrides).get(suffix, ()))
        fields = {key: getattr(self, key) for key in self.__dataclass_fields__ if key != "overrides"}
        if "weight_format" in override and "weight_granularity" not in override:
            fields["weight_granularity"] = _default_granularity(override["weight_format"])
        fields.update(override)
        return replace(self, overrides=(), **fields)

    def selects(self, name: str) -> bool:
        match = re.fullmatch(r"(?:.*\.)?(transformer_blocks|token_refiner\.refiner_blocks)\.(\d+)\.(.+)", name)
        if match is None:
            raise ValueError(f"not an H3 LoRA target name: {name!r}")
        stack, index, suffix = match.group(1), int(match.group(2)), match.group(3)
        if suffix not in self.modules:
            return False
        if stack == "transformer_blocks":
            return index not in self.skip_blocks
        return self.include_refiner


def qat_config(train: Any) -> SparkARQATConfig | None:
    values = train.get("qat") if hasattr(train, "get") else None
    return None if values is None else SparkARQATConfig.from_mapping(values)


def checkpoint_qat(path: str) -> SparkARQATConfig | None:
    import json
    from pathlib import Path

    root = Path(str(path)).expanduser().resolve()
    if root.is_file():
        root = root.parent
    manifest = root / "checkpoint-manifest.json"
    if not manifest.is_file():
        return None
    extras = json.loads(manifest.read_text(encoding="utf-8")).get("contract", {}).get("extras", {})
    recorded = extras.get("qat")
    return None if recorded is None else SparkARQATConfig.from_mapping(recorded["config"])


def inference_qat_config(config: Mapping[str, Any], checkpoint_path: str) -> SparkARQATConfig | None:
    choice = config.get("inference", {}).get("qat", "checkpoint")
    if choice == "off" or choice is False:
        return None
    if choice != "checkpoint":
        raise ValueError("inference.qat must be checkpoint (as trained) or off; quantize with train.qat during training")
    return checkpoint_qat(checkpoint_path) if checkpoint_path else None


def _absmax(values, dim: int):
    return values.abs().amax(dim=dim, keepdim=True)


def _div(values, divisor: float):
    import torch

    return values / torch.full((), divisor, dtype=values.dtype, device=values.device)


def _safe_scale(amax, qmax: float):
    import torch

    scale = _div(amax, qmax)
    return torch.where(scale > 0, scale, torch.ones_like(scale))


def _quantize_int(values, scale, qmax: int):
    import torch

    return torch.clamp(torch.round(values / scale), -qmax, qmax) * scale


def _quantize_fp8_e4m3(values, scale):
    import torch

    scaled = torch.clamp(values / scale, -_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    return scaled.to(torch.float8_e4m3fn).to(values.dtype) * scale


def _quantize_mxfp8_rows(values):
    import torch

    shape = values.shape
    if shape[-1] % _MX_BLOCK:
        raise ValueError(f"MXFP8 needs the last dim to be a multiple of {_MX_BLOCK}, got {shape[-1]}")
    blocks = values.reshape(*shape[:-1], shape[-1] // _MX_BLOCK, _MX_BLOCK)
    amax = _absmax(blocks, -1)
    exponent = torch.ceil(torch.log2(_div(torch.where(amax > 0, amax, torch.ones_like(amax)), _FP8_E4M3_MAX)))
    scale = torch.exp2(exponent.clamp(-127.0, 127.0))
    scaled = torch.clamp(blocks / scale, -_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    quantized = scaled.to(torch.float8_e4m3fn).to(values.dtype) * scale
    return torch.where(amax > 0, quantized, torch.zeros_like(blocks)).reshape(shape)


def _by_rows(values, quantize, dtype):
    import torch

    shape = values.shape
    rows = values.reshape(-1, shape[-1])
    out = torch.empty(rows.shape, dtype=torch.float32 if dtype is None else dtype, device=values.device)
    step = max(1, _ROW_CHUNK_ELEMENTS // max(1, shape[-1]))
    for start in range(0, rows.shape[0], step):
        out[start : start + step] = quantize(rows[start : start + step].float())
    return out.reshape(shape)


_FUSED_CHECKED: dict[tuple[Any, str], bool] = {}


def _fused_matches_reference(device, fmt: str) -> bool:
    import warnings

    import torch

    try:
        from . import qat_triton
    except Exception as exc:
        warnings.warn(f"H3 QAT fused {fmt} quantizer unavailable ({exc}); using the PyTorch reference")
        return False
    width = _MX_BLOCK
    generator = torch.Generator().manual_seed(0)
    patterns = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    values = patterns[torch.isfinite(patterns.float())]
    values = values[torch.randperm(values.numel(), generator=generator)]
    body = values[: values.numel() // (width - 1) // 8 * 8 * (width - 1)].reshape(-1, width - 1)
    cases = []
    for anchor in (0.0, 1e-30, 1e-3, 1.0, 448.0, 1e30):
        head = torch.full((body.shape[0], 1), anchor, dtype=torch.bfloat16)
        cases.append(torch.cat((head, body), 1).reshape(-1, width * 8))
    ratios = torch.randint(1, 256, (4096, 128), generator=generator).to(torch.bfloat16) * torch.logspace(-8, 8, 4096)[:, None]
    ratios[0] = -0.0
    ratios[1, :width] = 0.0
    cases.append(ratios.to(torch.bfloat16))
    try:
        for case in cases:
            case = case.to(device)
            fused, reference = qat_triton.mxfp8_rows(case), _by_rows(case, _quantize_mxfp8_rows, torch.bfloat16)
            if not torch.equal(fused.view(torch.int16), reference.view(torch.int16)):
                warnings.warn(f"H3 QAT fused {fmt} quantizer differs from the reference on {device}; using the reference")
                return False
    except Exception as exc:
        warnings.warn(f"H3 QAT fused {fmt} quantizer failed on {device} ({type(exc).__name__}: {exc}); using the reference")
        return False
    return True


def _fused(values, fmt: str, dtype):
    import os

    import torch

    if (
        dtype != torch.bfloat16
        or values.dtype != torch.bfloat16
        or values.device.type != "cuda"
        or fmt != "mxfp8"
        or values.shape[-1] % _MX_BLOCK
        or os.environ.get("SPARKSTREAMER_H3_QAT_TRITON", "1") == "0"
    ):
        return None
    key = (values.device, fmt)
    if key not in _FUSED_CHECKED:
        _FUSED_CHECKED[key] = _fused_matches_reference(values.device, fmt)
    if not _FUSED_CHECKED[key]:
        return None
    from . import qat_triton

    return qat_triton.mxfp8_rows(values.contiguous())


def quantize_weight(weight, config: SparkARQATConfig, dtype=None):
    fmt = config.weight_format
    if fmt == "mxfp8":
        fused = _fused(weight, fmt, dtype)
        return fused if fused is not None else _by_rows(weight, _quantize_mxfp8_rows, dtype)
    if config.weight_granularity == "group":
        in_features = weight.shape[-1]
        size = config.weight_group_size
        if in_features % size:
            raise ValueError(f"weight input dim {in_features} is not a multiple of group size {size}")
        return _by_rows(
            weight,
            lambda rows: _quantize_rows(rows.reshape(rows.shape[0], in_features // size, size), fmt).reshape(rows.shape),
            dtype,
        )
    return _by_rows(weight, lambda rows: _quantize_rows(rows, fmt), dtype)


def quantize_activation(values, config: SparkARQATConfig, dtype=None):
    fmt = config.activation_format
    if fmt == "mxfp8":
        fused = _fused(values, fmt, dtype)
        return fused if fused is not None else _by_rows(values, _quantize_mxfp8_rows, dtype)
    return _by_rows(values, lambda rows: _quantize_rows(rows, fmt), dtype)


def _quantize_rows(values, fmt: str):
    if fmt == "fp8_e4m3":
        return _quantize_fp8_e4m3(values, _safe_scale(_absmax(values, -1), _FP8_E4M3_MAX))
    qmax = _INT_QMAX[fmt]
    return _quantize_int(values, _safe_scale(_absmax(values, -1), qmax), qmax)


_STRAIGHT_THROUGH = None


def _straight_through(values, quantized):
    global _STRAIGHT_THROUGH
    if _STRAIGHT_THROUGH is None:
        import torch

        class StraightThrough(torch.autograd.Function):
            @staticmethod
            def forward(ctx, source, target):
                del ctx
                return target.to(source.dtype)

            @staticmethod
            def backward(ctx, grad):
                del ctx
                return grad, None

        _STRAIGHT_THROUGH = StraightThrough
    return _STRAIGHT_THROUGH.apply(values, quantized)


_LOW_RANK_AT = None


def _low_rank_at(source, quantized, lora_a, lora_b, scaling):
    global _LOW_RANK_AT
    if _LOW_RANK_AT is None:
        import torch
        import torch.nn.functional as F

        class LowRankAt(torch.autograd.Function):
            @staticmethod
            def forward(ctx, source, quantized, a, b, scale):
                ctx.save_for_backward(quantized, a, b)
                ctx.scale = scale
                return F.linear(F.linear(source, a), b) * scale

            @staticmethod
            def backward(ctx, grad):
                quantized, a, b = ctx.saved_tensors
                grad = grad * ctx.scale
                low = F.linear(quantized, a)
                grad_b = grad.reshape(-1, grad.shape[-1]).t() @ low.reshape(-1, low.shape[-1])
                grad_low = grad @ b
                grad_a = grad_low.reshape(-1, grad_low.shape[-1]).t() @ quantized.reshape(-1, quantized.shape[-1])
                return None, grad_low @ a, grad_a.to(a.dtype), grad_b.to(b.dtype), None

        _LOW_RANK_AT = LowRankAt
    return _LOW_RANK_AT.apply(source, quantized, lora_a, lora_b, scaling)


class SparkARQATController:

    def __init__(self, config: SparkARQATConfig, targets: tuple[str, ...]) -> None:
        self.config = config
        self.targets = targets
        self.formats = {target: config.format_for(target) for target in targets}
        self.enabled = True
        self.sgf_plus = False

    @contextlib.contextmanager
    def suspended(self) -> Iterator[None]:
        previous, self.enabled = self.enabled, False
        try:
            yield
        finally:
            self.enabled = previous

    def metadata(self) -> dict[str, Any]:
        record = {
            "schema": "sparkstreamer.minimax-h3-qat.v1",
            "version": H3_QAT_VERSION,
            "config": self.config.as_dict(),
            "target_count": len(self.targets),
            "weight_source": "merged_base_plus_lora",
            "scale_rule": "absmax_dynamic",
        }
        if self.sgf_plus:
            record["weight_source"] = "merged_base_plus_denoiser_lora"
            record["sgf_plus_writer"] = "bf16_correction"
        return record


def _check_plain_lora(name: str, module: Any) -> None:
    import torch

    base = getattr(module, "base_layer", None)
    if not isinstance(base, torch.nn.Linear):
        raise ValueError(f"H3 QAT target {name!r} is not a PEFT LoRA linear")
    if list(module.lora_A) != ["default"] or list(module.active_adapters) != ["default"]:
        raise ValueError(f"H3 QAT expects the single 'default' adapter at {name!r}")
    if module.lora_variant or module.merged:
        raise ValueError(f"H3 QAT expects an unmerged vanilla LoRA at {name!r}")
    if not isinstance(module.lora_dropout["default"], torch.nn.Identity):
        raise ValueError(f"H3 QAT expects LoRA dropout 0 at {name!r}")


def _check_sgf_plus_lora(name: str, module: Any) -> None:
    import torch

    from .sgf_plus import CONTEXT_ADAPTER, DENOISER_ADAPTER, _role_lora_forward

    base = getattr(module, "base_layer", None)
    if not isinstance(base, torch.nn.Linear):
        raise ValueError(f"H3 QAT target {name!r} is not a PEFT LoRA linear")
    if set(module.lora_A) != {DENOISER_ADAPTER, CONTEXT_ADAPTER}:
        raise ValueError(f"SGF+ QAT expects the denoiser and writer adapters at {name!r}")
    if module.lora_variant or module.merged:
        raise ValueError(f"SGF+ QAT expects unmerged vanilla LoRA at {name!r}")
    if not all(isinstance(module.lora_dropout[adapter], torch.nn.Identity) for adapter in module.lora_A):
        raise ValueError(f"SGF+ QAT expects LoRA dropout 0 at {name!r}")
    if any(module.lora_A[a].bias is not None or module.lora_B[a].bias is not None for a in module.lora_A):
        raise ValueError(f"SGF+ QAT expects bias-free LoRA factors at {name!r}")
    if getattr(vars(module).get("forward"), "__func__", None) is not _role_lora_forward:
        raise ValueError(f"SGF+ QAT expects the SGF+ role forward at {name!r} (enable_h3_sgf_plus first)")


def _qat_sgf_plus_forward(controller: SparkARQATController, name: str):
    from .sgf_plus import CONTEXT_ADAPTER, DENOISER_ADAPTER, _role_lora_forward, current_roles

    config = controller.formats[name]

    def forward(self, x, *args, **kwargs):
        if not controller.enabled or args or kwargs:
            return _role_lora_forward(self, x, *args, **kwargs)
        import torch
        import torch.nn.functional as F

        roles = current_roles()
        if roles is None:
            raise RuntimeError("SGF+ LoRA layer ran outside an SGF forward (no row roles)")
        if self.disable_adapters or self.merged:
            raise RuntimeError("SGF+ needs both role adapters active and unmerged")
        base = self.base_layer
        merged = torch.addmm(
            base.weight,
            self.lora_B[DENOISER_ADAPTER].weight,
            self.lora_A[DENOISER_ADAPTER].weight,
            alpha=self.scaling[DENOISER_ADAPTER],
        )
        with torch.no_grad():
            quantized_weight = quantize_weight(merged, config, merged.dtype)
            quantized_input = None if config.activation_format is None else quantize_activation(x, config, x.dtype)
        weight = _straight_through(merged, quantized_weight)
        quantized = x if quantized_input is None else _straight_through(x, quantized_input)
        result = F.linear(quantized.to(weight.dtype), weight, base.bias)
        uniform = roles if isinstance(roles, bool) else roles.uniform
        if uniform is False:
            if torch.is_grad_enabled():
                unused = (self.lora_A[CONTEXT_ADAPTER].weight, self.lora_B[CONTEXT_ADAPTER].weight)
                if any(p.requires_grad for p in unused):
                    result = result + (unused[0].sum() + unused[1].sum()).to(result.dtype) * 0
            return result
        if uniform is None and x.shape[-2] != roles.mask.shape[0]:
            raise RuntimeError(
                f"SGF+ row roles cover {roles.mask.shape[0]} rows, the LoRA input has {x.shape[-2]}"
            )
        source = self._cast_input_dtype(x, self.lora_A[DENOISER_ADAPTER].weight.dtype)
        writer = self.lora_B[CONTEXT_ADAPTER](self.lora_A[CONTEXT_ADAPTER](source)) * self.scaling[CONTEXT_ADAPTER]
        if quantized_input is not None and torch.is_grad_enabled():
            denoiser = _low_rank_at(
                source,
                self._cast_input_dtype(quantized, self.lora_A[DENOISER_ADAPTER].weight.dtype),
                self.lora_A[DENOISER_ADAPTER].weight,
                self.lora_B[DENOISER_ADAPTER].weight,
                self.scaling[DENOISER_ADAPTER],
            )
        else:
            denoiser = self.lora_B[DENOISER_ADAPTER](self.lora_A[DENOISER_ADAPTER](source)) * self.scaling[DENOISER_ADAPTER]
        correction = writer - denoiser
        del writer, denoiser
        if uniform is None:
            correction = correction * roles.weights(correction.dtype)[0]
        return result + correction.to(result.dtype)

    return forward


def _qat_forward(controller: SparkARQATController, name: str):
    config = controller.formats[name]

    def forward(self, x, *args, **kwargs):
        if not controller.enabled or self.disable_adapters or args or kwargs:
            return type(self).forward(self, x, *args, **kwargs)
        import torch
        import torch.nn.functional as F

        base = self.base_layer
        merged = torch.addmm(
            base.weight,
            self.lora_B["default"].weight,
            self.lora_A["default"].weight,
            alpha=self.scaling["default"],
        )
        with torch.no_grad():
            quantized = quantize_weight(merged, config, merged.dtype)
            activations = None if config.activation_format is None else quantize_activation(x, config, x.dtype)
        weight = _straight_through(merged, quantized)
        if activations is not None:
            x = _straight_through(x, activations)
        return F.linear(x.to(weight.dtype), weight, base.bias)

    return forward


def _check_blocks(name: str, module: Any, config: SparkARQATConfig) -> None:
    in_features = module.base_layer.in_features
    sizes = [_MX_BLOCK if fmt == "mxfp8" else None for fmt in (config.weight_format, config.activation_format)]
    if config.weight_granularity == "group":
        sizes.append(config.weight_group_size)
    for size in sizes:
        if size and in_features % size:
            raise ValueError(f"H3 QAT target {name!r}: input dim {in_features} is not a multiple of {size}")


def install_h3_qat(model: Any, lora: Any, config: SparkARQATConfig | None) -> SparkARQATController | None:
    if config is None:
        return None
    from .weights import canonical_lora_key

    wanted = set(lora.targets)
    found: dict[str, Any] = {}
    for name, module in model.named_modules():
        key = canonical_lora_key(name).removeprefix("base_model.model.")
        if key in wanted:
            if key in found:
                raise ValueError(f"H3 QAT found LoRA target {key!r} twice")
            found[key] = module
    if set(found) != wanted:
        raise ValueError(f"H3 QAT could not locate LoRA targets {sorted(wanted - set(found))[:4]}")
    targets = [(target, found[target]) for target in lora.targets if config.selects(target)]
    if not targets:
        raise ValueError("train.qat selects no linear")
    controller = SparkARQATController(config, tuple(name for name, _ in targets))
    from .sgf_plus import CONTEXT_ADAPTER

    plus = {name for name, module in targets if CONTEXT_ADAPTER in getattr(module, "lora_A", {})}
    if plus and len(plus) != len(targets):
        raise ValueError("SGF+ QAT found targets with and without the writer adapter")
    controller.sgf_plus = bool(plus)
    for name, module in targets:
        if plus:
            _check_sgf_plus_lora(name, module)
        else:
            _check_plain_lora(name, module)
            if "forward" in vars(module):
                raise ValueError(f"H3 QAT target {name!r} already has an instance forward")
        _check_blocks(name, module, controller.formats[name])
        build = _qat_sgf_plus_forward if plus else _qat_forward
        module.forward = types.MethodType(build(controller, name), module)
    return controller


class SparkARQuantProbe:

    def __init__(self, configs: Mapping[str, SparkARQATConfig], forwards: int) -> None:
        if not configs or forwards < 1:
            raise ValueError("H3 quantization probe needs candidates and a positive forward count")
        self.configs = dict(configs)
        self.forwards = forwards
        self.calls: dict[str, int] = {}
        self.records: dict[str, list[dict[str, float]]] = {}

    def observe(self, name: str, module: Any, x: Any, reference: Any) -> None:
        import torch
        import torch.nn.functional as F

        base = module.base_layer
        merged = torch.addmm(
            base.weight, module.lora_B["default"].weight, module.lora_A["default"].weight, alpha=module.scaling["default"]
        )
        ref = reference.float()
        norm = ref.norm().clamp_min(1e-30)
        flat = x.float().reshape(-1, x.shape[-1])
        record = {
            "tokens": float(flat.shape[0]),
            "input_crest": float(flat.abs().amax() / flat.square().mean().sqrt().clamp_min(1e-30)),
            "channel_crest": float(
                flat.abs().amax(dim=0).amax() / flat.abs().amax(dim=0).median().clamp_min(1e-30)
            ),
        }
        for label, candidate in self.configs.items():
            config = candidate.format_for(name)
            weight = quantize_weight(merged, config, merged.dtype)
            inputs = x if config.activation_format is None else quantize_activation(x, config, x.dtype)
            output = F.linear(inputs, weight, base.bias).float()
            record[label] = float((output - ref).norm() / norm)
        self.records.setdefault(name, []).append(record)

    def report(self) -> dict[str, Any]:
        return {
            "schema": "sparkstreamer.minimax-h3-quant-probe.v1",
            "forwards": self.forwards,
            "configs": {label: config.as_dict() for label, config in self.configs.items()},
            "layers": self.records,
        }


def _probe_forward(probe: SparkARQuantProbe, name: str):
    def forward(self, x, *args, **kwargs):
        output = type(self).forward(self, x, *args, **kwargs)
        count = probe.calls.get(name, 0)
        if count < probe.forwards and not args and not kwargs and not self.disable_adapters:
            probe.calls[name] = count + 1
            import torch

            with torch.no_grad():
                probe.observe(name, self, x, output)
        return output

    return forward


def install_h3_quant_probe(model: Any, lora: Any, probe: SparkARQuantProbe | None) -> SparkARQuantProbe | None:
    if probe is None:
        return None
    from .weights import canonical_lora_key

    wanted = set(lora.targets)
    for name, module in model.named_modules():
        key = canonical_lora_key(name).removeprefix("base_model.model.")
        if key in wanted:
            _check_plain_lora(key, module)
            if "forward" in vars(module):
                raise ValueError(f"H3 quantization probe cannot share {key!r} with an instance forward")
            module.forward = types.MethodType(_probe_forward(probe, key), module)
            wanted.discard(key)
    if wanted:
        raise ValueError(f"H3 quantization probe could not locate {sorted(wanted)[:4]}")
    return probe


def quant_probe_from_environment() -> SparkARQuantProbe | None:
    import json
    import os

    path = os.environ.get("SPARKSTREAMER_H3_QAT_PROBE", "").strip()
    if not path:
        return None
    with open(path, encoding="utf-8") as handle:
        spec = json.load(handle)
    configs = {str(label): SparkARQATConfig.from_mapping(values) for label, values in spec["configs"].items()}
    return SparkARQuantProbe(configs, int(spec["forwards"]))


def quantization_error(weight, config: SparkARQATConfig) -> dict[str, float]:
    values = weight.float()
    quantized = quantize_weight(values, config)
    difference = (quantized - values).norm()
    norm = values.norm()
    cosine = float((quantized * values).sum() / (quantized.norm() * norm).clamp_min(1e-30))
    return {"relative_error": float(difference / norm.clamp_min(1e-30)), "cosine": cosine}


__all__ = [
    "SparkARQuantProbe",
    "install_h3_quant_probe",
    "quant_probe_from_environment",
    "checkpoint_qat",
    "inference_qat_config",
    "H3_QAT_ACTIVATION_FORMATS",
    "H3_QAT_VERSION",
    "H3_QAT_WEIGHT_FORMATS",
    "SparkARQATConfig",
    "SparkARQATController",
    "install_h3_qat",
    "qat_config",
    "quantization_error",
    "quantize_activation",
    "quantize_weight",
]
