"""Small CUDA architecture helpers shared by inference optimizations."""

from __future__ import annotations

import functools

import torch


# FP8 E4M3 support is determined by compute capability (Ada SM89 and later).
_FP8_MIN_CC = (8, 9)

# Keep the accumulator-tuning allowlist explicit rather than opting future
# devices into it. This tuning choice must not gate FP8 availability.
_SPLIT_ACCUMULATOR_CC_MAJORS = frozenset({11, 12})


def get_compute_capability(device: torch.device | None = None) -> tuple[int, int] | None:
    """Return ``(major, minor)`` for a CUDA device, or ``None`` off CUDA."""
    if not torch.cuda.is_available() or (device is not None and device.type != "cuda"):
        return None
    return tuple(torch.cuda.get_device_capability(device))


def use_split_accumulator(device: torch.device | None = None) -> bool:
    """Whether *device* uses the accumulator split/join tuning."""
    capability = get_compute_capability(device)
    return capability is not None and capability[0] in _SPLIT_ACCUMULATOR_CC_MAJORS


def is_sm120(device: torch.device | None = None) -> bool:
    """Whether *device* belongs to the SM120 family, such as RTX 5090."""
    capability = get_compute_capability(device)
    return capability is not None and capability[0] == 12


def supports_fp8(device: torch.device | None = None) -> bool:
    """Whether *device* has FP8 E4M3 tensor cores (Ada SM89 and later)."""
    capability = get_compute_capability(device)
    return capability is not None and capability >= _FP8_MIN_CC


@functools.lru_cache(maxsize=None)
def _probe_fp8_rowwise_scaled_mm(device_index: int) -> bool:
    device = torch.device("cuda", device_index)
    x = torch.zeros((16, 64), device=device, dtype=torch.float8_e4m3fn)
    w = torch.zeros((64, 64), device=device, dtype=torch.float8_e4m3fn).t()
    scale_a = torch.ones((16, 1), device=device, dtype=torch.float32)
    scale_b = torch.ones((1, 64), device=device, dtype=torch.float32)
    try:
        torch._scaled_mm(x, w, scale_a=scale_a, scale_b=scale_b,
                         out_dtype=torch.bfloat16, use_fast_accum=True)
    except Exception:
        # An unsupported recipe surfaces as RuntimeError, NotImplementedError or
        # a bare assertion depending on the PyTorch build; all mean "unusable".
        return False
    return True


def supports_fp8_rowwise_scaled_mm(device: torch.device | None = None) -> bool:
    """Whether ``torch._scaled_mm`` accepts the row-wise FP8 recipe here.

    Row-wise scaling dispatches to different backends per architecture and
    PyTorch build, and an unsupported combination only reports itself once a
    GEMM actually runs. Probing a tiny GEMM up front turns that into a clear
    failure at model-conversion time.
    """
    if not supports_fp8(device):
        return False
    index = torch.cuda.current_device() if device is None or device.index is None else device.index
    return _probe_fp8_rowwise_scaled_mm(index)
