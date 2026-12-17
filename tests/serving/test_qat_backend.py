# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _clear_switch(monkeypatch):
    monkeypatch.delenv("SPARKSTREAMER_QAT_GEMM", raising=False)


def _patch(monkeypatch, capability, *, native=None, fp8=None):
    import sparkstreamer.serving.quantization as qk

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(
        qk, "native_supported", lambda *a, **k: native if native is not None else capability[0] >= 10
    )
    monkeypatch.setattr(qk, "fp8_hopper_supported", lambda *a, **k: fp8 if fp8 is not None else False)
    import sparkstreamer.serving.quantization as qc

    return qc


def test_sm120_selects_native(monkeypatch):
    qc = _patch(monkeypatch, (12, 0), native=True)
    assert qc._select_backend(torch.device("cuda")) == "native"


def test_sm90_selects_fp8(monkeypatch):
    qc = _patch(monkeypatch, (9, 0), native=False, fp8=True)
    assert qc._select_backend(torch.device("cuda")) == "fp8"


def test_ampere_refuses_instead_of_slow_bf16(monkeypatch):
    qc = _patch(monkeypatch, (8, 0), native=False, fp8=False)
    with pytest.raises(ValueError, match="no packed GEMM kernel"):
        qc._select_backend(torch.device("cuda"))


def test_explicit_native_is_corrected_on_sm90(monkeypatch):
    qc = _patch(monkeypatch, (9, 0), native=False, fp8=True)
    monkeypatch.setenv("SPARKSTREAMER_QAT_GEMM", "native")
    assert qc._select_backend(torch.device("cuda")) == "fp8"


def test_explicit_native_is_refused_on_ampere(monkeypatch):
    qc = _patch(monkeypatch, (8, 0), native=False, fp8=False)
    monkeypatch.setenv("SPARKSTREAMER_QAT_GEMM", "native")
    with pytest.raises(ValueError, match="block-scaled MMA"):
        qc._select_backend(torch.device("cuda"))


def test_explicit_fp8_is_refused_without_fp8_cores(monkeypatch):
    qc = _patch(monkeypatch, (8, 0), native=False, fp8=False)
    monkeypatch.setenv("SPARKSTREAMER_QAT_GEMM", "fp8")
    with pytest.raises(ValueError, match="needs an FP8 tensor core"):
        qc._select_backend(torch.device("cuda"))


def test_removed_fake_backend_says_why(monkeypatch):
    qc = _patch(monkeypatch, (12, 0), native=True)
    monkeypatch.setenv("SPARKSTREAMER_QAT_GEMM", "fake")
    with pytest.raises(ValueError, match="was removed"):
        qc._select_backend(torch.device("cuda"))


def test_non_cuda_is_refused(monkeypatch):
    qc = _patch(monkeypatch, (9, 0), native=False, fp8=True)
    with pytest.raises(ValueError, match="needs a CUDA device"):
        qc._select_backend(torch.device("cpu"))


def _mxfp8_encode_reference(x: torch.Tensor):
    blocks = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = blocks.abs().amax(dim=-1)
    mant, exp = torch.frexp(amax / 448.0)
    e = torch.where(mant == 0.5, exp - 1, exp).clamp(-127, 127)
    byte = torch.where(amax == 0, torch.full_like(e, 127), e + 127).to(torch.uint8)
    scale = torch.exp2((byte.to(torch.int32) - 127).float())
    q = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).reshape(x.shape), byte


def test_fp8_bridge_hands_both_kernels_a_column_major_weight(monkeypatch):
    import sys
    import types

    import sparkstreamer.serving.quantization as qk
    from sparkstreamer.serving.quantization import decode_mxfp8

    calls = []

    def sm90_rule(kernel, a, b, scale_a, scale_b, out_dtype):
        calls.append(kernel)
        if a.stride(-1) != 1 or b.stride(0) != 1:
            raise RuntimeError("Only multiplication of row-major and column-major matrices is supported by cuBLASLt")
        return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)

    monkeypatch.setattr(
        torch, "_scaled_mm",
        lambda a, b, *, scale_a, scale_b, out_dtype, **_: sm90_rule("scaled_mm", a, b, scale_a, scale_b, out_dtype),
    )
    flashinfer = types.ModuleType("vllm.utils.flashinfer")
    flashinfer.flashinfer_scaled_fp8_mm = lambda a, b, sa, sb, dt: sm90_rule("flashinfer", a, b, sa, sb, dt)
    monkeypatch.setitem(sys.modules, "vllm.utils.flashinfer", flashinfer)

    torch.manual_seed(0)
    xc, xs = _mxfp8_encode_reference(torch.randn(64, 256) * 8.0)
    wc, ws = _mxfp8_encode_reference(torch.randn(96, 256) * 0.02)
    ref = decode_mxfp8(xc, xs) @ decode_mxfp8(wc, ws).t()
    out = qk.mxfp8_gemm_via_fp8(xc, xs, wc, ws).float()
    assert calls == ["scaled_mm"]
    assert ((out - ref).norm() / ref.norm()).item() < 0.05


@pytest.mark.skipif(
    torch.version.hip is not None or not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="the per-tensor FP8 GEMM needs an SM89+ card",
)
def test_fp8_bridge_reproduces_the_mxfp8_product():
    import sparkstreamer.serving.quantization as qk
    from sparkstreamer.serving.quantization import decode_mxfp8

    torch.manual_seed(0)
    x = torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16) * 8.0
    w = torch.randn(512, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    xc, xs = qk.quantize_mxfp8(x)
    wc, ws = qk.quantize_mxfp8(w)
    ref = decode_mxfp8(xc, xs) @ decode_mxfp8(wc, ws).t()
    out = qk.mxfp8_gemm_via_fp8(xc, xs, wc, ws).float()
    assert ((out - ref).norm() / ref.norm()).item() < 0.05
