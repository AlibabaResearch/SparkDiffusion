"""Exercise serving dispatch and packed numerics without model assets."""

from types import SimpleNamespace

import pytest
import torch

from scripts.sparkstreamer.vllm_infer import _provider
from sparkstreamer.serving import quantization as qat
from sparkstreamer.serving import rola


def test_rocm_backend_selection(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.2")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(gcnArchName="gfx1201:xnack-"))
    monkeypatch.delenv("SPARKSTREAMER_QAT_GEMM", raising=False)
    device = torch.device("cuda")
    assert qat._select_backend(device) == "emulate"
    assert not qat.native_supported(device)
    assert not qat.fp8_hopper_supported(device)
    assert _provider("auto", device) == "triton"
    for choice in ("native", "fp8"):
        monkeypatch.setenv("SPARKSTREAMER_QAT_GEMM", choice)
        with pytest.raises(ValueError, match="gfx1201"):
            qat._select_backend(device)


@pytest.fixture
def r9700(monkeypatch):
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires a ROCm device")
    device = torch.device("cuda", 0)
    if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1201":
        pytest.skip("requires gfx1201")
    monkeypatch.delenv("SPARKSTREAMER_QAT_GEMM", raising=False)
    torch.manual_seed(42)
    return device


def test_r9700_packed_projection(r9700):
    from .test_qat_backend import _mxfp8_encode_reference

    # Ragged M and N, and an input width with an odd number of MX blocks.
    x = torch.randn(2, 33, 160, dtype=torch.bfloat16)
    w = torch.randn(139, 160, dtype=x.dtype)
    xc, xs = _mxfp8_encode_reference(x)
    wc, ws = _mxfp8_encode_reference(w)
    x_gpu = x.to(r9700)
    codes, scales = qat.quantize_mxfp8(x_gpu.flatten(0, 1))
    assert torch.equal(codes.cpu(), xc.flatten(0, 1))
    assert torch.equal(scales.cpu(), xs.flatten(0, 1))

    layer = torch.nn.Module()
    layer.register_buffer("weight_codes", wc.to(r9700))
    layer.register_buffer("weight_scales", ws.to(r9700))
    method = qat.QATMXFP8LinearMethod()
    method.process_weights_after_loading(layer)
    assert layer._qat_backend == "emulate"
    actual = method.apply(layer, x_gpu).cpu().float()
    reference = qat.decode_mxfp8(xc, xs) @ qat.decode_mxfp8(wc, ws).T
    relative_rms = (actual - reference).norm() / reference.norm()
    print(f"packed projection relative RMS vs decoded FP32: {relative_rms:.6f}")
    assert relative_rms < 0.005


def test_r9700_routed_attention(r9700):
    config = rola.SparkARServingRoLaConfig(enabled=True, provider=_provider("auto", r9700), fallback="error")
    q, k, v = [torch.randn(1, 2, n, 128, device=r9700, dtype=torch.bfloat16) for n in (131, 773, 773)]
    bounds = dict(prefix_rows=39, current_key_start=642)
    block_map, qp, kp, sizes = rola.build_rola_block_map(q, k, config=config, **bounds)
    assert not block_map.all()
    calls = rola.rola_provider_calls().get("triton", 0)
    actual = rola.dispatch_sparse_attention(
        q, k, v, block_map, sizes, config=config, query_padded=qp, key_padded=kp, **bounds
    )
    assert rola.rola_provider_calls()["triton"] == calls + 1
    mask = block_map.cpu().repeat_interleave(64, -2).repeat_interleave(64, -1)[..., :131, :773]
    reference = torch.nn.functional.scaled_dot_product_attention(
        q.cpu().float(), k.cpu().float(), v.cpu().float(), attn_mask=mask
    )
    relative_rms = (actual.cpu().float() - reference).norm() / reference.norm()
    print(f"RoLA sparse attention relative RMS vs masked FP32 SDPA: {relative_rms:.6f}")
    assert relative_rms < 0.01


def test_r9700_pinned_projection_round_trip(r9700):
    residency = pytest.importorskip("vllm_omni.diffusion.offloader.module_residency")
    layer = torch.nn.Linear(128, 96, dtype=torch.bfloat16)
    inputs = torch.randn(32, 128, device=r9700, dtype=torch.bfloat16)
    with torch.inference_mode():
        reference = torch.nn.functional.linear(inputs, layer.weight.to(r9700), layer.bias.to(r9700))
        stager = residency.PinnedModuleStager(layer, r9700, cache_retention=residency.BoundedAllocatorCache(r9700))
        for _ in range(2):
            stager.load()
            assert layer.weight.device == r9700
            torch.testing.assert_close(layer(inputs), reference, rtol=0, atol=0)
            stager.offload()
            assert layer.weight.device.type == "cpu" and layer.weight.is_pinned()
