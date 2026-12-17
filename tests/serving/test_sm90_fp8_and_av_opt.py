# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sparkstreamer.serving import attention as attn_mod
from sparkstreamer.serving.transformer import SparkARAVPlan
from sparkstreamer.serving.cache import SparkARServingKVCache
from sparkstreamer.serving.transformer import build_layout
from sparkstreamer.serving import quantization as qat_config, quantization as qk


def _encode_mxfp8_cpu(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lead = w.shape[:-1]
    blk = w.float().reshape(*lead, -1, 32)
    amax = blk.abs().amax(dim=-1)
    mant, exp = torch.frexp(amax / 448.0)
    e = torch.where(mant == 0.5, exp - 1, exp).clamp(-127, 127)
    sbyte = torch.where(amax == 0, torch.full_like(e, 127), e + 127).to(torch.uint8)
    scale = torch.exp2((sbyte.to(torch.int32) - 127).float())
    q = (blk / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    codes = q.view(torch.uint8).reshape(w.shape)
    return codes, sbyte


def test_prepare_fp8_weight_layout_and_accuracy():
    torch.manual_seed(0)
    w = torch.randn(64, 128, dtype=torch.float32) * torch.linspace(0.05, 5.0, 64).unsqueeze(1)
    codes, scales = _encode_mxfp8_cpu(w)

    w_row_t, w_row_scale, w_t_t, w_t_scale = qk.prepare_fp8_weight(codes, scales)

    assert w_row_t.shape == (128, 64)
    assert w_row_t.dtype == torch.float8_e4m3fn
    assert w_row_t.stride() == (1, 128)
    assert w_row_scale.shape == (1, 64)

    assert w_t_t.shape == (128, 64)
    assert w_t_t.stride() == (1, 128)
    assert w_t_scale.ndim == 0

    ref = qat_config.decode_mxfp8(codes, scales)
    rec_row = w_row_t.t().float() * w_row_scale.t()
    rec_ten = w_t_t.t().float() * w_t_scale
    err_row = (rec_row - ref).pow(2).mean().sqrt()
    err_ten = (rec_ten - ref).pow(2).mean().sqrt()
    assert err_row < err_ten


def test_quantize_fp8_per_token_cpu_accuracy():
    torch.manual_seed(1)
    x = torch.randn(16, 128, dtype=torch.bfloat16) * torch.linspace(0.1, 10.0, 16).unsqueeze(1)
    fp8, scale = qk.quantize_fp8_per_token(x)
    assert fp8.shape == x.shape
    assert fp8.dtype == torch.float8_e4m3fn
    assert scale.shape == (16, 1)
    rec = fp8.float() * scale
    rel = (rec - x.float()).pow(2).mean().sqrt() / x.float().pow(2).mean().sqrt()
    assert rel < 0.03


def test_fp8_linear_cached_uses_rowwise_and_falls_back_cleanly(monkeypatch):
    torch.manual_seed(2)
    x = torch.randn(8, 64, dtype=torch.bfloat16)
    w = torch.randn(32, 64, dtype=torch.float32)
    codes, scales = _encode_mxfp8_cpu(w)
    cache = qk.prepare_fp8_weight(codes, scales)

    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def _fake_scaled_mm(a, b, *, scale_a, scale_b, out_dtype):
        calls.append((tuple(scale_a.shape), tuple(scale_b.shape)))
        out = (a.float() * scale_a) @ (b.float() * scale_b)
        return out.to(out_dtype)

    monkeypatch.setattr(qk, "_FP8_MM_MODE", None)
    monkeypatch.setattr(torch, "_scaled_mm", _fake_scaled_mm)

    out = qk.fp8_linear_cached(x, cache, out_dtype=torch.bfloat16)
    assert qk._FP8_MM_MODE == "rowwise"
    assert calls == [((8, 1), (1, 32))]
    ref = x.float() @ qat_config.decode_mxfp8(codes, scales).t()
    rel = (out.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()
    assert rel < 0.04


def test_qat_mxfp8_linear_method_caches_fp8_weight_once(monkeypatch):
    method = qat_config.QATMXFP8LinearMethod()
    w = torch.randn(32, 64, dtype=torch.float32)
    codes, scales = _encode_mxfp8_cpu(w)
    layer = torch.nn.Module()
    layer.register_parameter("weight_codes", torch.nn.Parameter(codes, requires_grad=False))
    layer.register_parameter("weight_scales", torch.nn.Parameter(scales, requires_grad=False))

    monkeypatch.setattr(qat_config, "_select_backend", lambda dev: "fp8")
    method.process_weights_after_loading(layer)
    assert hasattr(layer, "_qat_weight_cache")

    def _fake_scaled_mm(a, b, *, scale_a, scale_b, out_dtype):
        return ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)

    monkeypatch.setattr(qk, "_FP8_MM_MODE", None)
    monkeypatch.setattr(torch, "_scaled_mm", _fake_scaled_mm)
    with patch.object(qk, "quantize_mxfp8", side_effect=AssertionError("should not call quantize_mxfp8")):
        out = method.apply(layer, torch.randn(4, 64, dtype=torch.bfloat16))
    assert out.shape == (4, 32)


def test_av_current_attention_matches_full_rollout_bit_exact():
    torch.manual_seed(3)
    tags = torch.zeros(4, dtype=torch.long)
    plan = SparkARAVPlan.build(2, lag_latents=1)
    layout = build_layout(
        tags,
        latent_height=2,
        latent_width=2,
        num_audio_latents=int(plan.latents(0).numel()),
        device=torch.device("cpu"),
    )
    cache = SparkARServingKVCache(num_layers=1, offload=False)

    viewmats = torch.eye(4).view(1, 1, 4, 4).repeat(1, 11, 1, 1)
    intrinsics = torch.eye(3).view(1, 1, 3, 3).repeat(1, 11, 1, 1)

    def _fake_rope(pos):
        t = pos[0, :, :1].float() * 0.01
        return t.repeat(1, 96)

    ctx = attn_mod.SparkARAttentionContext(
        layout=layout,
        viewmats=viewmats,
        intrinsics=intrinsics,
        chunk_index=0,
        cache=cache,
        av_plan=plan,
    )
    prepared = attn_mod.prepare_sparkar_rotaries(ctx, _fake_rope, dtype=torch.float32)
    assert prepared.prope_matrices[1][1] is prepared.prope_matrices[2][1]

    s = int(layout.sequence_length)
    cond = int(layout.condition_indices.numel())
    q = torch.randn(1, s, 2, 128, dtype=torch.float32)
    k = torch.randn(1, s, 2, 128, dtype=torch.float32)
    v = torch.randn(1, s, 2, 128, dtype=torch.float32)

    full_out = attn_mod.sparkar_rollout_attention(q, k, v, control=prepared, layer=0)
    fast_out = attn_mod.av_current_attention(
        q[:, cond:],
        k[:, cond:],
        v[:, cond:],
        control=prepared,
        layer=0,
        condition_key=k[:, :cond],
        condition_value=v[:, :cond],
    )
    assert torch.equal(full_out[:, cond:], fast_out)


def test_av_window_cache_auto_memory_threshold(monkeypatch):
    monkeypatch.delenv("SPARKSTREAMER_AV_WINDOW_CACHE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(total_memory=32 * 1024**3),
    )
    assert attn_mod._av_window_cache_enabled(torch.device("cuda:0")) is False
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(total_memory=80 * 1024**3),
    )
    assert attn_mod._av_window_cache_enabled(torch.device("cuda:0")) is True
    monkeypatch.setenv("SPARKSTREAMER_AV_WINDOW_CACHE", "0")
    assert attn_mod._av_window_cache_enabled(torch.device("cuda:0")) is False
    monkeypatch.setenv("SPARKSTREAMER_AV_WINDOW_CACHE", "1")
    assert attn_mod._av_window_cache_enabled(torch.device("cpu")) is True


def test_av_window_kv_skips_frozen_history_on_repeat_steps_and_handles_sgf_plus_roles(monkeypatch):
    calls: list[tuple[int, bool, bool]] = []

    def _spy_transform_into(x, cos, sin, cam, out, *, rope=True, silu=False):
        calls.append((x.shape[2], rope, silu))
        out.copy_(x)
        return out

    monkeypatch.setattr(attn_mod, "transform_into", _spy_transform_into)
    fast = attn_mod.FastState(
        viewmats=torch.eye(4),
        intrinsics=torch.eye(3),
        noise=torch.zeros(1),
        times=torch.zeros(1),
        one=torch.ones(()),
        group=None,
        rank=0,
        world=1,
        layers=1,
        sgf_plus=True,
    )
    h, d = 2, 128
    cond_k = torch.randn(1, 6, h, d, dtype=torch.bfloat16)
    cond_v = torch.randn(1, 6, h, d, dtype=torch.bfloat16)
    cond_k_writer = torch.randn(1, 6, h, d, dtype=torch.bfloat16)
    cond_v_writer = torch.randn(1, 6, h, d, dtype=torch.bfloat16)
    hist_a = [torch.randn(1, 4, h, d, dtype=torch.bfloat16)]
    hist_v = [(0, torch.randn(1, 20, h, d, dtype=torch.bfloat16), torch.randn(1, 20, h, d, dtype=torch.bfloat16))]
    own_k = torch.randn(1, 4, h, d, dtype=torch.bfloat16)
    own_v = torch.randn(1, 4, h, d, dtype=torch.bfloat16)
    cur_k = torch.randn(1, 20, h, d, dtype=torch.bfloat16)
    cur_v = torch.randn(1, 20, h, d, dtype=torch.bfloat16)
    total = 6 + 4 + 4 + 20 + 20
    key_rot = (torch.ones(total, 96), torch.zeros(total, 96))
    cam = torch.eye(4, dtype=torch.bfloat16).view(1, 1, 4, 4).repeat(1, total, 1, 1)
    rola_denoiser = SimpleNamespace(proj_k=torch.nn.Linear(d, d, bias=False).to(torch.bfloat16))
    rola_writer = SimpleNamespace(proj_k=torch.nn.Linear(d, d, bias=False).to(torch.bfloat16))

    attn_mod._av_window_kv(
        fast, 0, 1,
        cond_k=cond_k, cond_v=cond_v, audio_keys=hist_a, audio_values=hist_a,
        own_key=own_k, own_value=own_v, history=hist_v, current_key=cur_k, current_value=cur_v,
        key_rotary=key_rot, cam=cam, rola_mod=rola_denoiser, need_k_lr=True,
    )
    step0_rows = sum(n for n, _, _ in calls)
    assert step0_rows == 3 * total

    calls.clear()
    attn_mod._av_window_kv(
        fast, 0, 1,
        cond_k=cond_k, cond_v=cond_v, audio_keys=hist_a, audio_values=hist_a,
        own_key=own_k, own_value=own_v, history=hist_v, current_key=cur_k, current_value=cur_v,
        key_rotary=key_rot, cam=cam, rola_mod=rola_denoiser, need_k_lr=True,
    )
    step1_rows = sum(n for n, _, _ in calls)
    assert step1_rows == 3 * (4 + 20)

    calls.clear()
    with attn_mod.writing(True):
        attn_mod._av_window_kv(
            fast, 0, 1,
            cond_k=cond_k_writer, cond_v=cond_v_writer, audio_keys=hist_a, audio_values=hist_a,
            own_key=own_k, own_value=own_v, history=hist_v, current_key=cur_k, current_value=cur_v,
            key_rotary=key_rot, cam=cam, rola_mod=rola_writer, need_k_lr=True,
        )
    kv_calls = [(n, r) for n, r, s in calls if not s]
    assert sum(n for n, _ in kv_calls) == 2 * (6 + 4 + 20)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Triton")
def test_av_window_cache_cuda_triton_parity_with_rola(monkeypatch):
    from sparkstreamer.serving.rola import SparkARServingRoLa, SparkARServingRoLaConfig

    device = torch.device("cuda:0")
    torch.manual_seed(7)
    tags = torch.zeros(4, dtype=torch.long, device=device)
    plan = SparkARAVPlan.build(3, lag_latents=1)
    layout0 = build_layout(tags, latent_height=2, latent_width=2, num_audio_latents=int(plan.latents(0).numel()), device=device)
    layout1 = build_layout(tags, latent_height=2, latent_width=2, num_audio_latents=int(plan.latents(1).numel()), device=device)

    cache = SparkARServingKVCache(num_layers=1, offload=False)
    viewmats = torch.eye(4, device=device).view(1, 1, 4, 4).repeat(1, 16, 1, 1)
    intrinsics = torch.eye(3, device=device).view(1, 1, 3, 3).repeat(1, 16, 1, 1)

    def _fake_rope(pos):
        t = pos[0, :, :1].float() * 0.01
        return t.repeat(1, 96)

    h = 2
    cond0 = int(layout0.condition_indices.numel())
    own0 = int(layout0.audio_indices.numel())
    vid0 = int(layout0.sequence_length) - cond0 - own0
    cache.stage(0, 0, torch.randn(1, vid0, h, 128, device=device, dtype=torch.bfloat16),
                torch.randn(1, vid0, h, 128, device=device, dtype=torch.bfloat16))
    cache.stage_audio(0, 0, torch.randn(1, own0, h, 128, device=device, dtype=torch.bfloat16),
                      torch.randn(1, own0, h, 128, device=device, dtype=torch.bfloat16))
    cache.commit_chunk(0)

    rola = SparkARServingRoLa(
        head_dim=128,
        num_heads=h,
        config=SparkARServingRoLaConfig(enabled=True, topk_ratio=0.5, rank=128, block_size=64, provider="triton", dense_chunks=1),
        device=device,
        dtype=torch.bfloat16,
    ).eval()

    ctx1 = attn_mod.SparkARAttentionContext(
        layout=layout1,
        viewmats=viewmats,
        intrinsics=intrinsics,
        chunk_index=1,
        cache=cache,
        av_plan=plan,
        rola=rola,
    )
    prepared1 = attn_mod.prepare_sparkar_rotaries(ctx1, _fake_rope, dtype=torch.bfloat16)

    cond1 = int(layout1.condition_indices.numel())
    cur1 = int(layout1.sequence_length) - cond1
    cond_k = torch.randn(1, cond1, h, 128, device=device, dtype=torch.bfloat16)
    cond_v = torch.randn(1, cond1, h, 128, device=device, dtype=torch.bfloat16)

    fast = attn_mod.FastState(
        viewmats=viewmats, intrinsics=intrinsics, noise=torch.zeros(1, device=device),
        times=torch.zeros(1, device=device), one=torch.ones((), device=device),
        group=None, rank=0, world=1, layers=1, sgf_plus=False,
    )
    monkeypatch.setattr(attn_mod, "_FUSE_ROPE_PROPE", True)

    with torch.inference_mode():
        tok = attn_mod.AV_RUN.set(fast)
        try:
            for step in range(3):
                q = torch.randn(1, cur1, h, 128, device=device, dtype=torch.bfloat16)
                k = torch.randn(1, cur1, h, 128, device=device, dtype=torch.bfloat16)
                v = torch.randn(1, cur1, h, 128, device=device, dtype=torch.bfloat16)

                monkeypatch.setenv("SPARKSTREAMER_AV_WINDOW_CACHE", "0")
                ref = attn_mod.av_current_attention(
                    q, k, v, control=prepared1, layer=0, condition_key=cond_k, condition_value=cond_v
                )

                monkeypatch.setenv("SPARKSTREAMER_AV_WINDOW_CACHE", "1")
                got = attn_mod.av_current_attention(
                    q, k, v, control=prepared1, layer=0, condition_key=cond_k, condition_value=cond_v
                )
                max_diff = (got.float() - ref.float()).abs().max().item()
                assert max_diff <= 1e-2, f"step {step} AV window cache parity diff={max_diff}"
        finally:
            attn_mod.AV_RUN.reset(tok)


def test_sync_env_flags_refreshes_preimported_serving_modules(monkeypatch):
    import importlib.util
    from pathlib import Path

    attn_mod = pytest.importorskip("sparkstreamer.serving.attention")
    bsa_mod = pytest.importorskip("sparkstreamer.serving.rola_sparse_exact")

    tool_path = Path(__file__).resolve().parents[2] / "scripts" / "sparkstreamer" / "vllm_infer.py"
    spec = importlib.util.spec_from_file_location("vllm_infer_sync_test", tool_path)
    vllm_infer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vllm_infer)

    try:
        monkeypatch.setenv("SPARKSTREAMER_FAST", "0")
        monkeypatch.setenv("SPARKSTREAMER_FUSE_ROPE_PROPE", "0")
        monkeypatch.setenv("SPARKSTREAMER_BSA_TMA", "0")
        monkeypatch.setenv("SPARKSTREAMER_BSA_WS", "0")
        vllm_infer._sync_serving_env_flags()
        assert vllm_infer._active_opt_flags() == {
            "fast": False,
            "fuse_rope_prope": False,
            "bsa_tma": False,
            "bsa_ws": False,
        }
        assert not attn_mod.ENABLED
        assert not attn_mod._FUSE_ROPE_PROPE
        assert not bsa_mod._TMA
        assert not bsa_mod._WS

        monkeypatch.setenv("SPARKSTREAMER_FAST", "1")
        monkeypatch.setenv("SPARKSTREAMER_FUSE_ROPE_PROPE", "1")
        monkeypatch.setenv("SPARKSTREAMER_BSA_TMA", "1")
        monkeypatch.setenv("SPARKSTREAMER_BSA_WS", "1")
        vllm_infer._sync_serving_env_flags()
        assert vllm_infer._active_opt_flags() == {
            "fast": True,
            "fuse_rope_prope": True,
            "bsa_tma": True,
            "bsa_ws": True,
        }
        assert attn_mod.ENABLED
        assert attn_mod._FUSE_ROPE_PROPE
        assert bsa_mod._TMA
        assert bsa_mod._WS
    finally:
        monkeypatch.undo()
        attn_mod.sync_env_flags()
        bsa_mod.sync_env_flags()


@pytest.mark.parametrize("block_k", [4096, 8192])
def test_fp8_per_token_quant_1pass_compiles_for_sm90(block_k):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    qk = pytest.importorskip("sparkstreamer.serving.quantization")
    src = ASTSource(
        fn=qk._fp8_per_token_quant_1pass_kernel,
        signature={
            "X": "*bf16",
            "OUT": "*fp8e4nv",
            "SCALE": "*fp32",
            "M": "i32",
            "K": "i32",
        },
        constexprs={"BLOCK_K": block_k},
    )
    compiled = triton.compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": 8})
    assert compiled is not None


@pytest.mark.skipif(
    torch.version.hip is not None or not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (8, 9),
    reason="SM89+ GPU required for Triton fp8e4nv execution",
)
@pytest.mark.parametrize("k", [3584, 5376, 8192])
def test_fp8_per_token_quant_1pass_matches_cpu_reference(k):
    qk = pytest.importorskip("sparkstreamer.serving.quantization")
    torch.manual_seed(0)
    x = torch.randn(128, k, device="cuda", dtype=torch.bfloat16) * 3.0
    q_gpu, s_gpu = qk.quantize_fp8_per_token(x)
    q_ref, s_ref = qk.quantize_fp8_per_token(x.cpu())
    assert torch.allclose(s_gpu.cpu(), s_ref, rtol=1e-5, atol=1e-6)
    assert torch.allclose(q_gpu.float().cpu(), q_ref.float(), rtol=0.0, atol=1e-6)
