# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import importlib.util
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
h3 = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

from sparkstreamer.backends.minimax_h3.rola import (
    SparkARRoLa,
    SparkARRoLaConfig,
    block_sparse_attention,
    build_rola_block_map,
)
from sparkstreamer.backends.minimax_h3.sgf_attention import (
    SparkARSGFAttention,
    prepare_sgf_rotaries,
    sgf_attention,
)
from sparkstreamer.backends.minimax_h3.stage1_segmented import segment_cameras

REFERENCE_DIR = Path(__file__).resolve().parents[2] / "sparkstreamer/serving"
HEADS = 2


def _load_inference_rola():
    if not (REFERENCE_DIR / "rola.py").is_file():
        pytest.skip("inference RoLA sources are not in this checkout")
    pytest.importorskip("triton", reason="the serving RoLA forward imports its Triton kernels")
    pytest.importorskip("vllm_omni", reason="the serving RoLA forward imports vLLM-Omni through serving.attention")
    package = types.ModuleType("_rola_reference")
    package.__path__ = [str(REFERENCE_DIR)]
    sys.modules["_rola_reference"] = package
    spec = importlib.util.spec_from_file_location("_rola_reference.rola", REFERENCE_DIR / "rola.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _cameras(rows, generator, dtype=torch.float64):
    rotation, _ = torch.linalg.qr(torch.randn(rows, 3, 3, generator=generator, dtype=dtype))
    views = torch.eye(4, dtype=dtype).repeat(rows, 1, 1)
    views[:, :3, :3] = rotation
    views[:, :3, 3] = torch.randn(rows, 3, generator=generator, dtype=dtype)
    return views.unsqueeze(0), torch.eye(3, dtype=dtype).repeat(1, rows, 1, 1)


def _randomise(module, generator):
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype) * 0.3)


def test_training_rola_matches_inference_rola_outputs_and_gradients() -> None:
    reference = _load_inference_rola()
    generator = torch.Generator().manual_seed(0)
    prefix, history, current = 70, 230, 150
    rows_q, rows_k = current, prefix + history + current
    config = dict(topk_ratio=0.3, rank=128, block_size=64, force_current_block=True)
    theirs = reference.SparkARServingRoLa(
        128, 4, reference.SparkARServingRoLaConfig(enabled=True, provider="torch", **config), dtype=torch.float64
    )
    _randomise(theirs, generator)
    ours = SparkARRoLa(128, 4, SparkARRoLaConfig(sparse_kernel="reference", **config), dtype=torch.float64)
    ours.load_state_dict(theirs.state_dict())

    rope = h3.MiniMaxH3RotaryPosEmbed()
    positions = torch.randint(0, 40, (rows_k, 3), generator=generator)
    key_rotary = tuple(value.double() for value in rope(positions))
    query_rotary = tuple(value[-rows_q:] for value in key_rotary)
    query_views, query_K = _cameras(rows_q, generator)
    key_views, key_K = _cameras(rows_k, generator)
    q = torch.randn(1, HEADS, rows_q, 128, generator=generator, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, HEADS, rows_k, 128, generator=generator, dtype=torch.float64, requires_grad=True)
    v = torch.randn(1, HEADS, rows_k, 128, generator=generator, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(1, HEADS, rows_q, 128, generator=generator, dtype=torch.float64)
    common = dict(prefix_rows=prefix, current_key_start=prefix + history, head_offset=2)

    expected = theirs(
        q, k, v, query_rotary=query_rotary, key_rotary=key_rotary,
        query_viewmats=query_views, query_k=query_K, key_viewmats=key_views, key_k=key_K, **common,
    )
    expected_grads = torch.autograd.grad((expected * weight).sum(), (q, k, v, *theirs.parameters()))
    actual = ours(
        q, k, v, query_rotary=query_rotary, key_rotary=key_rotary,
        query_viewmats=query_views, query_K=query_K, key_viewmats=key_views, key_K=key_K, **common,
    )
    actual_grads = torch.autograd.grad((actual * weight).sum(), (q, k, v, *ours.parameters()))

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    for got, want in zip(actual_grads, expected_grads, strict=True):
        assert ((got - want).norm() / want.norm()) < 1e-6


def test_router_keeps_prefix_topk_and_current_blocks() -> None:
    generator = torch.Generator().manual_seed(1)
    q = torch.randn(1, 2, 130, 16, generator=generator)
    k = torch.randn(1, 2, 64 * 10 + 5, 16, generator=generator)
    config = SparkARRoLaConfig(topk_ratio=0.25, block_size=64, sparse_kernel="reference")
    block_map = build_rola_block_map(q, k, prefix_rows=100, current_key_start=64 * 8, config=config)
    assert block_map.shape == (1, 2, 3, 11)
    assert block_map[..., :2].all()
    video = block_map[..., 2:].sum(-1)
    assert (video >= 2).all() and (video <= 3).all()
    for query_block in range(3):
        assert block_map[:, :, query_block, min(8 + query_block, 10)].all()


def test_router_keeps_both_key_blocks_of_an_unaligned_current_tile() -> None:
    generator = torch.Generator().manual_seed(4)
    current, start = 40, 83
    q = torch.randn(1, 2, current, 8, generator=generator)
    k = torch.randn(1, 2, start + current, 8, generator=generator)
    config = SparkARRoLaConfig(topk_ratio=0.1, block_size=16, sparse_kernel="reference")
    block_map = build_rola_block_map(q, k, prefix_rows=20, current_key_start=start, config=config)
    for token in range(current):
        assert block_map[:, :, token // 16, (start + token) // 16].all()


def test_rank_below_128_is_rejected() -> None:
    with pytest.raises(ValueError, match="128"):
        SparkARRoLaConfig(rank=64)


def test_reference_and_dense_masked_kernels_agree() -> None:
    generator = torch.Generator().manual_seed(2)
    q = torch.randn(1, 2, 150, 32, generator=generator, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 2, 400, 32, generator=generator, dtype=torch.float64, requires_grad=True)
    v = torch.randn(1, 2, 400, 32, generator=generator, dtype=torch.float64, requires_grad=True)
    block_map = torch.rand(1, 2, 3, 7, generator=generator) < 0.4
    block_map[..., 0] = True
    outputs = {}
    for kernel in ("reference", "dense_masked"):
        config = SparkARRoLaConfig(sparse_kernel=kernel)
        out = block_sparse_attention(q, k, v, block_map, config=config)
        outputs[kernel] = (out, torch.autograd.grad(out.sum(), (q, k, v)))
    torch.testing.assert_close(outputs["reference"][0], outputs["dense_masked"][0], rtol=1e-10, atol=1e-10)
    for got, want in zip(outputs["reference"][1], outputs["dense_masked"][1], strict=True):
        torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-10)


CHUNKS = 7
FRAMES = 5 * CHUNKS


def _segment_setup(modes):
    from sparkstreamer.backends.minimax_h3.layout import build_stage1_layout

    layout = build_stage1_layout([1, 1, 2], FRAMES, 8, 8, num_audio_latents=3).to("cpu")
    generator = torch.Generator().manual_seed(3)
    shape = (1, layout.sequence_length, HEADS, 128)
    q, k, v = (torch.randn(shape, generator=generator, dtype=torch.float64).requires_grad_() for _ in range(3))
    rotation, _ = torch.linalg.qr(torch.randn(FRAMES, 3, 3, generator=generator))
    views = torch.eye(4).repeat(FRAMES, 1, 1)
    views[:, :3, :3] = rotation
    views[:, :3, 3] = torch.randn(FRAMES, 3, generator=generator)
    viewmats, camera_K = segment_cameras(
        layout, views.unsqueeze(0), torch.eye(3).repeat(1, FRAMES, 1, 1), layout.camera_frame_ids
    )
    control = prepare_sgf_rotaries(
        SparkARSGFAttention(layout, viewmats, camera_K, "replay", num_chunks=CHUNKS, **modes),
        h3.MiniMaxH3RotaryPosEmbed(),
    )
    weight = torch.randn(shape, generator=generator, dtype=torch.float64)
    return control, q, k, v, weight


def _attend(q, k, v):
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * q.shape[-1] ** -0.5
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v)


def _run(control, q, k, v, weight, rola=None, head_offset=0):
    output = sgf_attention(
        q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_attend,
        rola=rola, rola_head_offset=head_offset,
    )
    return output, torch.autograd.grad((output * weight).sum(), (q, k, v), retain_graph=rola is not None)


@pytest.mark.parametrize(
    "modes",
    [dict(position_mode="absolute", clean_history="unbounded"), dict(position_mode="local", clean_history="window")],
)
def test_rola_with_all_blocks_and_closed_gate_equals_dense_segmentation(modes) -> None:
    control, q, k, v, weight = _segment_setup(modes)
    rola = SparkARRoLa(128, HEADS, SparkARRoLaConfig(topk_ratio=1.0, sparse_kernel="reference", gate_bias_init=-1e4),
                  dtype=torch.float64)
    expected, expected_grads = _run(control, q, k, v, weight)
    actual, actual_grads = _run(control, q, k, v, weight, rola=rola)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    for got, want in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-10)


def test_open_gate_trains_rola_parameters_for_local_heads_only() -> None:
    control, q, k, v, weight = _segment_setup(dict(position_mode="local", clean_history="window"))
    rola = SparkARRoLa(128, 2 * HEADS, SparkARRoLaConfig(topk_ratio=0.2, sparse_kernel="reference"), dtype=torch.float64)
    with torch.no_grad():
        rola.gate_proj.weight.normal_(0.0, 0.1)
    output = sgf_attention(
        q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_attend,
        rola=rola, rola_head_offset=HEADS,
    )
    (output * weight).sum().backward()
    for name in ("proj_q", "proj_k", "gate_proj"):
        assert getattr(rola, name).weight.grad.abs().sum() > 0, name
    assert (rola.gate_bias.grad[:HEADS] == 0).all()
    assert (rola.gate_bias.grad[HEADS:] != 0).all()


@pytest.mark.parametrize(
    "modes",
    [dict(position_mode="absolute", clean_history="unbounded"), dict(position_mode="local", clean_history="window")],
)
def test_per_chunk_rola_checkpoint_keeps_outputs_and_gradients(modes) -> None:
    control, q, k, v, weight = _segment_setup(modes)
    rola = SparkARRoLa(128, 2 * HEADS, SparkARRoLaConfig(topk_ratio=0.2, sparse_kernel="reference"), dtype=torch.float64)
    with torch.no_grad():
        rola.gate_proj.weight.normal_(0.0, 0.1)
    results = []
    for checkpointed in (False, True):
        run_control = replace(control, rola_checkpoint=checkpointed)
        output = sgf_attention(
            q, k, v, control=run_control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_attend,
            rola=rola, rola_head_offset=HEADS,
        )
        results.append((output, torch.autograd.grad((output * weight).sum(), (q, k, v, *rola.parameters()))))
    (expected, expected_grads), (actual, actual_grads) = results
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for got, want in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize(
    "modes",
    [dict(position_mode="absolute", clean_history="unbounded"), dict(position_mode="local", clean_history="window")],
)
def test_chunk_zero_is_dense_and_later_chunks_use_rola(modes, checkpointed) -> None:
    control, q, k, v, _ = _segment_setup(modes)
    control = replace(control, rola_checkpoint=checkpointed)
    rola = SparkARRoLa(128, HEADS, SparkARRoLaConfig(topk_ratio=0.2, sparse_kernel="reference"), dtype=torch.float64)
    calls = []
    hook = rola.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(kwargs["current_key_start"] - kwargs["prefix_rows"]),
        with_kwargs=True,
    )
    dense = sgf_attention(q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_attend)
    actual = sgf_attention(
        q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_attend, rola=rola,
    )
    hook.remove()
    chunk_rows = 5 * control.layout.rows_per_video_frame
    prefix = len(control.layout.condition_indices) + len(control.layout.audio_indices)
    history = [i if modes["clean_history"] == "unbounded" else min(i, 5) for i in range(1, CHUNKS)]
    assert calls == [i * chunk_rows for i in history] + [min(i, 5) * chunk_rows for i in range(1, CHUNKS)]
    first_rows = torch.cat((
        control.layout.clean_video_indices[:chunk_rows], control.layout.noisy_video_indices[:chunk_rows],
    ))
    torch.testing.assert_close(actual[:, first_rows], dense[:, first_rows], rtol=0, atol=0)
    torch.testing.assert_close(actual[:, :prefix], dense[:, :prefix], rtol=0, atol=0)
    assert not torch.allclose(actual[:, prefix + chunk_rows:], dense[:, prefix + chunk_rows:])
    expected_grads = torch.autograd.grad(dense[:, first_rows].sum(), (q, k, v))
    actual_grads = torch.autograd.grad(actual[:, first_rows].sum(), (q, k, v))
    for got, want in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_rollout_chunk_zero_is_dense_and_chunk_one_uses_rola() -> None:
    from sparkstreamer.backends.minimax_h3.layout import build_stage0p5_layout
    from sparkstreamer.backends.minimax_h3.sgf_attention import SparkARRawKVCache

    replay, q, k, v, _ = _segment_setup(dict(position_mode="local", clean_history="window"))
    layout = build_stage0p5_layout([1, 1, 2], 5, 8, 8, num_audio_latents=3).to("cpu")
    q, k, v = (x[:, :layout.sequence_length] for x in (q, k, v))
    rola = SparkARRoLa(128, HEADS, SparkARRoLaConfig(topk_ratio=0.2, sparse_kernel="reference"), dtype=torch.float64)
    calls = []
    hook = rola.register_forward_pre_hook(lambda module, args: calls.append(True))
    cache = SparkARRawKVCache()
    with torch.no_grad():
        for index in (0, 1):
            control = prepare_sgf_rotaries(
                replace(replay, layout=layout, mode="rollout", chunk_index=index, cache=cache),
                h3.MiniMaxH3RotaryPosEmbed(),
            )
            dense = sgf_attention(q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_attend)
            actual = sgf_attention(
                q, k, v, control=replace(control, commit_cache=True), layer=0,
                apply_rotary=h3._apply_rotary_emb, attend=_attend, rola=rola,
            )
            if index == 0:
                torch.testing.assert_close(actual, dense, rtol=0, atol=0)
                assert calls == []
            else:
                assert calls == [True]
                assert not torch.allclose(actual, dense)
            assert [entry[0] for entry in cache.layers[0]] == list(range(index + 1))
    hook.remove()


@pytest.mark.parametrize(
    "modes",
    [dict(position_mode="absolute", clean_history="unbounded"), dict(position_mode="local", clean_history="window")],
)
def test_dense_chunks_two_makes_chunks_zero_and_one_bitwise_dense_in_replay(modes) -> None:
    control, q, k, v, _ = _segment_setup(modes)
    config = SparkARRoLaConfig(topk_ratio=0.2, sparse_kernel="reference", dense_chunks=2)
    rola = SparkARRoLa(128, HEADS, config, dtype=torch.float64)
    dense = sgf_attention(q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_attend)
    actual = sgf_attention(
        q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_attend, rola=rola,
    )
    off = sgf_attention(
        q, k, v, control=replace(control, use_rola=False), layer=0, apply_rotary=h3._apply_rotary_emb,
        attend=_attend, rola=rola,
    )
    torch.testing.assert_close(off, dense, rtol=0, atol=0)
    layout = control.layout
    chunk_rows = 5 * layout.rows_per_video_frame
    rows = lambda lo, hi: torch.cat(
        (layout.clean_video_indices[lo * chunk_rows : hi * chunk_rows],
         layout.noisy_video_indices[lo * chunk_rows : hi * chunk_rows])
    )
    torch.testing.assert_close(actual[:, rows(0, 2)], dense[:, rows(0, 2)], rtol=0, atol=0)
    assert not torch.allclose(actual[:, rows(2, 3)], dense[:, rows(2, 3)])
    one = SparkARRoLa(128, HEADS, replace(config, dense_chunks=1), dtype=torch.float64)
    one.load_state_dict(rola.state_dict())
    actual_one = sgf_attention(
        q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_attend, rola=one,
    )
    torch.testing.assert_close(actual_one[:, rows(0, 1)], dense[:, rows(0, 1)], rtol=0, atol=0)
    assert not torch.allclose(actual_one[:, rows(1, 2)], dense[:, rows(1, 2)])


def test_dense_chunks_two_makes_chunks_zero_and_one_bitwise_dense_in_rollout() -> None:
    from sparkstreamer.backends.minimax_h3.layout import build_stage0p5_layout
    from sparkstreamer.backends.minimax_h3.sgf_attention import SparkARRawKVCache

    replay, q, k, v, _ = _segment_setup(dict(position_mode="local", clean_history="window"))
    layout = build_stage0p5_layout([1, 1, 2], 5, 8, 8, num_audio_latents=3).to("cpu")
    q, k, v = (x[:, : layout.sequence_length] for x in (q, k, v))
    rola = SparkARRoLa(
        128, HEADS, SparkARRoLaConfig(topk_ratio=0.2, sparse_kernel="reference", dense_chunks=2), dtype=torch.float64
    )
    calls = []
    hook = rola.register_forward_pre_hook(lambda module, args: calls.append(True))
    cache = SparkARRawKVCache()
    with torch.no_grad():
        for index in (0, 1, 2):
            control = prepare_sgf_rotaries(
                replace(replay, layout=layout, mode="rollout", chunk_index=index, cache=cache),
                h3.MiniMaxH3RotaryPosEmbed(),
            )
            dense = sgf_attention(q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_attend)
            actual = sgf_attention(
                q, k, v, control=replace(control, commit_cache=True), layer=0,
                apply_rotary=h3._apply_rotary_emb, attend=_attend, rola=rola,
            )
            if index < 2:
                torch.testing.assert_close(actual, dense, rtol=0, atol=0)
                assert calls == []
            else:
                assert calls == [True]
                assert not torch.allclose(actual, dense)
    hook.remove()


@pytest.mark.parametrize("value", [0, -1, 1.0, 2.5, "2", True, None])
def test_dense_chunks_must_be_a_positive_integer(value) -> None:
    with pytest.raises(ValueError, match="dense_chunks"):
        SparkARRoLaConfig(dense_chunks=value)
    with pytest.raises(ValueError, match="dense_chunks"):
        SparkARRoLaConfig.from_mapping({"dense_chunks": value})


def test_dense_chunks_contract_dict_keeps_legacy_form_for_one() -> None:
    from sparkstreamer.backends.minimax_h3.rola_config import contract_dense_chunks

    assert SparkARRoLaConfig().dense_chunks == 1
    assert "dense_chunks" not in SparkARRoLaConfig().as_dict()
    assert SparkARRoLaConfig(dense_chunks=2).as_dict()["dense_chunks"] == 2
    assert SparkARRoLaConfig.from_mapping(SparkARRoLaConfig(dense_chunks=3).as_dict()).dense_chunks == 3
    assert contract_dense_chunks({"version": "v", "config": {"rank": 128}}) == 1
    assert contract_dense_chunks({"version": "v", "config": {"dense_chunks": 2}}) == 2


def test_rola_off_is_the_dense_segmented_attention() -> None:
    control, q, k, v, weight = _segment_setup(dict(position_mode="local", clean_history="window"))
    rola = SparkARRoLa(128, 2 * HEADS, SparkARRoLaConfig(topk_ratio=0.2, sparse_kernel="reference"), dtype=torch.float64)
    with torch.no_grad():
        rola.gate_proj.weight.normal_(0.0, 0.1)
    dense = sgf_attention(q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_attend)
    off = sgf_attention(
        q, k, v, control=replace(control, use_rola=False), layer=0, apply_rotary=h3._apply_rotary_emb,
        attend=_attend, rola=rola, rola_head_offset=HEADS,
    )
    on = sgf_attention(
        q, k, v, control=control, layer=0, apply_rotary=h3._apply_rotary_emb, attend=_attend,
        rola=rola, rola_head_offset=HEADS,
    )
    torch.testing.assert_close(off, dense, rtol=0, atol=0)
    assert not torch.allclose(on, dense)


_FP32_TILE64 = pytest.mark.skip(reason="fp32 Flex with 64-row tiles needs 180 KB shared memory (A100: 164 KB)")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention kernel test needs CUDA")
@pytest.mark.parametrize(
    ("dtype", "tolerance", "shape"),
    [
        pytest.param(torch.float32, 2e-5, (150, 400, 64, 70), marks=_FP32_TILE64),
        pytest.param(torch.float32, 2e-5, (5040, 5040 * 6 + 1300, 64, 1300), marks=_FP32_TILE64),
        (torch.float32, 2e-5, (5040, 5040 * 6 + 1300, 128, 1300)),
        (torch.bfloat16, 2e-2, (150, 400, 64, 70)),
        (torch.bfloat16, 2e-2, (5040, 5040 * 6 + 1300, 64, 1300)),
        (torch.bfloat16, 2e-2, (5040, 5040 * 6 + 1300, 128, 1300)),
    ],
)
def test_flex_kernel_matches_dense_masked_oracle(dtype, tolerance, shape) -> None:
    rows_q, rows_k, block, prefix = shape
    generator = torch.Generator(device="cuda").manual_seed(4)
    make = lambda rows: torch.randn(1, 2, rows, 128, generator=generator, device="cuda", dtype=dtype)
    q, k, v = (make(rows).requires_grad_() for rows in (rows_q, rows_k, rows_k))
    config = SparkARRoLaConfig(block_size=block, topk_ratio=0.1)
    block_map = build_rola_block_map(q, k, prefix_rows=prefix, current_key_start=rows_k - rows_q, config=config)
    grad_out = torch.randn(q.shape, generator=generator, device="cuda", dtype=dtype)
    results = {}
    for kernel in ("flex", "dense_masked"):
        out = block_sparse_attention(q, k, v, block_map, config=replace(config, sparse_kernel=kernel))
        results[kernel] = (out.float(), [g.float() for g in torch.autograd.grad(out, (q, k, v), grad_out)])
    flex_out, flex_grads = results["flex"]
    oracle_out, oracle_grads = results["dense_masked"]
    torch.testing.assert_close(flex_out, oracle_out, rtol=tolerance, atol=tolerance)
    for got, want in zip(flex_grads, oracle_grads, strict=True):
        relative = (got - want).norm() / want.norm()
        assert relative < tolerance * 2, float(relative)
