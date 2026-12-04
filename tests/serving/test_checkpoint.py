# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import sparkstreamer.serving.pipeline as pipeline

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def tiny_contract(monkeypatch):
    dims = {
        "attn.to_q": (4, 6),
        "attn.to_k": (4, 6),
        "attn.to_v": (4, 6),
        "attn.to_out.0": (6, 4),
        "ff.net.0.proj": (4, 8),
        "ff.net.2": (4, 4),
    }
    monkeypatch.setattr(pipeline, "TARGET_DIMS", dims)
    monkeypatch.setattr(pipeline, "BLOCK_COUNTS", (("transformer_blocks", 2), ("token_refiner.refiner_blocks", 1)))
    monkeypatch.setattr(pipeline, "LORA_RANK", 2)
    monkeypatch.setattr(pipeline, "LORA_ALPHA", 2)
    generator = torch.Generator().manual_seed(11)
    tensors = {}
    for target, (in_dim, out_dim) in pipeline._expected_targets().items():
        tensors[f"{target}.lora_A.weight"] = torch.randn(2, in_dim, generator=generator) / 10
        tensors[f"{target}.lora_B.weight"] = torch.randn(out_dim, 2, generator=generator) / 10
    return tensors


ROLA_CONTRACT = {
    "version": "h3-rola.v2-rank128-full-rope",
    "config": {"topk_ratio": 0.1, "rank": 128, "block_size": 64, "force_current_block": True},
}


def _write_checkpoint(
    root, tensors, *, stage1r=False, rola=None, sampler=None, extras=None, live=None, ema=True,
    objective="flow_matching",
):
    torch.save({"schema": "sparkstreamer.minimax-h3-ema.v1", "shadow": tensors} if ema else None, root / "ema.pt")
    files = [{"path": "ema.pt", "size": (root / "ema.pt").stat().st_size}]
    if live is not None:
        torch.save({"metadata": {"step": 3900}, "state": live}, root / "adapter.pt")
        files.append({"path": "adapter.pt", "size": (root / "adapter.pt").stat().st_size})
    manifest = {
        "schema": "sparkstreamer.checkpoint.v2",
        "step": 3900,
        "contract": {
            "family": "minimax_h3",
            "stage": "stage1" if stage1r else "stage2",
            "camera_translation_transform": "logd4",
            "parameterization": "peft-lora-r384-alpha384",
            "causal_mode": "teacher_forcing" if stage1r else "self_gradient_forcing",
            "objective": objective,
            "objective_variant": "data_ward_velocity",
            "extras": {
                "chunk_latents": 5,
                "window_chunks": 6,
                "target_latents": 45 if stage1r else 47,
                "rollout_latents": 50,
                "student_rope_mode": "sliding_local",
                "encoder_profile": {"pixel_frames": 158, "height": 768, "width": 1344},
                **({"stage1_attention": "segmented"} if stage1r else {}),
                **({"rola": rola} if rola is not None else {}),
                **({"stage2_sampler": sampler} if sampler is not None else {}),
                **(extras or {}),
            },
        },
        "files": files,
    }
    raw = json.dumps(manifest).encode()
    (root / "checkpoint-manifest.json").write_bytes(raw)
    (root / "COMPLETE.json").write_text(
        json.dumps(
            {
                "schema": "sparkstreamer.checkpoint-complete.v2",
                "step": 3900,
                "manifest_digest": hashlib.blake2s(raw).hexdigest(),
            }
        )
    )


def test_published_target_topology_includes_refiner():
    assert len(pipeline._expected_targets()) == 312
    assert "token_refiner.refiner_blocks.1.ff.net.0.proj" in pipeline._expected_targets()


def test_loads_ema_shadow_and_canonicalizes_wrapped_peft_names(tmp_path, tiny_contract):
    wrapped = {
        "base_model.model._fsdp_wrapped_module." + key.replace(".weight", ".default.weight"): value
        for key, value in tiny_contract.items()
    }
    _write_checkpoint(tmp_path, wrapped)
    adapter = pipeline.load_stage2_adapter(tmp_path, expected_step=3900)
    assert adapter.step == 3900 and adapter.rank == 2 and adapter.alpha == 2
    assert adapter.tensors.keys() == tiny_contract.keys()
    with pytest.raises(ValueError, match="expected=1200"):
        pipeline.load_stage2_adapter(tmp_path, expected_step=1200)


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "shape", "nan", "wrong_stage", "wrong_velocity", "digest", "truncated"]
)
def test_rejects_incompatible_or_incomplete_release(tmp_path, tiny_contract, mutation):
    values = dict(tiny_contract)
    first = next(iter(values))
    if mutation == "missing":
        del values[first]
    elif mutation == "duplicate":
        values["base_model.model." + first] = values[first]
    elif mutation == "shape":
        values[first] = values[first][:-1]
    elif mutation == "nan":
        values[first] = torch.full_like(values[first], float("nan"))
    _write_checkpoint(tmp_path, values)
    if mutation == "digest":
        with (tmp_path / "checkpoint-manifest.json").open("a") as handle:
            handle.write(" ")
    elif mutation in ("wrong_stage", "wrong_velocity"):
        before, after = (
            (b'"stage2"', b'"stage1"') if mutation == "wrong_stage" else (b'"data_ward_velocity"', b'"noise"')
        )
        raw = (tmp_path / "checkpoint-manifest.json").read_bytes().replace(before, after)
        (tmp_path / "checkpoint-manifest.json").write_bytes(raw)
        complete = json.loads((tmp_path / "COMPLETE.json").read_text())
        complete["manifest_digest"] = hashlib.blake2s(raw).hexdigest()
        (tmp_path / "COMPLETE.json").write_text(json.dumps(complete))
    elif mutation == "truncated":
        with (tmp_path / "ema.pt").open("r+b") as handle:
            handle.truncate(20)
    with pytest.raises(ValueError):
        pipeline.load_stage2_adapter(tmp_path)


class _Linear(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.weight = nn.Parameter(
            torch.arange(output_dim * input_dim).reshape(output_dim, input_dim).to(torch.bfloat16) / 100
        )

    def forward(self, value):
        return F.linear(value, self.weight), None


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv_proj, self.attn.out_proj = _Linear(4, 18), _Linear(6, 4)
        self.mlp = nn.Module()
        self.mlp.fc1, self.mlp.fc2 = _Linear(4, 8), _Linear(4, 4)


class _Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(), _Block()])
        self.token_refiner = nn.Module()
        self.token_refiner.blocks = nn.ModuleList([_Block()])


def test_live_sidecars_keep_base_weights_and_obey_native_qkv_swiglu_order(tiny_contract):
    model = _Transformer()
    originals = {name: value.detach().clone() for name, value in model.named_parameters()}
    adapter = pipeline.Stage2Adapter(tiny_contract, {}, 3900, rank=2, alpha=2)
    pipeline.install_static_adapter(model, adapter)
    x = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, -0.1, 0, 0.2]], dtype=torch.bfloat16)

    def delta(target, *, swap=False):
        A, B = (tiny_contract[f"{target}.lora_{side}.weight"].to(torch.bfloat16) for side in ("A", "B"))
        if swap:
            up, gate = B.chunk(2)
            B = torch.cat((gate, up))
        return F.linear(F.linear(x, A), B)

    actual, bias = model.blocks[0].attn.qkv_proj(x)
    expected_delta = torch.cat([delta("transformer_blocks.0.attn.to_" + side) for side in ("q", "k", "v")], -1)
    torch.testing.assert_close(
        actual, F.linear(x, originals["blocks.0.attn.qkv_proj.weight"]) + expected_delta, rtol=0, atol=0
    )
    assert bias is None
    actual, _ = model.blocks[0].mlp.fc1(x)
    torch.testing.assert_close(
        actual,
        F.linear(x, originals["blocks.0.mlp.fc1.weight"]) + delta("transformer_blocks.0.ff.net.0.proj", swap=True),
        rtol=0,
        atol=0,
    )
    assert len(list(model.named_parameters())) == len(originals)
    assert any("sparkstreamer_lora.A0" in name for name, _ in model.named_buffers())
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, originals[name], rtol=0, atol=0)
    with pytest.raises(ValueError, match="already adapted"):
        pipeline.install_static_adapter(model, adapter)


def test_live_adapter_validation_does_not_partially_install(tiny_contract):
    model = _Transformer()
    model.token_refiner.blocks[-1].mlp.fc2.weight.data = model.token_refiner.blocks[-1].mlp.fc2.weight.float()
    with pytest.raises(ValueError, match="BF16 native projections"):
        pipeline.install_static_adapter(model, pipeline.Stage2Adapter(tiny_contract, {}, 3900, rank=2, alpha=2))
    assert not any(hasattr(module, "sparkstreamer_lora") for module in model.modules())


def _rola_tensors(blocks=2):
    leaves = {"proj_q.weight": (128, 128), "proj_k.weight": (128, 128), "gate_proj.weight": (2, 128), "gate_bias": (2,)}
    return {
        f"base_model.model.transformer_blocks.{index}._fsdp_wrapped_module.attn.rola.{leaf}": torch.full(shape, index + 0.5)
        for index in range(blocks)
        for leaf, shape in leaves.items()
    }


def test_loads_stage1r_lora_and_its_trained_rola(tmp_path, tiny_contract):
    _write_checkpoint(tmp_path, {**tiny_contract, **_rola_tensors()}, stage1r=True, rola=ROLA_CONTRACT)
    adapter = pipeline.load_sparkar_adapter(tmp_path, expected_step=3900)
    assert adapter.kind == "stage1r" and adapter.tensors.keys() == tiny_contract.keys()
    assert adapter.rola_contract == ROLA_CONTRACT
    assert set(adapter.rola) == {
        f"blocks.{index}.attn.rola.{leaf}"
        for index in range(2)
        for leaf in ("proj_q.weight", "proj_k.weight", "gate_proj.weight", "gate_bias")
    }
    assert torch.all(adapter.rola["blocks.1.attn.rola.gate_bias"] == 1.5)
    with pytest.raises(ValueError, match="Stage2 SGF"):
        pipeline.load_stage2_adapter(tmp_path)


def test_stage2_checkpoints_still_load_without_rola(tmp_path, tiny_contract):
    _write_checkpoint(tmp_path, tiny_contract)
    adapter = pipeline.load_sparkar_adapter(tmp_path)
    assert adapter.kind == "stage2" and adapter.rola is None


def test_dense_stage1r_comparison_arm_loads_without_rola(tmp_path, tiny_contract):
    _write_checkpoint(tmp_path, tiny_contract, stage1r=True)
    adapter = pipeline.load_sparkar_adapter(tmp_path)
    assert adapter.kind == "stage1r" and adapter.rola is None and adapter.rola_contract is None


def test_course_stage4_checkpoint_loads_with_its_causal_cd_objective(tmp_path, tiny_contract):
    _write_checkpoint(
        tmp_path, {**tiny_contract, **_rola_tensors()}, stage1r=True, rola=ROLA_CONTRACT, objective="causal_cd"
    )
    adapter = pipeline.load_sparkar_adapter(tmp_path)
    assert adapter.kind == "stage4" and adapter.rola_contract == ROLA_CONTRACT
    assert adapter.relay_steps == 0
    with pytest.raises(ValueError, match="Stage2 SGF"):
        pipeline.load_stage2_adapter(tmp_path)


@pytest.mark.parametrize("mutation", ["missing_leaf", "no_contract", "stage2_with_rola", "bad_leaf"])
def test_rejects_incomplete_or_uncontracted_rola(tmp_path, tiny_contract, mutation):
    rola = _rola_tensors()
    if mutation == "missing_leaf":
        rola.pop(next(iter(rola)))
    elif mutation == "bad_leaf":
        rola["base_model.model.transformer_blocks.0.attn.rola.extra.weight"] = torch.zeros(1)
    stage1r = mutation != "stage2_with_rola"
    contract = None if mutation in ("no_contract", "stage2_with_rola") else ROLA_CONTRACT
    _write_checkpoint(tmp_path, {**tiny_contract, **rola}, stage1r=stage1r, rola=contract)
    with pytest.raises(ValueError, match="RoLA"):
        pipeline.load_sparkar_adapter(tmp_path)


CROSSDISTILL_SAMPLER = {"version": "h3-crossdistill.v1", "relay": "deterministic", "relay_steps": 1}


def test_stage2_student_may_keep_its_trained_rola(tmp_path, tiny_contract):
    _write_checkpoint(tmp_path, {**tiny_contract, **_rola_tensors()}, rola=ROLA_CONTRACT)
    adapter = pipeline.load_sparkar_adapter(tmp_path)
    assert adapter.kind == "stage2" and adapter.rola_contract == ROLA_CONTRACT
    assert adapter.tensors.keys() == tiny_contract.keys() and len(adapter.rola) == 8
    assert adapter.relay_steps == 0


def test_crossdistill_stage2_checkpoint_names_its_relay(tmp_path, tiny_contract):
    _write_checkpoint(tmp_path, tiny_contract, sampler=CROSSDISTILL_SAMPLER)
    assert pipeline.load_sparkar_adapter(tmp_path).relay_steps == 1


@pytest.mark.parametrize(
    "sampler,stage1r",
    [
        ({**CROSSDISTILL_SAMPLER, "version": "h3-crossdistill.v0"}, False),
        ({**CROSSDISTILL_SAMPLER, "relay": "stochastic"}, False),
        ({**CROSSDISTILL_SAMPLER, "relay_steps": 4}, False),
        (CROSSDISTILL_SAMPLER, True),
    ],
)
def test_rejects_unknown_samplers(tmp_path, tiny_contract, sampler, stage1r):
    _write_checkpoint(tmp_path, tiny_contract, stage1r=stage1r, sampler=sampler)
    with pytest.raises(ValueError, match="sampler"):
        pipeline.load_sparkar_adapter(tmp_path)


AV_PROFILE = {"training_profile": {"audio_layout": "chunk_causal", "audio_lag_latents": 12, "audio_window_rule": "time_trim"}}


def test_loads_the_live_adapter_or_the_ema(tmp_path, tiny_contract):
    live = {key: value + 1.0 for key, value in tiny_contract.items()}
    _write_checkpoint(tmp_path, tiny_contract, live=live)
    ema = pipeline.load_sparkar_adapter(tmp_path)
    assert ema.weights == "ema" and all(torch.equal(ema.tensors[k], v) for k, v in tiny_contract.items())
    adapter = pipeline.load_sparkar_adapter(tmp_path, weights="live")
    assert adapter.weights == "live" and all(torch.equal(adapter.tensors[k], v) for k, v in live.items())
    with pytest.raises(ValueError, match="weights must be one of"):
        pipeline.load_sparkar_adapter(tmp_path, weights="final")


def test_live_needs_its_adapter_recorded_in_the_manifest(tmp_path, tiny_contract):
    _write_checkpoint(tmp_path, tiny_contract)
    with pytest.raises(ValueError, match="needs adapter.pt"):
        pipeline.load_sparkar_adapter(tmp_path, weights="live")
    torch.save({"state": tiny_contract}, tmp_path / "adapter.pt")
    with pytest.raises(ValueError, match="live adapter component"):
        pipeline.load_sparkar_adapter(tmp_path, weights="live")


def test_live_rola_loads_from_the_live_state(tmp_path, tiny_contract):
    live = {**tiny_contract, **_rola_tensors()}
    _write_checkpoint(tmp_path, {**tiny_contract, **_rola_tensors()}, rola=ROLA_CONTRACT, live=live)
    adapter = pipeline.load_sparkar_adapter(tmp_path, weights="live")
    assert adapter.rola is not None and adapter.rola_contract == ROLA_CONTRACT


def test_an_early_checkpoint_without_ema_points_to_live(tmp_path, tiny_contract):
    _write_checkpoint(tmp_path, tiny_contract, live=tiny_contract, ema=False)
    with pytest.raises(ValueError, match="no EMA yet.*weights=live"):
        pipeline.load_sparkar_adapter(tmp_path)
    assert pipeline.load_sparkar_adapter(tmp_path, weights="live").weights == "live"


def test_chunk_causal_av_checkpoints_load_but_the_pipeline_refuses_them(tmp_path, tiny_contract):
    _write_checkpoint(tmp_path, tiny_contract, extras=AV_PROFILE)
    adapter = pipeline.load_sparkar_adapter(tmp_path)
    assert adapter.audio_layout == "chunk_causal"
    with pytest.raises(NotImplementedError, match="does not generate audio per chunk"):
        pipeline.require_supported_audio(adapter)
    released = tmp_path / "released"
    released.mkdir()
    _write_checkpoint(released, tiny_contract)
    adapter = pipeline.load_sparkar_adapter(released)
    assert adapter.audio_layout == "prefix"
    pipeline.require_supported_audio(adapter)


@pytest.mark.parametrize(
    "extras, match",
    [
        ({"sgf_plus": {"version": "h3-sgf-plus.v1", "config": {"condition_role": "context"}}}, "per_role only"),
        ({"qat": {"version": "h3-qat.v1"}}, "unreadable contract extras.qat"),
        ({"training_profile": {"audio_layout": "interleaved"}}, "audio layout"),
    ],
)
def test_refuses_what_the_single_adapter_bf16_path_cannot_run(tmp_path, tiny_contract, extras, match):
    _write_checkpoint(tmp_path, tiny_contract, extras=extras)
    with pytest.raises(ValueError, match=match):
        pipeline.load_sparkar_adapter(tmp_path)


def test_trained_rola_sets_the_runtime_routing(tmp_path, tiny_contract):
    contract = {"version": ROLA_CONTRACT["version"], "config": {**ROLA_CONTRACT["config"], "dense_chunks": 2}}
    _write_checkpoint(tmp_path, {**tiny_contract, **_rola_tensors()}, rola=contract, live={**tiny_contract, **_rola_tensors()})
    adapter = pipeline.load_sparkar_adapter(tmp_path, weights="live")
    config = pipeline.trained_rola_model_config({"ar_diffusion_height": 768}, adapter)
    assert config == {
        "ar_diffusion_height": 768,
        "sparkstreamer_rola_enabled": True,
        "sparkstreamer_rola_topk_ratio": 0.1,
        "sparkstreamer_rola_rank": 128,
        "sparkstreamer_rola_block_size": 64,
        "sparkstreamer_rola_force_current_block": True,
        "sparkstreamer_rola_dense_chunks": 2,
        "sparkstreamer_rola_fallback": "error",
    }
    assert pipeline.trained_rola_model_config({"sparkstreamer_rola_block_size": 128}, adapter)["sparkstreamer_rola_block_size"] == 128
    dense = tmp_path / "dense"
    dense.mkdir()
    _write_checkpoint(dense, tiny_contract)
    assert pipeline.trained_rola_model_config({"a": 1}, pipeline.load_sparkar_adapter(dense)) == {"a": 1}


SGF_PLUS = {"sgf_plus": {"version": "h3-sgf-plus.v1", "config": {"split_rola": True, "condition_role": "per_role"}}}


def _writer(tensors, scale=2.0):
    return {key.replace(".weight", ".context.weight"): value * scale for key, value in tensors.items()}


def test_sgf_plus_checkpoint_carries_writer_adapter_and_rola(tmp_path, tiny_contract):
    rola = _rola_tensors()
    writer_rola = {key.replace(".attn.rola.", ".attn.rola_context."): value + 1 for key, value in rola.items()}
    tensors = {**tiny_contract, **_writer(tiny_contract), **rola, **writer_rola}
    _write_checkpoint(tmp_path, tensors, rola=ROLA_CONTRACT, extras=SGF_PLUS, live=tensors)
    adapter = pipeline.load_sparkar_adapter(tmp_path, weights="live")
    assert adapter.tensors.keys() == adapter.writer_tensors.keys() == tiny_contract.keys()
    for key, value in tiny_contract.items():
        assert torch.equal(adapter.writer_tensors[key], value * 2.0)
    assert all(".attn.rola." in name for name in adapter.rola)
    assert all(".attn.rola_context." in name for name in adapter.writer_rola)
    name = next(iter(adapter.rola))
    assert torch.equal(adapter.writer_rola[name.replace(".attn.rola.", ".attn.rola_context.")], adapter.rola[name] + 1)


def test_sgf_plus_split_rola_needs_the_writer_rola(tmp_path, tiny_contract):
    tensors = {**tiny_contract, **_writer(tiny_contract), **_rola_tensors()}
    _write_checkpoint(tmp_path, tensors, rola=ROLA_CONTRACT, extras=SGF_PLUS)
    with pytest.raises(ValueError, match="no writer RoLA"):
        pipeline.load_sparkar_adapter(tmp_path)
    missing = tmp_path / "missing"
    missing.mkdir()
    _write_checkpoint(missing, tiny_contract, extras=SGF_PLUS)
    with pytest.raises(ValueError, match="adapter tensor set differs"):
        pipeline.load_sparkar_adapter(missing)


def test_commit_forwards_run_the_writer_adapter(tiny_contract):
    model = _Transformer()
    writer = {key: value * 3.0 for key, value in tiny_contract.items()}
    adapter = pipeline.Stage2Adapter(tiny_contract, {}, 3900, rank=2, alpha=2, writer_tensors=writer)
    pipeline.install_static_adapter(model, adapter)
    x = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.bfloat16)
    base = F.linear(x, model.blocks[0].mlp.fc2.weight)

    def delta(values):
        A, B = (values[f"transformer_blocks.0.ff.net.2.lora_{side}.weight"].to(torch.bfloat16) for side in ("A", "B"))
        return F.linear(F.linear(x, A), B)

    torch.testing.assert_close(model.blocks[0].mlp.fc2(x)[0], base + delta(tiny_contract), rtol=0, atol=0)
    with pipeline.writing(True):
        torch.testing.assert_close(model.blocks[0].mlp.fc2(x)[0], base + delta(writer), rtol=0, atol=0)
    torch.testing.assert_close(model.blocks[0].mlp.fc2(x)[0], base + delta(tiny_contract), rtol=0, atol=0)


def _parallel_linear(cls_name, **attributes):
    linear = pytest.importorskip("vllm.model_executor.layers.linear")
    module = object.__new__(getattr(linear, cls_name))
    nn.Module.__init__(module)
    for key, value in attributes.items():
        setattr(module, key, value)
    return module


def test_tensor_parallel_lora_slices_recompose_the_unsharded_delta(monkeypatch):
    generator = torch.Generator().manual_seed(3)
    rank_dim, hidden, heads, head, ffn, tp = 4, 12, 4, 3, 10, 2
    x = torch.randn(5, hidden, generator=generator)
    qkv = [(torch.randn(rank_dim, hidden, generator=generator), torch.randn(heads * head, rank_dim, generator=generator))
           for _ in range(3)]
    full = torch.cat([x @ A.T @ B.T for A, B in qkv], dim=-1)
    pieces = []
    for rank in range(tp):
        module = _parallel_linear("QKVParallelLinear", tp_size=tp, tp_rank=rank, num_heads=heads // tp,
                                  num_kv_heads=heads // tp, head_size=head)
        local, reduce_partial = pipeline._shard_factors("qkv", module, qkv)
        assert not reduce_partial
        pieces.append([x @ A.T @ B.T for A, B in local])
    rebuilt = torch.cat([torch.cat([pieces[rank][slot] for rank in range(tp)], -1) for slot in range(3)], -1)
    assert torch.allclose(rebuilt, full, atol=1e-5)
    A, B = torch.randn(rank_dim, hidden, generator=generator), torch.randn(2 * ffn, rank_dim, generator=generator)
    full = x @ A.T @ B.T
    halves = []
    for rank in range(tp):
        module = _parallel_linear("MergedColumnParallelLinear", tp_size=tp, tp_rank=rank, output_sizes=[ffn, ffn])
        (local_A, local_B), = pipeline._shard_factors("fc1", module, [(A, B)])[0]
        halves.append((x @ local_A.T @ local_B.T).split(ffn // tp, -1))
    gate = torch.cat([h[0] for h in halves], -1)
    up = torch.cat([h[1] for h in halves], -1)
    assert torch.allclose(torch.cat((gate, up), -1), full, atol=1e-5)
    A, B = torch.randn(rank_dim, ffn, generator=generator), torch.randn(hidden, rank_dim, generator=generator)
    h = torch.randn(5, ffn, generator=generator)
    partial = 0
    for rank in range(tp):
        module = _parallel_linear("RowParallelLinear", tp_size=tp, tp_rank=rank, input_size_per_partition=ffn // tp)
        local, reduce_partial = pipeline._shard_factors("fc2", module, [(A, B)])
        assert reduce_partial and local[0][1] is B
        partial = partial + h[:, rank * ffn // tp : (rank + 1) * ffn // tp] @ local[0][0].T
    assert torch.allclose(partial @ B.T, h @ A.T @ B.T, atol=1e-5)
    module = _parallel_linear("RowParallelLinear", tp_size=1, tp_rank=0, input_size_per_partition=ffn)
    assert pipeline._shard_factors("fc2", module, [(A, B)]) == ([(A, B)], False)
    with pytest.raises(ValueError, match="columns"):
        module = _parallel_linear("RowParallelLinear", tp_size=2, tp_rank=0, input_size_per_partition=3)
        pipeline._shard_factors("fc2", module, [(A, B)])


def test_qat_checkpoints_load_with_their_training_config(tmp_path, tiny_contract):
    _write_checkpoint(tmp_path, tiny_contract, extras={"qat": {"version": "h3-qat.v1", "config": {"weight_format": "int8"}}})
    assert pipeline.load_sparkar_adapter(tmp_path).qat == {"weight_format": "int8"}


def test_fake_quant_merges_the_selected_projections_and_keeps_sidecars_elsewhere(tiny_contract):
    config = pipeline.FakeQuantConfig.from_mapping(
        {"weight_format": "int8", "activation_format": "int8", "modules": ["attn.to_q", "attn.to_k", "attn.to_v", "ff.net.2"]}
    )
    model = _Transformer()
    originals = {name: value.detach().clone() for name, value in model.named_parameters()}
    adapter = pipeline.Stage2Adapter(tiny_contract, {}, 3900, rank=2, alpha=2)
    summary = pipeline.install_static_adapter(model, adapter, quant=config)
    assert summary == {"sidecar": 2 * 2 + 4, "int8/int8": 2 * 2}
    block = model.blocks[0]
    assert not hasattr(block.attn.qkv_proj, "sparkstreamer_lora") and hasattr(block.attn.out_proj, "sparkstreamer_lora")
    merged = torch.cat([
        torch.addmm(
            originals["blocks.0.attn.qkv_proj.weight"][6 * i : 6 * (i + 1)],
            tiny_contract[f"transformer_blocks.0.attn.to_{slot}.lora_B.weight"].bfloat16(),
            tiny_contract[f"transformer_blocks.0.attn.to_{slot}.lora_A.weight"].bfloat16(),
        )
        for i, slot in enumerate("qkv")
    ])
    expected = torch.cat([
        pipeline.quantize_weight_shard(piece, config, tp_size=1, row_parallel=False) for piece in merged.split(6)
    ])
    assert torch.equal(block.attn.qkv_proj.weight, expected)
    x = torch.randn(3, 4).bfloat16()
    activations = pipeline.quantize_activation_shard(x, config, tp_size=1, row_parallel=False)
    assert torch.equal(block.attn.qkv_proj(x)[0], F.linear(activations, expected))
    with pytest.raises(ValueError, match="all or none"):
        partial = pipeline.FakeQuantConfig.from_mapping({"weight_format": "int8", "modules": ["attn.to_q"]})
        pipeline.install_static_adapter(_Transformer(), adapter, quant=partial)


def test_fake_quant_of_sgf_plus_quantizes_the_denoiser_and_adds_the_bf16_writer_correction(tiny_contract):
    config = pipeline.FakeQuantConfig.from_mapping(
        {"weight_format": "int8", "activation_format": "int8", "modules": ["attn.to_q", "attn.to_k", "attn.to_v", "ff.net.2"]}
    )
    model = _Transformer()
    originals = {name: value.detach().clone() for name, value in model.named_parameters()}
    writer = {key: value * 3.0 for key, value in tiny_contract.items()}
    adapter = pipeline.Stage2Adapter(tiny_contract, {}, 3900, rank=2, alpha=2, writer_tensors=writer)
    summary = pipeline.install_static_adapter(model, adapter, quant=config)
    assert summary == {"sidecar": 2 * 2 + 4, "int8/int8": 2 * 2, "writer_correction": 2 * 2}
    fc2 = model.blocks[0].mlp.fc2
    factor = lambda values, side: values[f"transformer_blocks.0.ff.net.2.lora_{side}.weight"].to(torch.bfloat16)
    weight = pipeline.quantize_weight_shard(
        torch.addmm(originals["blocks.0.mlp.fc2.weight"], factor(tiny_contract, "B"), factor(tiny_contract, "A")),
        config, tp_size=1, row_parallel=False,
    )
    assert torch.equal(fc2.weight, weight)
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(7)).bfloat16()
    quantized = F.linear(pipeline.quantize_activation_shard(x, config, tp_size=1, row_parallel=False), weight)
    correction = F.linear(
        F.linear(x, torch.cat((factor(writer, "A"), factor(tiny_contract, "A")))),
        torch.cat((factor(writer, "B"), -factor(tiny_contract, "B")), 1),
    )
    assert correction.abs().max() > 0
    assert torch.equal(fc2(x)[0], quantized)
    with pipeline.writing(True):
        got = fc2(x)[0]
    assert torch.equal(got, quantized + correction)
    delta = lambda values: F.linear(F.linear(x.float(), factor(values, "A").float()), factor(values, "B").float())
    torch.testing.assert_close(got.float(), quantized.float() + delta(writer) - delta(tiny_contract), rtol=0.02, atol=0.02)
    assert torch.equal(fc2(x)[0], quantized) and "_sparkar_writer_input" not in vars(fc2)
    out_proj = model.blocks[0].attn.out_proj
    assert hasattr(out_proj, "sparkstreamer_lora") and hasattr(out_proj, "sparkstreamer_lora_writer")
