# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import json
from collections import OrderedDict

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")

from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.diagnostics import PARAM_GROUPS, parameter_group
from sparkstreamer.backends.minimax_h3.lora import H3_LORA_SUFFIXES, SparkARLoRARuntime
from sparkstreamer.backends.minimax_h3.sgf_plus import (
    H3_SGF_PLUS_VERSION,
    SparkARSGFPlusConfig,
    attach_context_rola,
    enable_h3_sgf_plus,
    local_roles,
    sgf_plus_config,
    split_context_initialization,
)
from sparkstreamer.errors import ConfigurationError

from .test_stage1_av import _batch, _example, _flash_stub, _stage2_av_core, _tiny_model

TARGET_BLOCKS = ("transformer_blocks.0", "transformer_blocks.1", "token_refiner.refiner_blocks.0")


def _student(*, plus: bool, condition_role: str = "per_role", split_rola: bool = True, rola: bool = True):
    model = _tiny_model(rola=rola)
    model.requires_grad_(False)
    if plus and rola and split_rola:
        attach_context_rola(model)
    targets = tuple(sorted(f"{block}.{suffix}" for block in TARGET_BLOCKS for suffix in H3_LORA_SUFFIXES))
    wrapped = peft.get_peft_model(
        model,
        peft.LoraConfig(r=8, lora_alpha=8, lora_dropout=0.0, target_modules=list(targets), bias="none"),
        adapter_name="default",
        autocast_adapter_dtype=False,
    )
    torch.manual_seed(3)
    with torch.no_grad():
        for name, parameter in wrapped.named_parameters():
            if "lora_" in name:
                parameter.normal_(0.0, 0.05)
    wrapped.double()
    standard = peft.get_peft_model_state_dict(
        wrapped, state_dict=wrapped.state_dict(keep_vars=True), adapter_name="default"
    )
    lora = SparkARLoRARuntime(
        model=wrapped,
        targets=targets,
        parameter_by_key=OrderedDict((key, standard[key]) for key in sorted(standard)),
        peft_config=wrapped.peft_config["default"],
        peft_module=peft,
        base_identity={"tiny": True},
        rank=8,
        alpha=8,
    )
    if rola:
        names = sorted(name for name, _ in wrapped.named_parameters() if ".attn.rola." in name)
        for name in names:
            parameter = wrapped.get_parameter(name)
            parameter.requires_grad_(True)
            lora.parameter_by_key[name] = parameter
        lora.rola_keys = tuple(names)
        lora.rola = {"schema": "tiny"}
    if plus:
        config = SparkARSGFPlusConfig(enabled=True, split_rola=split_rola and rola, condition_role=condition_role)
        enable_h3_sgf_plus(lora, model, config)
    return model.eval(), lora


def _rollout(model, *, exit_index=3, seed=9, replay=False):
    core = _stage2_av_core(model)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        inputs = core.prepare_inputs(_batch(), generator=generator)
        inputs.prompt = inputs.prompt.double()
        inputs.anchor_rows = inputs.anchor_rows.double()
        rollout = core.rollout(inputs, generator=generator, exit_index=exit_index)
    if not replay:
        return core, inputs, rollout
    return core, inputs, rollout, core.replay_av(model, inputs, rollout)


def _perturb_writer(lora, scale=0.05, seed=11):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for key in lora.context_pairs:
            parameter = lora.parameter_by_key[key]
            parameter.add_(scale * torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype))


@pytest.mark.parametrize("condition_role", ["per_role", "context", "denoiser"])
def test_step_zero_equals_plain_sgf(monkeypatch, condition_role) -> None:
    _flash_stub(monkeypatch)
    plain, _ = _student(plus=False)
    plus, lora = _student(plus=True, condition_role=condition_role)
    assert len(lora.context_pairs) == 2 * len(lora.targets) + 4 * 2
    _, _, want, (want_v, want_a) = _rollout(plain, replay=True)
    _, _, got, (got_v, got_a) = _rollout(plus, replay=True)
    for a, b in ((got.cache_target, want.cache_target), (got.audio_target, want.audio_target)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    exact = condition_role != "per_role"
    for a, b in ((got_v, want_v), (got_a, want_a)):
        torch.testing.assert_close(a, b, rtol=0 if exact else 1e-12, atol=0 if exact else 1e-14)


@pytest.mark.parametrize("condition_role", ["per_role", "context", "denoiser"])
def test_writer_serves_commit_and_condition_rows_only(monkeypatch, condition_role) -> None:
    _flash_stub(monkeypatch)
    model, lora = _student(plus=True, condition_role=condition_role)
    _, inputs, before = _rollout(model)
    _perturb_writer(lora)
    _, _, after = _rollout(model)
    latents = inputs.chunk_latents(0)
    chunk0 = (before.cache_target[:, :, :5], after.cache_target[:, :, :5])
    audio0 = (before.audio_target.index_select(3, latents), after.audio_target.index_select(3, latents))
    if condition_role != "context":
        assert torch.equal(*chunk0) and torch.equal(*audio0)
    else:
        assert not torch.allclose(*chunk0) and not torch.allclose(*audio0)
    assert not torch.allclose(before.cache_target[:, :, 5:], after.cache_target[:, :, 5:])


@pytest.mark.parametrize(
    ("condition_role", "split_rola", "exit_index"),
    [
        ("per_role", True, 3),
        ("per_role", True, 0),
        ("per_role", False, 2),
        ("context", True, 3),
        ("denoiser", True, 1),
        ("context", False, 0),
        ("denoiser", False, 2),
    ],
)
def test_replay_reproduces_the_rollout_with_distinct_roles(monkeypatch, condition_role, split_rola, exit_index) -> None:
    _flash_stub(monkeypatch)
    model, lora = _student(plus=True, condition_role=condition_role, split_rola=split_rola)
    _perturb_writer(lora)
    _, inputs, rollout, (video, audio) = _rollout(model, exit_index=exit_index, replay=True)
    torch.testing.assert_close(video, rollout.cache_target.to(video.dtype), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(audio, rollout.audio_target.to(audio.dtype), rtol=1e-9, atol=1e-9)


def _video_rollout(model, *, exit_index=2, seed=5):
    from sparkstreamer.backends.minimax_h3.sgf_rollout import h3_sgf_replay
    from sparkstreamer.backends.minimax_h3.stage2 import SparkARSGFCore

    core = SparkARSGFCore(model, torch.zeros(2, 32, 263), torch.device("cpu"))
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        inputs = core.prepare_inputs(_batch(), generator=generator)
        inputs.prompt = inputs.prompt.double()
        inputs.anchor_rows = inputs.anchor_rows.double()
        inputs.audio_rows = inputs.audio_rows.double()
        rollout = core.rollout(inputs, generator=generator, exit_index=exit_index)
        return rollout, h3_sgf_replay(student=model, inputs=inputs, rollout=rollout)


@pytest.mark.parametrize("condition_role", ["per_role", "context", "denoiser"])
def test_video_only_sgf_plus_starts_at_sgf_and_replays_its_rollout(monkeypatch, condition_role) -> None:
    _flash_stub(monkeypatch)
    plain, _ = _student(plus=False)
    model, lora = _student(plus=True, condition_role=condition_role)
    want, want_replay = _video_rollout(plain)
    got, got_replay = _video_rollout(model)
    torch.testing.assert_close(got.cache_target, want.cache_target, rtol=0, atol=0)
    exact = condition_role != "per_role"
    torch.testing.assert_close(got_replay, want_replay, rtol=0 if exact else 1e-12, atol=0 if exact else 1e-14)
    _perturb_writer(lora)
    rollout, replay = _video_rollout(model)
    assert not torch.allclose(rollout.cache_target[:, :, 5:], want.cache_target[:, :, 5:])
    assert torch.equal(rollout.cache_target[:, :, :5], want.cache_target[:, :, :5]) == (condition_role != "context")
    torch.testing.assert_close(replay, rollout.cache_target.to(replay.dtype), rtol=1e-9, atol=1e-9)


def _replay_gradients(model, lora, *, checkpointing=False):
    if checkpointing:
        import functools

        import torch.utils.checkpoint

        func = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
        for module in (model, model.token_refiner):
            module.gradient_checkpointing = True
            module._gradient_checkpointing_func = func
    core, inputs, rollout = _rollout(model, exit_index=2)
    for parameter in lora.parameter_by_key.values():
        parameter.grad = None
    model.train()
    video, audio = core.replay_av(model, inputs, rollout)
    (video.square().sum() + audio.square().sum()).backward()
    model.eval()
    return {key: None if p.grad is None else p.grad.clone() for key, p in lora.parameter_by_key.items()}


def _nonzero(grad) -> bool:
    return grad is not None and bool(grad.abs().sum() > 0)


@pytest.mark.parametrize("condition_role", ["per_role", "context", "denoiser"])
def test_replay_gradients_reach_each_role_only_through_its_rows(monkeypatch, condition_role) -> None:
    _flash_stub(monkeypatch)
    model, lora = _student(plus=True, condition_role=condition_role)
    _perturb_writer(lora)
    grads = _replay_gradients(model, lora)
    last = f".transformer_blocks.{len(model.transformer_blocks) - 1}."
    unread = (".attn.to_q.", ".attn.to_out.0.", ".ff.net.0.proj.", ".ff.net.2.", ".attn.rola_context.")
    for writer, denoiser in lora.context_pairs.items():
        if ".token_refiner." in writer:
            if condition_role == "per_role":
                assert _nonzero(grads[writer]) and _nonzero(grads[denoiser]), writer
            else:
                writes = condition_role == "context"
                assert _nonzero(grads[writer]) == writes and _nonzero(grads[denoiser]) != writes, writer
        elif last in writer and any(leaf in writer for leaf in unread):
            assert not _nonzero(grads[writer]) and _nonzero(grads[denoiser]), writer
        elif not writer.endswith("gate_bias"):
            assert _nonzero(grads[writer]) and _nonzero(grads[denoiser]), writer
    trained_rola = [key for key in lora.context_pairs if ".attn.rola_context." in key and last not in key]
    assert trained_rola and all(_nonzero(grads[key]) for key in trained_rola if not key.endswith("gate_bias"))


def test_activation_checkpointing_recomputes_with_the_same_roles(monkeypatch) -> None:
    _flash_stub(monkeypatch)
    model, lora = _student(plus=True)
    _perturb_writer(lora)
    plain = _replay_gradients(model, lora)
    again, again_lora = _student(plus=True)
    _perturb_writer(again_lora)
    checkpointed = _replay_gradients(again, again_lora, checkpointing=True)
    assert again.gradient_checkpointing and again.token_refiner.gradient_checkpointing
    for key, grad in plain.items():
        if grad is None:
            assert checkpointed[key] is None, key
        else:
            torch.testing.assert_close(checkpointed[key], grad, rtol=1e-10, atol=1e-12)


def test_a_rank_with_one_role_still_gives_the_other_adapter_a_zero_gradient() -> None:
    from sparkstreamer.backends.minimax_h3.sgf_plus import SparkARLoraRoles, role_scope

    model, _ = _student(plus=True)
    for uniform in (False, True):
        layer = model.transformer_blocks[0].attn.to_q
        layer.zero_grad(set_to_none=True)
        x = torch.randn(1, 3, layer.in_features, dtype=torch.float64)
        with role_scope(SparkARLoraRoles(uniform=uniform)):
            layer(x).sum().backward()
        used, unused = ("context", "default") if uniform else ("default", "context")
        assert _nonzero(layer.lora_B[used].weight.grad)
        for leaf in (layer.lora_A[unused], layer.lora_B[unused]):
            assert leaf.weight.grad is not None and not _nonzero(leaf.weight.grad)
        with torch.no_grad(), role_scope(SparkARLoraRoles(uniform=uniform)):
            torch.testing.assert_close(layer(x), layer(x), rtol=0, atol=0)


def test_enabling_sgf_plus_leaves_the_global_rng_alone() -> None:
    state = torch.get_rng_state()
    _student(plus=False)
    after_plain = torch.get_rng_state()
    torch.set_rng_state(state)
    _student(plus=True)
    assert torch.equal(torch.get_rng_state(), after_plain)


def test_lora_layer_outside_an_sgf_forward_refuses(monkeypatch) -> None:
    model, _ = _student(plus=True)
    layer = model.transformer_blocks[0].attn.to_q
    with pytest.raises(RuntimeError, match="outside an SGF forward"):
        layer(torch.zeros(1, 3, layer.in_features, dtype=torch.float64))


def test_runtime_keys_metadata_and_diagnostic_groups() -> None:
    _, lora = _student(plus=True)
    metadata = lora.metadata()
    assert metadata["sgf_plus"]["version"] == H3_SGF_PLUS_VERSION
    assert metadata["sgf_plus"]["config"] == {"split_rola": True, "condition_role": "per_role"}
    assert metadata["trainable_parameters"] == sum(p.numel() for p in lora.parameter_by_key.values())
    for writer, denoiser in lora.context_pairs.items():
        assert writer in metadata["state_keys"] and writer in lora.parameter_by_key
        assert lora.parameter_by_key[writer] is not lora.parameter_by_key[denoiser]
        assert torch.equal(lora.parameter_by_key[writer], lora.parameter_by_key[denoiser])
        assert lora.parameter_by_key[writer].requires_grad
        group = parameter_group(writer)
        assert group.startswith("writer_") and group in PARAM_GROUPS
        assert group == "writer_" + parameter_group(denoiser)
    assert any(key.endswith(".lora_A.context.weight") for key in lora.context_pairs)
    assert set(lora.rola_keys) >= {key for key in lora.context_pairs if ".attn.rola_context." in key}
    assert set(lora.lora_keys) >= {key for key in lora.context_pairs if ".attn.rola_context." not in key}


def test_split_context_initialization() -> None:
    expected = {"a": 1, "b": 2, "a.context": 3}
    pairs = {"a.context": "a"}
    assert split_context_initialization(expected, {"a": 0, "b": 0}, pairs) == ({"a": 1, "b": 2}, pairs)
    assert split_context_initialization(expected, {"a": 0, "b": 0, "a.context": 0}, pairs) == (expected, {})
    assert split_context_initialization(expected, {"a": 0}, {}) == (expected, {})


def test_local_roles_follow_the_ulysses_row_shards(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3 import distributed

    mask = torch.tensor([True] * 6 + [False] * 6 + [True] * 3)
    assert local_roles(mask, sp_enabled=False).mask is not None
    assert local_roles(torch.ones(4, dtype=torch.bool), sp_enabled=False).uniform is True
    assert local_roles(torch.zeros(4, dtype=torch.bool), sp_enabled=False).uniform is False
    monkeypatch.setattr(distributed, "get_sp_size", lambda: 3)
    pieces = []
    for rank in range(3):
        monkeypatch.setattr(distributed, "get_sp_rank", lambda rank=rank: rank)
        start, stop = distributed.contiguous_packed_bounds(15, sp_size=3, sp_rank=rank)
        roles = local_roles(mask, sp_enabled=True)
        local = mask[start:stop]
        if roles.uniform is None:
            assert torch.equal(roles.mask, local)
        else:
            assert bool(local.all()) == roles.uniform and bool(local.any()) == roles.uniform
        pieces.append(local)
    assert torch.equal(torch.cat(pieces), mask)


def test_config_parsing() -> None:
    assert sgf_plus_config({}) is None and sgf_plus_config({"sgf_plus": {"enabled": False}}) is None
    config = sgf_plus_config({"sgf_plus": {"enabled": True}})
    assert config == SparkARSGFPlusConfig(enabled=True, split_rola=True, condition_role="per_role")
    for bad in (
        {"enabled": "yes"},
        {"enabled": True, "condition_role": "teacher"},
        {"enabled": True, "extra": 1},
        {"condition_role": "per_role"},
    ):
        with pytest.raises(ValueError):
            sgf_plus_config({"sgf_plus": bad})


ARMS = {
    "causal-few-rola-d2-dmd-cd-sgfplus.yaml": "causal-few-rola-d2-dmd-cd.yaml",
    "infer-causal-few-rola-d2-dmd-cd-sgfplus-158f-sp4.yaml": "infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml",
}


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch):
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")


@pytest.mark.parametrize("name", ARMS)
def test_sgf_plus_arm_differs_from_stage5_only_by_the_switch(name, monkeypatch) -> None:
    arm, base = _example(name), _example(ARMS[name])
    assert validate_h3_config(arm).stage == validate_h3_config(base).stage == "stage2"
    assert arm["model"].pop("sgf_plus") == {"enabled": True, "split_rola": True, "condition_role": "per_role"}
    assert arm["name"] != base["name"] and "sgfplus" in arm["name"]
    if arm["action"] == "train":
        student = arm["checkpoint"]["initialization"]["student"]
        assert student == {
            "path": "/shared/run/causal-few-rola-d2-dmd-cd/checkpoint_model_<STAGE5_HANDOFF_STEP>",
            "weight_source": "live",
            "stage": "stage2",
        }
        arm["checkpoint"]["initialization"]["student"] = base["checkpoint"]["initialization"]["student"]
    for section in ("runtime",) + (("checkpoint",) if arm["action"] == "infer" else ()):
        for key, value in arm[section].items():
            if value != base[section][key]:
                assert "sgfplus" in str(value), (section, key)
                arm[section][key] = base[section][key]
    arm["name"] = base["name"]
    assert arm == base


def _stage5(**changes):
    config = _example("causal-few-rola-d2-dmd-cd.yaml")
    config["model"]["sgf_plus"] = {"enabled": True}
    for path, value in changes.items():
        *parents, leaf = path.split(".")
        node = config
        for part in parents:
            node = node.setdefault(part, {})
        if value is None:
            node.pop(leaf, None)
        else:
            node[leaf] = value
    return config


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"model.sgf_plus": {"enabled": True, "mode": 1}}, "unknown model.sgf_plus keys"),
        ({"model.sgf_plus": {"enabled": True, "condition_role": "anchor"}}, "condition_role"),
        ({"model.rola": None, "train.rola_chunk_checkpoint": False}, "split_rola requires model.rola"),
    ],
)
def test_config_rejects_unsupported_sgf_plus(changes, match) -> None:
    with pytest.raises(ConfigurationError, match=match):
        validate_h3_config(_stage5(**changes))


def test_config_accepts_sgf_plus_with_train_qat() -> None:
    validate_h3_config(_stage5(**{"train.qat": {"weight_format": "fp8_e4m3"}}))


def test_config_accepts_disabled_and_rola_free_sgf_plus() -> None:
    validate_h3_config(_stage5(**{"model.sgf_plus": {"enabled": False}}))
    validate_h3_config(_stage5(**{
        "model.sgf_plus": {"enabled": True, "split_rola": False},
        "model.rola": None,
        "train.rola_chunk_checkpoint": False,
    }))


def test_config_rejects_sgf_plus_outside_stage2() -> None:
    config = _example("causal-few-rola-d2-cd.yaml")
    config["model"]["sgf_plus"] = {"enabled": True}
    with pytest.raises(ConfigurationError, match="Stage2 self_gradient_forcing"):
        validate_h3_config(config)


def test_checkpoint_contract_records_sgf_plus_only_when_enabled() -> None:
    from sparkstreamer.checkpoint import assert_resume_compatible
    from sparkstreamer.errors import CheckpointError

    from .test_rola_dense_chunks import _profile
    from sparkstreamer.backends.minimax_h3.artifacts import h3_silence_profile
    from sparkstreamer.backends.minimax_h3.codec import H3_PREENCODE_VERSION
    from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract

    def contract(sgf_plus):
        model = {"rola": {"dense_chunks": 2}}
        if sgf_plus is not None:
            model["sgf_plus"] = sgf_plus
        return _checkpoint_contract(
            encoder_profile=_profile(H3_PREENCODE_VERSION),
            silence_profile=h3_silence_profile(),
            base_model={"x": 1},
            config={"model": model, "train": {"stage": "stage2"}},
        )

    plain = contract(None)
    assert "sgf_plus" not in plain.extras
    assert contract({"enabled": False}).as_dict() == plain.as_dict()
    plus = contract({"enabled": True})
    assert plus.extras["sgf_plus"] == {
        "version": H3_SGF_PLUS_VERSION,
        "config": {"split_rola": True, "condition_role": "per_role"},
    }
    json.dumps(plus.as_dict())
    for expected, actual in ((plus, plain), (plain, plus), (plus, contract({"enabled": True, "condition_role": "denoiser"}))):
        with pytest.raises(CheckpointError):
            assert_resume_compatible(expected, actual)


def test_launcher_runs_sgf_plus_as_stage6_from_the_stage5_final() -> None:
    from pathlib import Path

    from sparkstreamer.backends.minimax_h3.stage_chain import A_HANDOFFS, CHAIN_A, config_name, a_handoff_overrides

    arm = "causal-few-rola-d2-dmd-cd-sgfplus"
    assert CHAIN_A[-3:] == ("causal-few-rola-d2-dmd-cd", arm, f"{arm}-extrap")
    assert A_HANDOFFS[arm] == {"student": "causal-few-rola-d2-dmd-cd", "teacher": "stage0p5-av", "critic": "stage0p5-av"}
    assert config_name(arm) == "causal-few-rola-d2-dmd-cd-sgfplus.yaml"
    root = Path("/run")
    assert a_handoff_overrides(arm, lambda stage: root / stage) == [
        'checkpoint.initialization.student.path="/run/causal-few-rola-d2-dmd-cd"',
        'checkpoint.initialization.teacher.path="/run/stage0p5-av"',
        'checkpoint.initialization.critic.path="/run/stage0p5-av"',
    ]


def test_per_role_replay_appends_a_denoiser_copy_of_the_prefix(monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3 import sgf_plus as plus_module

    _flash_stub(monkeypatch)
    model, _ = _student(plus=True)
    seen = []
    real = plus_module.sgf_plus_row_roles

    def spy(control, total_rows, **kwargs):
        roles = real(control, total_rows, **kwargs)
        seen.append((control.mode, bool(control.commit_cache), int(control.condition_copy), roles.clone(), control.layout))
        return roles

    monkeypatch.setattr(plus_module, "sgf_plus_row_roles", spy)
    _rollout(model, replay=True)
    replays = [entry for entry in seen if entry[0] == "replay"]
    rollouts = [entry for entry in seen if entry[0] == "rollout"]
    assert len(replays) == 1 and rollouts
    for _, commit, copy, roles, _ in rollouts:
        assert copy == 0 and bool(roles.all()) == commit and bool(roles.any()) == commit
    _, _, copy, roles, layout = replays[0]
    base = int(layout.position_ids.shape[0])
    assert copy == len(layout.condition_indices) and roles.numel() == base + copy
    assert bool(roles[layout.condition_indices].all()) and not bool(roles[base:].any())
    assert bool(roles[layout.clean_video_indices].all()) and not bool(roles[layout.noisy_video_indices].any())
    assert bool(roles[layout.clean_audio_indices].all()) and not bool(roles[layout.noisy_audio_indices].any())


def test_block_scopes_refuse_to_nest() -> None:
    from types import SimpleNamespace

    from sparkstreamer.backends.minimax_h3.sgf_plus import SparkARLoraRoles, _wrap_block_forward, role_scope

    class Block(torch.nn.Module):
        def forward(self, hidden, temb, adaln_indices, rotary, attention_mask):
            return hidden

    block = Block()
    _wrap_block_forward(block)
    control = SimpleNamespace(lora_roles=SparkARLoraRoles(uniform=True))
    x = torch.zeros(1)
    assert torch.equal(block(x, None, None, None, control), x)
    with role_scope(True), pytest.raises(RuntimeError, match="must not nest"):
        block(x, None, None, None, control)


def test_rola_export_refuses_sgf_plus_checkpoints() -> None:
    from sparkstreamer.backends.minimax_h3.rola_export import inference_rola_state
    from sparkstreamer.errors import BackendContractError

    values = {"base_model.model.transformer_blocks.0.attn.rola_context.proj_q.weight": torch.zeros(1)}
    with pytest.raises(BackendContractError, match="context writer"):
        inference_rola_state(values, num_blocks=1)


def _sgf_plus_checkpoint(root, sgf_plus):
    from .test_rola_dense_chunks import _write_source

    _write_source(root, rola=None)
    manifest = json.loads((root / "checkpoint-manifest.json").read_text())
    if sgf_plus is not None:
        manifest["contract"]["extras"]["sgf_plus"] = sgf_plus
    (root / "checkpoint-manifest.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize(
    ("source", "runtime", "match"),
    [
        ({"version": H3_SGF_PLUS_VERSION, "config": {"split_rola": True, "condition_role": "per_role"}}, None, "set the same model.sgf_plus"),
        (
            {"version": H3_SGF_PLUS_VERSION, "config": {"split_rola": True, "condition_role": "context"}},
            {"version": H3_SGF_PLUS_VERSION, "config": {"split_rola": True, "condition_role": "per_role"}},
            "model.sgf_plus differs",
        ),
        (None, {"version": H3_SGF_PLUS_VERSION, "config": {"split_rola": True, "condition_role": "per_role"}}, None),
        ({"version": H3_SGF_PLUS_VERSION, "config": {"split_rola": True, "condition_role": "per_role"}},
         {"version": H3_SGF_PLUS_VERSION, "config": {"split_rola": True, "condition_role": "per_role"}}, None),
        (None, None, None),
    ],
)
def test_loading_checks_the_sgf_plus_settings(tmp_path, source, runtime, match) -> None:
    from sparkstreamer.backends.minimax_h3.weights import load_initial_weights
    from sparkstreamer.errors import BackendContractError

    from .test_rola_dense_chunks import _rola_lora

    _sgf_plus_checkpoint(tmp_path, source)
    lora = _rola_lora(1)
    lora.rola_keys, lora.rola = (), None
    lora.sgf_plus = runtime
    spec = {"path": str(tmp_path), "stage": "stage2", "weight_source": "ema"}
    if match is None:
        assert "step=7" in load_initial_weights(spec, lora)
    else:
        with pytest.raises(BackendContractError, match=match):
            load_initial_weights(spec, lora)


def test_sgf_plus_hands_off_from_plain_sgf_stage2(tmp_path) -> None:
    from collections import OrderedDict
    from types import SimpleNamespace

    import torch

    from sparkstreamer.backends.minimax_h3.weights import load_initial_weights

    from .test_rola_dense_chunks import _write_source

    _write_source(tmp_path, rola=None)
    torch.save(
        {"schema": "sparkstreamer.minimax-h3-ema.v1", "shadow": {"a": torch.full((2, 2), 3.0)}},
        tmp_path / "ema.pt",
    )
    denoiser = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))
    writer = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))
    lora = SimpleNamespace(
        rank=384,
        parameter_by_key=OrderedDict([("a", denoiser), ("a.context", writer)]),
        rola_keys=(),
        rola=None,
        sgf_plus={"version": H3_SGF_PLUS_VERSION, "config": {"split_rola": True, "condition_role": "per_role"}},
        context_pairs={"a.context": "a"},
    )
    identity = load_initial_weights({"path": str(tmp_path), "stage": "stage2", "weight_source": "ema"}, lora)
    assert "sgf-plus-writer=denoiser-copy" in identity
    assert torch.equal(denoiser, torch.full((2, 2), 3.0, dtype=torch.bfloat16))
    assert torch.equal(writer, denoiser)


def _qat(lora, mapping=None):
    from sparkstreamer.backends.minimax_h3.qat import SparkARQATConfig, install_h3_qat

    config = SparkARQATConfig.from_mapping(mapping or {"weight_format": "int8", "activation_format": "int8"})
    return install_h3_qat(lora.model, lora, config), config


def test_qat_writer_rows_add_the_bf16_correction_to_the_quantized_denoiser() -> None:
    import torch.nn.functional as F

    from sparkstreamer.backends.minimax_h3.qat import quantize_activation, quantize_weight
    from sparkstreamer.backends.minimax_h3.sgf_plus import SparkARLoraRoles, _role_lora_forward, role_scope

    model, lora = _student(plus=True)
    _perturb_writer(lora)
    controller, config = _qat(lora)
    assert controller.sgf_plus and controller.metadata()["sgf_plus_writer"] == "bf16_correction"
    layer = model.transformer_blocks[0].attn.to_q
    x = torch.randn(1, 6, layer.in_features, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
    mask = torch.tensor([True, False, True, False, False, True])
    with torch.no_grad():
        merged = torch.addmm(
            layer.base_layer.weight, layer.lora_B["default"].weight, layer.lora_A["default"].weight,
            alpha=layer.scaling["default"],
        )
        quantized = F.linear(
            quantize_activation(x, config, x.dtype), quantize_weight(merged, config, merged.dtype), layer.base_layer.bias
        )
        lora_out = {name: layer.lora_B[name](layer.lora_A[name](x)) * layer.scaling[name] for name in ("default", "context")}
        correction = lora_out["context"] - lora_out["default"]
        assert correction.abs().max() > 0
        with role_scope(False):
            assert torch.equal(layer(x), quantized)
        with role_scope(True):
            assert torch.equal(layer(x), quantized + correction)
        with role_scope(SparkARLoraRoles(mask=mask)):
            assert torch.equal(layer(x), quantized + correction * mask.double().unsqueeze(-1))
        with controller.suspended(), role_scope(True):
            assert torch.equal(layer(x), _role_lora_forward(layer, x))
    x = x.clone().requires_grad_(True)
    with role_scope(True):
        layer(x).sum().backward()
    assert x.grad is not None
    for adapter in ("default", "context"):
        assert layer.lora_A[adapter].weight.grad is not None
        assert layer.lora_B[adapter].weight.grad is not None
    for adapter in ("default", "context"):
        layer.lora_A[adapter].weight.grad = None
        layer.lora_B[adapter].weight.grad = None
    with role_scope(False):
        layer(x).sum().backward()
    assert layer.lora_A["default"].weight.grad is not None
    assert layer.lora_B["default"].weight.grad is not None
    for adapter in ("context",):
        assert layer.lora_A[adapter].weight.grad is not None
        assert layer.lora_B[adapter].weight.grad is not None
        assert torch.count_nonzero(layer.lora_A[adapter].weight.grad) == 0
        assert torch.count_nonzero(layer.lora_B[adapter].weight.grad) == 0


def test_qat_writer_rows_send_the_denoiser_no_gradient() -> None:
    from sparkstreamer.backends.minimax_h3.qat import quantize_activation
    from sparkstreamer.backends.minimax_h3.sgf_plus import _role_lora_forward, role_scope

    model, lora = _student(plus=True)
    _perturb_writer(lora)
    controller, config = _qat(lora)
    layer = model.transformer_blocks[0].attn.to_q
    x = torch.randn(1, 6, layer.in_features, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    assert (quantize_activation(x, config, x.dtype) - x).abs().max() > 0
    assert layer.lora_B["default"].weight.abs().max() > 0 and layer.lora_A["default"].weight.abs().max() > 0

    def grads(fn):
        for adapter in ("default", "context"):
            layer.lora_A[adapter].weight.grad = None
            layer.lora_B[adapter].weight.grad = None
        with role_scope(True):
            fn(x).sum().backward()
        out = {}
        for adapter in ("default", "context"):
            for part in ("A", "B"):
                weight = getattr(layer, f"lora_{part}")[adapter].weight
                out[(adapter, part)] = torch.zeros_like(weight) if weight.grad is None else weight.grad.clone()
        return out

    quantized = grads(layer)
    with controller.suspended():
        reference = grads(lambda value: _role_lora_forward(layer, value))
    for part in ("A", "B"):
        assert quantized[("default", part)].abs().max() < 1e-12
        assert torch.allclose(quantized[("context", part)], reference[("context", part)], rtol=0, atol=1e-12)
        assert torch.count_nonzero(reference[("default", part)]) == 0


@pytest.mark.parametrize("condition_role", ["per_role", "context"])
def test_qat_at_step_zero_equals_the_stage5_qat(monkeypatch, condition_role) -> None:
    _flash_stub(monkeypatch)
    plain, plain_lora = _student(plus=False)
    plus, plus_lora = _student(plus=True, condition_role=condition_role)
    mapping = {"weight_format": "int8", "activation_format": "int8"}
    _qat(plain_lora, mapping)
    _qat(plus_lora, mapping)
    _, _, want = _rollout(plain)
    _, _, got = _rollout(plus)
    _, _, bf16 = _rollout(_student(plus=False)[0])
    for a, b, c in ((got.cache_target, want.cache_target, bf16.cache_target), (got.audio_target, want.audio_target, bf16.audio_target)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert not torch.equal(a, c)


def test_config_takes_as_trained_inference_qat_for_sgf_plus() -> None:
    validate_h3_config(_stage5(**{"inference.qat": "checkpoint"}))
    validate_h3_config(_stage5(**{"inference.qat": "off"}))
    for choice in ("mxfp8_attn_nvfp4_ffn", {"weight_format": "mxfp8", "activation_format": "mxfp8"}):
        with pytest.raises(ConfigurationError, match="inference.qat must be checkpoint"):
            validate_h3_config(_stage5(**{"inference.qat": choice}))
