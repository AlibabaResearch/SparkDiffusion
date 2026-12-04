# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

import hashlib
import json
import random
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.errors import (
    BackendContractError,
    CheckpointError,
    ConfigurationError,
    DataContractError,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "sparkstreamer" / "configs"


def _config(stage):
    name = (
        "causal-few-rola-d2-dmd-cd.yaml"
        if stage == "stage2"
        else "causal-multi-dense-fm.yaml"
    )
    text = (EXAMPLES / name).read_text()
    text = text.replace("${SPARKSTREAMER_RUN_ROOT}", "/shared/run").replace(
        "${SPARKSTREAMER_VALIDATION_ROOT}", "/local/validation"
    )
    return yaml.safe_load(text)


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_causal_examples_select_exact_stage_and_geometry(stage):
    config = _config(stage)
    resolved = validate_h3_config(config)
    assert resolved.stage == stage
    assert resolved.encoded_latents == 47
    assert config["validation"]["rollout_latents"] == 50
    config["data"]["train_target_latents"] = 50
    with pytest.raises(ConfigurationError, match="train_target_latents"):
        validate_h3_config(config)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("model", "student_rope_mode", "native_absolute"),
        ("model", "score_rope_mode", "sliding_local"),
        ("train", "tail_camera_policy", "zero"),
        ("train", "audio_condition_policy", "resample"),
    ],
)
def test_sgf_rejects_semantic_drift(section, key, value):
    config = _config("stage2")
    config[section][key] = value
    with pytest.raises(ConfigurationError, match=key):
        validate_h3_config(config)


def test_sgf_critic_ratio_accepts_continuation_schedules():
    config = _config("stage2")
    config["train"]["critic_updates_per_student"] = 1
    validate_h3_config(config)
    config["train"]["critic_updates_per_student"] = 0
    with pytest.raises(ConfigurationError, match="critic_updates_per_student"):
        validate_h3_config(config)


@pytest.mark.parametrize(
    "name",
    [
        "infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml",
        "infer-causal-few-rola-d2-dmd-cd-sgfplus-158f-sp4.yaml",
    ],
)
def test_causal_inference_examples_use_the_training_contract(name):
    config = yaml.safe_load((EXAMPLES / name).read_text())
    assert validate_h3_config(config).action == "infer"
    assert config["validation"]["num_inference_steps"] == 4


def _lora():
    torch = pytest.importorskip("torch")
    from sparkstreamer.backends.minimax_h3.lora import SparkARLoRARuntime

    model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    lora = SparkARLoRARuntime(
        model=model,
        targets=("weight",),
        parameter_by_key=OrderedDict(weight=model.weight),
        peft_config=None,
        peft_module=SimpleNamespace(__version__="0.20.0"),
        base_identity={"architecture": "unit-test"},
        rank=384,
        alpha=384,
    )
    return model, lora


@pytest.mark.parametrize("step", [20, 196, 333])
@pytest.mark.parametrize("reject", [None, "horizon", "reader", "teacher", "legacy"])
def test_sgf_checkpoint_restores_both_optimizers_rng_reader_and_delayed_ema(
    tmp_path, monkeypatch, step, reject
):
    torch = pytest.importorskip("torch")
    from sparkstreamer.backends.minimax_h3.ema import SparkARShardedEMA
    from sparkstreamer.backends.minimax_h3.optimizer import FP32MasterAdamW
    from sparkstreamer.backends.minimax_h3.runtime import SparkARTrainingRuntime, _checkpoint_contract
    from sparkstreamer.backends.minimax_h3.stage2_runtime import SparkARSGFTrainingRuntime
    from sparkstreamer.checkpoint import verify_checkpoint

    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: torch.get_rng_state())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda value, device: None)

    class Reader:
        cursor = 17
        identity = "original-member"

        def state_dict(self):
            return {"cursor": self.cursor, "identity": self.identity}

        def validate_state_dict(self, values):
            if values["identity"] != self.identity:
                raise DataContractError("reader index identity differs")
            assert isinstance(values["cursor"], int)

        def load_state_dict(self, values):
            self.validate_state_dict(values)
            self.cursor = values["cursor"]

    runtime = SparkARTrainingRuntime.__new__(SparkARTrainingRuntime)
    runtime.torch, runtime.dist = torch, torch.distributed
    runtime.stage, runtime.rank, runtime.is_main = "stage2", 0, True
    runtime.device = torch.device("cpu")
    runtime.topology = SimpleNamespace(raw_world_size=1, raw_rank=0)
    runtime.model, runtime.lora = _lora()
    critic, critic_lora = _lora()
    runtime.optimizer = FP32MasterAdamW(runtime.lora.parameters, lr=2e-6, betas=(0.0, 0.999))
    critic_optimizer = FP32MasterAdamW(critic_lora.parameters, lr=4e-7, betas=(0.0, 0.999))
    runtime.scheduler = torch.optim.lr_scheduler.LambdaLR(runtime.optimizer, lambda _: 1.0)
    critic_scheduler = torch.optim.lr_scheduler.LambdaLR(critic_optimizer, lambda _: 1.0)
    runtime.extra_roles = {
        "critic": {
            "model": critic,
            "lora": critic_lora,
            "optimizer": critic_optimizer,
            "scheduler": critic_scheduler,
        }
    }
    runtime.reader = Reader()
    runtime.student_step = (step - 1) // 5
    runtime._global_step, runtime._weights_id = step, "parent"
    runtime.runtime_cfg = {"output_dir": str(tmp_path)}
    runtime.checkpoint_cfg = _config("stage2")["checkpoint"]
    runtime.contract = _checkpoint_contract(
        encoder_profile={}, silence_profile={}, base_model={}, config=_config("stage2")
    )
    from dataclasses import replace

    extras = {**runtime.contract.extras, "initialization": {"teacher": "content:old:step=7000"}}
    if reject == "legacy":
        extras.pop("resume_semantics")
    runtime.contract = replace(runtime.contract, extras=extras)
    for model, optimizer, scheduler in (
        (runtime.model, runtime.optimizer, runtime.scheduler),
        (critic, critic_optimizer, critic_scheduler),
    ):
        model.weight.float().square().sum().backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
    runtime.ema = SparkARShardedEMA(runtime.model, decay=0.99, device="cpu") if step >= 196 else None
    expected = runtime.model.weight.detach().clone(), critic.weight.detach().clone()
    runtime.save_checkpoint(step)
    path = tmp_path / f"checkpoint_model_{step:06d}"
    assert verify_checkpoint(path).step == step
    expected_rng = (random.random(), float(np.random.rand()), torch.rand(3))
    with torch.no_grad():
        runtime.model.weight.zero_()
        critic.weight.zero_()
    runtime.reader.cursor = 999
    runtime.student_step = 0
    runtime.ema = None
    if reject:
        import copy

        if reject == "horizon":
            cfg = _config("stage2")
            cfg["train"]["max_steps"] *= 2
            changed = _checkpoint_contract(
                encoder_profile={}, silence_profile={}, base_model={}, config=cfg
            )
            runtime.contract = replace(
                changed, extras={**changed.extras, "initialization": extras["initialization"]}
            )
        elif reject == "teacher":
            runtime.contract = replace(
                runtime.contract,
                extras={**extras, "initialization": {"teacher": "content:new:step=7000"}},
            )
        elif reject == "reader":
            runtime.reader.identity = "changed-member"
        before_optimizer = copy.deepcopy(runtime.optimizer.state_dict())
        before_scheduler = copy.deepcopy(runtime.scheduler.state_dict())
        before_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        with pytest.raises(BackendContractError, match="evidence|extras|reader"):
            runtime.load_checkpoint(str(path))
        assert not torch.count_nonzero(runtime.model.weight)
        assert not torch.count_nonzero(critic.weight)
        assert runtime.reader.cursor == 999
        assert runtime.student_step == 0 and runtime.ema is None
        assert runtime.scheduler.state_dict() == before_scheduler
        assert runtime.optimizer.state_dict()["param_groups"] == before_optimizer["param_groups"]
        for key, saved in before_optimizer["state"].items():
            for name, value in saved.items():
                current = runtime.optimizer.state_dict()["state"][key][name]
                assert torch.equal(current, value) if torch.is_tensor(value) else current == value
        assert random.getstate() == before_rng[0]
        assert np.array_equal(np.random.get_state()[1], before_rng[1][1])
        assert torch.equal(torch.get_rng_state(), before_rng[2])
        return
    runtime.load_checkpoint(str(path))
    SparkARSGFTrainingRuntime._check_ema_boundary(runtime)
    assert runtime.student_step == (step - 1) // 5
    assert runtime.reader.cursor == 17
    assert torch.equal(runtime.model.weight, expected[0])
    assert torch.equal(critic.weight, expected[1])
    assert runtime.optimizer.state[runtime.model.weight]["step"] == 1
    assert critic_optimizer.state[critic.weight]["step"] == 1
    assert (random.random(), float(np.random.rand())) == expected_rng[:2]
    assert torch.equal(torch.rand(3), expected_rng[2])


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_saved_checkpoint_validation_publishes_live_and_ema_locally(tmp_path, monkeypatch, stage):
    torch = pytest.importorskip("torch")
    from sparkstreamer.backends.minimax_h3 import runtime as runtime_module
    from sparkstreamer.backends.minimax_h3.artifacts import SparkARArtifactBatch
    from sparkstreamer.backends.minimax_h3.codec import H3_AV_PREENCODE_VERSION
    from sparkstreamer.backends.minimax_h3.ema import SparkARShardedEMA
    from sparkstreamer.backends.minimax_h3.optimizer import FP32MasterAdamW
    from sparkstreamer.backends.minimax_h3.runtime import SparkARTrainingRuntime, _checkpoint_contract
    from sparkstreamer.checkpoint import verify_checkpoint
    from sparkstreamer.inference import GeneratedSample
    from sparkstreamer.runtime import Topology
    from sparkstreamer.runtime.output_layout import public_validation_dir, validation_staging_root
    from sparkstreamer.runtime.serialization import canonical_json_bytes

    cuda_rng = torch.Generator(device="cpu").manual_seed(71)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: cuda_rng.get_state())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, device: cuda_rng.set_state(state))

    def consume_rng():
        random.random()
        np.random.rand()
        torch.rand(1)
        torch.rand(1, generator=cuda_rng)

    batch = SparkARArtifactBatch(
        sample_id="cpu/validation-case",
        start_frame=7,
        plan_fingerprint="cpu-fixed-plan",
        target_latents=torch.zeros(1, 1, 1, 2, 2),
        anchor_latents=torch.zeros(1, 1, 1, 2, 2),
        prompt_embeds=torch.zeros(1, 2),
        text_token_tags=torch.zeros(1, dtype=torch.long),
        source_frame_indices=torch.tensor([7]),
        camera_viewmats=torch.eye(4).unsqueeze(0),
        camera_K=torch.eye(3).unsqueeze(0),
        source_fps=24.0,
        validation_slot=0,
        validation_noise_seed=1051,
        dataset_source="cpu",
    )

    class Reader:
        def __init__(self, cursor):
            self.cursor, self.closed, self.prepared = cursor, False, False
            self.encoder_profile = {"format_version": H3_AV_PREENCODE_VERSION}

        def state_dict(self):
            return {"cursor": self.cursor}

        def validate_state_dict(self, values):
            assert isinstance(values["cursor"], int)

        def load_state_dict(self, values):
            self.validate_state_dict(values)
            self.cursor = values["cursor"]

        def bind_silence_latents(self, silence):
            assert silence is runtime.silence

        def prepare(self, dist):
            assert not dist.is_initialized()
            self.prepared = True

        def next(self):
            assert not self.closed
            self.cursor += 1
            consume_rng()
            return batch

        def close(self):
            self.closed = True

    shared_output, local_validation_root = tmp_path / "shared-training", tmp_path / "node-local"
    shared_output.mkdir()
    local_validation_root.mkdir()
    config = _config(stage)
    config["runtime"].update(
        output_dir=str(shared_output), validation_output_dir=str(local_validation_root)
    )
    config["data"]["preencode_version"] = H3_AV_PREENCODE_VERSION
    config["train"]["stage1_attention"] = "segmented" if stage == "stage1" else "mask"
    config["validation"].update(
        sample_count=1, passes=["live", "ema"], num_inference_steps=4, generate_audio=True
    )
    for key in (
        "loss_noise_levels",
        "loss_camera_conditions",
        "loss_camera_chunks",
        "generate_every_validations",
        "eval_sampler",
        "history",
    ):
        config["validation"].pop(key, None)
    runtime = SparkARTrainingRuntime.__new__(SparkARTrainingRuntime)
    runtime.torch, runtime.dist = torch, torch.distributed
    runtime.stage, runtime.rank, runtime.is_main = stage, 0, True
    runtime.device, runtime.topology = torch.device("cpu"), Topology(1, 0, 1, 0)
    runtime.config, runtime.runtime_cfg = config, config["runtime"]
    runtime.model_cfg, runtime.train_cfg = config["model"], config["train"]
    runtime.checkpoint_cfg, runtime.extra_roles = config["checkpoint"], {}
    runtime.audio_visual, runtime.audio_condition = True, "data"
    runtime.silence = torch.zeros(1)
    runtime.reader = Reader(cursor=17)
    runtime.model, runtime.lora = _lora()
    with torch.no_grad():
        runtime.model.weight.fill_(0.5)
    runtime.ema = SparkARShardedEMA(runtime.model, decay=0.5, device="cpu")
    runtime.optimizer = FP32MasterAdamW(runtime.lora.parameters, lr=0.25, weight_decay=0.0)
    runtime.scheduler = torch.optim.lr_scheduler.LambdaLR(runtime.optimizer, lambda _: 1.0)
    runtime.model.weight.float().square().sum().backward()
    runtime.optimizer.step()
    runtime.scheduler.step()
    runtime.optimizer.zero_grad(set_to_none=True)
    runtime.ema.update(runtime.model)
    step = 196
    runtime._global_step, runtime._weights_id = step, "parent-before-save"
    runtime.student_step = (step - 1) // 5 if stage == "stage2" else 0
    runtime.contract = _checkpoint_contract(
        encoder_profile=runtime.reader.encoder_profile, silence_profile={}, base_model={}, config=config
    )
    runtime.model.train()
    live_weight = runtime.model.weight.detach().clone()
    ema_weight = runtime.ema.shadow["weight"].clone()
    assert not torch.equal(live_weight, ema_weight.to(live_weight.dtype))

    streams, observed_weights, packaged_ids = [], [], []

    def open_reader(actual_config, topology, **kwargs):
        assert actual_config is config and topology is runtime.topology
        assert kwargs["index_field"] == "test_index" and kwargs["fixed_validation"]
        assert kwargs["fixed_validation_sample_count"] == 1
        stream = Reader(cursor=0)
        streams.append(stream)
        return stream

    def generate_joint(actual_batch, *, noise_seed, num_inference_steps):
        assert actual_batch is batch and noise_seed == 1051 and num_inference_steps == 4
        assert not runtime.model.training
        consume_rng()
        weight = runtime.model.weight.detach().clone()
        observed_weights.append(weight)
        return weight.float().reshape(1, 1, 1, 2, 2), weight.float()

    runtime.core = SimpleNamespace(generate_joint=generate_joint)
    monkeypatch.setattr(runtime_module, "_reader", open_reader)
    if stage == "stage1":
        monkeypatch.setattr(runtime, "_validation_loss", lambda: {"live": {"mean": 0.25}})
    conditioners = SimpleNamespace(video_vae=object(), audio_vae=object())

    def load_vaes(model_cfg, **kwargs):
        assert model_cfg is runtime.model_cfg
        assert kwargs == dict(
            device=runtime.device, qwen=False, video_vae=True, audio_vae=True, schedulers=False
        )
        return conditioners

    def package(latents, **kwargs):
        assert torch.equal(latents.reshape(2, 2), observed_weights[-1].float())
        assert torch.equal(kwargs["audio_latents"], observed_weights[-1].float())
        assert kwargs["reference_latents"] is batch.target_latents
        assert kwargs["video_vae"] is conditioners.video_vae
        assert kwargs["audio_vae"] is conditioners.audio_vae
        assert kwargs["num_inference_steps"] == 4 and kwargs["audio_condition"] == "generated"
        packaged_ids.append(kwargs["weights_id"])
        return GeneratedSample(
            artifacts={"compare.mp4": b"cpu-compare", "generated.mp4": b"cpu-generated"},
            shape=(1, 3, 2, 2, 2),
            dtype="float32",
            metrics={"finite_fraction": 1.0},
            provenance={
                "weights_id": kwargs["weights_id"],
                "num_inference_steps": kwargs["num_inference_steps"],
                "model_weight": observed_weights[-1].float().tolist(),
            },
        )

    monkeypatch.setattr(runtime_module, "load_conditioners", load_vaes)
    monkeypatch.setattr(runtime_module, "package_generated", package)
    weights_id = runtime.save_checkpoint(step)
    checkpoint = shared_output / f"checkpoint_model_{step:06d}"
    assert weights_id == runtime._weights_id == verify_checkpoint(checkpoint).manifest_digest
    saved_live = torch.load(checkpoint / "adapter.pt", weights_only=True)["state"]["weight"]
    saved_ema = torch.load(checkpoint / "ema.pt", weights_only=True)["shadow"]["weight"]
    assert torch.equal(saved_live, live_weight) and torch.equal(saved_ema, ema_weight)
    checkpoint_bytes = {
        p.relative_to(checkpoint): p.read_bytes() for p in checkpoint.rglob("*") if p.is_file()
    }
    state_before = runtime._rank_state()
    report = runtime.validate(step)
    state_after = runtime._rank_state()
    assert state_after["reader"] == state_before["reader"] == {"cursor": 17}
    assert state_after["python_rng"] == state_before["python_rng"]
    assert state_after["numpy_rng"] == state_before["numpy_rng"]
    for key in ("torch_rng", "cuda_rng"):
        assert torch.equal(state_after[key], state_before[key])
    assert runtime.model.training and not runtime.reader.closed
    assert torch.equal(runtime.model.weight, saved_live)
    assert torch.equal(runtime.ema.shadow["weight"], saved_ema)
    assert len(streams) == 1 and streams[0].cursor == 1 and streams[0].prepared and streams[0].closed
    assert len(observed_weights) == 2
    assert torch.equal(observed_weights[0], saved_live)
    assert torch.equal(observed_weights[1], saved_ema.to(saved_live.dtype))
    assert packaged_ids == [f"{weights_id}:live:{step}", f"{weights_id}:ema:{step}"]
    if stage == "stage1":
        assert report["live"]["mean"] == 0.25
        report = report["generation"]
    assert set(report) == {"live", "ema", "validation_plan"}
    assert Path(report["validation_plan"]["path"]) == shared_output / "validation/frozen-plan.json"
    for index, name in enumerate(("live", "ema")):
        destination = public_validation_dir(local_validation_root, step=step, pass_name=name)
        assert report[name]["output_dirs"] == [str(destination)]
        assert report[name]["slots"] == [0] and report[name]["sample_count"] == 1
        complete = json.loads((destination / "COMPLETE.json").read_text())
        assert complete["schema"] == "sparkstreamer.validation-comparison.v1"
        assert complete["pass"] == name and complete["step"] == step
        assert complete["local_slots"] == complete["global_slots"] == 1
        manifests = list((destination / "manifests").glob("*.json"))
        assert len(manifests) == 1
        comparison = json.loads(manifests[0].read_text())
        assert (local_validation_root / comparison["compare_mp4"]).read_bytes() == b"cpu-compare"
        assert comparison["weights_source"] == name and comparison["num_inference_steps"] == 4
        manifest = comparison["sparkstreamer_manifest"]
        assert manifest["weights_id"] == manifest["provenance"]["weights_id"] == packaged_ids[index]
        assert manifest["provenance"]["model_weight"] == observed_weights[index].float().tolist()
        assert {record["path"] for record in manifest["artifacts"]} == {
            "slot-000000/compare.mp4", "slot-000000/generated.mp4"
        }
        assert report[name]["ordered_manifest_digests"] == [
            hashlib.blake2s(canonical_json_bytes(manifest)).hexdigest()
        ]
    assert not validation_staging_root(local_validation_root).exists()
    assert sorted(p.name for p in (shared_output / "validation").iterdir()) == ["frozen-plan.json"]
    assert runtime._weights_id == verify_checkpoint(checkpoint).manifest_digest == weights_id
    assert {
        p.relative_to(checkpoint): p.read_bytes() for p in checkpoint.rglob("*") if p.is_file()
    } == checkpoint_bytes


def test_stage_transition_validates_all_tensors_before_mutation(tmp_path):
    torch = pytest.importorskip("torch")
    from sparkstreamer.backends.minimax_h3.weights import load_initial_weights

    (tmp_path / "COMPLETE.json").write_text("{}")
    (tmp_path / "checkpoint-manifest.json").write_text(
        json.dumps(
            {
                "step": 7000,
                "contract": {
                    "family": "minimax_h3",
                    "stage": "stage0p5",
                    "camera_translation_transform": "logd4",
                    "parameterization": "peft-lora-r384-alpha384",
                    "extras": {
                        "encoder_profile": {"pixel_frames": 158, "height": 768, "width": 1344}
                    },
                },
            }
        )
    )
    model, lora = _lora()
    before = model.weight.detach().clone()
    torch.save(
        {"schema": "sparkstreamer.minimax-h3-ema.v1", "shadow": {"weight": torch.ones(3)}},
        tmp_path / "ema.pt",
    )
    spec = {"path": str(tmp_path), "stage": "stage0p5", "weight_source": "ema"}
    with pytest.raises(BackendContractError, match="descriptor"):
        load_initial_weights(spec, lora)
    assert torch.equal(model.weight, before)
    torch.save(
        {"schema": "sparkstreamer.minimax-h3-ema.v1", "shadow": {"weight": torch.full((2, 2), 1.234)}},
        tmp_path / "ema.pt",
    )
    identity = load_initial_weights(spec, lora)
    assert identity.startswith("stage0p5:ema:version=h3-initialization-content.v1:sha256=")
    assert int(identity.rsplit("step=", 1)[1]) == 7000
    assert torch.equal(model.weight, torch.full((2, 2), 1.234, dtype=torch.bfloat16))
    with pytest.raises(BackendContractError, match="contract"):
        load_initial_weights({**spec, "stage": "stage1"}, lora)


def test_stage2_checkpoint_rejects_changed_teacher_before_resume():
    from dataclasses import replace

    from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract
    from sparkstreamer.checkpoint import assert_resume_compatible

    contract = _checkpoint_contract(
        encoder_profile={}, silence_profile={}, base_model={}, config=_config("stage2")
    )
    first = replace(
        contract,
        extras={**contract.extras, "initialization": {"teacher": "stage0p5:ema:step=10500"}},
    )
    changed = replace(
        contract,
        extras={**contract.extras, "initialization": {"teacher": "stage0p5:ema:step=7000"}},
    )
    with pytest.raises(CheckpointError, match="extras"):
        assert_resume_compatible(first, changed)


def test_stage1_cosine_lr_and_optimizer_replay_and_reject_changed_horizon(tmp_path, monkeypatch):
    import math
    torch = pytest.importorskip("torch")
    from sparkstreamer.backends.minimax_h3.ema import SparkARShardedEMA
    from sparkstreamer.backends.minimax_h3.optimizer import FP32MasterAdamW
    from sparkstreamer.backends.minimax_h3.runtime import SparkARTrainingRuntime, _checkpoint_contract

    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: torch.get_rng_state())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda value, device: None)
    cfg = yaml.safe_load((EXAMPLES / "causal-multi-dense-fm.yaml").read_text())

    class Reader:
        def state_dict(self):
            return {"cursor": 17}

        def validate_state_dict(self, values):
            assert values == {"cursor": 17}

        def load_state_dict(self, values):
            self.validate_state_dict(values)

    def build(horizon):
        values = json.loads(json.dumps(cfg))
        values["train"]["max_steps"] = horizon
        optimizer_cfg = values["train"]["optimizer"]
        runtime = SparkARTrainingRuntime.__new__(SparkARTrainingRuntime)
        runtime.torch, runtime.dist = torch, torch.distributed
        runtime.stage, runtime.rank, runtime.is_main = "stage1", 0, True
        runtime.device = torch.device("cpu")
        runtime.topology = SimpleNamespace(raw_world_size=1, raw_rank=0)
        runtime.model, runtime.lora = _lora()
        runtime.optimizer = FP32MasterAdamW(runtime.lora.parameters, lr=optimizer_cfg["learning_rate"])
        warmup, minimum = optimizer_cfg["warmup_steps"], optimizer_cfg["min_lr_ratio"]

        def scale(step):
            if step < warmup:
                return step / max(1, warmup)
            progress = min(1.0, (step - warmup) / max(1, horizon - warmup))
            return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))

        runtime.scheduler = torch.optim.lr_scheduler.LambdaLR(runtime.optimizer, scale)
        runtime.ema = SparkARShardedEMA(runtime.model, decay=0.99, device="cpu")
        runtime.extra_roles, runtime.reader = {}, Reader()
        runtime.student_step, runtime._global_step, runtime._weights_id = 0, 133, "parent"
        runtime.runtime_cfg = {"output_dir": str(tmp_path)}
        runtime.checkpoint_cfg = {**values["checkpoint"], "ema": {**values["checkpoint"]["ema"], "device": "cpu"}}
        runtime.contract = _checkpoint_contract(config=values, encoder_profile={}, silence_profile={}, base_model={})
        return runtime

    def update(runtime):
        runtime.model.weight.grad = torch.ones_like(runtime.model.weight)
        lr = runtime.optimizer.param_groups[0]["lr"]
        runtime.optimizer.step()
        runtime.scheduler.step()
        runtime.ema.update(runtime.model)
        runtime.optimizer.zero_grad(set_to_none=True)
        return lr

    original = build(413)
    for _ in range(133):
        update(original)
    original.save_checkpoint(133)
    root = tmp_path / "checkpoint_model_000133"
    changed = build(826)
    before = changed.model.weight.detach().clone()
    with pytest.raises(BackendContractError, match="extras"):
        changed.load_checkpoint(str(root))
    assert torch.equal(changed.model.weight, before)
    assert not changed.optimizer.state and changed.scheduler.last_epoch == 0
    resumed = build(413)
    resumed.load_checkpoint(str(root))
    for _ in range(10):
        assert update(original) == update(resumed)
        assert torch.equal(original.model.weight, resumed.model.weight)
        for key in original.ema.shadow:
            assert torch.equal(original.ema.shadow[key], resumed.ema.shadow[key])


def _gloo_training_failure(rank, store_path, queue, failure, audio_visual):
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from sparkstreamer.backends.minimax_h3.runtime import SparkARTrainingRuntime

    dist.init_process_group("gloo", store=dist.FileStore(store_path, 2), rank=rank,
                            world_size=2, timeout=timedelta(seconds=20))
    events = {"forward": 0, "backward": 0}
    try:
        runtime = SparkARTrainingRuntime.__new__(SparkARTrainingRuntime)
        runtime.dist = dist
        runtime.topology = SimpleNamespace(raw_world_size=2, raw_rank=rank)
        runtime.stage = "stage1"
        runtime.audio_visual = audio_visual
        runtime.device = torch.device("cpu")
        runtime.torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda _: None))
        runtime.model = torch.nn.Linear(1, 1)
        runtime._weights_id = "fixture"
        runtime.train_cfg = {"objective": "flow_matching"}
        runtime.audio_loss_weight, runtime.audio_condition = 1.0, "data"
        runtime._noise_identity = lambda: (42, "fixture")
        batch = SimpleNamespace(sample_id="sample", start_frame=0, plan_fingerprint="plan")

        def read():
            if failure == "read" and rank == 1:
                raise DataContractError("injected read failure")
            return batch

        def forward(*args, **kwargs):
            events["forward"] += 1
            value = float("nan") if rank == 1 else 1.0
            loss = torch.tensor(value, requires_grad=True)
            loss.register_hook(lambda grad: events.__setitem__("backward", events["backward"] + 1))
            return SimpleNamespace(total=loss) if audio_visual else loss

        def validate(values):
            if rank == 1:
                raise DataContractError("injected reader identity drift")

        runtime.reader = SimpleNamespace(next=read, validate_state_dict=validate)
        runtime.core = SimpleNamespace(forward_losses=forward, forward_loss=forward)
        try:
            if failure == "resume":
                runtime._verify_resume_checkpoint = lambda _: SimpleNamespace(path=Path(store_path).parent)
                before = runtime.model.weight.detach().clone()
                try:
                    runtime.load_checkpoint("fixture")
                finally:
                    assert torch.equal(runtime.model.weight, before)
            elif failure in {"rollout", "pcm", "healthy_rollout"}:
                from sparkstreamer.backends.minimax_h3 import crossdistill, sgf_rollout
                from sparkstreamer.backends.minimax_h3.crossdistill_config import SparkARCrossDistillConfig

                def model_forward(student, inputs, noisy, timestep, **kwargs):
                    events["forward"] += 1
                    value = float("nan") if rank == 1 and failure != "healthy_rollout" else 0.1
                    return noisy * value

                noise = torch.ones(1, 2, 50, 2, 2)
                inputs = SimpleNamespace(sp_enabled=False)
                if failure == "pcm":
                    crossdistill.h3_student_forward = model_forward
                    crossdistill.h3_pcm_loss(
                        student=None, teacher=None, inputs=inputs,
                        rollout=SimpleNamespace(initial_noise=noise, cache_target=noise), config=SparkARCrossDistillConfig(),
                        finite_guard=runtime._check_finite,
                    )
                else:
                    sgf_rollout.h3_student_forward = model_forward
                    sgf_rollout.h3_sgf_rollout(
                        student=None, inputs=inputs, noise=noise, exit_index=rank * 3,
                        finite_guard=runtime._check_finite,
                    )
            else:
                runtime.train_microbatch(0, 1)
        except BackendContractError as exc:
            queue.put((rank, events, str(exc)))
        else:
            queue.put((rank, events, "NO ERROR"))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("audio_visual", [False, True])
@pytest.mark.parametrize("failure", ["read", "loss", "rollout", "pcm", "resume", "healthy_rollout"])
def test_gloo_training_failure_stops_all_ranks_before_next_phase(tmp_path, failure, audio_visual):
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    if failure == "resume":
        torch.save([{"reader": {}}, {"reader": {}}], tmp_path / "rank-state.pt")
    queue = torch.multiprocessing.get_context("fork").Queue()
    torch.multiprocessing.start_processes(
        _gloo_training_failure,
        args=(str(tmp_path / "gloo-store"), queue, failure, audio_visual),
        nprocs=2, join=True, start_method="fork",
    )
    results = [queue.get(timeout=5) for _ in range(2)]
    queue.close()
    for rank, events, message in results:
        if failure == "healthy_rollout":
            assert message == "NO ERROR"
            assert events == {"forward": 50, "backward": 0}
            continue
        assert "rank 1" in message
        label = {"read": "data preflight", "resume": "checkpoint reader verification"}.get(failure, "non-finite")
        assert label in message
        assert events == {"forward": int(failure not in {"read", "resume"}), "backward": 0}


@pytest.mark.parametrize("stage", ["stage1", "stage2"])
def test_validation_camera_cadence_and_tail_are_audited(tmp_path, stage):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    from sparkstreamer.backends.minimax_h3.geometry import latent_aligned_pixel_indices
    from sparkstreamer.backends.minimax_h3.validation_inputs import _load_cameras

    count = 170 if stage == "stage1" else 47
    views = torch.eye(4).repeat(count, 1, 1)
    views[:, 0, 3] = torch.arange(count) * 0.01
    row = {
        "validation_start_frame": 70,
        "camera_convention": "relative_w2c+normalized_K",
        "camera_alignment": "latent",
    }
    key = "source_frame_indices" if stage == "stage1" else "source_latent_frame_indices"
    indices = (
        torch.arange(170) if stage == "stage1" else torch.tensor(latent_aligned_pixel_indices(158))
    )
    values = {"viewmats": views, "K": torch.eye(3).repeat(count, 1, 1), key: indices + 70}
    path = tmp_path / "camera.safetensors"
    save_file(values, str(path))
    selected, _ = _load_cameras(path, row, stage=stage)
    assert selected.shape == (50 if stage == "stage1" else 47, 4, 4)
    if stage == "stage1":
        assert float(selected[-1, 0, 3]) == pytest.approx(1.66)
    values[key][-1] += 1
    save_file(values, str(path))
    with pytest.raises(DataContractError, match=r"camera|indices"):
        _load_cameras(path, row, stage=stage)
