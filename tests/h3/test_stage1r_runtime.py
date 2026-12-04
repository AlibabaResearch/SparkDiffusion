# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import copy
import json
import re
import shutil
from collections import OrderedDict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.lora import SparkARLoRARuntime, register_h3_rola
from sparkstreamer.backends.minimax_h3.rola import H3_ROLA_VERSION, SparkARRoLaConfig, attach_h3_rola
from sparkstreamer.backends.minimax_h3.runtime import SparkARTrainingRuntime, _checkpoint_contract
from sparkstreamer.backends.minimax_h3.weights import (
    H3_INITIALIZATION_IDENTITY_VERSION,
    load_initial_weights,
    truncate_lora_rank,
)
from sparkstreamer.config import load_config
from sparkstreamer.errors import BackendContractError, ConfigurationError


@pytest.mark.parametrize("segmented", [False, True])
@pytest.mark.parametrize("generate_audio", [False, True])
def test_validation_dispatch_preserves_loss_and_generates_audio(segmented, generate_audio):
    from unittest.mock import Mock

    runtime = object.__new__(SparkARTrainingRuntime)
    runtime.train_cfg = {"stage1_attention": "segmented" if segmented else "mask"}
    runtime.config = {"validation": {"generate_audio": generate_audio}}
    loss = {"live": {"mean": 0.25, "audio": {"mean": 0.5}}}
    generation = {"live": {"output_dirs": ["validation-20"]}}
    runtime._validation_loss = Mock(return_value=loss)
    runtime._validation_generation = Mock(return_value=generation)
    report = runtime._validate(20)
    if segmented:
        runtime._validation_loss.assert_called_once_with()
        assert report["live"] == loss["live"]
        assert ("generation" in report) == generate_audio
        if generate_audio:
            assert report["generation"] == generation
    else:
        runtime._validation_loss.assert_not_called()
        assert report == generation
    if not segmented or generate_audio:
        runtime._validation_generation.assert_called_once_with(20)
    else:
        runtime._validation_generation.assert_not_called()
    assert "generation" not in loss


@pytest.mark.parametrize("validate_every", [0, 200])
def test_stage1_validation_includes_final_step(monkeypatch, validate_every):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from sparkstreamer.backends.minimax_h3 import runtime as module

    fake = SimpleNamespace(is_main=False, reader=Mock())
    monkeypatch.setattr(module, "SparkARTrainingRuntime", lambda config: fake)
    engine = Mock()
    monkeypatch.setattr(module, "TrainingEngine", engine)
    config = {
        "train": {"stage": "stage1", "max_steps": 619, "gradient_accumulation_steps": 8},
        "checkpoint": {"save_every_steps": 400, "save_steps": [20, 619]},
        "validation": {"validate_every_steps": validate_every, "smoke_step": 20},
    }
    assert module.run_training(config) == 0
    policy = engine.call_args.args[1]
    assert policy.should_validate(20)
    assert policy.should_validate(619) == bool(validate_every)
    assert policy.should_save(619)
    fake.reader.close.assert_called_once_with()


@pytest.mark.parametrize("validate_every", [0, 500])
def test_stage2_validation_includes_final_step(monkeypatch, validate_every):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from sparkstreamer.backends.minimax_h3 import stage2_runtime as module

    fake = SimpleNamespace(is_main=False, global_step=0, reader=Mock(), validate=Mock(), save_checkpoint=Mock())

    def outer_step():
        fake.global_step += 1
        return {}

    fake.train_outer_step = outer_step
    monkeypatch.setattr(module, "SparkARSGFTrainingRuntime", lambda config: fake)
    config = {
        "train": {"max_steps": 21},
        "checkpoint": {"save_every_steps": 1000, "save_steps": [20, 21]},
        "validation": {"validate_every_steps": validate_every, "smoke_step": 20},
    }
    assert module.run_sgf_training(config) == 0
    assert [call.args[0] for call in fake.validate.call_args_list] == ([20, 21] if validate_every else [20])
    assert [call.args[0] for call in fake.save_checkpoint.call_args_list] == [20, 21]
    fake.reader.close.assert_called_once_with()


ROOT = Path(__file__).resolve().parents[2]
STAGE1 = ROOT / "sparkstreamer/configs/causal-multi-dense-fm.yaml"
LORA_KEY = "base_model.model.transformer_blocks.0.attn.to_q.lora_A.weight"


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")


def _released_stage1_config() -> dict:
    config = load_config(STAGE1).mutable_copy()
    train = config["train"]
    train["stage1_attention"] = "mask"
    train["objective"] = "anyflow_forward_map"
    train.pop("flow_matching", None)
    train.update(
        objective_variant="v1_5",
        anyflow_gate=0.25,
        deltatime_type="r",
        finite_difference_epsilon=5.0,
        diffusion_ratio=0.5,
        consistency_ratio=0.25,
        weight_type="gaussian",
        audio_layout="prefix",
        audio_loss_weight=0.0,
        gradient_accumulation_steps=1,
        global_batch_size=16,
    )
    for key in ("audio_lag_latents", "audio_tail", "audio_window_rule", "audio_condition"):
        train.pop(key, None)
    train["optimizer"]["warmup_steps"] = 1000
    config["data"]["preencode_version"] = "h3.158f.v1"
    config["data"]["silent_v1_rows"] = False
    config["validation"]["generate_audio"] = False
    config["validation"]["passes"] = ["live", "ema"]
    config["validation"]["num_inference_steps"] = 4
    for key in ("eval_sampler", "history", "loss_camera_conditions", "loss_camera_chunks", "loss_noise_levels"):
        config["validation"].pop(key, None)
    return config


@pytest.mark.parametrize("node_rank", [0, 1, 2])
@pytest.mark.parametrize("smoke", [False, True])
@pytest.mark.parametrize("custom_root", [False, True])
def test_launcher_keeps_checkpoints_shared_and_validation_local(
    tmp_path, monkeypatch, node_rank, smoke, custom_root
):
    import os
    import sys

    home = tmp_path / "home"
    shared = tmp_path / "shared/run"
    for key in (
        "LOCAL_RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE", "RANK", "NPROC_PER_NODE",
        "MASTER_ADDR", "MASTER_PORT",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", str(shared))
    monkeypatch.setenv(
        "SPARKSTREAMER_VALIDATION_ROOT", str(home / "custom-validation") if custom_root else ""
    )
    monkeypatch.setenv("SPARKSTREAMER_NUM_NODES", "3")
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", [
        "launcher", "stage0p5-av", "1", str(int(smoke)), "", str(shared), str(node_rank), "", "40001"
    ])
    launcher = (ROOT / "scripts/sparkstreamer/launch_av_training.sh").read_text()
    planning = launcher.split("<<'PY'\n", 1)[1].split("\ndef preflight(", 1)[0]
    namespace = {}
    exec(compile(planning, "launch_av_training.sh", "exec"), namespace)
    validation_root = Path(os.environ["SPARKSTREAMER_VALIDATION_ROOT"])
    assert validation_root.is_relative_to(home)
    if custom_root:
        assert validation_root == home / "custom-validation"
    else:
        assert validation_root.name == f"node-{node_rank}"
    assert not shared.exists()
    assert not home.exists()
    for stage, _path, config, checkpoint, command, _reference in namespace["plans"]:
        output_name = f"smoke-{stage}" if smoke else stage
        assert Path(config["runtime"]["output_dir"]) == shared / output_name
        assert checkpoint.parent == shared / output_name
        destination = validation_root / output_name
        assert config["runtime"]["validation_output_dir"] == str(destination)
        assert f"runtime.validation_output_dir={json.dumps(str(destination))}" in command


class _Attn(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.heads = 2
        self.to_q = torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _Attn()


class _Transformer(torch.nn.Module):
    def __init__(self, blocks: int = 50) -> None:
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList(_Block() for _ in range(blocks))


def _runtime(blocks: int = 50) -> tuple[SparkARLoRARuntime, _Transformer]:
    transformer = _Transformer(blocks).requires_grad_(False)
    for module in attach_h3_rola(transformer, SparkARRoLaConfig()):
        module.requires_grad_(False)
    wrapper = torch.nn.Module()
    wrapper.base_model = torch.nn.Module()
    wrapper.base_model.model = transformer
    lora = torch.nn.Parameter(torch.zeros(4, 256, dtype=torch.bfloat16))
    runtime = SparkARLoRARuntime(
        model=wrapper,
        targets=("transformer_blocks.0.attn.to_q",),
        parameter_by_key=OrderedDict([(LORA_KEY, lora)]),
        peft_config=None,
        peft_module=type("peft", (), {"__version__": "test"}),
        base_identity={},
        rank=384,
        alpha=384,
    )
    return runtime, transformer


def test_registered_rola_is_trainable_adapter_state() -> None:
    runtime, transformer = _runtime()
    before = runtime.metadata()
    assert "rola" not in before
    register_h3_rola(runtime, SparkARRoLaConfig().as_dict(), H3_ROLA_VERSION)

    assert len(runtime.rola_keys) == 200 and runtime.lora_keys == (LORA_KEY,)
    assert list(runtime.parameter_by_key)[0] == LORA_KEY
    block = transformer.transformer_blocks[7].attn.rola
    for parameter in block.parameters():
        assert parameter.requires_grad
        assert any(parameter is value for value in runtime.parameters)
    metadata = runtime.metadata()
    assert metadata["rola"]["version"] == H3_ROLA_VERSION
    assert metadata["rola"]["trainable_parameters"] == 50 * (2 * 128 * 128 + 128 + 2)
    assert metadata["trainable_parameters"] == 4 * 256 + metadata["rola"]["trainable_parameters"]
    with pytest.raises(BackendContractError, match="already"):
        register_h3_rola(runtime, SparkARRoLaConfig().as_dict(), H3_ROLA_VERSION)


def test_rola_topology_must_cover_all_50_blocks() -> None:
    runtime, _ = _runtime(blocks=49)
    with pytest.raises(BackendContractError, match="topology"):
        register_h3_rola(runtime, SparkARRoLaConfig().as_dict(), H3_ROLA_VERSION)


def _stage1_checkpoint(
    root: Path, shadow: dict, parameterization: str = "peft-lora-r384-alpha384", **extras: str
) -> Path:
    root.mkdir()
    (root / "COMPLETE.json").write_text("{}")
    contract = {
        "family": "minimax_h3",
        "stage": "stage1",
        "camera_translation_transform": "logd4",
        "parameterization": parameterization,
        "extras": {
            "encoder_profile": {"pixel_frames": 158, "height": 768, "width": 1344},
            "chunk_latents": 5,
            "window_chunks": 6,
            "target_latents": 45,
            "rollout_latents": 50,
            "student_rope_mode": "native_absolute",
            **extras,
        },
    }
    (root / "checkpoint-manifest.json").write_text(json.dumps({"contract": contract, "step": 9}))
    torch.save({"schema": "sparkstreamer.minimax-h3-ema.v1", "shadow": shadow}, root / "ema.pt")
    return root


def _assert_initialization_identity(identity: str, source: str = "ema", svd_rank: int | None = None) -> None:
    assert H3_INITIALIZATION_IDENTITY_VERSION == "h3-initialization-content.v1"
    svd = rf":svd-r{svd_rank}:energy=\d+\.\d{{6}}" if svd_rank is not None else ""
    assert re.fullmatch(
        rf"stage1:{source}:version={re.escape(H3_INITIALIZATION_IDENTITY_VERSION)}:sha256=[0-9a-f]{{64}}{svd}:step=9",
        identity,
    )
    assert int(identity.rsplit("step=", 1)[1]) == 9


def test_lora_only_stage1_initializes_a_rola_run(tmp_path: Path) -> None:
    runtime, transformer = _runtime()
    register_h3_rola(runtime, SparkARRoLaConfig().as_dict(), H3_ROLA_VERSION)
    rola_before = {key: runtime.parameter_by_key[key].detach().clone() for key in runtime.rola_keys}
    wrapped_key = LORA_KEY.replace("attn.", "_fsdp_wrapped_module.attn.").replace(
        "lora_A.weight", "lora_A.default.weight"
    )
    root = _stage1_checkpoint(tmp_path / "stage1", {wrapped_key: torch.full((4, 256), 0.5)})
    spec = {"path": str(root), "stage": "stage1", "weight_source": "ema"}
    _assert_initialization_identity(load_initial_weights(spec, runtime))
    assert torch.all(runtime.parameter_by_key[LORA_KEY] == 0.5)
    for key, value in rola_before.items():
        assert torch.equal(runtime.parameter_by_key[key], value)

    partial = {wrapped_key: torch.zeros(4, 256), runtime.rola_keys[0]: torch.zeros(128, 128)}
    root = _stage1_checkpoint(tmp_path / "partial", partial)
    spec = {"path": str(root), "stage": "stage1", "weight_source": "ema"}
    with pytest.raises(BackendContractError, match="keys differ"):
        load_initial_weights(spec, runtime)


def _stage1r_config() -> dict:
    config = _released_stage1_config()
    train = config["train"]
    train["objective"] = "flow_matching"
    for key in (
        "objective_variant",
        "anyflow_gate",
        "deltatime_type",
        "finite_difference_epsilon",
        "diffusion_ratio",
        "consistency_ratio",
        "weight_type",
    ):
        train.pop(key)
    train["stage1_attention"] = "segmented"
    config["model"]["rola"] = {"topk_ratio": 0.1, "sparse_kernel": "flex"}
    config["validation"]["smoke_step"] = 0
    config["validation"]["validate_every_steps"] = 0
    config["checkpoint"]["initialization"]["student"]["stage"] = "stage1"
    return config


def test_stage1r_config_validates() -> None:
    validate_h3_config(_stage1r_config())
    chunked = _stage1r_config()
    chunked["train"]["rola_chunk_checkpoint"] = True
    validate_h3_config(chunked)
    chunked["train"]["deterministic_attention"] = True
    validate_h3_config(chunked)
    rola_off = _stage1r_config()
    del rola_off["model"]["rola"]
    validate_h3_config(rola_off)
    validated = _stage1r_config()
    validated["validation"].update(smoke_step=1, validate_every_steps=100, loss_noise_levels=[0.5, 0.92])
    validate_h3_config(validated)
    for config in (validated, _released_stage1_config()):
        config["validation"]["num_inference_steps"] = 30
        with pytest.raises(ConfigurationError, match="num_inference_steps"):
            validate_h3_config(config)


def test_stage1r_flow_matching_has_no_anyflow_settings() -> None:
    for key, value in (("anyflow_gate", 0.25), ("weight_type", "gaussian"), ("diffusion_ratio", 0.5)):
        config = _stage1r_config()
        config["train"][key] = value
        with pytest.raises(ConfigurationError, match=f"train.{key} is AnyFlow-only"):
            validate_h3_config(config)


def test_stage1r_may_shard_the_frozen_base_per_node_like_stage2() -> None:
    config = _stage1r_config()
    config["train"]["fsdp"].update(frozen_base_shard_size=4, sharding_strategy="HYBRID_SHARD")
    validate_h3_config(config)
    config["train"]["fsdp"]["sharding_strategy"] = "FULL_SHARD"
    with pytest.raises(ConfigurationError, match="sharding_strategy"):
        validate_h3_config(config)
    config["train"]["fsdp"].update(frozen_base_shard_size=0, sharding_strategy="HYBRID_SHARD")
    with pytest.raises(ConfigurationError, match="frozen_base_shard_size"):
        validate_h3_config(config)
    released = _released_stage1_config()
    released["train"]["fsdp"].update(frozen_base_shard_size=4, sharding_strategy="HYBRID_SHARD")
    with pytest.raises(ConfigurationError, match="logical-DP FULL_SHARD"):
        validate_h3_config(released)


def test_validation_output_dir_is_any_training_runs_setting() -> None:
    config = _stage1r_config()
    config["runtime"]["validation_output_dir"] = "/tmp/validation"
    validate_h3_config(config)


def test_stage1r_may_shorten_warmup_but_keeps_the_peak_learning_rate() -> None:
    config = _stage1r_config()
    config["train"]["optimizer"]["warmup_steps"] = 10
    validate_h3_config(config)
    config["train"]["optimizer"]["warmup_steps"] = -1
    with pytest.raises(ConfigurationError, match="warmup_steps"):
        validate_h3_config(config)
    config["train"]["optimizer"].update(warmup_steps=10, learning_rate=1e-4)
    with pytest.raises(ConfigurationError, match="learning_rate"):
        validate_h3_config(config)
    released = _released_stage1_config()
    released["train"]["optimizer"]["warmup_steps"] = 10
    with pytest.raises(ConfigurationError, match="warmup_steps"):
        validate_h3_config(released)


def _sp4_accum2(config: dict) -> dict:
    config["distributed"]["sequence_parallel_size"] = 4
    config["train"]["gradient_accumulation_steps"] = 2
    return config


def test_stage1r_may_trade_dp_for_sp4_with_two_sample_accumulation() -> None:
    config = _sp4_accum2(_stage1r_config())
    validate_h3_config(config)
    config["train"]["gradient_accumulation_steps"] = 1
    with pytest.raises(ConfigurationError, match="global batch mismatch"):
        validate_h3_config(config)


def test_released_stage1_keeps_sp2_and_no_accumulation() -> None:
    config = _released_stage1_config()
    config["distributed"]["sequence_parallel_size"] = 4
    with pytest.raises(ConfigurationError, match="sequence_parallel_size=2"):
        validate_h3_config(config)
    config = _released_stage1_config()
    config["train"]["gradient_accumulation_steps"] = 2
    with pytest.raises(ConfigurationError, match="gradient_accumulation_steps"):
        validate_h3_config(config)


def _smoke_rank(config: dict, rank: int = 64) -> dict:
    config["model"]["adapter"].update(
        rank=rank, alpha=rank, expected_trainable_parameters=5_404_672 * rank
    )
    return config


def test_stage1r_smoke_may_narrow_lora_to_rank_64() -> None:
    config = _smoke_rank(_stage1r_config())
    assert validate_h3_config(config).adapter_rank == 64
    contract = _checkpoint_contract(encoder_profile={}, silence_profile={}, base_model={}, config=config)
    assert contract.parameterization == "peft-lora-r64-alpha64"
    assert contract.extras["lora_trainable_parameters"] == 345_899_008
    released = _checkpoint_contract(
        encoder_profile={}, silence_profile={}, base_model={}, config=_stage1r_config()
    )
    assert released.parameterization == "peft-lora-r384-alpha384"
    with pytest.raises(ConfigurationError, match="model.adapter.rank"):
        validate_h3_config(_smoke_rank(_released_stage1_config()))
    with pytest.raises(ConfigurationError, match="model.adapter.rank"):
        validate_h3_config(_smoke_rank(_stage1r_config(), 128))
    config = _smoke_rank(_stage1r_config())
    config["model"]["adapter"]["expected_trainable_parameters"] = 2_075_394_048
    with pytest.raises(ConfigurationError, match="expected_trainable_parameters"):
        validate_h3_config(config)


def test_rank_truncation_keeps_the_best_low_rank_update() -> None:
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(8, 24, generator=generator)
    b = torch.randn(40, 8, generator=generator)
    a_key, b_key = LORA_KEY, LORA_KEY.replace("lora_A", "lora_B")
    out, energy = truncate_lora_rank({a_key: a, b_key: b}, {a_key: torch.zeros(3, 24), b_key: torch.zeros(40, 3)})
    u, sigma, vh = torch.linalg.svd((b @ a).double())
    best = (u[:, :3] * sigma[:3]) @ vh[:3]
    assert out[a_key].shape == (3, 24) and out[b_key].shape == (40, 3)
    torch.testing.assert_close((out[b_key] @ out[a_key]).double(), best, rtol=1e-5, atol=1e-4)
    assert energy == pytest.approx(float(sigma[:3].square().sum() / sigma.square().sum()), rel=1e-5)
    same, full = truncate_lora_rank({a_key: a, b_key: b}, {a_key: a, b_key: b})
    assert same[a_key] is a and same[b_key] is b and full is None


def _rank2_runtime() -> SparkARLoRARuntime:
    b_key = LORA_KEY.replace("lora_A", "lora_B")
    return SparkARLoRARuntime(
        model=torch.nn.Module(),
        targets=("transformer_blocks.0.attn.to_q",),
        parameter_by_key=OrderedDict(
            [
                (LORA_KEY, torch.nn.Parameter(torch.zeros(2, 256, dtype=torch.bfloat16))),
                (b_key, torch.nn.Parameter(torch.zeros(256, 2, dtype=torch.bfloat16))),
            ]
        ),
        peft_config=None,
        peft_module=type("peft", (), {"__version__": "test"}),
        base_identity={},
        rank=2,
        alpha=2,
    )


def _initialization_checkpoint(root: Path, values: dict, format: str, source: str) -> tuple[dict, Path, Path]:
    if format == "native":
        _stage1_checkpoint(root, values)
        component = root / ("ema.pt" if source == "ema" else "adapter.pt")
        if source == "live":
            torch.save({"state": values}, component)
        contract_path = root / "checkpoint-manifest.json"
    else:
        from safetensors.torch import save_file

        root.mkdir()
        (root / "COMPLETE.json").write_text("{}")
        contract = {
            "model_family": "minimax_h3", "stage": "stage1_tf",
            "pixel_frames": 158, "encoded_latents": 47, "target_latents": 45,
            "target_height": 768, "target_width": 1344,
            "video_timestep_shift": 12.0, "audio_timestep_shift": 3.0,
            "keyframe_noise_aug": 0.999,
            "camera_prope": {"relative_translation_transform": "logd4"},
            "chunk_latents": 5, "window_chunks": 6, "flow_objective": "anyflow_forward_map",
        }
        contract_path = root / "model.pt"
        torch.save({"config": {"h3_runtime_contract": contract}, "global_step": 9}, contract_path)
        component = root / ("adapter_model_ema.safetensors" if source == "ema" else "adapter_model.safetensors")
        save_file(values, str(component))
    return {"path": str(root), "stage": "stage1", "weight_source": source}, component, contract_path


@pytest.mark.parametrize("format", ["native", "peft"])
@pytest.mark.parametrize("source", ["live", "ema"])
def test_initialization_identity_detects_same_step_bf16_replacement_and_ignores_path(
    tmp_path: Path, format: str, source: str
) -> None:
    runtime = _rank2_runtime()
    values = {key: torch.ones_like(value) for key, value in runtime.parameter_by_key.items()}
    spec, component, contract_path = _initialization_checkpoint(tmp_path / "source", values, format, source)
    contract_bytes = contract_path.read_bytes()
    original = load_initial_weights(spec, runtime)
    _assert_initialization_identity(original, source=source)
    relocated = tmp_path / "relocated"
    shutil.copytree(component.parent, relocated)
    assert load_initial_weights({**spec, "path": str(relocated)}, runtime) == original
    assert load_initial_weights({**spec, "path": str(component)}, runtime) == original

    values[LORA_KEY].view(torch.int16)[0, 0] += 1
    if format == "native":
        payload = {"schema": "sparkstreamer.minimax-h3-ema.v1", "shadow": values} if source == "ema" else {"state": values}
        torch.save(payload, component)
    else:
        from safetensors.torch import save_file

        save_file(values, str(component))
    assert contract_path.read_bytes() == contract_bytes
    changed = load_initial_weights(spec, runtime)
    _assert_initialization_identity(changed, source=source)
    assert changed != original
    assert changed == load_initial_weights(spec, runtime)
    for key, value in values.items():
        assert torch.equal(runtime.parameter_by_key[key], value)
    assert load_initial_weights({**spec, "path": str(relocated)}, runtime) == original


def test_initialization_identity_is_canonical_and_order_independent(tmp_path: Path) -> None:
    runtime = _rank2_runtime()
    b_key = LORA_KEY.replace("lora_A", "lora_B")
    a = torch.arange(512, dtype=torch.float32).reshape(256, 2).T.to(torch.bfloat16)
    b = torch.arange(512, dtype=torch.float32).reshape(256, 2).to(torch.bfloat16)
    assert not a.is_contiguous()
    first = _stage1_checkpoint(tmp_path / "first", {LORA_KEY: a, b_key: b})
    wrapped = {
        key.replace("attn.", "_fsdp_wrapped_module._checkpoint_wrapped_module.attn.").replace(
            ".weight", ".default.weight"
        ): value.contiguous()
        for key, value in reversed(list({LORA_KEY: a, b_key: b}.items()))
    }
    second = _stage1_checkpoint(tmp_path / "second", wrapped)
    manifest = second / "checkpoint-manifest.json"
    manifest.write_text(json.dumps(json.loads(manifest.read_text()), sort_keys=True))
    spec = {"path": str(first), "stage": "stage1", "weight_source": "ema"}
    identity = load_initial_weights(spec, runtime)
    runtime.parameter_by_key = OrderedDict(reversed(list(runtime.parameter_by_key.items())))
    assert load_initial_weights({**spec, "path": str(second)}, runtime) == identity


@pytest.mark.parametrize("format", ["native", "peft"])
def test_initialization_identity_binds_source_contract_semantics(tmp_path: Path, format: str) -> None:
    runtime = _rank2_runtime()
    values = {key: torch.ones_like(value) for key, value in runtime.parameter_by_key.items()}
    spec, _, contract_path = _initialization_checkpoint(tmp_path / "source", values, format, "ema")
    identity = load_initial_weights(spec, runtime)
    if format == "native":
        manifest = json.loads(contract_path.read_text())
        manifest["contract"]["objective_variant"] = "different_source_objective"
        contract_path.write_text(json.dumps(manifest))
    else:
        payload = torch.load(contract_path, weights_only=True)
        payload["config"]["h3_runtime_contract"]["objective_variant"] = "different_source_objective"
        torch.save(payload, contract_path)
    assert load_initial_weights(spec, runtime) != identity


@pytest.mark.parametrize("change", ["dtype", "signed_zero"])
def test_initialization_identity_binds_descriptors_and_actual_bits(tmp_path: Path, change: str) -> None:
    runtime = _rank2_runtime()
    values = {key: torch.zeros_like(value) for key, value in runtime.parameter_by_key.items()}
    root = _stage1_checkpoint(tmp_path / "source", values)
    spec = {"path": str(root), "stage": "stage1", "weight_source": "ema"}
    original = load_initial_weights(spec, runtime)
    if change == "dtype":
        values[LORA_KEY] = values[LORA_KEY].float()
    else:
        values[LORA_KEY][0, 0] = -0.0
    assert torch.equal(values[LORA_KEY], runtime.parameter_by_key[LORA_KEY])
    torch.save({"schema": "sparkstreamer.minimax-h3-ema.v1", "shadow": values}, root / "ema.pt")
    assert load_initial_weights(spec, runtime) != original


@pytest.mark.parametrize("invalid", ["shape", "dtype", "collision", "contract_hash"])
def test_initialization_validation_and_hash_finish_before_copy(tmp_path: Path, invalid: str) -> None:
    runtime = _rank2_runtime()
    values = {key: torch.ones_like(value) for key, value in runtime.parameter_by_key.items()}
    b_key = LORA_KEY.replace("lora_A", "lora_B")
    if invalid == "shape":
        values[b_key] = torch.ones(255, 2, dtype=torch.bfloat16)
    elif invalid == "dtype":
        values[LORA_KEY] = torch.ones(4, 256)
        values[b_key] = torch.ones(256, 4, dtype=torch.float64)
    elif invalid == "collision":
        values[LORA_KEY.replace("lora_A.weight", "lora_A.default.weight")] = values[LORA_KEY]
    root = _stage1_checkpoint(tmp_path / "source", values)
    if invalid == "contract_hash":
        manifest_path = root / "checkpoint-manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["contract"]["extras"]["nonfinite"] = float("nan")
        manifest_path.write_text(json.dumps(manifest))
    before = {key: value.detach().clone() for key, value in runtime.parameter_by_key.items()}
    match = "hashed" if invalid == "contract_hash" else "keys differ" if invalid == "collision" else "descriptor differs"
    with pytest.raises(BackendContractError, match=match):
        load_initial_weights({"path": str(root), "stage": "stage1", "weight_source": "ema"}, runtime)
    for key, value in before.items():
        assert torch.equal(runtime.parameter_by_key[key], value)


def test_initialization_identity_binds_effective_svd_values(tmp_path: Path, monkeypatch) -> None:
    from sparkstreamer.backends.minimax_h3 import weights

    runtime = _rank2_runtime()
    b_key = LORA_KEY.replace("lora_A", "lora_B")
    root = _stage1_checkpoint(tmp_path / "source", {LORA_KEY: torch.ones(4, 256), b_key: torch.ones(256, 4)})
    spec = {"path": str(root), "stage": "stage1", "weight_source": "ema"}
    effective = {key: torch.ones_like(value, dtype=torch.float32) for key, value in runtime.parameter_by_key.items()}
    monkeypatch.setattr(weights, "truncate_lora_rank", lambda values, expected: (effective, 0.5))
    first = load_initial_weights(spec, runtime)
    _assert_initialization_identity(first, svd_rank=2)
    effective[LORA_KEY] = effective[LORA_KEY] * 2
    second = load_initial_weights(spec, runtime)
    _assert_initialization_identity(second, svd_rank=2)
    assert first != second
    assert torch.all(runtime.parameter_by_key[LORA_KEY] == 2)


def test_rank_384_stage1_initializes_a_narrower_smoke_lora(tmp_path: Path) -> None:
    b_key = LORA_KEY.replace("lora_A", "lora_B")
    runtime = _rank2_runtime()
    generator = torch.Generator().manual_seed(1)
    a, b = torch.randn(4, 256, generator=generator), torch.randn(256, 4, generator=generator)
    root = _stage1_checkpoint(tmp_path / "stage1", {LORA_KEY: a, b_key: b})
    spec = {"path": str(root), "stage": "stage1", "weight_source": "ema"}
    identity = load_initial_weights(spec, runtime)
    _assert_initialization_identity(identity, svd_rank=2)
    assert identity == load_initial_weights(spec, runtime)
    u, sigma, vh = torch.linalg.svd((b @ a).double())
    best = (u[:, :2] * sigma[:2]) @ vh[:2]
    got = runtime.parameter_by_key[b_key].double() @ runtime.parameter_by_key[LORA_KEY].double()
    assert float((got - best).norm() / best.norm()) < 1e-2


def test_narrow_stage1r_checkpoint_loads_without_truncation(tmp_path: Path) -> None:
    b_key = LORA_KEY.replace("lora_A", "lora_B")
    runtime = _rank2_runtime()
    a, b = torch.full((2, 256), 0.5), torch.full((256, 2), 0.25)
    root = _stage1_checkpoint(tmp_path / "r2", {LORA_KEY: a, b_key: b}, "peft-lora-r2-alpha2")
    spec = {"path": str(root), "stage": "stage1", "weight_source": "ema"}
    _assert_initialization_identity(load_initial_weights(spec, runtime))
    assert torch.all(runtime.parameter_by_key[LORA_KEY] == 0.5)
    root = _stage1_checkpoint(tmp_path / "r8", {LORA_KEY: a, b_key: b}, "peft-lora-r8-alpha8")
    with pytest.raises(BackendContractError, match="contract differs"):
        load_initial_weights({**spec, "path": str(root)}, runtime)


def test_stage1r_checkpoint_loads_only_as_a_segmented_source(tmp_path: Path) -> None:
    runtime, _ = _runtime()
    shadow = {LORA_KEY: torch.full((4, 256), 0.5)}
    root = _stage1_checkpoint(
        tmp_path / "stage1r", shadow, student_rope_mode="sliding_local", stage1_attention="segmented"
    )
    spec = {"path": str(root), "stage": "stage1", "weight_source": "ema"}
    with pytest.raises(BackendContractError, match="causal window/RoPE"):
        load_initial_weights(spec, runtime)
    _assert_initialization_identity(load_initial_weights({**spec, "stage1_attention": "segmented"}, runtime))
    released = _stage1_checkpoint(tmp_path / "stage1", shadow)
    with pytest.raises(BackendContractError, match="causal window/RoPE"):
        load_initial_weights({**spec, "path": str(released), "stage1_attention": "segmented"}, runtime)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda c: c["train"].__setitem__("stage1_attention", "mask"), "requires stage1"),
        (lambda c: c["train"].__setitem__("stage1_attention", "windowed"), "mask' or 'segmented"),
        (lambda c: c["model"]["rola"].__setitem__("bogus", 1), "unknown model.rola"),
        (lambda c: c["model"]["rola"].__setitem__("topk_ratio", 0.0), "topk_ratio"),
        (lambda c: c["train"].__setitem__("rola_chunk_checkpoint", "yes"), "rola_chunk_checkpoint"),
        (lambda c: (c["train"].__setitem__("rola_chunk_checkpoint", True), c["model"].pop("rola")),
         "requires model.rola"),
        (lambda c: c["train"].__setitem__("deterministic_attention", 1), "deterministic_attention"),
        (lambda c: (c["train"].update(stage1_attention="mask", deterministic_attention=True), c["model"].pop("rola")),
         "deterministic_attention requires"),
        (lambda c: c["validation"].__setitem__("loss_noise_levels", []), "loss_noise_levels"),
        (lambda c: c["validation"].__setitem__("num_inference_steps", 1), "num_inference_steps"),
        (lambda c: c["validation"].__setitem__("loss_noise_levels", [0.5, 1.0]), "loss_noise_levels"),
        (lambda c: c["validation"].__setitem__("loss_noise_levels", [True]), "loss_noise_levels"),
        (lambda c: (c["validation"].__setitem__("loss_noise_levels", [0.5]), c["model"].pop("rola"),
                    c["train"].__setitem__("stage1_attention", "mask")),
         "loss_noise_levels requires"),
        (
            lambda c: c["checkpoint"]["initialization"]["student"].__setitem__("stage", "stage0p5"),
            "initialization.student",
        ),
    ],
)
def test_stage1r_config_rejects_inconsistent_settings(mutate, match) -> None:
    config = copy.deepcopy(_stage1r_config())
    mutate(config)
    with pytest.raises(ConfigurationError, match=match):
        validate_h3_config(config)


def _rola_shadow() -> dict:
    shadow = {"base_model.model.transformer_blocks.0._fsdp_wrapped_module.attn.to_q.lora_A.default.weight": torch.zeros(2)}
    for index in range(50):
        prefix = f"base_model.model.transformer_blocks.{index}._fsdp_wrapped_module.attn.rola."
        shadow[prefix + "proj_q.weight"] = torch.full((128, 128), float(index))
        shadow[prefix + "proj_k.weight"] = torch.zeros(128, 128)
        shadow[prefix + "gate_proj.weight"] = torch.zeros(1, 128)
        shadow[prefix + "gate_bias"] = torch.full((2,), -1.946)
    return shadow


def test_rola_sidecar_uses_inference_names(tmp_path: Path) -> None:
    from safetensors import safe_open

    from sparkstreamer.backends.minimax_h3.rola_export import export_rola_sidecar, inference_rola_state

    state = inference_rola_state(_rola_shadow())
    assert len(state) == 200 and "blocks.7.attn.rola.gate_bias" in state
    assert torch.all(state["blocks.7.attn.rola.proj_q.weight"] == 7.0)

    root = _stage1_checkpoint(tmp_path / "stage1r", _rola_shadow())
    manifest = json.loads((root / "checkpoint-manifest.json").read_text())
    manifest["contract"]["extras"]["rola"] = {"version": H3_ROLA_VERSION, "config": SparkARRoLaConfig().as_dict()}
    (root / "checkpoint-manifest.json").write_text(json.dumps(manifest))
    receipt = export_rola_sidecar(root, tmp_path / "rola.safetensors")
    assert receipt["tensors"] == 200 and receipt["rola_version"] == H3_ROLA_VERSION
    with safe_open(str(tmp_path / "rola.safetensors"), "pt") as handle:
        keys = set(handle.keys())
        assert handle.metadata()["source"] == "ema"
    assert all(key.startswith("blocks.") and ".attn.rola." in key for key in keys)


def test_rola_sidecar_rejects_incomplete_state(tmp_path: Path) -> None:
    from sparkstreamer.backends.minimax_h3.rola_export import export_rola_sidecar, inference_rola_state

    shadow = _rola_shadow()
    shadow.pop("base_model.model.transformer_blocks.49._fsdp_wrapped_module.attn.rola.gate_bias")
    with pytest.raises(BackendContractError, match="incomplete"):
        inference_rola_state(shadow)
    root = _stage1_checkpoint(tmp_path / "stage1", _rola_shadow())
    with pytest.raises(BackendContractError, match="no RoLA section"):
        export_rola_sidecar(root, tmp_path / "x.safetensors")


@pytest.mark.parametrize(
    "name",
    [
        "causal-multi-rola-d2-fm.yaml",
    ],
)
def test_stage1r_example_configs_validate(name: str) -> None:
    config = load_config(ROOT / "sparkstreamer" / "configs" / name).mutable_copy()
    assert validate_h3_config(config).stage == "stage1"
    assert config["train"]["objective"] == "flow_matching" and "anyflow_gate" not in config["train"]
