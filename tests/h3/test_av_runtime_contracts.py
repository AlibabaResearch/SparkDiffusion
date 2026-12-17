# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from sparkstreamer.backends.minimax_h3.artifacts import (
    h3_audio_profile,
    h3_encoder_contract,
    h3_silence_digest,
    h3_silence_profile,
)
from sparkstreamer.backends.minimax_h3.codec import H3_AV_PREENCODE_VERSION, H3_PREENCODE_VERSION
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.runtime import (
    _assert_encoder_audio_identity,
    _assert_encoder_silence_identity,
    _checkpoint_contract,
)
from sparkstreamer.checkpoint import CheckpointContract, assert_resume_compatible
from sparkstreamer.config import load_config
from sparkstreamer.config.loader import canonical_json
from sparkstreamer.errors import BackendContractError, CheckpointError, ConfigurationError

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "sparkstreamer" / "configs"

V1_CHECKPOINT_CONTRACT_DIGEST = "6ec5aabd2d9df5e854093923fa60580c2b6cbf6ef6039007e8ed891ba8d06e78"


def _silence() -> Any:
    torch = pytest.importorskip("torch")
    return torch.full((2, 32, 263), -0.75, dtype=torch.bfloat16)


def _profile(version: str) -> dict[str, Any]:
    contract = h3_encoder_contract(
        encoder_identity="official-minimax-h3-codec",
        silence_artifact_profile=h3_silence_profile(),
        format_version=version,
        silence_latents_digest=(
            h3_silence_digest(_silence()) if version == H3_AV_PREENCODE_VERSION else None
        ),
    )
    return json.loads(json.dumps(contract.as_dict(), sort_keys=True))


def test_v1_inference_contract_keeps_the_released_weight_profile() -> None:
    contract = _checkpoint_contract(
        encoder_profile=_profile(H3_PREENCODE_VERSION),
        silence_profile=h3_silence_profile(),
        base_model={"x": 1},
    )
    assert contract.data_generation == H3_PREENCODE_VERSION
    assert "audio_profile" not in contract.extras
    from sparkstreamer.backends.minimax_h3.runtime import _inference_contract_view

    assert contract.extras["resume_semantics"]["version"] == "h3-exact-resume.v2"
    digest = hashlib.blake2s(canonical_json(_inference_contract_view(contract).as_dict())).hexdigest()
    assert digest == V1_CHECKPOINT_CONTRACT_DIGEST


def test_av1_checkpoint_contract_records_the_audio_profile_for_resume() -> None:
    v1 = _checkpoint_contract(
        encoder_profile=_profile(H3_PREENCODE_VERSION),
        silence_profile=h3_silence_profile(),
        base_model={"x": 1},
    )
    av1 = _checkpoint_contract(
        encoder_profile=_profile(H3_AV_PREENCODE_VERSION),
        silence_profile=h3_silence_profile(),
        base_model={"x": 1},
    )
    assert av1.data_generation == H3_AV_PREENCODE_VERSION
    assert av1.extras["audio_profile"]["encoding"] == h3_audio_profile()
    assert av1.extras["audio_profile"]["audio_loss_mask"] == "per_sample_audio_present"
    assert_resume_compatible(av1, av1)
    with pytest.raises(CheckpointError, match="data_generation"):
        assert_resume_compatible(av1, v1)
    with pytest.raises(CheckpointError, match="data_generation"):
        assert_resume_compatible(v1, av1)

    changed = json.loads(json.dumps(av1.as_dict()))
    changed["extras"]["audio_profile"]["encoding"]["posterior"] = "sample"
    with pytest.raises(CheckpointError, match="extras"):
        assert_resume_compatible(av1, CheckpointContract.from_dict(changed))


def test_silence_identity_semantics_are_unchanged_for_both_generations() -> None:
    for version in (H3_PREENCODE_VERSION, H3_AV_PREENCODE_VERSION):
        profile = _profile(version)
        for frames in (153, 158, 170):
            _assert_encoder_silence_identity(profile, h3_silence_profile(pixel_frames=frames))
        with pytest.raises(BackendContractError, match="different silence artifact"):
            _assert_encoder_silence_identity(
                profile, {**h3_silence_profile(), "artifact": "synthetic-zero-latents"}
            )


def test_audio_identity_accepts_matching_runs() -> None:
    _assert_encoder_audio_identity(
        _profile(H3_PREENCODE_VERSION),
        h3_silence_profile(pixel_frames=153),
        preencode_version=H3_PREENCODE_VERSION,
    )
    _assert_encoder_audio_identity(
        _profile(H3_AV_PREENCODE_VERSION),
        h3_silence_profile(),
        preencode_version=H3_AV_PREENCODE_VERSION,
        silence_latents=_silence(),
    )


def test_audio_identity_requires_the_corpus_silence_bits() -> None:
    other = _silence().clone()
    other[0, 0, 0] = 0.5
    for silence in (other, None):
        with pytest.raises(BackendContractError, match="silence_latents_path does not hold"):
            _assert_encoder_audio_identity(
                _profile(H3_AV_PREENCODE_VERSION),
                h3_silence_profile(),
                preencode_version=H3_AV_PREENCODE_VERSION,
                silence_latents=silence,
            )


def test_audio_identity_rejects_a_config_and_contract_generation_mismatch() -> None:
    with pytest.raises(BackendContractError, match="differs from the encoder contract"):
        _assert_encoder_audio_identity(
            _profile(H3_AV_PREENCODE_VERSION),
            h3_silence_profile(),
            preencode_version=H3_PREENCODE_VERSION,
        )
    with pytest.raises(BackendContractError, match="differs from the encoder contract"):
        _assert_encoder_audio_identity(
            _profile(H3_PREENCODE_VERSION),
            h3_silence_profile(),
            preencode_version=H3_AV_PREENCODE_VERSION,
        )


def test_audio_identity_rejects_inconsistent_audio_profiles() -> None:
    changed = _profile(H3_AV_PREENCODE_VERSION)
    changed["extras"]["audio_encoding_profile"]["loudness_normalization"] = "peak"
    with pytest.raises(BackendContractError, match="different audio encoding profile"):
        _assert_encoder_audio_identity(
            changed, h3_silence_profile(), preencode_version=H3_AV_PREENCODE_VERSION
        )

    with pytest.raises(BackendContractError, match="158f encoded silence"):
        _assert_encoder_audio_identity(
            _profile(H3_AV_PREENCODE_VERSION),
            h3_silence_profile(pixel_frames=153),
            preencode_version=H3_AV_PREENCODE_VERSION,
        )

    unbound = json.loads(
        json.dumps(
            h3_encoder_contract(
                encoder_identity="unit-test", format_version=H3_AV_PREENCODE_VERSION
            ).as_dict()
        )
    )
    with pytest.raises(BackendContractError, match="158f encoded silence"):
        _assert_encoder_audio_identity(
            unbound, h3_silence_profile(), preencode_version=H3_AV_PREENCODE_VERSION
        )

    v1_with_audio = _profile(H3_PREENCODE_VERSION)
    v1_with_audio["extras"]["audio_encoding_profile"] = h3_audio_profile()
    with pytest.raises(BackendContractError, match="must not declare per-sample audio"):
        _assert_encoder_audio_identity(
            v1_with_audio, h3_silence_profile(), preencode_version=H3_PREENCODE_VERSION
        )


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", "/shared/run")
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", "/local/validation")


def _example(name: str) -> dict[str, Any]:
    return load_config(EXAMPLES / name).mutable_copy()


def _released_stage0p5(action: str = "train") -> dict[str, Any]:
    config = _example("stage0p5-av.yaml")
    config["data"]["preencode_version"] = H3_PREENCODE_VERSION
    config["data"]["silent_v1_rows"] = False
    config["train"].pop("audio_condition", None)
    config["train"].pop("stage0p5_av_scratch", None)
    config["train"]["audio_loss_weight"] = 0.0
    config["train"]["gradient_accumulation_steps"] = 1
    config["train"]["global_batch_size"] = 12
    config["train"]["optimizer"]["warmup_steps"] = 500
    config["checkpoint"]["ema"]["decay"] = 0.9999
    config["validation"].pop("stage0p5_loss", None)
    if action == "infer":
        config["action"] = "infer"
        config["distributed"]["world_size"] = 8
        config["checkpoint"] = {"resume_from": "/path/to/stage0p5-ckpt", "weight_source": "ema"}
        config["runtime"].pop("validation_output_dir", None)
    return config


def _video_only_causal(kind: str) -> dict[str, Any]:
    if kind.startswith("stage1"):
        config = _example("causal-multi-dense-fm.yaml")
        config["train"]["audio_layout"] = "prefix"
        for key in ("audio_lag_latents", "audio_tail", "audio_window_rule", "audio_condition"):
            config["train"].pop(key, None)
        config["train"]["audio_loss_weight"] = 0.0
        config["data"]["preencode_version"] = H3_PREENCODE_VERSION
        config["data"]["silent_v1_rows"] = False
        config["validation"]["generate_audio"] = False
        config["validation"]["passes"] = ["live", "ema"]
        config["validation"]["num_inference_steps"] = 4
        for key in ("eval_sampler", "history", "loss_camera_conditions", "loss_camera_chunks"):
            config["validation"].pop(key, None)
        config["checkpoint"]["initialization"]["student"]["stage"] = "stage1"
        if kind == "stage1_infer":
            config["action"] = "infer"
            config["distributed"]["world_size"] = 8
            config["checkpoint"] = {"resume_from": "/path/to/stage1-ckpt", "weight_source": "ema"}
            config["runtime"].pop("validation_output_dir", None)
        return config
    source = (
        "causal-few-rola-d2-dmd-cd.yaml"
        if kind == "stage2_train"
        else "infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml"
    )
    config = _example(source)
    config["train"]["audio_layout"] = "prefix"
    for key in ("audio_lag_latents", "audio_tail", "audio_window_rule", "audio_dmd"):
        config["train"].pop(key, None)
    config["train"]["audio_condition_policy"] = "fixed_noised_silence_per_rollout"
    config["data"]["preencode_version"] = H3_PREENCODE_VERSION
    config["data"]["silent_v1_rows"] = False
    config["validation"]["generate_audio"] = False
    return config


@pytest.mark.parametrize("action", ("train", "infer"))
def test_stage0p5_configs_accept_both_generations(action: str) -> None:
    config = _released_stage0p5(action)
    assert config["data"]["preencode_version"] == H3_PREENCODE_VERSION
    validate_h3_config(config)
    config["data"]["preencode_version"] = H3_AV_PREENCODE_VERSION
    validate_h3_config(config)


@pytest.mark.parametrize(
    "kind",
    ("stage1_train", "stage2_train", "stage1_infer", "stage2_infer"),
)
def test_causal_stages_stay_on_the_silence_only_generation(kind: str) -> None:
    config = _video_only_causal(kind)
    validate_h3_config(config)
    config["data"]["preencode_version"] = H3_AV_PREENCODE_VERSION
    with pytest.raises(ConfigurationError, match=r"only for H3 Stage0\.5"):
        validate_h3_config(config)


def test_unknown_preencode_versions_are_rejected() -> None:
    config = _example("stage0p5-av.yaml")
    config["data"]["preencode_version"] = "h3.158f.v2"
    with pytest.raises(ConfigurationError, match=r"data\.preencode_version must be one of"):
        validate_h3_config(config)


def _av1_config(weight: float, condition: str | None = None) -> dict[str, Any]:
    train: dict[str, Any] = {"stage": "stage0p5", "audio_loss_weight": weight}
    if condition is not None:
        train["audio_condition"] = condition
    return {"train": train}


def _av1_contract(config: dict[str, Any] | None) -> CheckpointContract:
    return _checkpoint_contract(
        encoder_profile=_profile(H3_AV_PREENCODE_VERSION),
        silence_profile=h3_silence_profile(),
        base_model={"x": 1},
        config=config,
    )


def test_av1_resume_requires_the_same_audio_objective() -> None:
    trained = _av1_contract(_av1_config(0.5))
    assert trained.extras["audio_profile"]["audio_loss_weight"] == 0.5
    assert trained.extras["audio_profile"]["audio_condition"] == "data"
    assert_resume_compatible(trained, _av1_contract(_av1_config(0.5, "data")))
    with pytest.raises(CheckpointError, match="audio_loss_weight"):
        assert_resume_compatible(trained, _av1_contract(_av1_config(0.25)))
    with pytest.raises(CheckpointError, match="audio_condition"):
        assert_resume_compatible(
            _av1_contract(_av1_config(0.0, "silence")), _av1_contract(_av1_config(0.0, "data"))
        )


def test_inference_loads_av1_weights_whatever_their_audio_objective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from sparkstreamer.backends.minimax_h3 import runtime as h3_runtime

    torch.save({"metadata": {"unit": 1}, "state": {"w": torch.ones(1)}}, tmp_path / "adapter.pt")
    loaded: list[Any] = []
    lora = SimpleNamespace(
        metadata=lambda: {"unit": 1},
        load_state_dict=lambda state, broadcast: loaded.append(state),
    )

    def load(contract: CheckpointContract, expected: CheckpointContract) -> str:
        monkeypatch.setattr(
            h3_runtime,
            "verify_checkpoint",
            lambda path: SimpleNamespace(contract=contract, path=tmp_path, manifest_digest="d"),
        )
        return h3_runtime._load_adapter_checkpoint(
            str(tmp_path), lora, torch=torch, expected_contract=expected, broadcast=False
        )

    inference_expectation = _av1_contract(None)
    assert load(_av1_contract(_av1_config(0.5)), inference_expectation) == "d"
    assert load(_av1_contract(_av1_config(0.0, "silence")), inference_expectation) == "d"
    assert len(loaded) == 2
    v1 = _checkpoint_contract(
        encoder_profile=_profile(H3_PREENCODE_VERSION),
        silence_profile=h3_silence_profile(),
        base_model={"x": 1},
    )
    with pytest.raises(CheckpointError, match="data_generation"):
        load(_av1_contract(_av1_config(0.5)), v1)


V1_CONTRACTS = {
    "provider/stage0p5/cfg": "17961e52e527d6f5",
    "provider/stage0p5/none": "90dfd8292c700744",
    "provider/stage1/cfg": "32ad1e11b28d504a",
    "provider/stage1/none": "90dfd8292c700744",
    "provider/stage2/cfg": "6e2068e42d6d9cf7",
    "provider/stage2/none": "90dfd8292c700744",
    "sparkstreamer.encoder.v1+silence/stage0p5/cfg": "58db0529116d622d",
    "sparkstreamer.encoder.v1+silence/stage0p5/none": "62d57040b6e087ce",
    "sparkstreamer.encoder.v1+silence/stage1/cfg": "381797c87a7ae7e9",
    "sparkstreamer.encoder.v1+silence/stage1/none": "62d57040b6e087ce",
    "sparkstreamer.encoder.v1+silence/stage2/cfg": "960992a3d0183e79",
    "sparkstreamer.encoder.v1+silence/stage2/none": "62d57040b6e087ce",
}


def test_every_v1_inference_contract_is_pinned() -> None:
    from sparkstreamer.backends.minimax_h3.artifacts import _encoder_profile
    from sparkstreamer.backends.minimax_h3.runtime import _inference_contract_view

    payloads = {
        "sparkstreamer.encoder.v1+silence": h3_encoder_contract(
            encoder_identity="official-minimax-h3-codec",
            silence_artifact_profile=h3_silence_profile(),
        ).as_dict(),
        "provider": {"schema": "sparkstreamer_minimax_h3_encoder_contract_v1", "silence": {}},
    }
    for label, payload in payloads.items():
        profile = _encoder_profile(json.loads(json.dumps(payload)))
        for stage in ("stage0p5", "stage1", "stage2"):
            config = {
                "train": {
                    "stage": stage,
                    "causal_mode": "x",
                    "objective": "anyflow_forward_map" if stage == "stage1" else "flow_matching",
                    "audio_loss_weight": 0.0,
                    "max_steps": 1,
                }
            }
            for name, value in (("cfg", config), ("none", None)):
                contract = _checkpoint_contract(
                    encoder_profile=profile,
                    silence_profile=h3_silence_profile(),
                    base_model={"a": 1},
                    config=value,
                )
                digest = hashlib.sha256(
                    json.dumps(_inference_contract_view(contract).as_dict(), sort_keys=True).encode()
                ).hexdigest()[:16]
                assert digest == V1_CONTRACTS[f"{label}/{stage}/{name}"]


def test_stage0p5_may_start_from_an_existing_stage0p5_adapter() -> None:
    from sparkstreamer.backends.minimax_h3.runtime import _student_initialization

    config = _released_stage0p5("train")
    assert _student_initialization(config) is None
    released = {"path": "/models/SolarWM-h3-stage0p5", "weight_source": "ema", "stage": "stage0p5"}
    config["checkpoint"]["initialization"] = {"student": released}
    validate_h3_config(config)
    assert _student_initialization(config) == released
    config["data"]["preencode_version"] = H3_AV_PREENCODE_VERSION
    config["train"]["audio_loss_weight"] = 0.5
    validate_h3_config(config)

    for change, message in (
        ({"weight_source": "optimizer"}, "ema or live"),
        ({"stage": "stage1"}, r"stage must be 'stage0p5'"),
        ({"path": ""}, "non-empty path"),
    ):
        config["checkpoint"]["initialization"] = {"student": {**released, **change}}
        with pytest.raises(ConfigurationError, match=message):
            validate_h3_config(config)
    config["checkpoint"]["initialization"] = {"student": released, "critic": released}
    with pytest.raises(ConfigurationError, match="may only name student"):
        validate_h3_config(config)


def test_causal_stages_still_require_their_initialization() -> None:
    from sparkstreamer.backends.minimax_h3.runtime import _student_initialization

    config = _example("causal-multi-dense-fm.yaml")
    assert _student_initialization(config)["stage"] == "stage0p5"
    del config["checkpoint"]["initialization"]
    with pytest.raises(KeyError):
        _student_initialization(config)


def test_cross_generation_eval_is_explicit_and_keeps_video_identity() -> None:
    from sparkstreamer.backends.minimax_h3.runtime import _inference_contract_view

    av1 = _av1_contract(_av1_config(0.5))
    v1 = _checkpoint_contract(
        encoder_profile=_profile(H3_PREENCODE_VERSION),
        silence_profile=h3_silence_profile(),
        base_model={"x": 1},
    )
    with pytest.raises(CheckpointError, match="data_generation"):
        assert_resume_compatible(_inference_contract_view(v1), _inference_contract_view(av1))
    assert_resume_compatible(
        _inference_contract_view(v1, ignore_generation=True),
        _inference_contract_view(av1, ignore_generation=True),
    )
    other_base = _checkpoint_contract(
        encoder_profile=_profile(H3_PREENCODE_VERSION),
        silence_profile=h3_silence_profile(),
        base_model={"x": 2},
    )
    with pytest.raises(CheckpointError, match="base_model"):
        assert_resume_compatible(
            _inference_contract_view(other_base, ignore_generation=True),
            _inference_contract_view(av1, ignore_generation=True),
        )
    assert av1.extras["audio_profile"]["audio_loss_weight"] == 0.5


@pytest.mark.parametrize("value", (True, False))
def test_cross_generation_eval_config_is_boolean(value: bool) -> None:
    config = _example("infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml")
    config["checkpoint"]["cross_generation_eval"] = value
    validate_h3_config(config)
    config["checkpoint"]["cross_generation_eval"] = "yes"
    with pytest.raises(ConfigurationError, match="cross_generation_eval must be boolean"):
        validate_h3_config(config)


@pytest.mark.parametrize("name", [
    "causal-multi-dense-fm.yaml",
    "causal-multi-rola-d2-fm.yaml",
    "causal-few-rola-d2-dmd-cd.yaml",
])
def test_exact_resume_binds_scheduler_horizon_and_inference_ignores_it(name, tmp_path, monkeypatch):
    import copy
    from sparkstreamer.backends.minimax_h3.runtime import _inference_contract_view

    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", str(tmp_path / "run"))
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", str(tmp_path / "validation"))
    cfg = _example(name)
    def contract(values):
        return _checkpoint_contract(config=values, encoder_profile={}, silence_profile={}, base_model={})

    first = contract(cfg)
    semantics = first.extras["resume_semantics"]
    assert semantics["sampling"] == "h3-finite-worker-epochs.v1"
    scheduler = semantics["scheduler"]["student"]
    assert scheduler["horizon"] == cfg["train"]["max_steps"]
    assert scheduler["base_lr"] == cfg["train"]["optimizer"]["learning_rate"]
    assert scheduler["clock"] == ("student_update" if cfg["train"]["stage"] == "stage2" else "global_step")
    for key in ("max_steps", "warmup_steps", "min_lr_ratio", "learning_rate"):
        changed = copy.deepcopy(cfg)
        target = changed["train"] if key == "max_steps" else changed["train"]["optimizer"]
        target[key] += 1
        other = contract(changed)
        with pytest.raises(CheckpointError, match="extras"):
            assert_resume_compatible(first, other)
        if key == "max_steps":
            assert_resume_compatible(_inference_contract_view(first), _inference_contract_view(other))
    assert_resume_compatible(first, contract(cfg))


def test_stage1r_checkpoint_records_the_configured_sp_size(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", str(tmp_path / "run"))
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", str(tmp_path / "validation"))
    config = _example("causal-multi-rola-d2-fm.yaml")
    config["distributed"]["sequence_parallel_size"] = 4
    contract = _checkpoint_contract(config=config, encoder_profile={}, silence_profile={}, base_model={})
    assert contract.sp_size == 4


def test_chain_reads_short_stage1_runs_live_and_stage0p5_only_as_ema(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", str(tmp_path / "run"))
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", str(tmp_path / "validation"))
    stage1r = _example("causal-multi-rola-d2-fm.yaml")
    stage2 = _example("causal-few-rola-d2-dmd-cd.yaml")
    assert stage1r["checkpoint"]["ema"]["decay"] ** stage1r["train"]["max_steps"] < 0.05
    assert stage1r["checkpoint"]["initialization"]["student"]["weight_source"] == "live"
    roles = stage2["checkpoint"]["initialization"]
    assert {role: spec["weight_source"] for role, spec in roles.items()} == {
        "student": "live", "teacher": "ema", "critic": "ema",
    }
    validate_h3_config(stage1r)
    validate_h3_config(stage2)
    for role in ("teacher", "critic"):
        changed = _example("causal-few-rola-d2-dmd-cd.yaml")
        changed["checkpoint"]["initialization"][role]["weight_source"] = "live"
        with pytest.raises(ConfigurationError, match=f"{role}.weight_source must be ema"):
            validate_h3_config(changed)
    stage2["checkpoint"]["initialization"]["student"]["weight_source"] = "ema"
    validate_h3_config(stage2)
    stage1_av = _example("causal-multi-dense-fm.yaml")
    stage1_av["checkpoint"]["initialization"]["student"]["weight_source"] = "live"
    with pytest.raises(ConfigurationError, match="weight_source must be ema"):
        validate_h3_config(stage1_av)
    released = _example("causal-multi-dense-fm.yaml")
    released["checkpoint"]["initialization"]["student"].update(stage="stage1", weight_source="best")
    with pytest.raises(ConfigurationError, match="must be ema or live"):
        validate_h3_config(released)
