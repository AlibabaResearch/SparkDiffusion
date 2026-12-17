# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

import sparkstreamer.backends.minimax_h3.inference as h3_inference
from sparkstreamer.backends.minimax_h3.artifacts import SparkARArtifactBatch
from sparkstreamer.backends.minimax_h3.inference import camera_fingerprint, package_generated

torch = pytest.importorskip("torch")
PACKAGE = Path(h3_inference.__file__).resolve().parent


def _package_generated_calls() -> list[tuple[str, int, ast.Call]]:
    calls = []
    for path in sorted(PACKAGE.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "package_generated"
            ):
                calls.append((path.name, node.lineno, node))
    return calls


def test_every_package_generated_call_site_matches_its_signature() -> None:
    parameters = inspect.signature(package_generated).parameters
    calls = _package_generated_calls()
    assert [name for name, _, _ in calls].count("runtime.py") == 2
    for name, line, call in calls:
        keywords = {keyword.arg for keyword in call.keywords}
        assert None not in keywords, f"{name}:{line} uses **kwargs"
        assert len(call.args) == 1, f"{name}:{line} passes extra positional arguments"
        unknown = keywords - set(parameters)
        assert not unknown, f"{name}:{line} passes unknown arguments {sorted(unknown)}"


def _stub_media(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        h3_inference,
        "decode_h3_latents",
        lambda vae, latents, *, device: torch.zeros((1, 3, 2, 4, 4)),
    )
    monkeypatch.setattr(h3_inference, "_mp4_bytes", lambda decoded: b"video")
    monkeypatch.setattr(h3_inference, "encode_compare_mp4", lambda *args, **kwargs: b"compare")


@pytest.mark.parametrize("solver", ("shifted-euler-data-ward", "flowmap", "self_forcing"))
def test_runtime_package_arguments_record_the_stage_solver(
    monkeypatch: pytest.MonkeyPatch, solver: str
) -> None:
    _stub_media(monkeypatch)
    packaged = package_generated(
        torch.zeros((1, 24, 2, 4, 4)),
        video_vae=object(),
        device=torch.device("cpu"),
        weights_id="weights:live:7",
        num_inference_steps=4,
        reference_latents=torch.zeros((24, 2, 4, 4)),
        sample_solver=solver,
        audio_latents=None,
        audio_vae=None,
    )
    assert packaged.provenance["sampler"] == solver
    assert packaged.provenance["solver"] == solver
    assert packaged.artifacts["compare.mp4"] == b"compare"


def test_package_generated_defaults_to_the_stage0p5_solver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_media(monkeypatch)
    packaged = package_generated(
        torch.zeros((1, 24, 2, 4, 4)),
        video_vae=object(),
        device=torch.device("cpu"),
        weights_id="weights",
        num_inference_steps=30,
    )
    assert packaged.provenance["sampler"] == "shifted-euler-data-ward"


def test_camera_fingerprint_covers_rollout_cameras() -> None:
    views = torch.eye(4).repeat(47, 1, 1)
    K = torch.eye(3).repeat(47, 1, 1)
    batch = SparkARArtifactBatch(
        sample_id="s",
        start_frame=0,
        plan_fingerprint="p",
        target_latents=None,
        anchor_latents=None,
        prompt_embeds=None,
        text_token_tags=None,
        source_frame_indices=None,
        camera_viewmats=views,
        camera_K=K,
        source_fps=None,
    )
    rollout = SparkARArtifactBatch(
        **{
            **batch.__dict__,
            "rollout_camera_viewmats": torch.eye(4).repeat(50, 1, 1),
            "rollout_camera_K": torch.eye(3).repeat(50, 1, 1),
        }
    )
    moved_views = rollout.rollout_camera_viewmats.clone()
    moved_views[-1, 0, 3] = 1.0
    moved = SparkARArtifactBatch(**{**rollout.__dict__, "rollout_camera_viewmats": moved_views})
    assert camera_fingerprint(batch) != camera_fingerprint(rollout)
    assert camera_fingerprint(rollout) != camera_fingerprint(moved)


def test_audio_condition_is_recorded_only_when_given(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_media(monkeypatch)
    common = {
        "video_vae": object(),
        "device": torch.device("cpu"),
        "weights_id": "weights",
        "num_inference_steps": 30,
    }
    plain = package_generated(torch.zeros((1, 24, 2, 4, 4)), **common)
    assert "audio_condition" not in plain.provenance
    conditioned = package_generated(torch.zeros((1, 24, 2, 4, 4)), **common, audio_condition="data")
    assert conditioned.provenance["audio_condition"] == "data"


def test_provenance_names_the_data_generation_it_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_media(monkeypatch)
    common = {
        "video_vae": object(),
        "device": torch.device("cpu"),
        "weights_id": "weights",
        "num_inference_steps": 30,
    }
    released = package_generated(torch.zeros((1, 24, 2, 4, 4)), **common)
    assert released.provenance["preencode_version"] == "h3.158f.v1"
    av1 = package_generated(
        torch.zeros((1, 24, 2, 4, 4)), **common, preencode_version="h3.158f.av1"
    )
    assert av1.provenance["preencode_version"] == "h3.158f.av1"


def test_runtime_call_sites_pass_the_contract_generation() -> None:
    for name, line, call in _package_generated_calls():
        if name != "runtime.py":
            continue
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        assert "preencode_version" in keywords, f"runtime.py:{line}"
        assert "encoder_profile" in ast.unparse(keywords["preencode_version"])
