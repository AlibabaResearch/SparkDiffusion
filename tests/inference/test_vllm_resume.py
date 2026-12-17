# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os

import pytest

from scripts.sparkstreamer.vllm_infer import _completed_case, _deployment_env, _verified_condition_sha256


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("quant", [{"mode": "off"}, {"mode": "on", "projections": {"sidecar": 8}}])
def test_resume_completed_case(tmp_path, legacy, quant):
    path = tmp_path / "scene.1.json"
    identity = {"quant": quant, "history": "gt", "history_sha256": "abc", "seed": 42}
    request = {"width": 1344, "height": 768, "output_type": "np", "fps": 24.0, "condition_sha256": "sample-a"}
    assert not _completed_case(path, identity, request, save_latents=False)

    record = {**identity, "fps": 24.0, "frames_written": 158, "audio_seconds": 6.6}
    if not legacy:
        record["request"] = request
    path.write_text(json.dumps(record))
    for suffix in (".mp4", ".wav", ".av.mp4"):
        path.with_suffix(suffix).touch()
    assert _completed_case(path, identity, request, save_latents=False)

    for change in ({"history_sha256": "def"}, {"seed": 43}, {"quant": {"mode": "auto"}}):
        with pytest.raises(ValueError, match="different run"):
            _completed_case(path, {**identity, **change}, request, save_latents=False)
    with pytest.raises(ValueError, match="different run"):
        _completed_case(path, identity, {**request, "fps": 30.0}, save_latents=False)
    if not legacy:
        with pytest.raises(ValueError, match="different run"):
            _completed_case(path, identity, {**request, "condition_sha256": "sample-b"}, save_latents=False)

    assert not _completed_case(path, identity, request, save_latents=True)
    path.with_suffix(".latents.safetensors").touch()
    assert _completed_case(path, identity, request, save_latents=True)
    path.with_suffix(".av.mp4").unlink()
    assert not _completed_case(path, identity, request, save_latents=False)


def test_latent_only_record_does_not_skip_video(tmp_path):
    path = tmp_path / "sample.json"
    identity = {"quant": {"mode": "auto"}}
    path.write_text(json.dumps(identity))
    assert _completed_case(path, identity, {"width": 1344, "height": 768, "output_type": "latent", "fps": None}, save_latents=False)
    with pytest.raises(ValueError, match="different run"):
        _completed_case(path, identity, {"width": 1344, "height": 768, "output_type": "np", "fps": 24.0}, save_latents=False)


@pytest.mark.parametrize("legacy", [False, True])
def test_deployment_changes_invalidate_completion(tmp_path, monkeypatch, legacy):
    path = tmp_path / "case.json"
    flags = {"SPARKSTREAMER_KV_OFFLOAD": "auto", "SPARKSTREAMER_KV_GPU_CHUNKS": "1"}
    for key, value in flags.items():
        monkeypatch.setenv(key, value)
    request = {"width": 1344, "height": 768, "output_type": "latent", "fps": None}
    recorded_env = _deployment_env(os.environ)
    recorded_env.update(SPARKSTREAMER_BOS_TOKEN="old", SPARKSTREAMER_TRAIN_CACHE_DIR="/other")
    assert _deployment_env(recorded_env) == _deployment_env(os.environ)
    record = {"sparkstreamer_env": recorded_env}
    if not legacy:
        record["request"] = request
    path.write_text(json.dumps(record))
    assert _completed_case(path, {}, request, save_latents=False)
    monkeypatch.setenv("SPARKSTREAMER_KV_GPU_CHUNKS", "2")
    with pytest.raises(ValueError, match="different run"):
        _completed_case(path, {}, request, save_latents=False)


def test_legacy_record_rejects_unverifiable_resolution(tmp_path):
    path = tmp_path / "case.json"
    path.write_text("{}")
    request = {"width": 640, "height": 768, "output_type": "latent", "fps": None}
    with pytest.raises(ValueError, match="older result has no dimensions"):
        _completed_case(path, {}, request, save_latents=False)


def test_legacy_record_cannot_skip_raw_input(tmp_path):
    path = tmp_path / "case.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="raw input fingerprints"):
        _completed_case(path, {}, {"raw_image_sha256": "abc"}, save_latents=False)


def test_verify_condition_against_bytes_even_when_receipt_exists(tmp_path):
    path = tmp_path / "condition.safetensors"
    path.write_bytes(b"first condition")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert _verified_condition_sha256(tmp_path, {}) == digest
    assert _verified_condition_sha256(tmp_path, {"condition_sha256": digest}) == digest
    path.write_bytes(b"other condition")
    with pytest.raises(ValueError, match="disagrees with READY.json"):
        _verified_condition_sha256(tmp_path, {"condition_sha256": digest})
