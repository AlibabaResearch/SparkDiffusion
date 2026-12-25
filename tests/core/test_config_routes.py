# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from sparkstreamer.config import load_config
from sparkstreamer.config.loader import canonical_json
from sparkstreamer.errors import ConfigurationError


def _write(tmp_path: Path, values: dict) -> Path:
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    return path


def _base() -> dict:
    return {
        "schema": "sparkstreamer.run.v1",
        "action": "train",
        "name": "unit",
        "model": {"family": "minimax_h3", "camera_translation_transform": "logd4"},
        "data": {"pixel_frames": 158},
        "distributed": {"sp_size": 1},
        "train": {
            "stage": "stage0p5",
            "causal_mode": "bidirectional",
            "objective": "flow_matching",
        },
        "runtime": {"seed": 7},
    }


def test_load_and_override_has_stable_digest(tmp_path: Path) -> None:
    path = _write(tmp_path, _base())
    first = load_config(path, ["runtime.seed=9"])
    second = load_config(path, ["runtime.seed=9"])
    assert first.values["runtime"]["seed"] == 9
    assert first.resolved_digest == second.resolved_digest


@pytest.mark.parametrize("key", ["", ".runtime.seed", "runtime..seed", "runtime.seed."])
def test_override_rejects_empty_key_segments(tmp_path: Path, key: str) -> None:
    path = _write(tmp_path, _base())

    with pytest.raises(ConfigurationError, match="override has an empty key") as exc:
        load_config(path, [f"{key}=private-value"])
    assert "private-value" not in str(exc.value)


def test_override_preserves_dots_and_equals_in_value(tmp_path: Path) -> None:
    resolved = load_config(_write(tmp_path, _base()), ["metadata.label=a..b=c"])
    assert resolved.values["metadata"]["label"] == "a..b=c"


def test_canonical_json_round_trip_preserves_scientific_notation_floats(
    tmp_path: Path,
) -> None:
    values = _base()
    values["train"]["optimizer"] = {"lr": 5e-5, "eps": 1e-8}
    path = tmp_path / "resolved.json"
    path.write_bytes(canonical_json(values))

    resolved = load_config(path)

    assert resolved.values["train"]["optimizer"] == {"lr": 5e-5, "eps": 1e-8}
    assert resolved.source_digest == resolved.resolved_digest


def test_training_output_paths_resolve_after_overrides(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    values = _base()
    values["runtime"].update(output_dir="outputs/default", validation_output_dir="~/validation")
    path = _write(tmp_path, values)
    resolved = load_config(path, ["runtime.output_dir=outputs/override"])
    assert resolved.values["runtime"]["output_dir"] == str(tmp_path / "outputs/override")
    assert resolved.values["runtime"]["validation_output_dir"] == str(tmp_path / "validation")
    absolute = load_config(path, [f"runtime.output_dir={tmp_path / 'outputs/override'}"])
    assert absolute.resolved_digest == resolved.resolved_digest


@pytest.mark.parametrize("value", ["", None, 3, "gs://bucket/run"])
def test_training_rejects_nonlocal_output_paths(tmp_path: Path, value) -> None:
    values = _base()
    values["runtime"]["output_dir"] = value
    with pytest.raises(ConfigurationError, match="must be a non-empty local path"):
        load_config(_write(tmp_path, values))


@pytest.mark.parametrize("action", ["TRAIN", " train "])
def test_training_action_is_normalized_before_output_path_validation(
    tmp_path: Path, monkeypatch, action: str
) -> None:
    monkeypatch.chdir(tmp_path)
    values = _base()
    values["action"] = action
    values["runtime"]["output_dir"] = "outputs/default"
    resolved = load_config(_write(tmp_path, values))
    assert resolved.values["action"] == "train"
    assert resolved.values["runtime"]["output_dir"] == str(tmp_path / "outputs/default")

    values["runtime"]["output_dir"] = "gs://bucket/run"
    with pytest.raises(ConfigurationError, match="must be a non-empty local path"):
        load_config(_write(tmp_path, values))


@pytest.mark.parametrize("name", [None, "", "   ", 123, True])
def test_non_string_or_blank_name_is_rejected(tmp_path: Path, name) -> None:
    values = _base()
    values["name"] = name
    with pytest.raises(ConfigurationError, match="name must be a non-empty run identifier"):
        load_config(_write(tmp_path, values))


def test_nontraining_output_path_is_not_rebased(tmp_path: Path) -> None:
    values = _base()
    values["action"] = "infer"
    values["runtime"]["output_dir"] = "outputs/inference"
    assert load_config(_write(tmp_path, values)).values["runtime"]["output_dir"] == "outputs/inference"


def test_unregistered_stage_is_rejected(tmp_path: Path) -> None:
    values = _base()
    values["train"]["stage"] = "unregistered"
    values["train"]["causal_mode"] = "teacher_forcing"
    values["train"]["objective"] = "anyflow_forward_map"
    with pytest.raises(ConfigurationError, match="unsupported route"):
        load_config(_write(tmp_path, values))


def test_h3_requires_logd4(tmp_path: Path) -> None:
    values = _base()
    values["model"]["camera_translation_transform"] = "linear"
    with pytest.raises(ConfigurationError, match="requires logd4"):
        load_config(_write(tmp_path, values))


def test_unknown_top_level_key_fails(tmp_path: Path) -> None:
    values = _base()
    values["typo"] = True
    with pytest.raises(ConfigurationError, match="unknown top-level"):
        load_config(_write(tmp_path, values))


def test_duplicate_yaml_keys_are_rejected(tmp_path: Path) -> None:
    config = tmp_path / "duplicate.yaml"
    config.write_text(
        """schema: sparkstreamer.run.v1
action: train
name: first
name: second
model: {}
data: {}
runtime: {}
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="duplicate YAML key"):
        load_config(config)


def test_non_json_yaml_values_are_rejected(tmp_path: Path) -> None:
    config = tmp_path / "timestamp.yaml"
    config.write_text(
        """schema: sparkstreamer.run.v1
action: train
name: timestamp
model: {}
data: {}
runtime:
  created: 2026-08-20
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="canonical JSON-compatible"):
        load_config(config)
