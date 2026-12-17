# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).

from __future__ import annotations

import gzip
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from sparkstreamer.cli import _run_backend, main
from sparkstreamer.errors import SparkARError

_TRAIN_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "sparkstreamer" / "configs"
    / "stage0p5-av.yaml"
)


def test_routes_command(capsys) -> None:
    assert main(["config", "routes"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "minimax_h3:stage2:self_gradient_forcing:flow_matching" in payload
    assert payload == sorted(payload)


def test_data_inspect(tmp_path: Path, capsys) -> None:
    index = tmp_path / "index.jsonl.gz"
    with gzip.open(index, "wt", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "sample_id": "sample",
                    "key": "sample-key",
                    "shard": "dataset/shard.tar",
                    "epoch_repeats": 3,
                }
            )
            + "\n"
        )
    assert main(["data", "inspect", str(index)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rows"] == 1
    assert payload["virtual_occurrences"] == 3


def test_cache_warmup_is_an_explicit_optional_data_command(tmp_path, capsys, monkeypatch) -> None:
    import sparkstreamer.data.transport as transport

    index = tmp_path / "index.jsonl"
    index.write_text(
        json.dumps(
            {
                "sample_id": "sample",
                "key": "key",
                "shard": "raw/shard.tar",
                "shard_size": 4,
            }
        )
        + "\n"
    )
    calls = []

    class Resolver:
        def __init__(self, **kwargs):
            self.max_bytes = kwargs["max_bytes"]

        def resolve(self, row):
            calls.append(row.shard)
            return tmp_path / "shard.tar"

    monkeypatch.setattr(transport, "GCSResolver", Resolver)
    assert (
        main(
            [
                "data",
                "warm-cache",
                str(index),
                "--root",
                "gs://bucket/release",
                "--cache-dir",
                str(tmp_path / "cache"),
                "--max-gib",
                "4",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["shards"] == 1
    assert calls == ["raw/shard.tar"]


def test_config_resolve_rejects_inline_secret_before_writing(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", str(tmp_path / "run-root"))
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", str(tmp_path / "validation-root"))
    output = tmp_path / "resolved" / "config.json"
    secret = "do-not-persist-this-value"

    assert (
        main(
            [
                "config",
                "resolve",
                "--config",
                str(_TRAIN_CONFIG),
                "--set",
                f"metadata.access_token={secret}",
                "--output",
                str(output),
            ]
        )
        == 2
    )

    captured = capsys.readouterr()
    assert "inline credential at metadata.access_token is forbidden" in captured.err
    assert secret not in captured.err
    assert not output.exists()
    assert not output.parent.exists()


def test_train_rejects_inline_secret_before_creating_output(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", str(tmp_path / "run-root"))
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", str(tmp_path / "validation-root"))
    output_dir = tmp_path / "run"
    secret = "do-not-persist-this-value"

    assert (
        main(
            [
                "train",
                "--config",
                str(_TRAIN_CONFIG),
                "--set",
                f"metadata.token={secret}",
                "--set",
                f"runtime.output_dir={output_dir}",
            ]
        )
        == 2
    )

    captured = capsys.readouterr()
    assert "inline credential at metadata.token is forbidden" in captured.err
    assert secret not in captured.err
    assert not output_dir.exists()


@pytest.mark.parametrize("separate_validation_root", [False, True])
def test_h3_train_probes_validation_publication_before_starting(
    tmp_path, monkeypatch, separate_validation_root
):
    from unittest.mock import Mock

    from sparkstreamer.errors import BackendContractError

    output = tmp_path / "training"
    destination = tmp_path / "validation" if separate_validation_root else output
    runtime = {"output_dir": str(output)}
    if separate_validation_root:
        runtime["validation_output_dir"] = str(destination)
    resolved = SimpleNamespace(
        values={"action": "train", "runtime": runtime, "validation": {"smoke_step": 20}},
        path=tmp_path / "config.yaml",
    )
    backend = Mock()
    calls = []

    def probe(path, *, require_create_only=False):
        calls.append((Path(path), require_create_only))
        if require_create_only:
            raise BackendContractError("validation publication unsupported")

    monkeypatch.setattr("sparkstreamer.cli.load_config", lambda *_args: resolved)
    monkeypatch.setattr(
        "sparkstreamer.cli.validate_route",
        lambda _config: SimpleNamespace(family="minimax_h3", key="minimax_h3:train"),
    )
    monkeypatch.setattr("sparkstreamer.backends.load_backend", lambda _family: backend)
    monkeypatch.setattr("sparkstreamer.cli.probe_training_output_dir", probe)
    monkeypatch.setenv("RANK", "0")
    with pytest.raises(BackendContractError, match="validation publication unsupported"):
        _run_backend(Namespace(config=resolved.path, set=[], command="train"))
    assert calls == [(output, False), (destination, True)]
    backend.train.assert_not_called()
    assert not output.exists()
    assert not destination.exists()


def test_backend_run_clears_result_from_an_earlier_invocation(tmp_path: Path, monkeypatch) -> None:
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    stale_result = output_dir / "run-result.json"
    stale_result.write_text('{"status":"failed"}\n', encoding="utf-8")

    class Resolved:
        values: ClassVar[dict[str, object]] = {
            "action": "train",
            "runtime": {"output_dir": str(output_dir)},
        }
        path = tmp_path / "config.yaml"
        source_digest = "source"
        resolved_digest = "resolved"

        @staticmethod
        def write_json(path: Path) -> None:
            path.write_text("{}\n", encoding="utf-8")

    class Backend:
        @staticmethod
        def validate_config(config) -> None:
            del config

        @staticmethod
        def train(config) -> int:
            del config
            assert not stale_result.exists()
            return 0

    monkeypatch.setattr("sparkstreamer.cli.load_config", lambda *_args: Resolved())
    monkeypatch.setattr(
        "sparkstreamer.cli.validate_route",
        lambda _config: SimpleNamespace(family="test", key="test:train"),
    )
    monkeypatch.setattr("sparkstreamer.cli.build_launch_manifest", lambda **_kwargs: {})
    monkeypatch.setattr("sparkstreamer.backends.load_backend", lambda _family: Backend())
    monkeypatch.setenv("RANK", "0")

    assert _run_backend(Namespace(config=Resolved.path, set=[], command="train")) == 0
    assert json.loads(stale_result.read_text(encoding="utf-8"))["status"] == "complete"


def test_camera_inference_routes_provenance_to_create_only_run_root(
    tmp_path: Path,
    monkeypatch,
) -> None:
    publish_root = tmp_path / "release"
    run_root = publish_root / "runs/camera-run"

    class Resolved:
        values: ClassVar[dict[str, object]] = {
            "action": "infer",
            "name": "camera-default-name",
            "inference": {
                "length": "camera",
                "output_layout": "dataset_triplet_v1",
                "run_id": "camera-run",
            },
            "runtime": {"output_dir": str(publish_root)},
        }
        path = tmp_path / "config.yaml"
        source_digest = "source"
        resolved_digest = "resolved"

        @staticmethod
        def write_json(path: Path) -> None:
            path.write_text("{}\n", encoding="utf-8")

    class Backend:
        @staticmethod
        def validate_config(config) -> None:
            del config

        @staticmethod
        def infer(config) -> int:
            del config
            assert (run_root / "resolved-config.json").is_file()
            publication = run_root / "publication/COMPLETE.json"
            publication.parent.mkdir(parents=True)
            publication.write_text("{}\n", encoding="utf-8")
            return 0

    monkeypatch.setattr("sparkstreamer.cli.load_config", lambda *_args: Resolved())
    monkeypatch.setattr(
        "sparkstreamer.cli.validate_route",
        lambda _config: SimpleNamespace(family="test", key="test:infer"),
    )
    monkeypatch.setattr("sparkstreamer.cli.build_launch_manifest", lambda **_kwargs: {})
    monkeypatch.setattr("sparkstreamer.backends.load_backend", lambda _family: Backend())
    monkeypatch.setenv("RANK", "0")

    assert _run_backend(Namespace(config=Resolved.path, set=[], command="infer")) == 0
    assert (run_root / "launch-manifest.json").is_file()
    assert (run_root / "run-result.json").is_file()
    assert (run_root / "COMPLETE.json").is_file()
    assert not (publish_root / "run-result.json").exists()
    with pytest.raises(SparkARError, match="run already exists"):
        _run_backend(Namespace(config=Resolved.path, set=[], command="infer"))
