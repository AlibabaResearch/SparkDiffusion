# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from sparkstreamer.checkpoint import verify_checkpoint
from sparkstreamer.runtime.serialization import canonical_json_bytes

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/sparkstreamer/convert_pre_rename_checkpoint.py"
_spec = importlib.util.spec_from_file_location("convert_pre_rename_checkpoint", _SCRIPT)
convert = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(convert)

pytestmark = pytest.mark.cpu

_BASE_PATH = "/models/SolarWM/solarwm-h3/models/SolarWM-h3-33B-base"


def _old_checkpoint(root: Path) -> dict[str, torch.Tensor]:

    root.mkdir()
    tensors = {
        "blocks.0.attn.to_q.lora_A.weight": torch.randn(4, 8, dtype=torch.bfloat16),
        "blocks.0.attn.rola.proj": torch.tensor([float("nan"), 1.0, -0.0]),
    }
    torch.save(
        {
            "metadata": {"schema": "solarwm.minimax-h3-lora.v1", "rola": {"schema": "solarwm.minimax-h3-rola.v1"}},
            "state": tensors,
        },
        root / "adapter.pt",
    )
    torch.save({"schema": "solarwm.minimax-h3-ema.v1", "shadow": tensors}, root / "ema.pt")
    torch.save({"global_step": 6}, root / "runtime.pt")
    (root / "NOTICE").write_text("Portions from SolarWM.\n")
    files = sorted(("adapter.pt", "ema.pt", "runtime.pt"))
    manifest = {
        "schema": "solarwm.checkpoint.v2",
        "step": 6,
        "contract": {
            "family": "minimax_h3",
            "stage": "stage2",
            "causal_mode": "self_gradient_forcing",
            "objective": "flow_matching",
            "objective_variant": "",
            "camera_translation_transform": "logd4",
            "parameterization": "data_ward_flow",
            "sp_size": 1,
            "data_generation": "h3.158f.av1",
            "extras": {
                "base_model": {"schema": "solarwm.minimax-h3-base-load.v1", "path": _BASE_PATH},
                "solarwm_rola_rank": 128,
                "pipeline": "SolarWMH3Pipeline",
                "note": "trained with the SolarWM recipe",
            },
        },
        "required_components": files,
        "files": [{"path": name, "size": (root / name).stat().st_size} for name in files],
        "metadata": {},
    }
    manifest_bytes = canonical_json_bytes(manifest)
    (root / "checkpoint-manifest.json").write_bytes(manifest_bytes)
    (root / "COMPLETE.json").write_bytes(
        canonical_json_bytes(
            {
                "schema": "solarwm.checkpoint-complete.v2",
                "step": 6,
                "manifest_digest": hashlib.blake2s(manifest_bytes).hexdigest(),
            }
        )
    )
    return tensors


def test_identifiers_are_renamed_but_paths_prose_and_upstream_names_are_not():
    assert convert.rename_identifier("solarwm.checkpoint.v2") == "sparkstreamer.checkpoint.v2"
    assert convert.rename_identifier("sparkstream.serving.pipeline") == "sparkstreamer.serving.pipeline"
    assert convert.rename_identifier("solarwm_rola_rank") == "sparkstreamer_rola_rank"
    assert convert.rename_identifier("SolarWMH3Pipeline") == "SparkStreamerH3Pipeline"
    assert convert.rename_identifier("sparkstreamer.checkpoint.v2") == "sparkstreamer.checkpoint.v2"
    assert convert.rename_identifier(_BASE_PATH) == _BASE_PATH
    assert convert.rename_identifier("SolarWM-h3-33B-sgf-stage2-158f-fix") == "SolarWM-h3-33B-sgf-stage2-158f-fix"
    assert convert.rename_identifier("trained with the SolarWM recipe") == "trained with the SolarWM recipe"


def test_pre_rename_checkpoint_converts_and_verifies(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    tensors = _old_checkpoint(old)
    before = {path.name: path.read_bytes() for path in old.iterdir()}

    report = convert.convert_directory(old, new, log=lambda *_: None)
    convert.check_directory(old, new, report, log=lambda *_: None)

    assert {path.name: path.read_bytes() for path in old.iterdir()} == before
    assert report["runtime.pt"] in ("linked", "copied")
    assert report["NOTICE"] in ("linked", "copied")
    verified = verify_checkpoint(new)
    assert verified.step == 6
    manifest = json.loads((new / "checkpoint-manifest.json").read_text())
    assert manifest["schema"] == "sparkstreamer.checkpoint.v2"
    extras = manifest["contract"]["extras"]
    assert extras["base_model"] == {"schema": "sparkstreamer.minimax-h3-base-load.v1", "path": _BASE_PATH}
    assert extras["sparkstreamer_rola_rank"] == 128 and "solarwm_rola_rank" not in extras
    assert extras["pipeline"] == "SparkStreamerH3Pipeline"
    assert extras["note"] == "trained with the SolarWM recipe"
    ema = torch.load(new / "ema.pt", map_location="cpu", weights_only=True)
    adapter = torch.load(new / "adapter.pt", map_location="cpu", weights_only=True)
    assert ema["schema"] == "sparkstreamer.minimax-h3-ema.v1"
    assert adapter["metadata"]["rola"]["schema"] == "sparkstreamer.minimax-h3-rola.v1"
    for name, value in tensors.items():
        for loaded in (ema["shadow"][name], adapter["state"][name]):
            assert loaded.dtype == value.dtype
            assert torch.equal(loaded.view(-1).view(torch.uint8), value.view(-1).view(torch.uint8))


def test_components_pruned_from_the_source_keep_their_recorded_size(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _old_checkpoint(old)
    (old / "runtime.pt").unlink()
    report = convert.convert_directory(old, new, log=lambda *_: None)
    convert.check_directory(old, new, report, log=lambda *_: None)
    assert report["__missing__"] == "runtime.pt"
    manifest = json.loads((new / "checkpoint-manifest.json").read_text())
    sizes = {record["path"]: record["size"] for record in manifest["files"]}
    assert sizes["ema.pt"] == (new / "ema.pt").stat().st_size
    assert sizes["runtime.pt"] > 0


def test_output_must_be_new(tmp_path):
    old = tmp_path / "old"
    _old_checkpoint(old)
    (tmp_path / "new").mkdir()
    with pytest.raises(SystemExit):
        convert.convert_directory(old, tmp_path / "new", log=lambda *_: None)


def test_run_config_yaml_keeps_paths():
    text = (
        "schema: solarwm.run.v1\n"
        "model:\n"
        f"  checkpoint_path: {_BASE_PATH}\n"
        "  solarwm_quant: auto\n"
        "data:\n"
        "  root: /data/solarwm_av1_preprocessed\n"
    )
    converted, changes = convert.convert_yaml_text(text)
    assert changes == 2
    assert converted == text.replace("solarwm.run.v1", "sparkstreamer.run.v1").replace(
        "solarwm_quant", "sparkstreamer_quant"
    )
