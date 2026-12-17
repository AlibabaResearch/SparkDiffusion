# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/sparkstreamer/convert_h3_training_weights.py"
spec = importlib.util.spec_from_file_location("h3_weight_conversion", SCRIPT)
conversion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conversion)


def test_qkv_conversion_preserves_head_interleaving():
    config = {"num_attention_heads": 3, "attention_head_dim": 2, "hidden_size": 4}
    weight = torch.arange(72, dtype=torch.float32).reshape(18, 4)
    x = torch.randn(5, 4)
    reference = torch.nn.functional.linear(x, weight).reshape(5, 3, 3, 2)
    result = conversion.convert_tensor("blocks.0.attn.qkv_proj.weight", weight, config)
    for index, tag in enumerate("qkv"):
        actual = torch.nn.functional.linear(
            x, result[f"transformer_blocks.0.attn.to_{tag}.weight"]
        ).reshape(5, 3, 2)
        torch.testing.assert_close(actual, reference[:, :, index])


def test_swiglu_conversion_swaps_gate_and_up():
    from diffusers.models.activations import SwiGLU

    weight = torch.randn(12, 4)
    x = torch.randn(5, 4)
    gate, up = torch.nn.functional.linear(x, weight).chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate) * up
    converted = conversion.convert_tensor("token_refiner.blocks.1.mlp.fc1.weight", weight, {})
    layer = SwiGLU(4, 6, bias=False)
    layer.proj.weight.data.copy_(converted["token_refiner.refiner_blocks.1.ff.net.0.proj.weight"])
    torch.testing.assert_close(layer(x), expected)


@pytest.mark.parametrize(
    "name", ["unknown.weight", "blocks.0.mlp.fc3.weight", "blocks.0.attn.qkv_proj.bias"]
)
def test_unknown_tensor_is_rejected(name):
    with pytest.raises(ValueError, match="Unmapped"):
        conversion.convert_tensor(name, torch.zeros(1), {})


def test_rope_buffer_must_match_computed_frequencies():
    expected = 1.0 / (10000.0 ** (torch.arange(16, dtype=torch.float32) / 16))
    assert conversion.convert_tensor("rope.inv_freq", expected, {"rope_freq_dim": 16}) == {}
    with pytest.raises(ValueError, match="RoPE"):
        conversion.convert_tensor("rope.inv_freq", expected + 1, {"rope_freq_dim": 16})


@pytest.mark.parametrize("source,target", list(conversion.TOP_LEVEL.items()))
def test_top_level_mapping_preserves_tensor(source, target):
    tensor = torch.randn(2, 3)
    assert conversion.convert_tensor(source + ".weight", tensor, {})[target + ".weight"] is tensor


def test_config_rejects_unknown_fields():
    with pytest.raises(ValueError, match="Unknown"):
        conversion.target_config({"unsupported_extension": True})


def _vae_fixture(tmp_path, *, sharded):
    from safetensors.torch import save_file

    heads, dim, channels, hidden, layers = 2, 3, 4, 5, 2
    torch.manual_seed(0)
    raw, baseline = {}, {"encoder.conv_in.weight": torch.randn(4, 3), "encoder.conv_in.bias": torch.randn(4)}
    for block in range(layers):
        prefix = f"decoder.transformer_blocks.{block}"
        raw[f"{prefix}.attn.to_qkv.weight"] = torch.randn(heads * 3 * dim, channels)
        raw[f"{prefix}.attn.to_qkv.bias"] = torch.randn(heads * 3 * dim)
        raw[f"{prefix}.ff.w1.weight"] = torch.randn(2 * hidden, channels)
        raw[f"{prefix}.ff.w1.bias"] = torch.randn(2 * hidden)
        for tag in "qkv":
            baseline[f"{prefix}.attn.to_{tag}.weight"] = torch.zeros(heads * dim, channels)
            baseline[f"{prefix}.attn.to_{tag}.bias"] = torch.zeros(heads * dim)
        baseline[f"{prefix}.ff.net.0.proj.weight"] = torch.zeros(2 * hidden, channels)
        baseline[f"{prefix}.ff.net.0.proj.bias"] = torch.zeros(2 * hidden)
    source = tmp_path / "MiniMax-H3/FL2VA"
    (source / "video_vae/source").mkdir(parents=True, exist_ok=True)
    save_file(raw, str(source / "video_vae/source/model.safetensors"))
    vae = tmp_path / ("sharded" if sharded else "single") / "vae"
    vae.mkdir(parents=True)
    config = {"decoder_num_attention_heads": heads, "decoder_attention_head_dim": dim, "decoder_num_layers": layers}
    (vae / "config.json").write_text(__import__("json").dumps(config))
    if sharded:
        names = sorted(baseline)
        parts = {"diffusion_pytorch_model-00001-of-00002.safetensors": names[: len(names) // 2],
                 "diffusion_pytorch_model-00002-of-00002.safetensors": names[len(names) // 2 :]}
        for file, keys in parts.items():
            save_file({key: baseline[key] for key in keys}, str(vae / file))
        index = {"metadata": {}, "weight_map": {key: file for file, keys in parts.items() for key in keys}}
        (vae / "diffusion_pytorch_model.safetensors.index.json").write_text(__import__("json").dumps(index))
    else:
        save_file(baseline, str(vae / "diffusion_pytorch_model.safetensors"))
    return source, vae, config, baseline


def test_sharded_compat_vae_gives_the_same_corrected_decoder(tmp_path):
    source, single, config, baseline = _vae_fixture(tmp_path, sharded=False)
    _, sharded, _, _ = _vae_fixture(tmp_path, sharded=True)
    expected, report = conversion.corrected_vae_decoder(source, single, config)
    actual, sharded_report = conversion.corrected_vae_decoder(source, sharded, config)
    assert expected.keys() == actual.keys() == baseline.keys()
    for name in expected:
        assert torch.equal(expected[name], actual[name]), name
    assert torch.equal(actual["encoder.conv_in.weight"], baseline["encoder.conv_in.weight"])
    assert not torch.equal(actual["decoder.transformer_blocks.1.attn.to_k.weight"],
                           baseline["decoder.transformer_blocks.1.attn.to_k.weight"])
    assert report["corrected_tensors"] == sharded_report["corrected_tensors"]
    assert [item["path"] for item in sharded_report["baseline_files"]] == [
        "diffusion_pytorch_model-00001-of-00002.safetensors",
        "diffusion_pytorch_model-00002-of-00002.safetensors",
    ]


def test_copied_vae_keeps_config_and_drops_compat_shards(tmp_path):
    _, sharded, _, _ = _vae_fixture(tmp_path, sharded=True)
    target = tmp_path / "stage/vae"
    target.parent.mkdir()
    conversion.copy_vae_without_weights(sharded, target)
    assert sorted(path.name for path in target.iterdir()) == ["config.json"]


def test_missing_vae_shard_is_reported(tmp_path):
    _, sharded, _, _ = _vae_fixture(tmp_path, sharded=True)
    (sharded / "diffusion_pytorch_model-00002-of-00002.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        conversion.vae_weight_files(sharded)
    with pytest.raises(FileNotFoundError, match="No VisualVAE weights"):
        conversion.vae_weight_files(tmp_path)


def test_merged_components_only_needs_no_base_dit_weights(tmp_path):
    source, vae, _, _ = _vae_fixture(tmp_path, sharded=True)
    base = vae.parent
    for name in (
        "transformer/config.json", "text_encoder/config.json", "audio_vae/config.json",
        "audio_vae/diffusion_pytorch_model.safetensors", "processor/preprocessor_config.json",
        "scheduler/scheduler_config.json", "audio_scheduler/scheduler_config.json", "tokenizer/tokenizer.json",
    ):
        path = base / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    (base / "text_encoder/model.safetensors.index.json").write_text('{"weight_map":{"weight":"shard.safetensors"}}')
    output = tmp_path / "bundle"
    with pytest.raises(FileNotFoundError, match="shard.safetensors"):
        conversion.repair_vae_bundle(source, base, output, merged_components_only=True)
    assert not output.exists()
    (base / "text_encoder/shard.safetensors").touch()
    conversion.repair_vae_bundle(source, base, output, merged_components_only=True)
    assert (output / "text_encoder").resolve() == base / "text_encoder"
    assert (output / "vae/diffusion_pytorch_model.safetensors").is_file()
    assert not (output / "COMPLETE.json").exists()  # Reserved for complete base models.
