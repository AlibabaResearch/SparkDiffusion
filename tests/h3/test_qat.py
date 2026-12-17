# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sparkstreamer.backends.minimax_h3.lora import H3_LORA_SUFFIXES
from sparkstreamer.backends.minimax_h3.qat import SparkARQATConfig, qat_config

torch = pytest.importorskip("torch")

from sparkstreamer.backends.minimax_h3.qat import (
    install_h3_qat,
    quantize_activation,
    quantize_weight,
)


def test_config_defaults_and_validation():
    config = SparkARQATConfig.from_mapping({"weight_format": "int8", "activation_format": "int8"})
    assert config.weight_granularity == "channel"
    assert config.modules == H3_LORA_SUFFIXES and config.skip_blocks == () and not config.include_refiner
    assert SparkARQATConfig.from_mapping({"weight_format": "int4"}).weight_granularity == "group"
    assert SparkARQATConfig.from_mapping({"weight_format": "mxfp8"}).weight_granularity == "block32"
    assert qat_config({}) is None
    assert qat_config({"qat": {"weight_format": "fp8_e4m3"}}).activation_format is None
    round_trip = SparkARQATConfig.from_mapping(config.as_dict())
    assert round_trip == config
    for bad in (
        {},
        {"weight_format": "int2"},
        {"weight_format": "nvfp4"},
        {"weight_format": "mxfp8", "activation_format": "nvfp4"},
        {"weight_format": "int8", "activation_format": "mxfp8"},
        {"weight_format": "mxfp8", "activation_format": "int8"},
        {"weight_format": "mxfp8", "weight_granularity": "channel"},
        {"weight_format": "int8", "weight_group_size": 96},
        {"weight_format": "int8", "modules": ["attn.to_q", "attn.to_q"]},
        {"weight_format": "int8", "modules": "attn.to_q"},
        {"weight_format": "int8", "modules": ["norm1"]},
        {"weight_format": "int8", "skip_blocks": [50]},
        {"weight_format": "int8", "include_refiner": 1},
        {"weight_format": "int8", "learned_scales": True},
    ):
        with pytest.raises(ValueError):
            SparkARQATConfig.from_mapping(bad)


def test_selects_blocks_modules_and_refiner():
    config = SparkARQATConfig.from_mapping(
        {"weight_format": "int8", "modules": ["ff.net.0.proj", "ff.net.2"], "skip_blocks": [0, 49]}
    )
    assert config.selects("transformer_blocks.3.ff.net.2")
    assert not config.selects("transformer_blocks.3.attn.to_q")
    assert not config.selects("transformer_blocks.49.ff.net.2")
    assert not config.selects("token_refiner.refiner_blocks.0.ff.net.2")
    assert SparkARQATConfig.from_mapping({"weight_format": "int8", "include_refiner": True}).selects(
        "token_refiner.refiner_blocks.1.attn.to_out.0"
    )


@pytest.mark.parametrize(
    ("values", "levels"),
    [
        ({"weight_format": "int8"}, 255),
        ({"weight_format": "int4", "weight_granularity": "channel"}, 15),
    ],
)
def test_integer_weight_rows_hit_their_grid(values, levels):
    torch.manual_seed(0)
    weight = torch.randn(24, 64) * torch.logspace(-2, 1, 24)[:, None]
    config = SparkARQATConfig.from_mapping(values)
    quantized = quantize_weight(weight, config)
    qmax = (levels - 1) // 2
    scale = weight.abs().amax(dim=1, keepdim=True) / qmax
    codes = quantized / scale
    assert torch.allclose(codes, codes.round(), atol=1e-4)
    assert codes.abs().max() <= qmax + 1e-4
    assert ((quantized - weight).abs() <= scale / 2 + 1e-6).all()
    assert torch.allclose(quantize_weight(quantized, config), quantized, atol=1e-6)


def test_int4_groups_scale_independently():
    weight = torch.ones(2, 256)
    weight[:, 128:] *= 100.0
    config = SparkARQATConfig.from_mapping({"weight_format": "int4", "weight_group_size": 128})
    assert torch.allclose(quantize_weight(weight, config), weight)
    channel = SparkARQATConfig.from_mapping({"weight_format": "int4", "weight_granularity": "channel"})
    assert quantize_weight(weight, channel)[:, :128].abs().max() == 0


def test_fp8_rows_match_torch_float8():
    torch.manual_seed(1)
    weight = torch.randn(8, 32)
    config = SparkARQATConfig.from_mapping({"weight_format": "fp8_e4m3"})
    scale = weight.abs().amax(dim=1, keepdim=True) / 448.0
    expected = (weight / scale).to(torch.float8_e4m3fn).float() * scale
    assert torch.equal(quantize_weight(weight, config), expected)


def test_int8_activation_is_per_token():
    activations = torch.randn(6, 16)
    activations[2] *= 50.0
    config = SparkARQATConfig.from_mapping({"weight_format": "int8", "activation_format": "int8"})
    quantized = quantize_activation(activations, config)
    scale = activations.abs().amax(dim=-1, keepdim=True) / 127.0
    assert ((quantized - activations).abs() <= scale / 2 + 1e-6).all()


def _tiny_h3_with_lora():
    pytest.importorskip("peft")
    h3 = pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3")
    from sparkstreamer.backends.minimax_h3.lora import H3_LORA_TARGET_COUNT, inject_h3_lora

    torch.manual_seed(3)
    model = h3.MiniMaxH3Transformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        hidden_size=32,
        num_layers=50,
        num_refiner_layers=2,
        ffn_dim=64,
        text_dim=16,
        freq_dim=16,
        time_embed_hidden_dim=32,
        time_embed_dim=16,
        rope_freq_dim=2,
    ).to(torch.bfloat16)
    model.requires_grad_(False)
    per_rank = 52 * (3 * (32 + 32) + (32 + 32) + (32 + 128) + (64 + 32))
    wrapped, lora = inject_h3_lora(
        model, {"rank": 64, "alpha": 64, "expected_trainable_parameters": 64 * per_rank}, base_identity={}
    )
    assert len(lora.targets) == H3_LORA_TARGET_COUNT
    with torch.no_grad():
        for key, parameter in lora.parameter_by_key.items():
            if key.endswith("lora_B.weight"):
                parameter.normal_(0.0, 0.02)
    return wrapped, lora


def _target(wrapped, name):
    return dict(wrapped.named_modules())[f"base_model.model.{name}"]


def test_install_none_leaves_the_student_untouched():
    wrapped, lora = _tiny_h3_with_lora()
    assert install_h3_qat(wrapped, lora, None) is None
    assert not any("forward" in vars(module) for module in wrapped.modules())


def test_installed_forward_is_merged_fake_quant_and_suspends_to_bf16():
    wrapped, lora = _tiny_h3_with_lora()
    config = SparkARQATConfig.from_mapping(
        {"weight_format": "int8", "activation_format": "int8", "skip_blocks": [7]}
    )
    controller = install_h3_qat(wrapped, lora, config)
    assert len(controller.targets) == 49 * 6
    assert controller.metadata()["config"]["skip_blocks"] == [7]
    module = _target(wrapped, "transformer_blocks.3.ff.net.0.proj")
    x = torch.randn(2, 5, 32, dtype=torch.bfloat16)
    merged = torch.addmm(module.base_layer.weight, module.lora_B["default"].weight, module.lora_A["default"].weight)
    expected = torch.nn.functional.linear(
        quantize_activation(x, config).bfloat16(), quantize_weight(merged, config).bfloat16()
    )
    assert torch.equal(module(x), expected)
    with controller.suspended():
        assert torch.equal(module(x), type(module).forward(module, x))
    skipped = _target(wrapped, "transformer_blocks.7.ff.net.0.proj")
    assert "forward" not in vars(skipped)
    refiner = _target(wrapped, "token_refiner.refiner_blocks.0.attn.to_q")
    assert "forward" not in vars(refiner)
    with pytest.raises(ValueError):
        install_h3_qat(wrapped, lora, config)


def test_straight_through_gradients_reach_both_lora_factors():
    wrapped, lora = _tiny_h3_with_lora()
    config = SparkARQATConfig.from_mapping({"weight_format": "int8", "activation_format": "int8"})
    install_h3_qat(wrapped, lora, config)
    module = _target(wrapped, "transformer_blocks.0.attn.to_out.0")
    a, b = module.lora_A["default"].weight, module.lora_B["default"].weight
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    upstream = torch.randn(4, 32, dtype=torch.bfloat16)
    (module(x) * upstream).sum().backward()
    grad_merged = upstream.float().T @ quantize_activation(x, config)
    assert torch.allclose(b.grad.float(), grad_merged @ a.float().T, rtol=0.05, atol=0.05)
    assert torch.allclose(a.grad.float(), b.float().T @ grad_merged, rtol=0.05, atol=0.05)
    assert module.base_layer.weight.grad is None


def test_each_selected_linear_quantizes_its_own_merged_weight(monkeypatch):
    import sparkstreamer.backends.minimax_h3.qat as qat

    wrapped, lora = _tiny_h3_with_lora()
    install_h3_qat(wrapped, lora, SparkARQATConfig.from_mapping({"weight_format": "mxfp8", "activation_format": "mxfp8"}))
    calls = []
    original = qat.quantize_weight

    def counting(weight, config, dtype=None):
        calls.append(tuple(weight.shape))
        return original(weight, config, dtype)

    monkeypatch.setattr(qat, "quantize_weight", counting)
    _target(wrapped, "transformer_blocks.10.attn.to_q")(torch.randn(1, 40, 32, dtype=torch.bfloat16))
    _target(wrapped, "transformer_blocks.10.ff.net.2")(torch.randn(1, 40, 64, dtype=torch.bfloat16))
    assert calls == [(32, 32), (32, 64)]


def test_rejects_merged_or_dropout_lora():
    wrapped, lora = _tiny_h3_with_lora()
    module = _target(wrapped, "transformer_blocks.0.attn.to_q")
    module.merge()
    with pytest.raises(ValueError, match="unmerged"):
        install_h3_qat(wrapped, lora, SparkARQATConfig.from_mapping({"weight_format": "int8"}))


def test_unknown_target_name_is_an_error():
    wrapped, _ = _tiny_h3_with_lora()
    lora = SimpleNamespace(targets=("transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.nope"))
    with pytest.raises(ValueError, match="could not locate"):
        install_h3_qat(wrapped, lora, SparkARQATConfig.from_mapping({"weight_format": "int8"}))


EXAMPLES = __import__("pathlib").Path(__file__).resolve().parents[2] / "sparkstreamer" / "configs"
INT8 = {"weight_format": "int8", "activation_format": "int8"}


@pytest.fixture
def run_roots(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARKSTREAMER_RUN_ROOT", str(tmp_path / "run"))
    monkeypatch.setenv("SPARKSTREAMER_VALIDATION_ROOT", str(tmp_path / "validation"))


def _example(name):
    from sparkstreamer.config import load_config

    return load_config(EXAMPLES / name).mutable_copy()


def _contract(config):
    from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract

    return _checkpoint_contract(config=config, encoder_profile={}, silence_profile={}, base_model={}).as_dict()


@pytest.mark.parametrize(
    "name", ["causal-multi-rola-d2-fm.yaml", "causal-few-rola-d2-dmd-cd.yaml"]
)
def test_train_qat_validates_and_is_recorded_in_the_contract(run_roots, name):
    from sparkstreamer.backends.minimax_h3.config import validate_h3_config

    config = _example(name)
    config["train"].pop("qat", None)
    plain = _contract(config)
    assert "qat" not in plain["extras"]
    config["train"]["qat"] = dict(INT8)
    validate_h3_config(config)
    recorded = _contract(config)["extras"]["qat"]
    assert recorded["version"] == "h3-qat.v1"
    assert SparkARQATConfig.from_mapping(recorded["config"]) == SparkARQATConfig.from_mapping(INT8)
    config["train"]["qat"] = {"weight_format": "int8", "activation_format": "fp8_e4m3"}
    from sparkstreamer.errors import ConfigurationError

    with pytest.raises(ConfigurationError):
        validate_h3_config(config)


def test_train_qat_is_rejected_where_it_cannot_apply(run_roots):
    from sparkstreamer.backends.minimax_h3.config import validate_h3_config
    from sparkstreamer.errors import ConfigurationError

    stage0p5 = _example("stage0p5-av.yaml")
    stage0p5["train"]["qat"] = dict(INT8)
    with pytest.raises(ConfigurationError, match="Stage1/Stage2-only"):
        validate_h3_config(stage0p5)
    shared = _example("causal-few-rola-d2-dmd-cd.yaml")
    shared["train"]["crossdistill"] = {}
    shared["train"]["qat"] = dict(INT8)
    shared["train"]["fsdp"]["pcm_teacher_placement"] = "shared_base"
    with pytest.raises(ConfigurationError, match="shared_base"):
        validate_h3_config(shared)


def test_inference_qat_choices(run_roots, tmp_path):
    import json

    from sparkstreamer.backends.minimax_h3.config import validate_h3_config
    from sparkstreamer.backends.minimax_h3.qat import checkpoint_qat, inference_qat_config
    from sparkstreamer.errors import ConfigurationError

    config = _example("infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml")
    for choice in ("checkpoint", "off", False):
        config.setdefault("inference", {})["qat"] = choice
        validate_h3_config(config)
    for choice in ("yes", True, ["off"], dict(INT8)):
        config["inference"]["qat"] = choice
        with pytest.raises(ConfigurationError, match="checkpoint.*or off"):
            validate_h3_config(config)

    released = tmp_path / "released"
    released.mkdir()
    trained = tmp_path / "trained"
    trained.mkdir()
    extras = {"qat": {"version": "h3-qat.v1", "config": SparkARQATConfig.from_mapping(INT8).as_dict()}}
    (trained / "checkpoint-manifest.json").write_text(json.dumps({"contract": {"extras": extras}}))
    (trained / "adapter.pt").write_bytes(b"")
    assert checkpoint_qat(str(released)) is None
    assert checkpoint_qat(str(trained / "adapter.pt")) == SparkARQATConfig.from_mapping(INT8)
    assert inference_qat_config({"inference": {}}, str(trained)) == SparkARQATConfig.from_mapping(INT8)
    assert inference_qat_config({"inference": {"qat": "off"}}, str(trained)) is None
    assert inference_qat_config({"inference": {"qat": False}}, str(trained)) is None
    assert inference_qat_config({}, "") is None
    mxfp8 = {"weight_format": "mxfp8"}
    with pytest.raises(ValueError, match="checkpoint.*or off"):
        inference_qat_config({"inference": {"qat": mxfp8}}, str(released))
    with pytest.raises(ValueError, match="checkpoint.*or off"):
        inference_qat_config({"inference": {"qat": "mxfp8"}}, str(trained))


def test_quant_probe_records_candidates_and_returns_bf16(tmp_path, monkeypatch):
    import json

    from sparkstreamer.backends.minimax_h3.qat import SparkARQuantProbe, install_h3_quant_probe, quant_probe_from_environment

    monkeypatch.delenv("SPARKSTREAMER_H3_QAT_PROBE", raising=False)
    assert quant_probe_from_environment() is None
    spec = tmp_path / "probe.json"
    spec.write_text(json.dumps({"forwards": 2, "configs": {"w8a8": INT8, "w4": {"weight_format": "int4", "weight_group_size": 16}}}))
    monkeypatch.setenv("SPARKSTREAMER_H3_QAT_PROBE", str(spec))
    probe = quant_probe_from_environment()
    assert isinstance(probe, SparkARQuantProbe) and set(probe.configs) == {"w8a8", "w4"}

    wrapped, lora = _tiny_h3_with_lora()
    install_h3_quant_probe(wrapped, lora, probe)
    name = "transformer_blocks.4.attn.to_v"
    module = _target(wrapped, name)
    x = torch.randn(3, 32, dtype=torch.bfloat16)
    for _ in range(3):
        assert torch.equal(module(x), type(module).forward(module, x))
    records = probe.report()["layers"][name]
    assert len(records) == 2
    assert 0 < records[0]["w8a8"] < records[0]["w4"] < 1
    assert records[0]["input_crest"] >= 1 and records[0]["tokens"] == 3
    with pytest.raises(ValueError):
        install_h3_qat(wrapped, lora, SparkARQATConfig.from_mapping(INT8))


FP8 = {"weight_format": "fp8_e4m3", "activation_format": "fp8_e4m3"}
MIXED = {
    "weight_format": "mxfp8",
    "activation_format": "mxfp8",
    "overrides": {suffix: dict(FP8) for suffix in ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0")},
}


def test_overrides_resolve_per_module_and_round_trip():
    config = SparkARQATConfig.from_mapping(MIXED)
    attention = config.format_for("transformer_blocks.3.attn.to_q")
    assert (attention.weight_format, attention.weight_granularity, attention.activation_format) == (
        "fp8_e4m3",
        "channel",
        "fp8_e4m3",
    )
    assert attention.overrides == ()
    ffn = config.format_for("transformer_blocks.3.ff.net.2")
    assert (ffn.weight_format, ffn.weight_granularity, ffn.activation_format) == ("mxfp8", "block32", "mxfp8")
    assert config.format_for("ff.net.0.proj") == ffn
    assert SparkARQATConfig.from_mapping(config.as_dict()) == config
    assert config.as_dict()["overrides"]["attn.to_v"] == FP8
    assert "overrides" not in SparkARQATConfig.from_mapping(INT8).as_dict()
    grouped = SparkARQATConfig.from_mapping(
        {"weight_format": "int4", "overrides": {"ff.net.2": {"weight_group_size": 64}}}
    ).format_for("ff.net.2")
    assert (grouped.weight_granularity, grouped.weight_group_size) == ("group", 64)


@pytest.mark.parametrize(
    "overrides",
    [
        {"attn.to_q": {"skip_blocks": [1]}},
        {"attn.to_q": {}},
        {"attn.to_q": {"weight_format": "int8", "activation_format": "mxfp8"}},
        {"norm1": dict(FP8)},
        {"attn.to_q": "fp8_e4m3"},
        ["attn.to_q"],
    ],
)
def test_invalid_overrides_are_rejected(overrides):
    with pytest.raises(ValueError):
        SparkARQATConfig.from_mapping({"weight_format": "mxfp8", "overrides": overrides})


def test_override_must_name_a_selected_module():
    with pytest.raises(ValueError, match="outside"):
        SparkARQATConfig.from_mapping(
            {"weight_format": "mxfp8", "modules": ["ff.net.0.proj", "ff.net.2"], "overrides": {"attn.to_q": dict(FP8)}}
        )


def test_installed_overrides_quantize_each_module_in_its_own_format():
    wrapped, lora = _tiny_h3_with_lora()
    config = SparkARQATConfig.from_mapping(MIXED)
    controller = install_h3_qat(wrapped, lora, config)
    assert controller.formats["transformer_blocks.5.attn.to_k"].weight_format == "fp8_e4m3"
    assert controller.formats["transformer_blocks.5.ff.net.0.proj"].weight_format == "mxfp8"
    for name, x in (
        ("transformer_blocks.5.attn.to_k", torch.randn(3, 32, dtype=torch.bfloat16)),
        ("transformer_blocks.5.ff.net.0.proj", torch.randn(3, 32, dtype=torch.bfloat16)),
    ):
        module = _target(wrapped, name)
        fmt = config.format_for(name)
        merged = torch.addmm(module.base_layer.weight, module.lora_B["default"].weight, module.lora_A["default"].weight)
        expected = torch.nn.functional.linear(
            quantize_activation(x, fmt).bfloat16(), quantize_weight(merged, fmt).bfloat16()
        )
        assert torch.equal(module(x), expected)


def test_mixed_config_validates_and_is_recorded(run_roots):
    from sparkstreamer.backends.minimax_h3.config import validate_h3_config
    from sparkstreamer.errors import ConfigurationError

    config = _example("causal-multi-rola-d2-fm.yaml")
    config["train"]["qat"] = MIXED
    validate_h3_config(config)
    recorded = _contract(config)["extras"]["qat"]["config"]
    assert SparkARQATConfig.from_mapping(recorded) == SparkARQATConfig.from_mapping(MIXED)
    infer = _example("infer-causal-few-rola-d2-dmd-cd-158f-sp4.yaml")
    infer.setdefault("inference", {})["qat"] = MIXED
    with pytest.raises(ConfigurationError, match="checkpoint.*or off"):
        validate_h3_config(infer)


def test_mxfp8_blocks_share_power_of_two_scales_without_saturation():
    torch.manual_seed(5)
    weight = torch.randn(6, 96) * torch.logspace(-3, 2, 96)[None, :]
    weight[2, 32:64] = 0.0
    config = SparkARQATConfig.from_mapping({"weight_format": "mxfp8", "activation_format": "mxfp8"})
    assert config.weight_granularity == "block32"
    quantized = quantize_weight(weight, config)
    blocks = weight.reshape(6, 3, 32)
    amax = blocks.abs().amax(-1, keepdim=True)
    scale = torch.exp2(torch.ceil(torch.log2(torch.where(amax > 0, amax, torch.ones_like(amax)) / 448.0)))
    ratio = (amax / scale)[amax > 0]
    assert (ratio > 224).all() and (ratio <= 448).all()
    codes = quantized.reshape(6, 3, 32) / scale
    assert torch.equal(codes, codes.to(torch.float8_e4m3fn).float())
    assert torch.equal(quantized[2, 32:64], torch.zeros(32))
    assert torch.allclose(quantize_weight(quantized, config), quantized)
    with pytest.raises(ValueError):
        quantize_weight(torch.randn(4, 48), config)


def test_mxfp8_activation_is_per_token_and_power_of_two_equivariant():
    activations = torch.randn(4, 64)
    config = SparkARQATConfig.from_mapping({"weight_format": "mxfp8", "activation_format": "mxfp8"})
    quantized = quantize_activation(activations, config)
    assert torch.equal(quantize_activation(activations * 8.0, config), quantized * 8.0)
    assert torch.equal(quantize_activation(activations[:1], config), quantized[:1])


def test_mxfp8_config_pairs_and_overrides():
    with pytest.raises(ValueError):
        SparkARQATConfig.from_mapping({"weight_format": "mxfp8", "activation_format": "fp8_e4m3"})
    with pytest.raises(ValueError):
        SparkARQATConfig.from_mapping({"weight_format": "mxfp8", "weight_granularity": "channel"})
    mixed = SparkARQATConfig.from_mapping(
        {
            "weight_format": "int8",
            "activation_format": "int8",
            "overrides": {"attn.to_q": {"weight_format": "mxfp8", "activation_format": "mxfp8"}},
        }
    )
    attention = mixed.format_for("transformer_blocks.0.attn.to_q")
    assert (attention.weight_format, attention.weight_granularity) == ("mxfp8", "block32")


def _one_pass_weight(weight, config):
    from sparkstreamer.backends.minimax_h3 import qat

    values = weight.float()
    fmt = config.weight_format
    if fmt == "mxfp8":
        return qat._quantize_mxfp8_rows(values)
    if config.weight_granularity == "group":
        out_features, in_features = values.shape
        size = config.weight_group_size
        grouped = values.reshape(out_features, in_features // size, size)
        return qat._quantize_rows(grouped, fmt).reshape(out_features, in_features)
    return qat._quantize_rows(values, fmt)


def _one_pass_activation(values, config):
    from sparkstreamer.backends.minimax_h3 import qat

    values = values.float()
    fmt = config.activation_format
    if fmt == "mxfp8":
        return qat._quantize_mxfp8_rows(values)
    return qat._quantize_rows(values, fmt)


@pytest.mark.parametrize(
    "mapping",
    [
        {"weight_format": "int8", "activation_format": "int8"},
        {"weight_format": "int8", "weight_granularity": "group", "weight_group_size": 128},
        {"weight_format": "int4", "weight_group_size": 128, "activation_format": "fp8_e4m3"},
        {"weight_format": "fp8_e4m3", "activation_format": "fp8_e4m3"},
        {"weight_format": "mxfp8", "activation_format": "mxfp8"},
    ],
)
@pytest.mark.parametrize("chunk_elements", [1, 700, 1 << 26])
def test_row_pieces_are_bit_identical_to_one_pass(monkeypatch, mapping, chunk_elements):
    from sparkstreamer.backends.minimax_h3 import qat

    monkeypatch.setattr(qat, "_ROW_CHUNK_ELEMENTS", chunk_elements)
    config = SparkARQATConfig.from_mapping(mapping)
    torch.manual_seed(7)
    weight = (torch.randn(37, 256) * torch.logspace(-3, 1, 256)[None, :]).bfloat16()
    weight[5] = 0.0
    weight[11, :64] *= 300.0
    expected = _one_pass_weight(weight, config)
    assert torch.equal(quantize_weight(weight, config), expected)
    assert torch.equal(quantize_weight(weight, config, torch.bfloat16), expected.bfloat16())
    if config.activation_format is None:
        return
    activations = (torch.randn(3, 29, 256) * torch.logspace(-2, 2, 29)[None, :, None]).bfloat16()
    activations[1, 4] = 0.0
    activations = activations.transpose(0, 1)
    expected = _one_pass_activation(activations, config)
    assert torch.equal(quantize_activation(activations, config), expected)
    assert torch.equal(quantize_activation(activations, config, torch.bfloat16), expected.bfloat16())


def test_checkpoint_qat_expands_home_like_weight_loading(tmp_path, monkeypatch):
    import json

    from sparkstreamer.backends.minimax_h3.qat import checkpoint_qat

    monkeypatch.setenv("HOME", str(tmp_path))
    trained = tmp_path / "trained"
    trained.mkdir()
    extras = {"qat": {"version": "h3-qat.v1", "config": SparkARQATConfig.from_mapping(INT8).as_dict()}}
    (trained / "checkpoint-manifest.json").write_text(json.dumps({"contract": {"extras": extras}}))
    assert checkpoint_qat("~/trained") == SparkARQATConfig.from_mapping(INT8)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="fused quantizers and device parity need CUDA")


@cuda
def test_fused_and_device_parity(monkeypatch):
    from sparkstreamer.backends.minimax_h3 import qat

    fmt = "mxfp8"
    config = SparkARQATConfig.from_mapping({"weight_format": fmt, "activation_format": fmt})
    generator = torch.Generator().manual_seed(3)
    x = (torch.randint(1, 256, (512, 1024), generator=generator) * torch.logspace(-8, 8, 512)[:, None]).bfloat16()
    x[0] = -0.0
    x[1, :64] = 0.0
    gpu = x.cuda()
    for quantize in (quantize_weight, quantize_activation):
        fused = quantize(gpu, config, torch.bfloat16)
        monkeypatch.setenv("SPARKSTREAMER_H3_QAT_TRITON", "0")
        reference = quantize(gpu, config, torch.bfloat16)
        monkeypatch.setenv("SPARKSTREAMER_H3_QAT_TRITON", "1")
        cpu = quantize(x, config, torch.bfloat16)
        assert qat._FUSED_CHECKED[(gpu.device, fmt)]
        assert torch.equal(fused.view(torch.int16), reference.view(torch.int16))
        assert torch.equal(reference.cpu().view(torch.int16), cpu.view(torch.int16))


def test_block_sizes_are_checked_at_installation():
    wrapped, lora = _tiny_h3_with_lora()
    with pytest.raises(ValueError, match="not a multiple of 128"):
        install_h3_qat(wrapped, lora, SparkARQATConfig.from_mapping({"weight_format": "int4", "weight_group_size": 128}))


def test_a_failing_fused_kernel_falls_back_to_the_reference(monkeypatch):
    import sys
    import types

    from sparkstreamer.backends.minimax_h3 import qat

    def broken(*_args, **_kwargs):
        raise RuntimeError("no kernel for this GPU")

    fake = types.ModuleType("sparkstreamer.backends.minimax_h3.qat_triton")
    fake.mxfp8_rows = broken
    monkeypatch.setitem(sys.modules, "sparkstreamer.backends.minimax_h3.qat_triton", fake)
    monkeypatch.setattr(sys.modules["sparkstreamer.backends.minimax_h3"], "qat_triton", fake, raising=False)
    with pytest.warns(UserWarning, match="failed"):
        assert qat._fused_matches_reference(torch.device("cpu"), "mxfp8") is False
