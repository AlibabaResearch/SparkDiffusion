# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).

from __future__ import annotations

import json
import random
from collections import Counter, OrderedDict
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from sparkstreamer.backends.minimax_h3.artifacts import (
    H3_MAX_EMPTY_EPOCHS,
    H3_READER_SAMPLING_VERSION,
    SparkARArtifactBatch,
    SparkARCameraFilterError,
    SparkARPlanMultiplexer,
    SparkARPreencodedStream,
    h3_encoder_contract,
    h3_silence_profile,
    load_silence_latents,
    read_encoder_contract,
    validate_fixed_validation_rows,
)
from sparkstreamer.backends.minimax_h3.distributed import (
    contiguous_packed_bounds,
    logical_node_data_world_size,
)
from sparkstreamer.backends.minimax_h3.fsdp import finite_clip_norm
from sparkstreamer.backends.minimax_h3.inference import _finite_generation_metrics
from sparkstreamer.backends.minimax_h3.lora import SparkARLoRARuntime
from sparkstreamer.backends.minimax_h3.preencode_runner import (
    H3_COMPLETE_PATH,
    H3_ENCODER_CONTRACT_PATH,
    H3_INDEX_PATH,
    H3_SILENCE_PATH,
    _published_rows,
)
from sparkstreamer.backends.minimax_h3.raw_data import normalize_raw_source_windows
from sparkstreamer.backends.minimax_h3.runtime import (
    _assert_encoder_silence_identity,
    _base_model_load_receipt,
    _base_model_profile,
    _checkpoint_contract,
    _load_lora_checkpoint,
    _publish_h3_validation_complete,
    _validation_schedule,
)
from sparkstreamer.data import CanonicalSampler, IndexRow, ReaderIdentity, SamplingConfig
from sparkstreamer.data.sampling import SamplePlan
from sparkstreamer.errors import BackendContractError, DataContractError
from sparkstreamer.runtime import Topology


def test_h3_finite_generation_metrics_are_explicit() -> None:
    torch = pytest.importorskip("torch")
    metrics = _finite_generation_metrics(
        latents=torch.tensor([0.0, 1.0]),
        decoded=torch.tensor([0.25, 0.75]),
        reference_decoded=torch.tensor([0.0, 1.0]),
    )
    assert metrics["finite_fraction"] == 1.0
    assert metrics["latent_finite_fraction"] == 1.0
    assert metrics["decoded_finite_fraction"] == 1.0
    assert metrics["reference_decoded_finite_fraction"] == 1.0


def test_generic_h3_raw_rows_use_the_first_contiguous_window() -> None:
    row = IndexRow.from_mapping(
        0,
        {
            "sample_id": "sample",
            "key": "sample",
            "shard": "raw/sample.tar",
            "num_frames": 200,
        },
    )
    normalized = normalize_raw_source_windows((row,))[0]
    assert normalized.values["start_frame"] == 0
    assert normalized.values["source_frame_indices"] == list(range(158))


@pytest.mark.parametrize("field", ("latents", "decoded", "reference_decoded"))
def test_h3_finite_generation_metrics_reject_nonfinite(field: str) -> None:
    torch = pytest.importorskip("torch")
    values = {
        "latents": torch.tensor([0.0]),
        "decoded": torch.tensor([0.0]),
        "reference_decoded": torch.tensor([0.0]),
    }
    values[field] = torch.tensor([float("inf")])
    with pytest.raises(RuntimeError, match="contains NaN or Inf"):
        _finite_generation_metrics(**values)


@pytest.mark.parametrize(
    ("weight_source", "sidecar_name"),
    (("live", "adapter_model.safetensors"), ("ema", "adapter_model_ema.safetensors")),
)
def test_h3_loader_selects_role_sidecar_and_returns_inventory(
    tmp_path, weight_source: str, sidecar_name: str
) -> None:
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    values = {"block.lora_A.weight": torch.arange(4, dtype=torch.float32).reshape(2, 2)}
    save_file(values, str(tmp_path / sidecar_name))
    (tmp_path / "model.pt").touch()

    class LoRA:
        loaded = None

        def load_state_dict(self, state, *, broadcast):
            self.loaded = (state, broadcast)

    lora = LoRA()
    identity = _load_lora_checkpoint(str(tmp_path / "model.pt"), lora, weight_source=weight_source)
    assert identity.startswith(f"inventory:file={sidecar_name}:bytes=")
    assert identity.endswith(f":role={weight_source}")
    assert "digest" not in identity
    assert lora.loaded is not None
    assert torch.equal(lora.loaded[0]["block.lora_A.weight"], values["block.lora_A.weight"])
    assert lora.loaded[1] is False


def test_h3_loader_does_not_reopen_loaded_sidecar_for_identity(tmp_path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")
    values = {"block.lora_A.weight": torch.arange(4, dtype=torch.float32).reshape(2, 2)}
    sidecar = tmp_path / "adapter_model.safetensors"
    sidecar.write_bytes(b"loaded-by-test-double")

    calls = []
    monkeypatch.setattr(
        safetensors_torch,
        "load_file",
        lambda path, *, device: calls.append((path, device)) or values,
    )
    real_open = Path.open

    def guarded_open(path, *args, **kwargs):
        if path == sidecar:
            raise AssertionError("loaded LoRA payload was reopened")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)

    class LoRA:
        def load_state_dict(self, state, *, broadcast):
            assert state is values
            assert broadcast is False

    identity = _load_lora_checkpoint(str(tmp_path), LoRA(), weight_source="live")
    assert calls == [(str(sidecar), "cpu")]
    assert identity == (
        f"inventory:file=adapter_model.safetensors:bytes={len(b'loaded-by-test-double')}:role=live"
    )


def test_h3_loader_requires_explicit_weight_source(tmp_path) -> None:
    with pytest.raises(BackendContractError, match="weight_source must be live or ema"):
        _load_lora_checkpoint(str(tmp_path / "model.pt"), object(), weight_source="")


@pytest.mark.parametrize("stage", ["stage0p5", "stage1"])
def test_h3_stage0p5_inference_loads_published_ema_and_checks_stage(tmp_path, stage) -> None:
    torch = pytest.importorskip("torch")
    from sparkstreamer.checkpoint import CheckpointTransaction

    values = {"block.lora_A.weight": torch.full((2, 2), 1.2345)}
    parameter = torch.zeros(2, 2, dtype=torch.bfloat16)
    lora = SimpleNamespace(parameter_by_key={"block.lora_A.weight": parameter})
    contract = _checkpoint_contract(
        encoder_profile={"pixel_frames": 158, "height": 768, "width": 1344},
        silence_profile={},
        base_model={},
        config={"train": {"stage": stage}},
    )
    root = tmp_path / "model"
    with CheckpointTransaction(root) as transaction:
        torch.save(
            {"schema": "sparkstreamer.minimax-h3-ema.v1", "shadow": values},
            transaction.path / "ema.pt",
        )
        transaction.commit(
            step=10500, contract=contract, required_components=["ema.pt"], metadata={}
        )
    if stage == "stage1":
        with pytest.raises(BackendContractError, match="contract"):
            _load_lora_checkpoint(str(root), lora, weight_source="ema")
        assert torch.count_nonzero(parameter) == 0
    else:
        identity = _load_lora_checkpoint(str(root), lora, weight_source="ema")
        assert identity.startswith("stage0p5:ema:version=h3-initialization-content.v1:sha256=")
        assert int(identity.rsplit("step=", 1)[1]) == 10500
        assert torch.equal(parameter, values["block.lora_A.weight"].to(torch.bfloat16))


def test_h3_base_identity_is_readable_and_path_independent() -> None:
    first = {
        "checkpoint_path": "/models/first/MiniMax-H3",
        "architecture": "minimax-h3-33b",
        "transformer_subfolder": "transformer",
        "revision": "release-2026-08",
    }
    second = {**first, "checkpoint_path": "/another/mount/MiniMax-H3"}
    assert _base_model_profile(first) == _base_model_profile(second)
    rendered = json.dumps(_base_model_profile(first), sort_keys=True)
    assert "checkpoint_path" not in rendered
    assert "digest" not in rendered
    assert "minimax-h3-33b" in rendered
    assert "release-2026-08" in rendered


def test_h3_base_load_receipt_records_strict_inventory_without_a_digest() -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(
        OrderedDict(
            (
                ("bf16", torch.nn.Linear(2, 3, dtype=torch.bfloat16)),
                ("fp32", torch.nn.Linear(3, 1, dtype=torch.float32)),
            )
        )
    )
    receipt = _base_model_load_receipt(
        {
            "checkpoint_path": "/models/MiniMax-H3",
            "architecture": "minimax-h3-33b",
            "transformer_subfolder": "transformer",
        },
        model,
    )
    assert receipt["strict_state_load"] == {
        "missing_keys": 0,
        "unexpected_keys": 0,
        "mismatched_shapes": 0,
        "load_errors": 0,
    }
    assert receipt["parameter_inventory"]["tensors"] == 4
    assert set(receipt["parameter_inventory"]["dtypes"]) == {"bfloat16", "float32"}
    assert "digest" not in json.dumps(receipt)
    assert "/models" not in json.dumps(receipt)


def test_h3_checkpoint_contract_keeps_structured_resume_semantics() -> None:
    encoder = h3_encoder_contract(encoder_identity="official-minimax-h3-codec").as_dict()
    silence = h3_silence_profile()
    base = {
        "schema": "sparkstreamer.minimax-h3-base-load.v1",
        "profile": _base_model_profile({"architecture": "minimax-h3-33b"}),
        "strict_state_load": {
            "missing_keys": 0,
            "unexpected_keys": 0,
            "mismatched_shapes": 0,
            "load_errors": 0,
        },
        "parameter_inventory": {
            "tensors": 1,
            "parameters": 2,
            "dtypes": {"bfloat16": {"tensors": 1, "parameters": 2}},
        },
    }
    contract = _checkpoint_contract(
        encoder_profile=encoder,
        silence_profile=silence,
        base_model=base,
    )
    assert contract.extras["encoder_profile"] == json.loads(json.dumps(encoder))
    assert contract.extras["silence_profile"] == silence
    assert contract.extras["base_model"] == base
    assert not any("digest" in key for key in contract.extras)


def _unit_lora_runtime() -> SparkARLoRARuntime:
    torch = pytest.importorskip("torch")
    parameters = OrderedDict(
        (("block.lora_A.weight", torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))),)
    )
    return SparkARLoRARuntime(
        model=object(),
        targets=("block",),
        parameter_by_key=parameters,
        peft_config=object(),
        peft_module=SimpleNamespace(__version__="unit-test"),
        base_identity={"profile": "minimax-h3-33b"},
        rank=384,
        alpha=384,
    )


def test_h3_lora_metadata_keeps_explicit_state_without_target_digest() -> None:
    metadata = _unit_lora_runtime().metadata()
    assert metadata["target_modules"] == ["block"]
    assert metadata["state_keys"] == ["block.lora_A.weight"]
    assert metadata["state_shapes"] == {"block.lora_A.weight": [2, 2]}
    assert metadata["state_dtypes"] == {"block.lora_A.weight": "bfloat16"}
    assert "target_modules_digest" not in metadata


def test_h3_lora_state_load_is_strict_for_keys_shapes_and_dtypes() -> None:
    torch = pytest.importorskip("torch")
    runtime = _unit_lora_runtime()
    key = "block.lora_A.weight"
    runtime.load_state_dict({key: torch.ones(2, 2, dtype=torch.bfloat16)}, broadcast=False)
    assert torch.equal(runtime.parameter_by_key[key], torch.ones(2, 2, dtype=torch.bfloat16))
    with pytest.raises(BackendContractError, match="keys differ"):
        runtime.load_state_dict({"other": torch.ones(2, 2)}, broadcast=False)
    with pytest.raises(BackendContractError, match="shape differs"):
        runtime.load_state_dict({key: torch.ones(1, 2, dtype=torch.bfloat16)}, broadcast=False)
    with pytest.raises(BackendContractError, match="dtype differs"):
        runtime.load_state_dict({key: torch.ones(2, 2, dtype=torch.float32)}, broadcast=False)


def test_h3_silence_loader_validates_key_shape_dtype_and_finite_values(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    path = tmp_path / "silence.safetensors"
    save_file(
        {
            "silence_153f": torch.zeros((2, 32, 255), dtype=torch.bfloat16),
            "silence_158f": torch.zeros((2, 32, 263), dtype=torch.bfloat16),
        },
        str(path),
    )
    value, profile = load_silence_latents(path)
    assert tuple(value.shape) == (2, 32, 263)
    assert profile == h3_silence_profile()
    invalid = torch.zeros((2, 32, 263), dtype=torch.bfloat16)
    invalid[0, 0, 0] = float("inf")
    save_file({"silence_158f": invalid}, str(tmp_path / "nonfinite.safetensors"))
    with pytest.raises(DataContractError, match="non-finite"):
        load_silence_latents(tmp_path / "nonfinite.safetensors")


def _plan_rows(repeats=(1, 1, 1)) -> tuple[IndexRow, ...]:
    return tuple(
        IndexRow.from_mapping(
            ordinal,
            {
                "sample_id": f"sample-{ordinal}",
                "key": f"sample-{ordinal}",
                "shard": "shards/a.tar",
                "num_frames": 180,
                "start_frame": 0,
                "epoch_repeats": repeat,
                "h3_preencoded_member": f"samples/{ordinal}.safetensors",
            },
        )
        for ordinal, repeat in enumerate(repeats)
    )


def _build_plan(rows=None, *, workers=2, topology=None, mode="node_shard", random_start=False):
    return SparkARPlanMultiplexer(
        _plan_rows() if rows is None else rows,
        SamplingConfig(
            seed=42,
            pixel_frames=158,
            random_start=random_start,
            fixed_start_from_index=not random_start,
            shuffle_buffer=4,
            partition_mode=mode,
        ),
        topology or Topology(1, 0, 1, 0),
        num_workers=workers,
        state_schema="sparkstreamer.minimax-h3-reader.v4",
    )


def _fake_stream(*, rows=None, workers=4, fixed=False):
    stream = object.__new__(SparkARPreencodedStream)
    stream.fixed_validation = fixed
    stream.fixed_validation_sample_count = 16 if fixed else 0
    stream.fixed_validation_noise_seed = 100
    stream.fixed_validation_successes = 0
    stream.topology = Topology(1, 0, 1, 0)
    stream.plan = _build_plan(_plan_rows((1,) * 8) if rows is None else rows, workers=workers)
    stream.rows = stream.plan.rows
    stream.encoder_profile = h3_encoder_contract(encoder_identity="unit-test").as_dict()
    return stream


def _empty_batch(sample_id="selected"):
    return SparkARArtifactBatch(
        sample_id=sample_id,
        start_frame=0,
        plan_fingerprint="plan",
        target_latents=None,
        anchor_latents=None,
        prompt_embeds=None,
        text_token_tags=None,
        source_frame_indices=None,
        camera_viewmats=None,
        camera_K=None,
        source_fps=None,
    )


def _outcomes_reader(stream, outcomes, workers):
    def read_artifact(row, plan):
        workers.append(plan.worker_id)
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    stream.read_artifact = read_artifact


def test_training_stream_skips_camera_filter_rejections() -> None:
    stream = _fake_stream()
    selected = object()
    workers = []
    _outcomes_reader(stream, iter((SparkARCameraFilterError("filtered"), selected)), workers)
    assert stream.next() is selected
    assert workers == [0, 1]
    assert stream.plan.next_worker == 2
    assert stream.plan.epoch_filter_stats == {"accepted": 1, "rejected": 1}


def test_training_stream_rotates_after_each_rejected_candidate() -> None:
    stream = _fake_stream()
    stream.plan.next_worker = 2
    selected = object()
    workers = []
    _outcomes_reader(
        stream,
        iter(
            (SparkARCameraFilterError("filtered once"), SparkARCameraFilterError("filtered twice"), selected)
        ),
        workers,
    )
    assert stream.next() is selected
    assert workers == [2, 3, 0]
    assert stream.plan.next_worker == 1


def test_training_stream_does_not_rotate_after_a_hard_failure() -> None:
    stream = _fake_stream()
    stream.plan.next_worker = 1
    workers = []
    _outcomes_reader(stream, iter((DataContractError("broken artifact"), object())), workers)
    with pytest.raises(DataContractError, match="broken artifact"):
        stream.next()
    assert workers == [1]
    assert stream.plan.next_worker == 1
    assert stream.plan.workers[1].cursor == 1
    assert stream.plan.epoch_filter_stats == {"accepted": 0, "rejected": 0}


def test_camera_rejection_does_not_hide_another_workers_artifact_error() -> None:
    stream = _fake_stream(rows=_plan_rows(), workers=2)
    visited = []
    _outcomes_reader(
        stream,
        iter((SparkARCameraFilterError("filtered"), DataContractError("corrupt tensor"), object())),
        visited,
    )
    with pytest.raises(DataContractError, match="corrupt tensor"):
        stream.next()
    assert visited == [0, 1]
    assert stream.plan.epoch_filter_stats == {"accepted": 0, "rejected": 1}


def test_fixed_h3_validation_skips_camera_rejections_before_assigning_a_slot() -> None:
    stream = _fake_stream(rows=_plan_rows((1, 1)), workers=1, fixed=True)
    stream.topology = SimpleNamespace(dp_world_size=8, dp_rank=3)
    selected = _empty_batch()
    _outcomes_reader(stream, iter((SparkARCameraFilterError("filtered"), selected, selected)), [])
    first = stream.next()
    state = stream.state_dict()
    resumed = _fake_stream(rows=_plan_rows((1, 1)), workers=1, fixed=True)
    resumed.topology = stream.topology
    resumed.load_state_dict(state)
    _outcomes_reader(resumed, iter((selected,)), [])
    second = stream.next()
    replayed = resumed.next()
    assert (first.validation_slot, first.validation_noise_seed) == (3, 103)
    assert (second.validation_slot, second.validation_noise_seed) == (11, 111)
    assert replayed == second


def test_fixed_h3_validation_selects_seeded_recipe_rows_and_reindexes_them() -> None:
    rows = tuple(
        IndexRow.from_mapping(
            slot,
            {
                "sample_id": f"sample-{slot}",
                "key": f"sample-{slot}",
                "shard": f"shards/{slot}.tar",
                "shard_size": 1,
                "start_frame": slot,
            },
        )
        for slot in range(8)
    )
    selected = validate_fixed_validation_rows(
        rows,
        logical_world_size=2,
        sample_count=4,
        selection_seed=42,
        noise_seed=100,
    )
    repeated = validate_fixed_validation_rows(
        rows,
        logical_world_size=2,
        sample_count=4,
        selection_seed=42,
        noise_seed=100,
    )
    assert [row.sample_id for row in selected] == [row.sample_id for row in repeated]
    assert len(selected) == 8
    assert [row.ordinal for row in selected] == list(range(8))
    assert all("validation_slot" not in row.values for row in selected)
    assert all("validation_noise_seed" not in row.values for row in selected)
    with pytest.raises(DataContractError, match="fewer rows"):
        validate_fixed_validation_rows(rows[:1], logical_world_size=2)
    with pytest.raises(DataContractError, match="complete logical-DP waves"):
        validate_fixed_validation_rows(rows, logical_world_size=2, sample_count=3)


def test_h3_validation_schedule_maps_sixteen_samples_to_two_sp2_waves() -> None:
    topology = Topology(16, 0, 8, 0, sp_size=2)
    assert _validation_schedule({"sample_count": 16}, topology) == (16, 2)
    with pytest.raises(BackendContractError, match="complete logical-DP waves"):
        _validation_schedule({"sample_count": 15}, topology)


def test_h3_validation_complete_requires_all_sixteen_unique_slots(tmp_path) -> None:
    destination = tmp_path / "validation" / "step_000020_live"
    compare = destination / "compare"
    manifests = destination / "manifests"
    compare.mkdir(parents=True)
    manifests.mkdir()
    for slot in range(16):
        (compare / f"rank{slot:03d}_round{slot // 8:02d}_dp{slot % 8:03d}.mp4").write_bytes(b"mp4")
        (manifests / f"rank_{slot:03d}.json").write_text(
            json.dumps({"logical_validation_rank": slot}),
            encoding="utf-8",
        )
    (compare / "rank015_round01_dp007.mp4").unlink()
    with pytest.raises(BackendContractError, match="output count differs"):
        _publish_h3_validation_complete(
            destination,
            step=20,
            pass_name="live",
            expected_local_slots=tuple(range(16)),
            global_slots=16,
        )
    (compare / "rank015_round01_dp007.mp4").write_bytes(b"mp4")
    _publish_h3_validation_complete(
        destination,
        step=20,
        pass_name="live",
        expected_local_slots=tuple(range(16)),
        global_slots=16,
    )
    complete = json.loads((destination / "COMPLETE.json").read_text(encoding="utf-8"))
    assert complete["local_slots"] == 16
    assert complete["global_slots"] == 16


def test_h3_validation_complete_accepts_one_nodes_eight_of_sixteen_slots(tmp_path) -> None:
    destination = tmp_path / "validation" / "step_000050_live"
    compare = destination / "compare"
    manifests = destination / "manifests"
    compare.mkdir(parents=True)
    manifests.mkdir()
    local_slots = (0, 1, 2, 3, 8, 9, 10, 11)
    for slot in local_slots:
        (compare / f"rank{slot:03d}.mp4").write_bytes(b"mp4")
        (manifests / f"rank_{slot:03d}.json").write_text(
            json.dumps({"logical_validation_rank": slot}),
            encoding="utf-8",
        )
    _publish_h3_validation_complete(
        destination,
        step=50,
        pass_name="live",
        expected_local_slots=local_slots,
        global_slots=16,
    )
    complete = json.loads((destination / "COMPLETE.json").read_text(encoding="utf-8"))
    assert complete["local_slots"] == 8
    assert complete["global_slots"] == 16


def test_sp2_bounds_are_contiguous_and_cover_uneven_packed_rows() -> None:
    assert contiguous_packed_bounds(11, sp_size=2, sp_rank=0) == (0, 6)
    assert contiguous_packed_bounds(11, sp_size=2, sp_rank=1) == (6, 11)
    assert logical_node_data_world_size(world_size=256, local_world_size=8, sp_size=2) == 4
    with pytest.raises(ValueError, match="divisible"):
        logical_node_data_world_size(world_size=16, local_world_size=7, sp_size=2)


def test_replicated_lora_norm_is_overflow_safe_and_clips_in_place() -> None:
    torch = pytest.importorskip("torch")
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    parameter.grad = torch.tensor((3.0e19, 4.0e19), dtype=torch.bfloat16)
    finite, norm = finite_clip_norm((parameter,), 1.0)
    assert finite
    assert norm == pytest.approx(5.0e19, rel=0.01)
    clipped = torch.linalg.vector_norm(parameter.grad.float()).item()
    assert clipped == pytest.approx(1.0, rel=0.01)


def test_worker_plan_multiplexer_is_round_robin_and_exactly_resumable() -> None:
    rows = tuple(
        IndexRow.from_mapping(
            ordinal,
            {
                "sample_id": f"sample-{ordinal}",
                "key": f"sample-{ordinal}",
                "shard": f"shards/{ordinal:03d}.tar",
                "num_frames": 158,
                "start_frame": 0,
            },
        )
        for ordinal in range(16)
    )
    sampling = SamplingConfig(
        seed=42,
        pixel_frames=158,
        random_start=False,
        fixed_start_from_index=True,
        shuffle_buffer=4,
        partition_mode="node_shard",
    )

    def build() -> SparkARPlanMultiplexer:
        return SparkARPlanMultiplexer(
            rows,
            sampling,
            Topology(1, 0, 1, 0),
            num_workers=4,
            state_schema="test.h3-workers.v1",
        )

    first = build()
    prefix = [first.next_plan() for _ in range(5)]
    assert [plan.worker_id for plan in prefix] == [0, 1, 2, 3, 0]
    profile = {"schema": "test.h3-encoder.v1", "format": "h3.158f.v1"}
    state = first.state_dict(encoder_profile=profile)
    expected = [first.next_plan().sample_id for _ in range(12)]
    resumed = build()
    resumed.load_state_dict(state, encoder_profile=profile)
    assert [resumed.next_plan().sample_id for _ in range(12)] == expected
    with pytest.raises(DataContractError, match="encoder profile changed"):
        build().load_state_dict(state, encoder_profile={**profile, "format": "h3.other"})


@pytest.mark.parametrize("mode", ("global_occurrence", "node_shard"))
def test_worker_epochs_are_fair_and_never_rewind_one_worker_early(mode) -> None:
    plan = _build_plan(mode=mode)
    emitted = [plan.next_plan() for _ in range(60)]
    assert Counter(item.sample_id for item in emitted) == {
        "sample-0": 20, "sample-1": 20, "sample-2": 20
    }
    for epoch in range(20):
        wave = emitted[epoch * 3 : (epoch + 1) * 3]
        assert {item.epoch for item in wave} == {epoch}
        assert [item.worker_id for item in wave] == [0, 1, 0]
    assert {worker.epoch for worker in plan.workers} == {19}


@pytest.mark.parametrize("mode", ("global_occurrence", "node_shard"))
def test_worker_epochs_preserve_virtual_occurrence_repeats(mode) -> None:
    plan = _build_plan(_plan_rows((1, 2, 3)), workers=4, mode=mode)
    emitted = [plan.next_plan() for _ in range(60)]
    assert Counter(item.sample_id for item in emitted) == {
        "sample-0": 10, "sample-1": 20, "sample-2": 30
    }
    for epoch in range(10):
        wave = emitted[epoch * 6 : (epoch + 1) * 6]
        assert len({(item.row_ordinal, item.repeat_ordinal) for item in wave}) == 6
        assert {item.epoch for item in wave} == {epoch}
        assert [item.worker_id for item in wave] == [0, 1, 2, 3, 0, 1]


@pytest.mark.parametrize("mode", ("global_occurrence", "node_shard"))
def test_empty_workers_are_allowed_and_skipped(mode) -> None:
    plan = _build_plan(_plan_rows((1,)), workers=4, mode=mode)
    assert [len(worker.plans) for worker in plan.workers] == [1, 0, 0, 0]
    emitted = [plan.next_plan() for _ in range(4)]
    assert [item.worker_id for item in emitted] == [0] * 4
    assert [item.epoch for item in emitted] == list(range(4))
    state = plan.state_dict(encoder_profile={})
    resumed = _build_plan(_plan_rows((1,)), workers=4, mode=mode)
    resumed.validate_state_dict(state, encoder_profile={})
    resumed.load_state_dict(state, encoder_profile={})
    assert resumed.next_plan() == plan.next_plan()


def test_node_shard_empty_epoch_skips_to_the_next_owned_epoch() -> None:
    topology = Topology(2, 0, 1, 0)
    identity = ReaderIdentity.from_topology(topology, num_workers=4)
    for number in range(100):
        row = IndexRow.from_mapping(
            0, {**_plan_rows((1,))[0].values, "shard": f"shards/{number}.tar"}
        )
        probe = _build_plan((row,), workers=4, topology=topology)
        sampler = CanonicalSampler((row,), probe.sampling, identity)
        if not sampler.node_shard_groups(0) and sampler.node_shard_groups(1):
            break
    else:
        pytest.fail("fixture needs an epoch-0 empty, epoch-1 owned shard")
    assert all(not worker.plans for worker in probe.workers)
    emitted = probe.next_plan()
    assert (emitted.epoch, emitted.worker_id) == (1, 0)
    assert probe.empty_epochs == 0


def test_all_empty_epochs_fail_after_at_most_64_skips(monkeypatch) -> None:
    monkeypatch.setattr(CanonicalSampler, "node_shard_groups", lambda self, epoch: ())
    plan = _build_plan(workers=4)
    with pytest.raises(DataContractError, match="skipping 64 empty epochs.*topology"):
        plan.next_plan()
    assert H3_MAX_EMPTY_EPOCHS == 64
    assert plan.epoch == plan.empty_epochs == 64
    state = plan.state_dict(encoder_profile={})
    resumed = _build_plan(workers=4)
    resumed.load_state_dict(state, encoder_profile={})
    with pytest.raises(DataContractError, match="skipping 64 empty epochs"):
        resumed.next_plan()
    assert resumed.state_dict(encoder_profile={}) == state


def test_exactly_64_empty_epochs_can_precede_a_nonempty_epoch(monkeypatch) -> None:
    original = CanonicalSampler.node_shard_groups
    monkeypatch.setattr(
        CanonicalSampler, "node_shard_groups",
        lambda self, epoch: () if epoch < 64 else original(self, epoch),
    )
    plan = _build_plan(workers=4)
    assert plan.next_plan().epoch == 64
    assert plan.empty_epochs == 0


@pytest.mark.parametrize("changes", ({"num_frames": 1}, {"start_frame": -1}, {"fps": "bad"}))
def test_empty_ownership_does_not_swallow_malformed_plan_errors(monkeypatch, changes) -> None:
    original = CanonicalSampler.node_shard_groups
    monkeypatch.setattr(
        CanonicalSampler, "node_shard_groups",
        lambda self, epoch: () if epoch == 0 else original(self, epoch),
    )
    row = IndexRow.from_mapping(0, {**_plan_rows((1,))[0].values, **changes})
    plan = _build_plan((row,), workers=4)
    before = plan.state_dict(encoder_profile={})
    with pytest.raises(DataContractError, match="sample sample-0"):
        plan.next_plan()
    assert plan.state_dict(encoder_profile={}) == before


@pytest.mark.parametrize("mode", ("global_occurrence", "node_shard"))
@pytest.mark.parametrize("random_start", (False, True))
def test_worker_epoch_rng_progression_matches_canonical_sampler(mode, random_start) -> None:
    rows = _plan_rows((1, 2, 4))
    plan = _build_plan(rows, workers=3, mode=mode, random_start=random_start)
    samplers = [CanonicalSampler(rows, plan.sampling, worker.identity) for worker in plan.workers]
    for epoch in range(4):
        expected = [tuple(sampler.iter_epoch(epoch)) for sampler in samplers]
        emitted = [plan.next_plan() for _ in range(7)]
        for worker_id in range(3):
            actual = tuple(item for item in emitted if item.worker_id == worker_id)
            assert actual == expected[worker_id]
    state = plan.state_dict(encoder_profile={})
    resumed = _build_plan(rows, workers=3, mode=mode, random_start=random_start)
    resumed.load_state_dict(state, encoder_profile={})
    assert [resumed.next_plan() for _ in range(21)] == [plan.next_plan() for _ in range(21)]


@pytest.mark.parametrize("bad_workers", ({0}, {1}, {0, 1}))
def test_camera_bad_workers_do_not_starve_healthy_workers_and_all_bad_fail(bad_workers) -> None:
    stream = _fake_stream(rows=_plan_rows(), workers=2)
    visited = []

    def read_artifact(row, plan):
        visited.append(plan)
        if plan.worker_id in bad_workers:
            raise SparkARCameraFilterError("filtered")
        return row.sample_id

    stream.read_artifact = read_artifact
    if len(bad_workers) == 2:
        with pytest.raises(SparkARCameraFilterError, match="nonempty logical epoch 0.*3 rejected"):
            stream.next()
        assert len(visited) == 3
        before = stream.state_dict()
        with pytest.raises(SparkARCameraFilterError, match="no camera-safe candidate"):
            stream.next()
        assert stream.state_dict() == before
    else:
        accepted = [stream.next() for _ in range(20)]
        assert all(
            item.worker_id not in bad_workers for item in visited if item.sample_id in accepted
        )
        assert max(item.epoch for item in visited) < 20
        for epoch in range(max(item.epoch for item in visited)):
            wave = [item for item in visited if item.epoch == epoch]
            assert Counter(item.sample_id for item in wave) == Counter(
                row.sample_id for row in stream.rows
            )


def test_camera_epoch_filter_stats_survive_next_calls_and_exact_resume() -> None:
    def build():
        stream = _fake_stream(rows=_plan_rows(), workers=2)
        def read_artifact(row, plan):
            if plan.epoch > 0 or plan.worker_id == 1:
                raise SparkARCameraFilterError("filtered")
            return row.sample_id
        stream.read_artifact = read_artifact
        return stream

    original = build()
    assert {original.next(), original.next()} == {"sample-0", "sample-2"}
    state = original.state_dict()
    assert state["epoch_filter_stats"] == {"accepted": 2, "rejected": 1}
    assert state["sampling_version"] == H3_READER_SAMPLING_VERSION
    resumed = build()
    before = resumed.state_dict()
    python_rng = random.getstate()
    resumed.validate_state_dict(state)
    assert resumed.state_dict() == before
    assert random.getstate() == python_rng
    resumed.load_state_dict(state)
    for stream in (original, resumed):
        with pytest.raises(SparkARCameraFilterError, match="nonempty logical epoch 1.*3 rejected"):
            stream.next()
    assert resumed.state_dict() == original.state_dict()
    assert resumed.state_dict()["epoch_filter_stats"] == {"accepted": 0, "rejected": 3}


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("schema",), "sparkstreamer.minimax-h3-reader.v3"),
        (("sampling_version",), "legacy"),
        (("reader_identity_digest",), "0" * 64),
        (("encoder_profile",), {}),
        (("num_workers",), 3),
        (("epoch",), -1),
        (("workers",), []),
        (("workers", 0, "worker_id"), 1),
        (("workers", 0, "epoch"), 0),
        (("workers", 0, "cursor"), 999),
        (("workers", 0, "cursor"), 0.5),
        (("workers", 0, "plan_fingerprint"), "wrong"),
        (("next_worker",), 2),
        (("next_worker",), True),
        (("plan_fingerprint",), "wrong"),
        (("empty_epochs",), 65),
        (("epoch_filter_stats",), {}),
        (("epoch_filter_stats", "accepted"), -1),
        (("epoch_filter_stats", "rejected"), 999),
        (("fixed_validation_successes",), 1),
    ],
)
def test_reader_state_preflight_and_failed_load_are_nonmutating(path, value) -> None:
    source = _fake_stream(rows=_plan_rows(), workers=2)
    source.read_artifact = lambda row, plan: row.sample_id
    for _ in range(5):
        source.next()
    state = deepcopy(source.state_dict())
    target = state
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    reader = _fake_stream(rows=_plan_rows(), workers=2)
    before = reader.state_dict()
    worker_objects = tuple(reader.plan.workers)
    for method in (reader.validate_state_dict, reader.load_state_dict):
        with pytest.raises(DataContractError):
            method(state)
        assert reader.state_dict() == before
        assert all(a is b for a, b in zip(reader.plan.workers, worker_objects, strict=True))


@pytest.mark.parametrize(
    "field",
    ("sampling_version", "reader_identity_digest", "epoch_filter_stats", "fixed_validation_successes"),
)
def test_reader_exact_resume_requires_new_state_fields(field) -> None:
    reader = _fake_stream(workers=2)
    state = reader.state_dict()
    del state[field]
    with pytest.raises(DataContractError):
        reader.validate_state_dict(state)


def test_published_asset_layout_and_sampler_controls_are_explicit() -> None:
    indices = list(range(100, 258))
    receipt = SimpleNamespace(
        rows=(
            {
                "sample_id": "sample-a",
                "key": "sample-a",
                "source_sample_id": "source-a",
                "shard": "shards/rank-00000-part-000000.tar",
                "start_frame": 100,
                "source_frame_indices": indices,
                "encoder_contract_digest": "e" * 64,
                "members": {
                    "tensors.safetensors": "samples/a/tensors.safetensors",
                    "manifest.json": "samples/a/manifest.json",
                },
                "provenance_member": "samples/a/provenance.json",
                "metadata": {
                    "source_fps": 29.97,
                    "source_num_frames": 300,
                    "source_epoch_repeats": 3,
                    "member_digest": {
                        "tensors.safetensors": "a" * 64,
                        "manifest.json": "b" * 64,
                    },
                },
            },
        )
    )
    rows = _published_rows([receipt])
    assert rows[0]["num_frames"] == 300
    assert rows[0]["epoch_repeats"] == 3
    assert rows[0]["fps"] == pytest.approx(29.97)
    assert "source_num_frames" not in rows[0]["metadata"]
    assert "source_epoch_repeats" not in rows[0]["metadata"]
    assert not any("validation" in key for key in rows[0])
    assert rows[0]["tensor_digest"] == "a" * 64
    assert rows[0]["manifest_digest"] == "b" * 64
    assert len(rows[0]["provenance_digest"]) == 64
    assert "latent_recipe_sample_id" not in rows[0]
    assert (
        H3_ENCODER_CONTRACT_PATH,
        H3_SILENCE_PATH,
        H3_INDEX_PATH,
        H3_COMPLETE_PATH,
    ) == (
        "encoder-contract.json",
        "silence/h3-silence-158f.safetensors",
        "index.jsonl",
        "COMPLETE.json",
    )
    broken = SimpleNamespace(rows=({**receipt.rows[0], "source_frame_indices": indices[:-1]},))
    with pytest.raises(DataContractError, match="158 contiguous"):
        _published_rows([broken])


def test_preencoded_reader_replays_finalized_index_without_num_frames_or_indices(
    tmp_path,
) -> None:
    contract = h3_encoder_contract(encoder_identity="unit-test")
    contract_path = tmp_path / "encoder-contract.json"
    contract_path.write_text(json.dumps(contract.as_dict()), encoding="utf-8")
    index_path = tmp_path / "index.jsonl"
    source_indices = list(range(7, 165))
    index_path.write_text(
        json.dumps(
            {
                "sample_id": "sample-a",
                "key": "sample-a",
                "shard": "shards/a.tar",
                "start_frame": 7,
                "members": {"tensors.safetensors": "samples/a/tensors.safetensors"},
                "encoder_contract_digest": contract.digest,
                "metadata": {"source_fps": 24.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    stream = SparkARPreencodedStream(
        root=str(tmp_path),
        index=str(index_path),
        topology=Topology(2, 0, 2, 0, sp_size=2),
        seed=42,
        encoder_contract_path=str(contract_path),
        shuffle_buffer=1,
    )
    try:
        assert stream.rows[0].values["num_frames"] == 165
        assert stream.rows[0].values["fps"] == 24.0
        assert stream._plans[0].source_frame_indices == tuple(source_indices)
    finally:
        stream.close()


def test_provider_encoder_contract_resolves_to_readable_semantics(tmp_path) -> None:
    payload = {
        "schema": "sparkstreamer_minimax_h3_encoder_contract_v1",
        "silence": {
            "path": "support/h3_silence_153_158_170.json",
            "generation": "123",
            "digest": "0" * 64,
        },
    }
    path = tmp_path / "provider-encoder-contract.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    loaded, profile = read_encoder_contract(path)
    assert loaded == payload
    assert profile == json.loads(
        json.dumps(h3_encoder_contract(encoder_identity="official-minimax-h3-codec").as_dict())
    )
    assert "digest" not in json.dumps(profile)


def test_fixed_validation_reader_maps_two_waves_to_distinct_logical_slots(tmp_path) -> None:
    contract = h3_encoder_contract(encoder_identity="unit-test")
    contract_path = tmp_path / "encoder-contract.json"
    contract_path.write_text(json.dumps(contract.as_dict()), encoding="utf-8")
    index_path = tmp_path / "fixed-validation.jsonl"
    rows = []
    for slot in range(16):
        start = slot * 10
        rows.append(
            {
                "sample_id": f"sample-{slot}",
                "key": f"sample-{slot}",
                "shard": f"shards/{slot}.tar",
                "num_frames": start + 158,
                "start_frame": start,
                "epoch_repeats": 1,
                "shard_size": 123,
                "shard_generation": "123456",
                "h3_preencoded_member": f"samples/{slot}.h3.safetensors",
                "h3_provenance_member": f"samples/{slot}.h3.provenance.json",
                "manifest_member": f"samples/{slot}.manifest.json",
            }
        )
    index_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    stream = SparkARPreencodedStream(
        root=str(tmp_path),
        index=str(index_path),
        topology=Topology(16, 4, 8, 4, sp_size=2),
        seed=42,
        encoder_contract_path=str(contract_path),
        fixed_validation=True,
        fixed_validation_sample_count=16,
        fixed_validation_selection_seed=42,
        fixed_validation_noise_seed=100,
    )
    try:
        assert len(stream._plans) == 2
        assert [plan.sample_id for plan in stream._plans] == [
            stream.rows[2].sample_id,
            stream.rows[10].sample_id,
        ]
        assert [plan.start_frame for plan in stream._plans] == [
            int(stream.rows[2].values["start_frame"]),
            int(stream.rows[10].values["start_frame"]),
        ]
    finally:
        stream.close()

    frozen_ids = tuple(f"sample-{slot}" for slot in reversed(range(16)))
    restored = SparkARPreencodedStream(
        root=str(tmp_path),
        index=str(index_path),
        topology=Topology(16, 4, 8, 4, sp_size=2),
        seed=42,
        encoder_contract_path=str(contract_path),
        fixed_validation=True,
        fixed_validation_sample_count=16,
        fixed_validation_selection_seed=999,
        fixed_validation_noise_seed=100,
        fixed_validation_sample_ids=frozen_ids,
    )
    try:
        assert [row.sample_id for row in restored.rows] == list(frozen_ids)
        assert [plan.sample_id for plan in restored._plans] == [frozen_ids[2], frozen_ids[10]]
    finally:
        restored.close()

    repeated_ids = list(frozen_ids)
    repeated_ids[10] = repeated_ids[2]
    repeated = SparkARPreencodedStream(
        root=str(tmp_path),
        index=str(index_path),
        topology=Topology(16, 4, 8, 4, sp_size=2),
        seed=42,
        encoder_contract_path=str(contract_path),
        fixed_validation=True,
        fixed_validation_sample_count=16,
        fixed_validation_selection_seed=999,
        fixed_validation_noise_seed=100,
        fixed_validation_sample_ids=repeated_ids,
    )
    try:
        assert [row.sample_id for row in repeated.rows] == repeated_ids
        assert [plan.sample_id for plan in repeated._plans] == [
            repeated_ids[2],
            repeated_ids[10],
        ]
    finally:
        repeated.close()


def test_h3_reader_treats_tensor_digest_as_offline_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    plan = SamplePlan(
        sample_id="sample",
        key="sample",
        shard="sample.tar",
        row_ordinal=0,
        repeat_ordinal=0,
        epoch=0,
        start_frame=0,
        source_frame_indices=tuple(range(158)),
        reader_rank=0,
        worker_id=0,
    )
    row = IndexRow.from_mapping(
        0,
        {
            "sample_id": "sample",
            "key": "sample",
            "shard": "sample.tar",
            "start_frame": 0,
            "source_frame_indices": list(range(158)),
            "h3_preencoded_member": "sample.h3.safetensors",
            "tensor_digest": "0" * 64,
        },
    )
    camera_c2w = torch.eye(4, dtype=torch.float32).repeat(158, 1, 1)
    camera_k = torch.eye(3, dtype=torch.float32).repeat(158, 1, 1)
    tensors = {
        "target_latents": torch.zeros((24, 47, 48, 84), dtype=torch.bfloat16),
        "anchor_latents": torch.zeros((24, 1, 48, 84), dtype=torch.bfloat16),
        "prompt_embeds": torch.zeros((2, 5120), dtype=torch.bfloat16),
        "text_token_tags": torch.zeros(2, dtype=torch.int64),
        "source_frame_indices": torch.arange(158, dtype=torch.int64),
        "camera_c2w": camera_c2w,
        "camera_K": camera_k,
    }
    monkeypatch.setattr(safetensors, "load", lambda _: tensors)

    class Shards:
        @staticmethod
        def read(_: IndexRow, member: str) -> bytes:
            assert member == "sample.h3.safetensors"
            return b"serialized tensor payload"

    prepared: list[SamplePlan] = []

    class Prefetcher:
        @staticmethod
        def prepare(value: SamplePlan) -> None:
            prepared.append(value)

    stream = object.__new__(SparkARPreencodedStream)
    stream.rows = (row,)
    stream.encoder_profile = h3_encoder_contract(encoder_identity="unit-test").as_dict()
    stream.shards = Shards()
    stream.plan = SimpleNamespace(
        next_plan=lambda: plan,
        current_plan_fingerprint="plan-fingerprint",
    )
    stream._shard_prefetcher = Prefetcher()
    stream.fixed_validation = False
    stream.camera_audit_latents = 47

    batch = stream._next_once()
    assert prepared == [plan]
    assert batch.sample_id == "sample"
    assert batch.plan_fingerprint == "plan-fingerprint"


def test_encoder_contract_can_bind_the_global_silence_artifact() -> None:
    plain = h3_encoder_contract(encoder_identity="unit-test")
    bound = h3_encoder_contract(
        encoder_identity="unit-test",
        silence_artifact_profile=h3_silence_profile(),
    )
    assert bound.extras["silence_artifact_profile"] == h3_silence_profile()
    assert bound.digest != plain.digest
    with pytest.raises(DataContractError, match="profile is unsupported"):
        h3_encoder_contract(
            encoder_identity="unit-test",
            silence_artifact_profile={**h3_silence_profile(), "posterior": "sample"},
        )


def test_runtime_rejects_silence_from_a_different_encoder_contract() -> None:
    profile = h3_silence_profile()
    contract = h3_encoder_contract(
        encoder_identity="unit-test",
        silence_artifact_profile=profile,
    )
    _assert_encoder_silence_identity(contract.as_dict(), profile)
    with pytest.raises(BackendContractError, match="different silence artifact"):
        _assert_encoder_silence_identity(
            contract.as_dict(),
            {**profile, "artifact": "synthetic-zero-latents"},
        )
