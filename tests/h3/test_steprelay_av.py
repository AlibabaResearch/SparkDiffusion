# SPDX-License-Identifier: Apache-2.0

"""Exercise the native AV sampler, noise draws and KV transfers without H3 weights."""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from sparkstreamer.backends.minimax_h3 import distributed, sgf_rollout_av
from sparkstreamer.backends.minimax_h3.full_inference import av_source_rollout
from sparkstreamer.backends.minimax_h3.torch_flow import predict_clean_sample


def _run(chunks=7, *, stages=1, oracle=False):
    count = chunks * 5
    values = {
        "prompt_embeds": torch.zeros(3, 8),
        "text_token_tags": torch.tensor([1, 0, 1]),
        "anchor_latents": torch.zeros(24, 1, 8, 8),
        "viewmats": torch.eye(4).repeat(count, 1, 1),
        "K": torch.eye(3).repeat(count, 1, 1),
    }
    settings = {"use_rola": False}
    if stages > 1:
        settings["steprelay_stages"] = stages
    config = {
        "train": {"audio_lag_latents": 12, "audio_layout": "chunk_causal"},
        "model": {"latent_height": 8, "latent_width": 8},
        "inference": settings,
    }
    vt, at = sgf_rollout_av.h3_av_schedules(device="cpu")
    bank, calls, progress = {}, [], []
    sp_rank = distributed.get_sp_rank()

    def forward(model, inputs, chunk, video, audio, video_t, audio_t, cache, *, commit=False, use_rola=True):
        assert not use_rola and not torch.is_grad_enabled()
        step = None if commit else vt.tolist().index(float(video_t))
        assert float(audio_t) == (1.0 if commit else float(at[step]))
        assert not commit or float(video_t) == 1.0
        calls.append((chunk, step))
        bounds = inputs.plan.audio_chunk_bounds
        assert 2 * audio.size(-1) == bounds[chunk + 1] - bounds[chunk]
        if oracle and commit:
            return video, audio  # Already wrote all four versions in the serial oracle.

        def context(layer, writing):
            past = list(range(max(0, chunk - 5), chunk))
            if oracle:
                # Chunk-major reference, independent of the parallel slot planner.
                def version(i):
                    return min(3, step + 2 * (chunk - i - 1) + int(writing))

                entries = [(i, *bank[i, version(i), layer]) for i in past]
            else:
                entries = cache.history(layer, chunk)
            assert [i for i, *_ in entries] == past
            signal = 0.0
            for i, *blocks in entries:
                assert [x.shape[1] for x in blocks] == [bounds[i + 1] - bounds[i]] * 2 + [80, 80]
                for k, block in enumerate(blocks):
                    assert block[0, 0, 0, 1] == 10 * sp_rank + layer * 4 + k
                    signal += (k + 1) * block[0, 0, 0, 0].float() / 100
            return signal

        if not commit:
            signal = sum(context(layer, False) for layer in range(2))
            dv, da = video * 0.1 + signal, audio * 0.2 - signal
            if not oracle:
                return dv, da
            video = predict_clean_sample(video, dv, video_t)
            audio = predict_clean_sample(audio, da, audio_t)
        for layer in range(2):
            history = context(layer, True)
            blocks = []
            for k, x in enumerate((audio, audio, video, video)):
                rows = 2 * audio.size(-1) if k < 2 else 80
                # H3 stores attention KVs in lower precision than the sampler latents.
                block = x.new_empty(1, rows, 1, 2, dtype=torch.bfloat16)
                block[..., 0] = x.mean() + history
                block[..., 1] = 10 * sp_rank + layer * 4 + k
                blocks.append(block)
            if oracle:
                bank[chunk, step, layer] = blocks
            else:
                cache.commit(layer, chunk, *blocks)
        return (dv, da) if oracle else (video, audio)

    rng = torch.Generator().manual_seed(42)
    with patch.object(sgf_rollout_av, "av_rollout_forward", forward):
        result = av_source_rollout(
            None, values, SimpleNamespace(rollout_latents=count), config=config, device="cpu", generator=rng,
            sp_enabled=distributed.get_sp_size() > 1, progress=progress.append, output_device="cpu",
        )
    assert progress == list(range(1, chunks + 1))
    if stages > 1:
        from steprelay import StepRelay

        schedule = StepRelay()
        owners = schedule.placement(stages)
        assert calls == [
            (op.chunk, None if op.encode else op.step)
            for tick in schedule.plan(chunks, window=5)
            for op in tick
            if op and owners[op.step] == distributed.get_dp_rank()
        ]
    else:
        assert len(calls) == 5 * chunks
    return result, rng.get_state()


def test_default_av_uses_only_final_commits_without_steprelay():
    from sparkstreamer.backends.minimax_h3.steprelay_av import load_schedule

    with patch.dict("sys.modules", steprelay=None):
        native, state = _run()
        with pytest.raises(ImportError, match="steprelay-video"):
            load_schedule()
    expected, oracle_state = _run(oracle=True)
    assert torch.equal(state, oracle_state)
    assert torch.equal(native.cache_target[:, :, :5], expected.cache_target[:, :, :5])
    assert torch.equal(native.audio_target[..., :16], expected.audio_target[..., :16])
    assert not torch.equal(native.cache_target, expected.cache_target)
    assert not torch.equal(native.audio_target, expected.audio_target)


def _worker(rank, store, stages, sp):
    dist = torch.distributed
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=store, rank=rank, world_size=stages * sp, timeout=timedelta(seconds=45)
    )
    try:
        distributed.init_sequence_parallel(sp)
        # Single chunk drains without KV transfers. Seven exercise window eviction
        # and three different stereo audio lengths on a reused process group.
        for chunks in (1, 7):
            expected, oracle_state = _run(chunks, oracle=True)
            actual, state = _run(chunks, stages=stages)
            assert torch.equal(state, oracle_state)
            assert actual.exit_index == expected.exit_index == 3
            for name, tensor in vars(expected).items():
                if torch.is_tensor(tensor):
                    torch.testing.assert_close(getattr(actual, name), tensor, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("stages,sp", [(2, 2), (3, 1), (4, 1)])
def test_steprelay_av_matches_serial_oracle(tmp_path, monkeypatch, stages, sp):
    pytest.importorskip("steprelay")
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo unavailable")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "store").as_uri(), stages, sp), nprocs=stages * sp)
