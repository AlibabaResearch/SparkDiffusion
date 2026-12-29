# SPDX-License-Identifier: Apache-2.0

"""Optional StepRelay execution for native, source-length SparkStreamer AV inference."""

from __future__ import annotations

from collections import defaultdict

import torch
import torch.distributed as dist

from . import distributed
from . import sgf_rollout_av as av
from .torch_flow import check_finite, predict_clean_sample, scale_noise


def load_schedule():
    try:
        from steprelay import StepRelay
    except ImportError as exc:
        raise ImportError(
            "StepRelay requires the optional steprelay-video package. See docs/inference.md "
            "for installation or set inference.steprelay_stages=1 to disable it."
        ) from exc
    return StepRelay(steps=4)


class _History:
    """Expose the native raw AV cache interface for one scheduled forward."""

    def __init__(self, op, bank, bounds):
        self.op = op
        self.bank = bank
        self.bounds = bounds

    def history(self, layer, chunk_index):
        if chunk_index != self.op.chunk:
            raise ValueError("Unexpected chunk in StepRelay history read")
        entries = []
        for chunk, version in self.op.reads:
            # Window trimming and rotary positions stay in sgf_attention_av.
            rows = self.bounds[chunk + 1] - self.bounds[chunk]
            k, v = self.bank[chunk, version][layer].unbind(0)
            entries.append((chunk, k[:, :rows], v[:, :rows], k[:, rows:], v[:, rows:]))
        return entries

    def commit(self, layer, chunk_index, audio_key, audio_value, video_key, video_value):
        if not self.op.encode or chunk_index != self.op.chunk:
            raise ValueError("Unexpected StepRelay cache write")
        # One contiguous message per layer. Copy only this chunk, never the history.
        rows = audio_key.size(1)
        block = video_key.new_empty(2, video_key.size(0), rows + video_key.size(1), *video_key.shape[2:])
        for target, audio, video in zip(block, (audio_key, audio_value), (video_key, video_value)):
            target[:, :rows].copy_(audio)
            target[:, rows:].copy_(video)
        self.bank[chunk_index, self.op.step][layer] = block


def _routes(slots, owners, stage):
    """Send each version once per remote reader and release it after its last use."""
    transfers = defaultdict(list)
    last_use = {}
    sent = set()
    for tick, slot in enumerate(slots):
        for op in slot:
            if op is None:
                continue
            dst = owners[op.step]
            if op.encode and stage == dst:
                last_use[op.chunk, op.step] = tick
            if not op.encode and op.step and owners[op.step - 1] != dst:
                transfers[tick].append((owners[op.step - 1], dst, (op.chunk, op.step), False))
            for key in op.reads:
                src = owners[key[1]]
                if src != dst and (key, dst) not in sent:
                    transfers[tick].append((src, dst, key, True))
                    sent.add((key, dst))
                    if stage == src:
                        last_use[key] = tick
                if stage == dst:
                    last_use[key] = tick
    expire = defaultdict(list)
    for key, tick in last_use.items():
        expire[tick].append(key)
    return transfers, expire


class _Pipeline:
    """Each SP rank exchanges its own KV heads with the matching rank in other stages."""

    def __init__(self, state, inputs, video_noise, audio_noise):
        self.stage = state.dp_rank
        self.group = state.dp_group
        self.ranks = state.dp_group_ranks
        self.bounds = inputs.plan.audio_chunk_bounds
        self.video = video_noise
        self.audio = audio_noise
        self.bank = {}
        self.latents = {}
        self.spec = {}
        self.dtypes = None

    def init_latents(self, prediction):
        # The first clean prediction sets the re-noising and wire dtypes. These
        # can be wider than the initial noise, e.g. in the FP64 reference model.
        # All stages participate once before any subset P2P on this group.
        types = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        codes = torch.zeros(2, dtype=torch.long, device=self.video.device)
        if self.stage == 0:
            codes[:] = codes.new_tensor([types.index(t.dtype) for t in prediction])
        dist.broadcast(codes, src=self.ranks[0], group=self.group)
        self.dtypes = tuple(types[i] for i in codes.tolist())

    def empty_pair(self, chunk):
        count = (self.bounds[chunk + 1] - self.bounds[chunk]) // 2
        return (
            self.video.new_empty((*self.video.shape[:2], 5, *self.video.shape[3:]), dtype=self.dtypes[0]),
            self.audio.new_empty((*self.audio.shape[:-1], count), dtype=self.dtypes[1]),
        )

    def record_spec(self, key):
        # Every receiver writes chunk zero locally before it reads any remote KV.
        # Keep only geometry, not references to those first (large) tensors.
        if not self.spec:
            rows = self.bounds[1] - self.bounds[0]
            for layer, value in self.bank[key].items():
                self.spec[layer] = (value.dtype, value.size(1), value.size(2) - rows, value.shape[3:])

    def exchange(self, transfers):
        requests = []
        for src, dst, key, kv in transfers:
            if self.stage not in (src, dst):
                continue
            sending = self.stage == src
            peer = self.ranks[dst if sending else src]
            chunk = key[0]
            if kv:
                if not sending:
                    rows = self.bounds[chunk + 1] - self.bounds[chunk]
                    self.bank[key] = {
                        layer: torch.empty((2, batch, rows + video_rows, *tail), device=self.video.device, dtype=dtype)
                        for layer, (dtype, batch, video_rows, tail) in self.spec.items()
                    }
                payload = self.bank[key].values()
            elif sending:
                payload = self.latents.pop(key)
            else:
                payload = self.latents[key] = self.empty_pair(chunk)
            for tensor in payload:
                requests.append(dist.P2POp(dist.isend if sending else dist.irecv, tensor, peer, self.group))
        if requests:
            for work in dist.batch_isend_irecv(requests):
                work.wait()

    def collect(self, chunk, result, output_device):
        if self.stage != len(self.ranks) - 1:
            result = (*self.empty_pair(chunk), *self.empty_pair(chunk))
        for value in result:
            dist.broadcast(value, src=self.ranks[-1], group=self.group)
        return tuple(t.to(output_device) if output_device is not None else t for t in result)


@torch.no_grad()
def steprelay_rollout(
    model, inputs, video_noise, audio_noise, *, stages, generator, progress, output_device, use_rola,
):
    schedule = load_schedule()
    state = distributed.state()
    if not state.initialized or state.dp_world_size != stages or stages < 2:
        raise ValueError("StepRelay needs one initialized SP group per pipeline stage")
    if inputs.sp_enabled != (state.sp_size > 1):
        raise ValueError("StepRelay SP layout differs from the model's packed sequence layout")
    owners = schedule.placement(stages)
    slots = list(schedule.plan(inputs.num_chunks, window=5))
    transfers, expire = _routes(slots, owners, state.dp_rank)
    pipe = _Pipeline(state, inputs, video_noise, audio_noise)
    vt, at = av.h3_av_schedules(device=video_noise.device)
    one = video_noise.new_ones(())
    clean, noise, outputs = {}, {}, []
    result = None

    def draw_chunk_noise(j):
        # Match native chunk-major RNG order even when forwards run out of order.
        # Retain only this stage's draws for the chunks in flight.
        for step in range(3):
            pair = pipe.empty_pair(j)
            for tensor in pair:
                tensor.normal_(generator=generator)
            if owners[step] == pipe.stage:
                noise[j, step] = tuple(distributed.broadcast_sp_tensor(t) for t in pair)

    for tick, slot in enumerate(slots):
        pipe.exchange(transfers[tick])
        for op in slot:
            if op is None:
                continue
            j, s = op.chunk, op.step
            key = j, s
            if owners[s] != pipe.stage:
                if s == 0 and not op.encode:
                    if j == 0:
                        pipe.init_latents(None)
                    draw_chunk_noise(j)
                continue
            cache = _History(op, pipe.bank, pipe.bounds)
            if op.encode:
                pipe.bank[key] = {}
                written = av.av_rollout_forward(
                    model, inputs, j, *clean.pop(key), one, one, cache, commit=True, use_rola=use_rola,
                )
                check_finite(*written, label=f"StepRelay AV chunk={j}, writer={s}")
                pipe.record_spec(key)
                continue

            if s == 0:
                video = video_noise[:, :, 5 * j : 5 * j + 5]
                audio = audio_noise.index_select(3, inputs.chunk_latents(j))
            else:
                video, audio = pipe.latents.pop(key)
            dv, da = av.av_rollout_forward(model, inputs, j, video, audio, vt[s], at[s], cache, use_rola=use_rola)
            x0 = predict_clean_sample(video, dv, vt[s])
            a0 = predict_clean_sample(audio, da, at[s])
            check_finite(x0, a0, label=f"StepRelay AV chunk={j}, step={s}")
            if s == 0:
                if j == 0:
                    pipe.init_latents((x0, a0))
                draw_chunk_noise(j)
            if s == 3 or j < inputs.num_chunks - 1:
                clean[key] = x0, a0
            if s == 3:
                result = tuple(t.contiguous() for t in (x0, a0, video, audio))
            else:
                nv, na = noise.pop(key)
                pipe.latents[j, s + 1] = (
                    scale_noise(x0, nv, vt[s + 1]).contiguous(),
                    scale_noise(a0, na, at[s + 1]).contiguous(),
                )
                check_finite(*pipe.latents[j, s + 1], label=f"StepRelay AV chunk={j}, next input={s + 1}")
        for key in expire[tick]:
            del pipe.bank[key]
        final = slot[-1]
        if final is not None and final.encode:
            outputs.append(pipe.collect(final.chunk, result, output_device))
            result = None
            if progress is not None:
                progress(final.chunk + 1)

    videos, audios, exits, audio_exits = zip(*outputs)
    return av.SparkARSGFRolloutAV(
        cache_target=torch.cat(videos, dim=2), audio_target=torch.cat(audios, dim=3),
        noisy_at_exit=torch.cat(exits, dim=2), audio_noisy_at_exit=torch.cat(audio_exits, dim=3),
        exit_index=3, native_exit_timestep=vt[3], audio_exit_timestep=at[3],
    )
