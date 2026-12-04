# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

from sparkstreamer.data.index import IndexRow
from sparkstreamer.errors import DataContractError

from .codec import (
    H3_AUDIO_FPS_TOLERANCE,
    H3_AUDIO_LATENTS,
    H3_AUDIO_MAX_RIGHT_PAD,
    H3_AUDIO_SAMPLING_RATE,
    H3_AUDIO_SOURCE_FPS,
    H3_AUDIO_WINDOW_SAMPLES,
    h3_audio_sample_offset,
)

_WAVE_SUBFORMAT_SUFFIX = bytes.fromhex("000000001000800000aa00389b71")
_WAVE_ENCODINGS = {
    (1, 16): ("pcm_s16le", "<i2", 2.0**15),
    (1, 24): ("pcm_s24le", None, 2.0**23),
    (1, 32): ("pcm_s32le", "<i4", 2.0**31),
    (3, 32): ("pcm_f32le", "<f4", None),
    (3, 64): ("pcm_f64le", "<f8", None),
}


def normalize_raw_source_windows(rows: Sequence[IndexRow]) -> tuple[IndexRow, ...]:

    normalized = []
    for row in rows:
        values = dict(row.values)
        has_start = "start_frame" in values
        has_indices = "source_frame_indices" in values
        if has_start and not has_indices:
            try:
                start = int(values["start_frame"])
            except (TypeError, ValueError) as exc:
                raise DataContractError(
                    f"H3 raw row {row.sample_id!r} has an invalid start frame"
                ) from exc
            values["source_frame_indices"] = list(range(start, start + 158))
        elif has_indices and not has_start:
            try:
                indices = tuple(int(value) for value in values["source_frame_indices"])
            except (TypeError, ValueError) as exc:
                raise DataContractError(
                    f"H3 raw row {row.sample_id!r} has invalid source indices"
                ) from exc
            if len(indices) != 158 or indices != tuple(range(indices[0], indices[0] + 158)):
                raise DataContractError(
                    f"H3 raw row {row.sample_id!r} source indices are not contiguous"
                )
            values["start_frame"] = indices[0]
        elif not has_start:
            values["start_frame"] = 0
            values["source_frame_indices"] = list(range(158))
        normalized.append(IndexRow.from_mapping(row.ordinal, values))
    return tuple(normalized)


def decode_resize_video(
    video_bytes: bytes,
    source_indices: Sequence[int],
    *,
    decord_num_threads: int = 2,
) -> tuple[np.ndarray, dict[str, int]]:

    try:
        import decord
        from PIL import Image
    except ImportError as exc:
        raise DataContractError("H3 raw decoding requires decord and Pillow") from exc
    indices = tuple(int(value) for value in source_indices)
    if len(indices) != 158 or any(right != left + 1 for left, right in pairwise(indices)):
        raise DataContractError("H3 raw decoding requires 158 contiguous source indices")
    decord.bridge.set_bridge("native")
    try:
        reader = decord.VideoReader(
            io.BytesIO(video_bytes), num_threads=max(1, int(decord_num_threads))
        )
        frames = reader.get_batch(list(indices)).asnumpy()
    except Exception as exc:
        raise DataContractError(f"cannot decode the selected H3 video window: {exc}") from exc
    if tuple(frames.shape[:1]) != (158,) or frames.ndim != 4 or frames.shape[-1] != 3:
        raise DataContractError(f"H3 decoded frames have shape {frames.shape}")
    source_h, source_w = int(frames.shape[1]), int(frames.shape[2])
    target_h, target_w = 768, 1344
    scale = max(target_w / source_w, target_h / source_h)
    resized_w = max(target_w, round(source_w * scale))
    resized_h = max(target_h, round(source_h * scale))
    left = max(0, (resized_w - target_w) // 2)
    top = max(0, (resized_h - target_h) // 2)
    output = np.empty((158, target_h, target_w, 3), dtype=np.uint8)
    for index, frame in enumerate(frames):
        image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
        if image.size != (resized_w, resized_h):
            image = image.resize((resized_w, resized_h), Image.Resampling.LANCZOS)
        if image.size != (target_w, target_h):
            image = image.crop((left, top, left + target_w, top + target_h))
        output[index] = np.asarray(image, dtype=np.uint8)
    return output, {
        "source_h": source_h,
        "source_w": source_w,
        "resized_h": resized_h,
        "resized_w": resized_w,
        "crop_top": top,
        "crop_left": left,
        "target_h": target_h,
        "target_w": target_w,
    }


def _invert_se3(matrices: np.ndarray) -> np.ndarray:
    matrices = np.asarray(matrices, dtype=np.float32)
    rotation = np.swapaxes(matrices[..., :3, :3], -1, -2)
    output = np.zeros_like(matrices)
    output[..., :3, :3] = rotation
    output[..., :3, 3] = -np.einsum("...ij,...j->...i", rotation, matrices[..., :3, 3])
    output[..., 3, 3] = 1
    return output


def _load_intrinsics_candidate(
    archive: Any,
    intrinsics_bytes: bytes | None,
) -> np.ndarray | None:
    if intrinsics_bytes:
        loaded = np.load(io.BytesIO(intrinsics_bytes), allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            try:
                for key in ("camera_K", "K", "intrinsics"):
                    if key in loaded.files:
                        return np.asarray(loaded[key])
                raise DataContractError("H3 intrinsics NPZ requires camera_K, K, or intrinsics")
            finally:
                loaded.close()
        return np.asarray(loaded)
    files = set(archive.files)
    for key in ("camera_K", "K", "intrinsics"):
        if key in files:
            return np.asarray(archive[key])
    if {"fx", "fy"} <= files:
        fx, fy = np.asarray(archive["fx"]), np.asarray(archive["fy"])
        cx = np.asarray(archive["cx"]) if "cx" in files else 0.5
        cy = np.asarray(archive["cy"]) if "cy" in files else 0.5
        return np.stack(np.broadcast_arrays(fx, fy, cx, cy), axis=-1)
    return None


def _normalise_K(
    candidate: np.ndarray | None,
    source_indices: Sequence[int],
    transform: Mapping[str, int],
    *,
    enforce_focal_guard: bool = True,
) -> np.ndarray:
    count = len(source_indices)
    if candidate is None:
        output = np.zeros((count, 3, 3), dtype=np.float32)
        output[:, 0, 0] = 969.6969696969696 / (960.0 * 2.0)
        output[:, 1, 1] = 969.6969696969696 / (540.0 * 2.0)
        output[:, 0, 2] = output[:, 1, 2] = 0.5
        output[:, 2, 2] = 1
        return output
    value = np.asarray(candidate, dtype=np.float64)
    maximum = max(source_indices)
    if value.shape == (3, 3):
        matrices = np.broadcast_to(value, (count, 3, 3)).copy()
    elif value.ndim == 3 and value.shape[1:] == (3, 3):
        if value.shape[0] > maximum:
            matrices = value[np.asarray(source_indices)].copy()
        elif value.shape[0] == 1:
            matrices = np.broadcast_to(value, (count, 3, 3)).copy()
        else:
            raise DataContractError("H3 camera K cannot align to source indices")
    elif value.shape == (4,) or (value.ndim == 2 and value.shape[1] == 4):
        vectors = value.reshape(1, 4) if value.shape == (4,) else value
        if vectors.shape[0] > maximum:
            vectors = vectors[np.asarray(source_indices)]
        elif vectors.shape[0] == 1:
            vectors = np.broadcast_to(vectors, (count, 4))
        else:
            raise DataContractError("H3 camera intrinsics vectors cannot align")
        matrices = np.zeros((count, 3, 3), dtype=np.float64)
        matrices[:, 0, 0] = vectors[:, 0]
        matrices[:, 1, 1] = vectors[:, 1]
        matrices[:, 0, 2] = vectors[:, 2]
        matrices[:, 1, 2] = vectors[:, 3]
        matrices[:, 2, 2] = 1
    else:
        raise DataContractError(f"unsupported H3 camera K shape {value.shape}")
    normalized = bool(
        np.nanmax(np.abs(matrices[:, (0, 1), (0, 1)])) <= 4
        and np.nanmax(np.abs(matrices[:, (0, 1), (2, 2)])) <= 4
    )
    if normalized:
        matrices[:, 0, :] *= transform["source_w"]
        matrices[:, 1, :] *= transform["source_h"]
    matrices[:, 0, 0] *= transform["resized_w"] / transform["source_w"]
    matrices[:, 1, 1] *= transform["resized_h"] / transform["source_h"]
    matrices[:, 0, 2] = (
        matrices[:, 0, 2] * transform["resized_w"] / transform["source_w"] - transform["crop_left"]
    )
    matrices[:, 1, 2] = (
        matrices[:, 1, 2] * transform["resized_h"] / transform["source_h"] - transform["crop_top"]
    )
    matrices[:, 0, :] /= transform["target_w"]
    matrices[:, 1, :] /= transform["target_h"]
    matrices[:, 2, :] = (0, 0, 1)
    focal = matrices[:, (0, 1), (0, 1)]
    if not np.isfinite(matrices).all() or (
        enforce_focal_guard and (np.any(focal <= 0) or np.any(focal > 4))
    ):
        raise DataContractError("H3 camera K exceeds the normalized PRoPE guards")
    return matrices.astype(np.float32)


def decode_camera(
    camera_bytes: bytes,
    source_indices: Sequence[int],
    transform: Mapping[str, int],
    *,
    intrinsics_bytes: bytes | None = None,
) -> tuple[np.ndarray, np.ndarray]:

    with np.load(io.BytesIO(camera_bytes), allow_pickle=False) as archive:
        files = set(archive.files)
        if "vipe_status" in files:
            status = str(np.asarray(archive["vipe_status"]).reshape(-1)[0]).strip().lower()
            if status != "ok":
                raise DataContractError(f"VIPE camera status is {status!r}")
        if "vipe_c2w" in files:
            c2w_full = np.asarray(archive["vipe_c2w"], dtype=np.float32)
        elif "vipe_w2c" in files:
            c2w_full = _invert_se3(archive["vipe_w2c"])
        elif "camera_c2w" in files or "c2w" in files:
            key = "camera_c2w" if "camera_c2w" in files else "c2w"
            c2w_full = np.asarray(archive[key], dtype=np.float32)
        elif "camera_w2c" in files or "w2c" in files:
            key = "camera_w2c" if "camera_w2c" in files else "w2c"
            c2w_full = _invert_se3(archive[key])
        else:
            raise DataContractError("H3 camera NPZ has no explicit c2w/w2c array")
        K = _load_intrinsics_candidate(archive, intrinsics_bytes)
    if c2w_full.ndim != 3 or c2w_full.shape[1:] != (4, 4):
        raise DataContractError("H3 camera pose array must be [N,4,4]")
    if c2w_full.shape[0] <= max(source_indices):
        raise DataContractError("H3 camera track is shorter than the selected window")
    c2w = c2w_full[np.asarray(source_indices)].copy()
    if not np.isfinite(c2w).all():
        raise DataContractError("H3 camera c2w contains non-finite values")
    return c2w.astype(np.float32), _normalise_K(K, source_indices, transform)


def require_audio_source_fps(fps: Any, *, sample_id: str) -> float:

    if fps is None:
        raise DataContractError(
            f"H3 sample {sample_id!r} has audio but no source fps; audio rows must be "
            f"{H3_AUDIO_SOURCE_FPS:g} fps"
        )
    try:
        value = float(fps)
    except (TypeError, ValueError) as exc:
        raise DataContractError(f"H3 sample {sample_id!r} has an invalid fps {fps!r}") from exc
    if not np.isfinite(value) or abs(value - H3_AUDIO_SOURCE_FPS) > H3_AUDIO_FPS_TOLERANCE:
        raise DataContractError(
            f"H3 sample {sample_id!r} has audio at {value:g} fps; audio rows must be "
            f"{H3_AUDIO_SOURCE_FPS:g} fps (frames are not retimed, audio would drift)"
        )
    return value


@dataclass(frozen=True)
class WavHeader:

    encoding: str
    tag: int
    channels: int
    sample_rate: int
    bits: int
    block_align: int
    data_offset: int
    data_size: int

    @property
    def num_samples(self) -> int:
        return self.data_size // self.block_align


def parse_wav_header(prefix: bytes, *, member_size: int | None = None) -> WavHeader:

    data = bytes(prefix)
    total = len(data) if member_size is None else int(member_size)
    if data[:4] in (b"RF64", b"BW64"):
        raise DataContractError(
            f"H3 audio member is {data[:4].decode()} (64-bit WAV); write a standard RIFF WAV "
            "below 4 GiB"
        )
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise DataContractError("H3 audio member is not a RIFF/WAVE file")
    fmt: tuple[int, int, int, int, int] | None = None
    cursor = 12
    while True:
        if cursor + 8 > len(data):
            if cursor + 8 > total:
                raise DataContractError("H3 WAV member lacks its data chunk")
            raise DataContractError(
                f"H3 WAV header chunks exceed the first {len(data)} bytes read for preflight"
            )
        chunk_id = data[cursor : cursor + 4]
        size = int.from_bytes(data[cursor + 4 : cursor + 8], "little")
        body_start = cursor + 8
        if chunk_id == b"data":
            if size == 0xFFFFFFFF:
                raise DataContractError(
                    "H3 WAV is streamed (data size 0xFFFFFFFF, length unknown); rewrite it "
                    "with a finalized header, e.g. ffmpeg -i in.wav -c copy out.wav"
                )
            if body_start + size > total:
                raise DataContractError(
                    f"H3 WAV data chunk declares {size} bytes but only "
                    f"{max(0, total - body_start)} follow; the file is truncated"
                )
            if size == 0 and body_start < total:
                raise DataContractError(
                    "H3 WAV data chunk declares 0 bytes but the member continues; the header "
                    "of a streamed WAV was never finalized"
                )
            break
        body_end = body_start + size
        if body_end > total:
            raise DataContractError(f"H3 WAV chunk {chunk_id!r} is truncated")
        if chunk_id == b"fmt ":
            if body_end > len(data):
                raise DataContractError("H3 WAV fmt chunk lies beyond the preflight prefix")
            body = data[body_start:body_end]
            if size < 16:
                raise DataContractError("H3 WAV fmt chunk is too short")
            tag = int.from_bytes(body[0:2], "little")
            channels = int.from_bytes(body[2:4], "little")
            rate = int.from_bytes(body[4:8], "little")
            block_align = int.from_bytes(body[12:14], "little")
            bits = int.from_bytes(body[14:16], "little")
            if tag == 0xFFFE:
                if size < 40 or body[26:40] != _WAVE_SUBFORMAT_SUFFIX:
                    raise DataContractError("H3 WAV extensible sub-format is unsupported")
                tag = int.from_bytes(body[24:26], "little")
            fmt = (tag, channels, rate, block_align, bits)
        cursor = body_end + (size & 1)
    if fmt is None:
        raise DataContractError("H3 WAV data chunk precedes (or lacks) its fmt chunk")
    tag, channels, rate, block_align, bits = fmt
    try:
        encoding = _WAVE_ENCODINGS[(tag, bits)][0]
    except KeyError as exc:
        raise DataContractError(
            f"H3 WAV encoding tag={tag} bits={bits} is unsupported; use PCM or float"
        ) from exc
    if channels < 1 or block_align != channels * bits // 8 or size % block_align:
        raise DataContractError("H3 WAV block alignment differs from its channel layout")
    return WavHeader(encoding, tag, channels, rate, bits, block_align, body_start, size)


def decode_wav_audio(audio_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]]:

    data = bytes(audio_bytes)
    header = parse_wav_header(data)
    pcm = data[header.data_offset : header.data_offset + header.data_size]
    _encoding, dtype, scale = _WAVE_ENCODINGS[(header.tag, header.bits)]
    if dtype is None:
        raw = np.frombuffer(pcm, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
        values = np.where(values >= 1 << 23, values - (1 << 24), values).astype(np.float32)
    else:
        values = np.frombuffer(pcm, dtype=np.dtype(dtype)).astype(np.float32)
    if scale is not None:
        values *= np.float32(1.0 / scale)
    waveform = np.ascontiguousarray(values.reshape(-1, header.channels).T)
    if not np.isfinite(waveform).all():
        raise DataContractError("H3 WAV member contains non-finite samples")
    return waveform, {
        "sample_rate": int(header.sample_rate),
        "channels": int(header.channels),
        "encoding": header.encoding,
        "num_samples": int(waveform.shape[1]),
    }


def h3_audio_window_plan(
    *,
    sample_rate: int,
    channels: int,
    num_samples: int,
    start_frame: int,
    sample_offset: Any = None,
    audio_latents: Any = None,
) -> dict[str, Any]:

    try:
        offset = h3_audio_sample_offset(start_frame)
    except (TypeError, ValueError) as exc:
        raise DataContractError(
            f"H3 audio window cannot start at frame {start_frame}: {exc}"
        ) from exc
    if sample_offset is not None and (
        isinstance(sample_offset, bool)
        or not isinstance(sample_offset, (int, np.integer))
        or int(sample_offset) != offset
    ):
        raise DataContractError(
            f"H3 audio_sample_offset={sample_offset!r} differs from {offset} "
            f"for start_frame {start_frame}"
        )
    if audio_latents is not None and (
        isinstance(audio_latents, bool) or audio_latents != H3_AUDIO_LATENTS
    ):
        raise DataContractError(f"H3 audio_latents={audio_latents!r} differs from 263")
    if sample_rate != H3_AUDIO_SAMPLING_RATE:
        raise DataContractError(
            f"H3 audio must be {H3_AUDIO_SAMPLING_RATE} Hz, got {sample_rate} Hz; "
            "resample before packing"
        )
    if channels == 1:
        channel_policy = "mono_duplicated_to_stereo"
    elif channels == 2:
        channel_policy = "stereo"
    else:
        raise DataContractError(f"H3 audio must be mono or stereo, got {channels}")
    end = offset + H3_AUDIO_WINDOW_SAMPLES
    pad = max(0, end - int(num_samples))
    if pad > H3_AUDIO_MAX_RIGHT_PAD or offset >= int(num_samples):
        raise DataContractError(
            f"H3 audio track has {num_samples} samples; window [{offset}, {end}) does not fit "
            f"(short by {pad}, at most {H3_AUDIO_MAX_RIGHT_PAD} may be zero-padded)"
        )
    return {
        "sample_rate": H3_AUDIO_SAMPLING_RATE,
        "source_channels": int(channels),
        "channel_policy": channel_policy,
        "source_samples": int(num_samples),
        "sample_offset": offset,
        "window_samples": H3_AUDIO_WINDOW_SAMPLES,
        "right_pad_samples": pad,
    }


def _rms_dbfs(values: np.ndarray) -> float | None:
    rms = float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))
    return None if rms == 0.0 else 20.0 * float(np.log10(rms))


def audio_window_levels(window: np.ndarray) -> dict[str, Any]:

    levels: dict[str, Any] = {
        "rms_dbfs": _rms_dbfs(window),
        "rms_dbfs_channels": [_rms_dbfs(channel) for channel in window],
    }
    try:
        import pyloudnorm
    except ImportError:
        return levels
    lufs = float(
        pyloudnorm.Meter(H3_AUDIO_SAMPLING_RATE).integrated_loudness(
            np.asarray(window, dtype=np.float64).T
        )
    )
    if np.isfinite(lufs):
        levels["lufs"] = lufs
    return levels


def decode_audio_window(
    audio_bytes: bytes,
    start_frame: int,
    *,
    sample_offset: Any = None,
    audio_latents: Any = None,
    decoded: tuple[np.ndarray, Mapping[str, Any]] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:

    if decoded is None:
        header = parse_wav_header(bytes(audio_bytes))
        sample_rate, channels, num_samples = (
            header.sample_rate,
            header.channels,
            header.num_samples,
        )
    else:
        _, known = decoded
        sample_rate, channels, num_samples = (
            int(known["sample_rate"]),
            int(known["channels"]),
            int(known["num_samples"]),
        )
    plan = h3_audio_window_plan(
        sample_rate=sample_rate,
        channels=channels,
        num_samples=num_samples,
        start_frame=start_frame,
        sample_offset=sample_offset,
        audio_latents=audio_latents,
    )
    waveform, info = decode_wav_audio(audio_bytes) if decoded is None else decoded
    offset = plan["sample_offset"]
    available = H3_AUDIO_WINDOW_SAMPLES - plan["right_pad_samples"]
    window = np.zeros((2, H3_AUDIO_WINDOW_SAMPLES), dtype=np.float32)
    window[:, :available] = waveform[:, offset : offset + available]
    return window, {**plan, "source_encoding": info["encoding"]}


__all__ = [
    "WavHeader",
    "audio_window_levels",
    "decode_audio_window",
    "decode_camera",
    "decode_resize_video",
    "decode_wav_audio",
    "h3_audio_window_plan",
    "normalize_raw_source_windows",
    "parse_wav_header",
    "require_audio_source_fps",
]
