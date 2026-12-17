# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from typing import Any

import numpy as np

from sparkstreamer.errors import DataContractError
from sparkstreamer.preencode import EncoderContract, validate_encoded_tensors

from .artifacts import h3_encoder_contract, h3_silence_digest, h3_silence_profile
from .codec import (
    H3_AUDIO_HOP_LENGTH,
    H3_AUDIO_LATENTS,
    H3_AUDIO_WINDOW_SAMPLES,
    H3_AV_PREENCODE_VERSION,
    H3_PREENCODE_VERSION,
    SparkARCodec,
    SparkARRawSample,
    validate_raw_sample,
)

H3_TEXT_ENCODER_LAYER = 50
H3_VIDEO_VAE_SEED = 42
H3_SILENCE_METADATA = {"artifact": "official-audiovae-encoded-stereo-zero-waveform"}
H3_ENCODER_RESIDENCIES = ("resident", "swap")


@contextmanager
def fp32_audio_encoding(audio_vae: Any) -> Iterator[None]:

    import torch

    for name, parameter in audio_vae.named_parameters():
        if parameter.is_floating_point() and parameter.dtype != torch.float32:
            raise DataContractError(
                f"h3.158f.av1 encodes with an FP32 AudioVAE; {name} is "
                f"{str(parameter.dtype).removeprefix('torch.')}"
            )
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn


def _pixels(value: Any, *, device: Any) -> Any:
    import torch

    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.ndim == 4 and tensor.shape[-1] == 3:
        tensor = tensor.permute(3, 0, 1, 2).unsqueeze(0)
    elif tensor.ndim == 5 and tensor.shape[1] == 3:
        pass
    else:
        raise DataContractError("H3 pixels must be [T,H,W,3] or [B,3,T,H,W]")
    if tuple(tensor.shape) != (1, 3, 158, 768, 1344):
        raise DataContractError(f"H3 pixels must be [1,3,158,768,1344], got {tuple(tensor.shape)}")
    return tensor.to(device=device, non_blocking=True).contiguous()


def encode_joint_prompt_condition(
    keyframe: Any, caption: str, *, processor: Any, tokenizer: Any, text_encoder: Any, device: Any
) -> tuple[Any, Any]:
    import torch
    from PIL import Image

    if not isinstance(keyframe, Image.Image):
        array = np.asarray(keyframe, dtype=np.uint8)
        keyframe = Image.fromarray(array, mode="RGB")
    vision = processor.image_processor(images=[keyframe], return_tensors="pt")
    grid = vision["image_grid_thw"]
    merge = processor.image_processor.merge_size**2
    image_tokens = int(grid[0].prod()) // merge
    label_ids = tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
    vision_ids = (
        [tokenizer.convert_tokens_to_ids("<|vision_start|>")]
        + [tokenizer.convert_tokens_to_ids("<|image_pad|>")] * image_tokens
        + [tokenizer.convert_tokens_to_ids("<|vision_end|>")]
    )
    caption_ids = tokenizer(str(caption), add_special_tokens=False)["input_ids"]
    token_ids = label_ids + vision_ids + caption_ids
    tags = [1] * len(label_ids) + [0] * len(vision_ids) + [1] * len(caption_ids)
    if not token_ids:
        raise DataContractError("H3 Qwen presentation produced no tokens")
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    token_types = torch.tensor(
        processor.create_mm_token_type_ids([token_ids]),
        dtype=torch.long,
        device=device,
    )
    outputs = text_encoder.model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        mm_token_type_ids=token_types,
        use_cache=False,
        output_hidden_states=True,
        pixel_values=vision["pixel_values"].to(device, text_encoder.dtype),
        image_grid_thw=grid.to(device),
    )
    if len(outputs.hidden_states) <= H3_TEXT_ENCODER_LAYER:
        raise DataContractError("H3 Qwen has no hidden state 50")
    hidden = outputs.hidden_states[H3_TEXT_ENCODER_LAYER][0].to(torch.bfloat16).contiguous().cpu()
    tags_tensor = torch.tensor(tags, dtype=torch.long)
    if tuple(hidden.shape) != (len(token_ids), 5120):
        raise DataContractError("H3 Qwen hidden state has the wrong shape")
    return hidden, tags_tensor


class SparkARReferenceCodec(SparkARCodec):

    def __init__(
        self,
        *,
        text_encoder: Any,
        tokenizer: Any,
        processor: Any,
        video_vae: Any,
        audio_vae: Any,
        device: Any,
        encoder_identity: str,
        encoder_residency: str = "resident",
        format_version: str = H3_PREENCODE_VERSION,
    ) -> None:
        if encoder_residency not in H3_ENCODER_RESIDENCIES:
            raise DataContractError(f"unknown H3 encoder residency {encoder_residency!r}")
        self.encoder_residency = encoder_residency
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.processor = processor
        self.video_vae = video_vae
        self.audio_vae = audio_vae
        self.video_vae.set_attention_backend("native")
        self.audio_vae.set_attention_backend("native")
        self.device = device
        self.identity = str(encoder_identity).strip()
        if not self.identity:
            raise DataContractError("official H3 codec requires encoder identity")
        self.format_version = str(format_version)
        self._contract = h3_encoder_contract(
            encoder_identity=self.identity, format_version=self.format_version
        )
        self._silence: Any = None
        self._encoders_active = True

    @property
    def contract(self) -> EncoderContract:
        return self._contract

    def bind_silence_profile(self) -> None:

        audio_visual = self.format_version == H3_AV_PREENCODE_VERSION
        self._contract = h3_encoder_contract(
            encoder_identity=self.identity,
            silence_artifact_profile=h3_silence_profile(),
            format_version=self.format_version,
            silence_latents_digest=(
                h3_silence_digest(self._silence_latents()) if audio_visual else None
            ),
        )

    def adopt_silence_artifact(self, payload: bytes) -> str:

        import torch
        from safetensors.torch import load

        try:
            value = load(bytes(payload))["silence_158f"].contiguous()
        except (KeyError, ValueError) as exc:
            raise DataContractError("published H3 silence artifact lacks silence_158f") from exc
        if (
            tuple(value.shape) != (2, 32, H3_AUDIO_LATENTS)
            or value.dtype != torch.bfloat16
            or not bool(torch.isfinite(value.float()).all())
        ):
            raise DataContractError("published H3 silence must be finite BF16 [2,32,263]")
        self._silence = value
        return h3_silence_digest(value)

    def silence_artifact_bytes(self) -> bytes:

        from safetensors.torch import save

        return save(
            {"silence_158f": self._silence_latents()},
            metadata=H3_SILENCE_METADATA,
        )

    def activate_encoders(self) -> None:

        if self._encoders_active:
            return
        self.text_encoder.to(self.device)
        self.video_vae.to(self.device)
        self._encoders_active = True

    def offload_encoders(self) -> None:

        import torch

        self.text_encoder.to("cpu")
        self.video_vae.to("cpu")
        self.audio_vae.to("cpu")
        self._encoders_active = False
        if getattr(self.device, "type", str(self.device)) == "cuda":
            torch.cuda.empty_cache()

    def _stage(self, name: str) -> None:

        if self.encoder_residency != "swap":
            return
        import torch

        other = "text_encoder" if name == "video_vae" else "video_vae"
        getattr(self, other).to("cpu")
        if getattr(self.device, "type", str(self.device)) == "cuda":
            torch.cuda.empty_cache()
        getattr(self, name).to(self.device)

    def _video_latents(self, pixels: Any, *, seed: int) -> Any:
        import torch

        mean = torch.tensor(self.video_vae.config.latents_mean).view(1, -1, 1, 1, 1)
        std = torch.tensor(self.video_vae.config.latents_std).view(1, -1, 1, 1, 1)
        pixel_mean = torch.tensor((0.485, 0.456, 0.406), device=pixels.device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor((0.229, 0.224, 0.225), device=pixels.device).view(1, -1, 1, 1, 1)
        normalized = (pixels.float().div(255.0) - pixel_mean) / pixel_std
        posterior = self.video_vae.encode(normalized, return_dict=False)[0]
        latent = posterior.sample(generator=torch.Generator().manual_seed(int(seed)))
        latent = latent.to(torch.float16).float().cpu()
        return ((latent - mean) / std).to(torch.bfloat16).contiguous()

    def _joint_prompt(self, keyframe: Any, caption: str) -> tuple[Any, Any]:
        return encode_joint_prompt_condition(
            keyframe,
            caption,
            processor=self.processor,
            tokenizer=self.tokenizer,
            text_encoder=self.text_encoder,
            device=self.device,
        )

    def _silence_latents(self) -> Any:
        import torch

        if self._silence is not None:
            return self._silence
        waveform = torch.zeros(
            (2, 1, H3_AUDIO_LATENTS * H3_AUDIO_HOP_LENGTH),
            dtype=torch.float32,
            device=self.device,
        )
        precision = (
            fp32_audio_encoding(self.audio_vae)
            if self.format_version == H3_AV_PREENCODE_VERSION
            else nullcontext()
        )
        with precision:
            posterior = self.audio_vae.encode(waveform, return_dict=False)[0]
        latent = posterior.mode().float().cpu()
        mean = torch.tensor(self.audio_vae.config.latents_mean).view(1, -1, 1)
        std = torch.tensor(self.audio_vae.config.latents_std).view(1, -1, 1)
        self._silence = ((latent - mean) / std).to(torch.bfloat16).contiguous()
        if tuple(self._silence.shape) != (2, 32, H3_AUDIO_LATENTS):
            raise DataContractError("official AudioVAE silence is not [2,32,263]")
        return self._silence

    def encode_audio(self, waveform: Any) -> Any:

        import torch

        tensor = waveform if isinstance(waveform, torch.Tensor) else torch.as_tensor(waveform)
        if tuple(tensor.shape) != (2, H3_AUDIO_WINDOW_SAMPLES) or tensor.dtype != torch.float32:
            raise DataContractError(
                f"H3 audio window must be float32 [2,{H3_AUDIO_WINDOW_SAMPLES}], got "
                f"{str(tensor.dtype).removeprefix('torch.')} {tuple(tensor.shape)}"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise DataContractError("H3 audio window contains non-finite samples")
        stereo = tensor.reshape(2, 1, H3_AUDIO_WINDOW_SAMPLES).to(
            device=self.device, dtype=torch.float32
        )
        with fp32_audio_encoding(self.audio_vae):
            posterior = self.audio_vae.encode(stereo.contiguous(), return_dict=False)[0]
        latent = posterior.mode().float().cpu()
        mean = torch.tensor(self.audio_vae.config.latents_mean).view(1, -1, 1)
        std = torch.tensor(self.audio_vae.config.latents_std).view(1, -1, 1)
        encoded = ((latent - mean) / std).to(torch.bfloat16).contiguous()
        if tuple(encoded.shape) != (2, 32, H3_AUDIO_LATENTS):
            raise DataContractError("official AudioVAE window is not [2,32,263]")
        return encoded

    def encode_target_video(self, sample: SparkARRawSample) -> Any:
        validate_raw_sample(sample)
        return self._video_latents(
            _pixels(sample.frames, device=self.device), seed=H3_VIDEO_VAE_SEED
        )[0]

    def encode_visual_anchor(self, sample: SparkARRawSample) -> Any:
        validate_raw_sample(sample)
        pixels = _pixels(sample.frames, device=self.device)[:, :, :1]
        return self._video_latents(pixels, seed=H3_VIDEO_VAE_SEED)[0]

    def encode_joint_prompt(self, sample: SparkARRawSample) -> tuple[Any, Any]:
        validate_raw_sample(sample)
        return self._joint_prompt(np.asarray(sample.frames)[0], sample.caption)

    def encode_silence_audio(self, sample: SparkARRawSample) -> Any:
        validate_raw_sample(sample)
        return self._silence_latents()

    def encode(
        self,
        *,
        sample_id: str,
        pixels: Any,
        caption: str,
        camera: Any,
        seed: int,
        audio_waveform: Any = None,
    ) -> Mapping[str, Any]:

        import torch

        audio_visual = self.format_version == H3_AV_PREENCODE_VERSION
        if audio_waveform is not None and not audio_visual:
            raise DataContractError(f"{self.format_version} preencode stores no per-sample audio")
        if not isinstance(camera, Mapping):
            raise DataContractError("H3 preencode camera must be a mapping")
        c2w = torch.as_tensor(camera.get("camera_c2w"), dtype=torch.float32)
        K = torch.as_tensor(camera.get("camera_K"), dtype=torch.float32)
        source_indices = torch.as_tensor(camera.get("source_frame_indices"), dtype=torch.long)
        prepared = _pixels(pixels, device=self.device)
        with torch.inference_mode():
            self._stage("video_vae")
            target = self._video_latents(prepared, seed=int(seed))[0]
            anchor = self._video_latents(prepared[:, :, :1], seed=int(seed))[0]
            self._stage("text_encoder")
            prompt, tags = self._joint_prompt(np.asarray(pixels)[0], str(caption))
            if audio_visual:
                present = audio_waveform is not None
                audio = self.encode_audio(audio_waveform) if present else self._silence_latents()
        values = {
            "target_latents": target,
            "anchor_latents": anchor,
            "prompt_embeds": prompt,
            "text_token_tags": tags,
            "source_frame_indices": source_indices.contiguous(),
            "camera_c2w": c2w.contiguous(),
            "camera_K": K.contiguous(),
        }
        if audio_visual:
            values["audio_latents"] = audio
            values["audio_present"] = torch.tensor(int(present), dtype=torch.uint8)
        validate_encoded_tensors(values, self.contract)
        return values


__all__ = [
    "H3_AUDIO_HOP_LENGTH",
    "H3_AUDIO_LATENTS",
    "H3_ENCODER_RESIDENCIES",
    "H3_SILENCE_METADATA",
    "H3_TEXT_ENCODER_LAYER",
    "H3_VIDEO_VAE_SEED",
    "SparkARReferenceCodec",
    "fp32_audio_encoding",
]
