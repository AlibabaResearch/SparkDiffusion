# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from typing import Any

from .sgf_attention import SparkARSGFAttention
from .stage1 import SparkARStage1Core


def segment_cameras(layout: Any, views: Any, intrinsics: Any, frame_ids: Any) -> tuple[Any, Any]:
    import torch

    rows = int(layout.rows_per_video_frame)
    frames = int(layout.num_clean_video_rows) // rows
    if frame_ids is not None:
        if views.shape[1] != frames or intrinsics.shape[1] != frames:
            raise ValueError("segmented Stage1 needs one camera per target latent")
        anchor = int(layout.camera_frame_ids[0])
        if not bool((layout.camera_frame_ids[: layout.num_condition_video_rows] == anchor).all()):
            raise ValueError("segmented Stage1 supports a single anchor camera")
        return (
            torch.cat((views[:, anchor : anchor + 1], views), dim=1),
            torch.cat((intrinsics[:, anchor : anchor + 1], intrinsics), dim=1),
        )
    anchor_rows = int(layout.num_condition_video_rows)
    expected = anchor_rows + 2 * frames * rows
    if views.shape[1] != expected or intrinsics.shape[1] != expected:
        raise ValueError("segmented Stage1 token cameras differ from the Stage1 layout")
    outputs = []
    for value in (views, intrinsics):
        target = value[:, anchor_rows : anchor_rows + frames * rows].unflatten(1, (frames, rows))
        anchor = value[:, :anchor_rows]
        if not torch.equal(target, target[:, :, :1].expand_as(target)) or not torch.equal(
            anchor, anchor[:, :1].expand_as(anchor)
        ):
            raise ValueError("segmented Stage1 needs one camera per latent; spatial cameras differ")
        outputs.append(torch.cat((anchor[:, :1], target[:, :, 0]), dim=1))
    return outputs[0], outputs[1]


class SparkARStage1SegmentedCore(SparkARStage1Core):

    def __init__(
        self,
        *args: Any,
        position_mode: str = "local",
        clean_history: str = "window",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.position_mode = position_mode
        self.clean_history = clean_history

    def attention_inputs(self, layout: Any, views: Any, intrinsics: Any, frame_ids: Any) -> dict:
        viewmats, camera_K = segment_cameras(layout, views, intrinsics, frame_ids)
        chunk_rows = 5 * int(layout.rows_per_video_frame)
        if int(layout.num_clean_video_rows) % chunk_rows:
            raise ValueError("segmented Stage1 needs whole 5-latent chunks")
        return {
            "sgf_attention": SparkARSGFAttention(
                layout,
                viewmats,
                camera_K,
                "replay",
                num_chunks=int(layout.num_clean_video_rows) // chunk_rows,
                position_mode=self.position_mode,
                clean_history=self.clean_history,
                rola_checkpoint=bool(self.train.get("rola_chunk_checkpoint", False)),
                deterministic_attention=bool(self.train.get("deterministic_attention", False)),
            )
        }


    def generate(self, batch: Any, *, noise_seed: int, num_inference_steps: int) -> Any:
        from types import SimpleNamespace

        from .stage2 import SparkARSGFCore

        if batch.rollout_camera_viewmats is None or batch.rollout_camera_K is None:
            raise ValueError("Stage1-R inference requires the source rollout cameras")
        source = SimpleNamespace(
            prompt_embeds=batch.prompt_embeds,
            text_token_tags=batch.text_token_tags,
            anchor_latents=batch.anchor_latents,
            camera_viewmats=batch.rollout_camera_viewmats[:47],
            camera_K=batch.rollout_camera_K[:47],
        )
        return SparkARSGFCore(self.model, self.silence, self.device).generate(
            source, noise_seed=noise_seed, num_inference_steps=num_inference_steps
        )


__all__ = ["SparkARStage1SegmentedCore", "segment_cameras"]
