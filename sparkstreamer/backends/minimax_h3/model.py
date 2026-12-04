# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

try:
    import torch
    from diffusers.models.attention_dispatch import dispatch_attention_fn
    from diffusers.models.transformers.transformer_minimax_h3 import (
        MINIMAX_H3_MODALITY_NUM,
        MiniMaxH3AttnProcessor,
        MiniMaxH3Transformer3DModel,
        MiniMaxH3TransformerBlock,
        MiniMaxH3TransformerOutput,
        _apply_rotary_emb,
    )
    from diffusers.utils import apply_lora_scale
    from torch.nn.attention.flex_attention import (
        flex_attention as _native_flex_attention,
    )
except (ImportError, ModuleNotFoundError) as exc:
    raise ImportError(
        "The SparkStreamer adapter requires a diffusers build containing "
        "MiniMaxH3Transformer3DModel (and its matching torch dependency)."
    ) from exc

from .anyflow_conditioning import SparkARAnyFlowConditioningMixin
from .camera import fixed_intrinsics_like
from .diffusers_compat import patch_minimax_h3_parameter_dtype
from .distributed import (
    get_sp_rank,
    get_sp_size,
    is_sequence_parallel_enabled,
    prepare_flex_attention_input,
    validate_packed_attention_mask,
)
from .distributed import (
    sequence_all_gather as sequence_model_parallel_all_gather,
)
from .distributed import (
    sequence_all_to_all as sequence_model_parallel_all_to_all_4D,
)
from .distributed import (
    shard_stage0p5_packed_sequence as shard_packed_sequence,
)
from .distributed import (
    state as get_sequence_parallel_state,
)

get_parameter_dtype = patch_minimax_h3_parameter_dtype()


FusedPrope = Callable[
    ..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]
]


def _inductor_flex_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: Any,
) -> torch.Tensor:

    if not torch.compiler.is_dynamo_compiling():
        raise RuntimeError(
            "H3 Stage1 FlexAttention escaped its Inductor graph; refusing the dense eager fallback"
        )
    return _native_flex_attention(
        query,
        key,
        value,
        block_mask=block_mask,
    )


def _training_flex_attention(query, key, value, block_mask):
    return _inductor_flex_attention(query, key, value, block_mask)


def _validation_flex_attention(query, key, value, block_mask):
    return _inductor_flex_attention(query, key, value, block_mask)


def _compile_flex_attention(entry):
    return torch.compile(
        entry,
        backend="inductor",
        fullgraph=True,
        dynamic=True,
        mode="max-autotune-no-cudagraphs",
    )


_compiled_training_flex_attention = _compile_flex_attention(_training_flex_attention)
_compiled_validation_flex_attention = _compile_flex_attention(_validation_flex_attention)


def _compiled_h3_flex_attention(query, key, value, block_mask, *, training=True):
    compiled = (
        _compiled_training_flex_attention if training else _compiled_validation_flex_attention
    )
    return compiled(query, key, value, block_mask)


@dataclass(frozen=True)
class SparkARAttentionControl:

    attention_mask: Any
    fused_prope: bool | FusedPrope | None
    prope_token_indices: torch.Tensor | None
    prope_frame_ids: torch.Tensor | None
    cam_viewmats: torch.Tensor | None
    cam_K: torch.Tensor | None
    prope_kwargs: dict[str, Any] | None
    sgf_attention: Any = None
    sequence_lengths: tuple[int, ...] = ()
    lora_roles: Any = None


def _is_flex_block_mask(mask: Any) -> bool:

    return (
        mask is not None and type(mask).__name__ == "BlockMask" and hasattr(mask, "kv_num_blocks")
    )


def _default_prope() -> FusedPrope:

    try:
        from .torch_prope import prope_qkv
    except (ImportError, ModuleNotFoundError) as exc:
        raise ImportError(
            "fused PRoPE was requested, but h3.torch_prope.prope_qkv is unavailable"
        ) from exc
    return prope_qkv


def _normalise_camera_rows(
    tensor: torch.Tensor,
    *,
    name: str,
    batch_size: int,
    num_selected_rows: int,
    frame_ids: torch.Tensor | None,
    matrix_size: int,
) -> torch.Tensor:

    if tensor.ndim != 4 or tuple(tensor.shape[-2:]) != (matrix_size, matrix_size):
        raise ValueError(
            f"{name} must be [B,N,{matrix_size},{matrix_size}], got {tuple(tensor.shape)}"
        )
    if tensor.shape[0] not in (1, batch_size):
        raise ValueError(
            f"{name} batch {tensor.shape[0]} cannot serve attention batch {batch_size}"
        )
    if tensor.shape[0] == 1 and batch_size != 1:
        tensor = tensor.expand(batch_size, -1, -1, -1)
    if tensor.shape[1] == num_selected_rows:
        return tensor
    if frame_ids is None:
        raise ValueError(
            f"{name} has {tensor.shape[1]} camera frames "
            f"for {num_selected_rows} selected token rows; "
            "pass prope_frame_ids to expand frame-aligned cameras"
        )
    frame_ids = frame_ids.to(device=tensor.device, dtype=torch.long)
    if frame_ids.ndim != 1 or frame_ids.numel() != num_selected_rows:
        raise ValueError(
            f"prope_frame_ids must have {num_selected_rows} entries, got {tuple(frame_ids.shape)}"
        )
    if frame_ids.numel() and (int(frame_ids.min()) < 0 or int(frame_ids.max()) >= tensor.shape[1]):
        raise ValueError(f"prope_frame_ids addresses outside {name}'s {tensor.shape[1]} frames")
    return tensor.index_select(1, frame_ids)


class SparkARH3AttnProcessor(MiniMaxH3AttnProcessor):

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: Any = None,
    ) -> torch.Tensor:
        if not isinstance(attention_mask, SparkARAttentionControl):
            return super().__call__(attn, hidden_states, rotary_emb, attention_mask)
        if rotary_emb is None:
            raise ValueError("SparkStreamer block attention requires native MM-RoPE")
        control = attention_mask
        if control.sequence_lengths:
            get_sequence_parallel_state().sequence_lengths = control.sequence_lengths
        return SparkARH3Transformer3DModel._attention_forward(
            attn,
            hidden_states,
            rotary_emb,
            control.attention_mask,
            fused_prope=control.fused_prope,
            prope_token_indices=control.prope_token_indices,
            prope_frame_ids=control.prope_frame_ids,
            cam_viewmats=control.cam_viewmats,
            cam_K=control.cam_K,
            prope_kwargs=control.prope_kwargs,
            sgf_attention=control.sgf_attention,
        )


class DeterministicRefinerAttnProcessor(MiniMaxH3AttnProcessor):

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: Any = None,
    ) -> torch.Tensor:
        if rotary_emb is not None or attention_mask is not None:
            raise ValueError("the H3 token refiner attends without rotary or mask")
        from flash_attn import flash_attn_func

        query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        hidden_states = flash_attn_func(
            query.contiguous(), key.contiguous(), value.contiguous(),
            dropout_p=0.0, causal=False, deterministic=True,
        )
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        hidden_states = attn.to_out[0](hidden_states)
        return attn.to_out[1](hidden_states)


class SparkARH3Transformer3DModel(SparkARAnyFlowConditioningMixin, MiniMaxH3Transformer3DModel):

    def use_deterministic_refiner_attention(self) -> None:

        for block in self.token_refiner.refiner_blocks:
            if block.attn.fused_projections:
                raise ValueError("deterministic refiner attention expects unfused projections")
            block.attn.set_processor(DeterministicRefinerAttnProcessor())

    def _install_sparkar_processors(self) -> None:

        for layer_index, block in enumerate(self.transformer_blocks):
            block.attn.set_processor(SparkARH3AttnProcessor())
            block.attn.h3_layer_index = layer_index

    @classmethod
    def from_config(
        cls,
        config: Any = None,
        return_unused_kwargs: bool = False,
        **kwargs: Any,
    ) -> Any:

        result = super().from_config(
            config,
            return_unused_kwargs=return_unused_kwargs,
            **kwargs,
        )
        if return_unused_kwargs:
            model, unused_kwargs = result
            model._install_sparkar_processors()
            return model, unused_kwargs
        result._install_sparkar_processors()
        return result

    @classmethod
    def strict_from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any):

        kwargs.pop("output_loading_info", None)
        model, loading_info = cls.from_pretrained(
            pretrained_model_name_or_path,
            output_loading_info=True,
            **kwargs,
        )
        problems = {
            name: loading_info.get(name)
            for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            if loading_info.get(name)
        }
        if problems:
            raise RuntimeError(f"MiniMax-H3 checkpoint did not strict-load: {problems}")
        return model

    @staticmethod
    def _prepare_prope(
        *,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        fused_prope: bool | FusedPrope | None,
        prope_token_indices: torch.Tensor | None,
        prope_frame_ids: torch.Tensor | None,
        cam_viewmats: torch.Tensor | None,
        cam_K: torch.Tensor | None,
        prope_kwargs: dict[str, Any] | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Callable[[torch.Tensor], torch.Tensor] | None,
        torch.Tensor | None,
    ]:
        cameras_present = cam_viewmats is not None or cam_K is not None
        if fused_prope is False:
            return query, key, value, None, None
        if not cameras_present and fused_prope is not True and not callable(fused_prope):
            return query, key, value, None, None
        if cam_viewmats is None or cam_K is None:
            raise ValueError("fused PRoPE requires both cam_viewmats and cam_K")
        if prope_token_indices is None:
            raise ValueError(
                "fused PRoPE requires explicit prope_token_indices; "
                "token_tags cannot distinguish Qwen vision rows"
            )

        indices = prope_token_indices.to(device=query.device, dtype=torch.long)
        if indices.ndim != 1:
            raise ValueError(
                f"prope_token_indices must be one-dimensional, got {tuple(indices.shape)}"
            )
        if indices.numel() == 0:
            return query, key, value, None, indices
        if int(indices.min()) < 0 or int(indices.max()) >= query.shape[1]:
            raise ValueError("prope_token_indices contains an out-of-range packed row")
        if torch.unique(indices).numel() != indices.numel():
            raise ValueError("prope_token_indices must not contain duplicates")

        viewmats = _normalise_camera_rows(
            cam_viewmats,
            name="cam_viewmats",
            batch_size=query.shape[0],
            num_selected_rows=indices.numel(),
            frame_ids=prope_frame_ids,
            matrix_size=4,
        ).to(device=query.device)
        intrinsics = _normalise_camera_rows(
            cam_K,
            name="cam_K",
            batch_size=query.shape[0],
            num_selected_rows=indices.numel(),
            frame_ids=prope_frame_ids,
            matrix_size=3,
        ).to(device=query.device)
        intrinsics = fixed_intrinsics_like(intrinsics)
        if callable(fused_prope):
            selected_q = query.index_select(1, indices).transpose(1, 2)
            selected_k = key.index_select(1, indices).transpose(1, 2)
            selected_v = value.index_select(1, indices).transpose(1, 2)
            selected_q, selected_k, selected_v, apply_output = fused_prope(
                selected_q,
                selected_k,
                selected_v,
                viewmats=viewmats,
                Ks=intrinsics,
                **(prope_kwargs or {}),
            )
            query = query.index_copy(1, indices, selected_q.transpose(1, 2))
            key = key.index_copy(1, indices, selected_k.transpose(1, 2))
            value = value.index_copy(1, indices, selected_v.transpose(1, 2))
            return query, key, value, apply_output, indices
        else:
            dtype = query.dtype
            batch, sequence = query.shape[:2]
            full_viewmats = (
                torch.eye(4, device=query.device, dtype=dtype)
                .view(1, 1, 4, 4)
                .expand(batch, sequence, 4, 4)
                .clone()
            )
            full_intrinsics = (
                torch.eye(3, device=query.device, dtype=dtype)
                .view(1, 1, 3, 3)
                .expand(batch, sequence, 3, 3)
                .clone()
            )
            full_viewmats = full_viewmats.index_copy(1, indices, viewmats.to(dtype))
            full_intrinsics = full_intrinsics.index_copy(1, indices, intrinsics.to(dtype))
            query, key, value, apply_output = _default_prope()(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                viewmats=full_viewmats,
                Ks=full_intrinsics,
                **(prope_kwargs or {}),
            )
            return (
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                apply_output,
                None,
            )

    @staticmethod
    def _sgf_attention_forward(attn, query, key, value, control):
        from .sgf_attention import sgf_attention as attend_sgf
        from .sgf_attention_av import SparkARSGFAttentionAV, sgf_attention_av

        if isinstance(control, SparkARSGFAttentionAV):
            attend_sgf = sgf_attention_av

        sp_enabled = is_sequence_parallel_enabled()
        if sp_enabled:
            if attn.heads % get_sp_size():
                raise ValueError("H3 SGF heads must be divisible by SP size")
            query = sequence_model_parallel_all_to_all_4D(query, scatter_dim=2, gather_dim=1)
            key = sequence_model_parallel_all_to_all_4D(key, scatter_dim=2, gather_dim=1)
            value = sequence_model_parallel_all_to_all_4D(value, scatter_dim=2, gather_dim=1)

        def segment_attention(q, k, v):
            from flash_attn import flash_attn_func

            return flash_attn_func(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                dropout_p=0.0,
                causal=False,
                deterministic=control.deterministic_attention,
            )

        rola = getattr(attn, "rola", None)
        attended = attend_sgf(
            query,
            key,
            value,
            control=control,
            layer=attn.h3_layer_index,
            apply_rotary=_apply_rotary_emb,
            attend=segment_attention,
            rola=rola,
            rola_context=getattr(attn, "rola_context", None),
            rola_head_offset=get_sp_rank() * query.shape[2] if sp_enabled and rola is not None else 0,
        )
        if sp_enabled:
            attended = sequence_model_parallel_all_to_all_4D(attended, scatter_dim=1, gather_dim=2)
        attended = attended.flatten(2, 3).type_as(query)
        return attn.to_out[1](attn.to_out[0](attended))

    @classmethod
    def _attention_forward(
        cls,
        attn: Any,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Any,
        *,
        fused_prope: bool | FusedPrope | None,
        prope_token_indices: torch.Tensor | None,
        prope_frame_ids: torch.Tensor | None,
        cam_viewmats: torch.Tensor | None,
        cam_K: torch.Tensor | None,
        prope_kwargs: dict[str, Any] | None,
        sgf_attention: Any = None,
    ) -> torch.Tensor:
        if attn.fused_projections:
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if sgf_attention is not None:
            return cls._sgf_attention_forward(attn, query, key, value, sgf_attention)

        query = _apply_rotary_emb(query, *rotary_emb)
        key = _apply_rotary_emb(key, *rotary_emb)
        query, key, value, apply_output, prope_indices = cls._prepare_prope(
            query=query,
            key=key,
            value=value,
            fused_prope=fused_prope,
            prope_token_indices=prope_token_indices,
            prope_frame_ids=prope_frame_ids,
            cam_viewmats=cam_viewmats,
            cam_K=cam_K,
            prope_kwargs=prope_kwargs,
        )

        sp_enabled = is_sequence_parallel_enabled()
        if sp_enabled:
            sp_size = get_sp_size()
            if attn.heads % sp_size:
                raise RuntimeError(
                    f"MiniMax-H3 attention heads={attn.heads} must be divisible "
                    f"by sp_size={sp_size}"
                )
            query = sequence_model_parallel_all_to_all_4D(query, scatter_dim=2, gather_dim=1)
            key = sequence_model_parallel_all_to_all_4D(key, scatter_dim=2, gather_dim=1)
            value = sequence_model_parallel_all_to_all_4D(value, scatter_dim=2, gather_dim=1)

        if _is_flex_block_mask(attention_mask):
            expected_shape = (int(query.shape[1]), int(key.shape[1]))
            if tuple(attention_mask.seq_lengths) != expected_shape:
                raise ValueError(
                    "H3 FlexAttention BlockMask/QK shape mismatch: "
                    f"mask={tuple(attention_mask.seq_lengths)} qk={expected_shape}"
                )
            if (
                query.device.type != "cuda"
                or key.device != query.device
                or value.device != query.device
            ):
                raise RuntimeError("H3 Stage1 FlexAttention requires Q/K/V on one CUDA device")
            query = prepare_flex_attention_input(query)
            key = prepare_flex_attention_input(key)
            value = prepare_flex_attention_input(value)
            attended = _compiled_h3_flex_attention(
                query,
                key,
                value,
                attention_mask,
                training=attn.training,
            ).transpose(1, 2)
        else:
            attended = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                backend=getattr(attn.processor, "_attention_backend", None),
                parallel_config=getattr(attn.processor, "_parallel_config", None),
            )

        if sp_enabled:
            attended = sequence_model_parallel_all_to_all_4D(attended, scatter_dim=1, gather_dim=2)

        if apply_output is not None:
            if prope_indices is None:
                attended = apply_output(attended.transpose(1, 2)).transpose(1, 2)
            elif prope_indices.numel():
                selected = attended.index_select(1, prope_indices).transpose(1, 2)
                selected = apply_output(selected).transpose(1, 2)
                attended = attended.index_copy(1, prope_indices, selected)
        attended = attended.flatten(2, 3).type_as(query)
        attended = attn.to_out[0](attended)
        return attn.to_out[1](attended)

    @apply_lora_scale("attention_kwargs")
    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
        *,
        r_timestep: torch.Tensor | None = None,
        attention_mask: Any = None,
        stage1_block_mask: Any = None,
        fused_prope: bool | FusedPrope | None = None,
        prope_token_indices: torch.Tensor | None = None,
        prope_frame_ids: torch.Tensor | None = None,
        cam_viewmats: torch.Tensor | None = None,
        cam_K: torch.Tensor | None = None,
        prope_kwargs: dict[str, Any] | None = None,
        stage0p5_sequence_parallel: bool = False,
        packed_sequence_parallel: bool | None = None,
        sgf_attention: Any = None,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:

        del attention_kwargs
        if attention_mask is not None and stage1_block_mask is not None:
            raise ValueError("pass only one of attention_mask and stage1_block_mask")
        if stage1_block_mask is not None:
            attention_mask = stage1_block_mask
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(f"position_ids must be [sequence,3], got {tuple(position_ids.shape)}")
        sequence_length = position_ids.shape[0]
        if token_tags.shape != (sequence_length,) or timestep_indices.shape != (sequence_length,):
            raise ValueError(
                "token_tags and timestep_indices must match the packed sequence length"
            )
        sp_enabled = is_sequence_parallel_enabled()
        if stage0p5_sequence_parallel and packed_sequence_parallel is False:
            raise ValueError("conflicting H3 sequence-parallel flags")
        requested_sp = (
            bool(stage0p5_sequence_parallel)
            if packed_sequence_parallel is None
            else bool(packed_sequence_parallel)
        )
        if sp_enabled != requested_sp:
            raise RuntimeError(
                "MiniMax-H3 SP runtime/forward contract mismatch: "
                f"runtime_sp={get_sp_size()} "
                f"packed_sequence_parallel={requested_sp}"
            )
        if sp_enabled:
            validate_packed_attention_mask(attention_mask, total_tokens=sequence_length)
        if sgf_attention is not None:
            if attention_mask is not None or fused_prope is not True:
                raise ValueError("H3 SGF requires its own segmented attention and fused PRoPE")
            from .sgf_attention import prepare_sgf_rotaries
            from .sgf_attention_av import SparkARSGFAttentionAV, prepare_sgf_rotaries_av

            prepare = prepare_sgf_rotaries_av if isinstance(sgf_attention, SparkARSGFAttentionAV) else prepare_sgf_rotaries
            sgf_attention = prepare(sgf_attention, self.rope)
        sgf_plus = getattr(self, "_h3_sgf_plus", None)
        lora_roles = None
        condition_copy = 0
        if sgf_plus is not None:
            if sgf_attention is None:
                raise ValueError("an SGF+ student runs only SGF rollout and replay forwards")
            from dataclasses import replace as replace_control

            from .sgf_plus import condition_copy_rows, local_roles, sgf_plus_row_roles

            if sgf_plus.condition_role == "per_role" and sgf_attention.mode == "replay":
                if prope_token_indices is not None or cam_viewmats is not None:
                    raise ValueError("SGF+ per_role replay expects SGF's own camera handling")
                condition_copy = condition_copy_rows(sgf_attention)
                sgf_attention = replace_control(sgf_attention, condition_copy=condition_copy)
            lora_roles = local_roles(
                sgf_plus_row_roles(
                    sgf_attention,
                    sequence_length + condition_copy,
                    condition_role=sgf_plus.condition_role,
                    device=hidden_states.device,
                ),
                sp_enabled=sp_enabled,
            )

        video_embeds = self.proj_in(hidden_states.to(get_parameter_dtype(self.proj_in)))
        audio_embeds = self.audio_proj_in(
            audio_hidden_states.to(get_parameter_dtype(self.audio_proj_in))
        )
        text_embeds = self.context_embedder(
            encoder_hidden_states.to(get_parameter_dtype(self.context_embedder))
        )
        text_copy = None
        if sgf_plus is None:
            text_embeds = self.token_refiner(text_embeds)
        else:
            from .sgf_plus import refiner_writes, run_token_refiner

            context = text_embeds
            text_embeds = run_token_refiner(self.token_refiner, context, refiner_writes(sgf_plus, sgf_attention))
            if condition_copy:
                text_copy = run_token_refiner(self.token_refiner, context, False)
        packed = text_embeds.new_zeros(
            (text_embeds.shape[0], sequence_length, text_embeds.shape[-1])
        )
        packed = packed.index_copy(1, text_indices, text_embeds)
        packed = packed.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
        packed = packed.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))
        if condition_copy:
            duplicate = packed[:, :condition_copy].index_copy(1, text_indices, text_copy)
            packed = torch.cat((packed, duplicate), dim=1)
            position_ids = torch.cat((position_ids, position_ids[:condition_copy]), dim=0)
            token_tags = torch.cat((token_tags, token_tags[:condition_copy]), dim=0)
            timestep_indices = torch.cat((timestep_indices, timestep_indices[:condition_copy]), dim=0)
            sequence_length += condition_copy

        temb = self._time_condition(timestep, r_timestep, parameter_dtype=get_parameter_dtype)
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags
        if sp_enabled:
            shard = shard_packed_sequence(
                hidden_states=packed,
                position_ids=position_ids,
                token_tags=token_tags,
                timestep_indices=timestep_indices,
                prope_token_indices=prope_token_indices,
                prope_frame_ids=prope_frame_ids,
                camera_viewmats=cam_viewmats,
                camera_K=cam_K,
            )
            packed = shard.hidden_states
            position_ids = shard.position_ids
            token_tags = shard.token_tags
            timestep_indices = shard.timestep_indices
            adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags
            prope_token_indices = shard.prope_token_indices
            prope_frame_ids = shard.prope_frame_ids
            cam_viewmats = shard.camera_viewmats
            cam_K = shard.camera_K
        rotary_emb = self.rope(position_ids)
        needs_control = (
            _is_flex_block_mask(attention_mask)
            or lora_roles is not None
            or fused_prope is not None
            or cam_viewmats is not None
            or cam_K is not None
            or prope_token_indices is not None
            or prope_frame_ids is not None
            or prope_kwargs is not None
        )
        attention_control = (
            SparkARAttentionControl(
                attention_mask=attention_mask,
                fused_prope=fused_prope,
                prope_token_indices=prope_token_indices,
                prope_frame_ids=prope_frame_ids,
                cam_viewmats=cam_viewmats,
                cam_K=cam_K,
                prope_kwargs=prope_kwargs,
                sgf_attention=sgf_attention,
                sequence_lengths=shard.sequence_lengths if sp_enabled else (),
                lora_roles=lora_roles,
            )
            if needs_control
            else attention_mask
        )
        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:

                def custom_forward(
                    states: torch.Tensor, current_block: Any = block
                ) -> torch.Tensor:
                    return current_block(states, temb, adaln_indices, rotary_emb, attention_control)

                packed = self._gradient_checkpointing_func(custom_forward, packed)
            else:
                packed = block(packed, temb, adaln_indices, rotary_emb, attention_control)

        packed = self.norm_out(packed, temb, timestep_indices).to(
            get_parameter_dtype(self.proj_out)
        )
        video_packed_output = self.proj_out(packed)
        audio_packed_output = self.audio_proj_out(packed)
        if sp_enabled:
            video_packed_output = sequence_model_parallel_all_gather(video_packed_output, dim=1)
            audio_packed_output = sequence_model_parallel_all_gather(audio_packed_output, dim=1)
            if (
                int(video_packed_output.shape[1]) != sequence_length
                or int(audio_packed_output.shape[1]) != sequence_length
            ):
                raise RuntimeError(
                    "MiniMax-H3 SP output gather did not restore the full packed "
                    f"sequence={sequence_length}: video={video_packed_output.shape[1]} "
                    f"audio={audio_packed_output.shape[1]}"
                )
        video_output = video_packed_output.index_select(1, video_indices)
        audio_output = audio_packed_output.index_select(1, audio_indices)
        if not return_dict:
            return video_output, audio_output
        return MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)


__all__ = [
    "FusedPrope",
    "SparkARAttentionControl",
    "MiniMaxH3TransformerBlock",
    "SparkARH3AttnProcessor",
    "SparkARH3Transformer3DModel",
]
