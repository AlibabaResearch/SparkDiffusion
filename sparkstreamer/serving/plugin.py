# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations


def sparkstreamer_transformer_config_subfolder(*, model: str | None, revision: str | None = None) -> str:
    if model is None:
        return "transformer"
    from vllm.transformers_utils.repo_utils import file_or_path_exists

    nested = "SolarWM-h3-33B-base/transformer"
    return nested if file_or_path_exists(model, f"{nested}/config.json", revision=revision) else "transformer"


from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType, StagePipelineConfig

SPARKSTREAMER_H3_PIPELINE = PipelineConfig(
    model_type="sparkstreamer_h3",
    model_arch="SparkStreamerH3Pipeline",
    diffusers_class_name="SparkStreamerH3Pipeline",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="diffusion",
            execution_type=StageExecutionType.DIFFUSION,
            input_sources=(),
            final_output=True,
            final_output_type="video",
            model_arch="SparkStreamerH3Pipeline",
        ),
    ),
)


MODEL_ARCH = "SparkStreamerH3Pipeline"
MODEL_CLASS = "SparkARPipeline"
MODEL_TYPE = "sparkstreamer_h3"
_PIPELINE_MODULE = "sparkstreamer.serving.pipeline"


def _build_qat(**kw):
    from .quantization import QATMixedConfig

    return QATMixedConfig(**kw)


def _build_qat_noop(**kw):
    from .quantization import QATNoOpConfig

    return QATNoOpConfig(**kw)


def register() -> None:
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, register_pipeline
    from vllm_omni.diffusion.model_metadata import _DIFFUSION_MODEL_METADATA, DiffusionModelMetadata
    from vllm_omni.diffusion.registry import _DIFFUSION_MODELS, _NO_CACHE_ACCELERATION, register_diffusion_model
    from vllm_omni.model_extras.registry import _EXTRA_SPECS
    from vllm_omni.quantization.factory import _OVERRIDES, register_quantization_override


    if MODEL_ARCH not in _DIFFUSION_MODELS:
        register_diffusion_model(MODEL_ARCH, _PIPELINE_MODULE, MODEL_CLASS)
    if MODEL_TYPE not in OMNI_PIPELINES:
        register_pipeline(SPARKSTREAMER_H3_PIPELINE)
    _NO_CACHE_ACCELERATION.add(MODEL_ARCH)
    _DIFFUSION_MODEL_METADATA.setdefault(
        MODEL_ARCH,
        DiffusionModelMetadata(
            supports_multimodal_inputs=True,
            max_multimodal_image_inputs=1,
            final_output_type="video",
        ),
    )
    _EXTRA_SPECS.setdefault(
        MODEL_ARCH,
        {"transformer_config_subfolder_resolver": sparkstreamer_transformer_config_subfolder},
    )
    if "qat" not in _OVERRIDES:
        register_quantization_override("qat", _build_qat)
    if "qat_noop" not in _OVERRIDES:
        register_quantization_override("qat_noop", _build_qat_noop)
