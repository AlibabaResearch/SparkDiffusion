# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

import pytest

from pathlib import Path

from vllm_omni.config import config_factory as factory_module
from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import StageExecutionType, load_deploy_config, merge_pipeline_deploy
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.diffusion.registry import _DIFFUSION_MODELS, _NO_CACHE_ACCELERATION

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_DEPLOY = Path(__file__).resolve().parents[2] / "sparkstreamer/serving/deploy/sparkstreamer_h3.yaml"


@pytest.mark.parametrize("model", ["SparkStreamer/SparkStreamer-H3", "/models/SparkStreamer-H3", "/models/sparkstreamer_h3"])
def test_name_discovery_selects_sparkar_topology_without_hf_metadata(monkeypatch, model):
    monkeypatch.setattr(StageConfigFactory, "get_hf_config", classmethod(lambda cls, **kwargs: None))
    monkeypatch.setattr(factory_module, "get_hf_file_to_dict", lambda *args, **kwargs: None)
    assert StageConfigFactory._try_infer_model_type(model, trust_remote_code=False) == "sparkstreamer_h3"


def test_native_registration_does_not_inherit_minimax_audio_reference_capabilities():
    assert _DIFFUSION_MODELS["SparkStreamerH3Pipeline"] == ("sparkstreamer.serving.pipeline", "", "SparkARPipeline")
    metadata = get_diffusion_model_metadata("SparkStreamerH3Pipeline")
    assert metadata.supports_multimodal_inputs
    assert metadata.max_multimodal_image_inputs == 1
    assert metadata.final_output_type == "video"
    assert not metadata.supports_mixed_reference_inputs
    assert not metadata.supports_latent_mask_editing
    assert "SparkStreamerH3Pipeline" in _NO_CACHE_ACCELERATION


def test_explicit_ar_deployment_keeps_sparkar_on_the_ar_diffusion_engine():
    topology = OMNI_PIPELINES["sparkstreamer_h3"]
    assert topology.default_deploy_config_name is None
    deploy = load_deploy_config(str(_DEPLOY))
    stages = merge_pipeline_deploy(topology, deploy)
    assert len(stages) == 1
    assert topology.stages[0].execution_type is StageExecutionType.DIFFUSION
    assert topology.stages[0].final_output_type == "video"
    stage = stages[0]
    assert stage.yaml_engine_args["max_num_seqs"] == 1
    assert stage.yaml_engine_args["model_class_name"] == "SparkStreamerH3Pipeline"
    assert stage.yaml_engine_args["engine_backend"].endswith("ar_diffusion.engine.ARDiffusionEngine")
