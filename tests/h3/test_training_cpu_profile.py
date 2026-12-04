# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

import copy
from pathlib import Path
import pytest
from sparkstreamer.config import load_config
from sparkstreamer.errors import ConfigurationError
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract
ROOT=Path(__file__).resolve().parents[2]
NAMES=['stage0p5-av.yaml','causal-multi-dense-fm.yaml']


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch):
 monkeypatch.setenv('SPARKSTREAMER_RUN_ROOT','/shared/run')
 monkeypatch.setenv('SPARKSTREAMER_VALIDATION_ROOT','/local/validation')


def config(name):
 c=load_config(ROOT/'sparkstreamer' / 'configs'/name).mutable_copy()
 if name==NAMES[0]:
  c['train'].pop('stage0p5_av_scratch',None)
  c['train']['gradient_accumulation_steps']=1
  c['train']['global_batch_size']=12
  c['train']['optimizer']['warmup_steps']=500
  c['checkpoint']['ema']['decay']=0.9999
 elif name==NAMES[1]:
  c['train']['stage1_attention']='mask'
  c['train']['audio_layout']='prefix'
  for k in ('audio_lag_latents','audio_tail','audio_window_rule','audio_condition'):
   c['train'].pop(k,None)
  c['train']['audio_loss_weight']=0.0
  c['train']['gradient_accumulation_steps']=1
  c['train']['global_batch_size']=16
  c['train']['optimizer']['warmup_steps']=1000
  c['data']['preencode_version']='h3.158f.v1'
  c['data']['silent_v1_rows']=False
  c['validation']['generate_audio']=False
  c['validation']['passes']=['live','ema']
  c['validation']['num_inference_steps']=4
  for k in ('eval_sampler','history','loss_camera_conditions','loss_camera_chunks','loss_noise_levels'):
   c['validation'].pop(k,None)
 return c
def profile(c):
 c['distributed']['world_size']=4;c['train']['global_batch_size']=2
 c['train']['fsdp'].update(execution_profile='training_cpu_state_v1',prefetch=False)
 c['train']['optimizer']['state_device']='cpu';c['checkpoint']['ema']['device']='cpu'
 return c
@pytest.mark.parametrize('name',NAMES)
def test_profile_preserves_released_geometry_and_contract(name):
 released=config(name); experimental=profile(copy.deepcopy(released))
 assert validate_h3_config(experimental)==validate_h3_config(released)
 before=copy.deepcopy(released)
 a=_checkpoint_contract(config=released,encoder_profile={},silence_profile={},base_model={})
 assert released==before
 b=_checkpoint_contract(config=experimental,encoder_profile={},silence_profile={},base_model={})
 assert a!=b
 assert b.extras['execution_profile']=='training_cpu_state_v1'
 explicit=copy.deepcopy(released)
 explicit['train']['fsdp'].update(execution_profile='released',prefetch=True,cpu_offload=False,cpu_offload_roles=[])
 explicit['train']['optimizer']['state_device']='cuda'
 assert _checkpoint_contract(config=explicit,encoder_profile={},silence_profile={},base_model={})==a
@pytest.mark.parametrize('name',NAMES)
@pytest.mark.parametrize('path,value',[
 ('train.fsdp.prefetch',True),('train.fsdp.frozen_base_shard_size',4),
 ('train.fsdp.cpu_offload',True),('train.fsdp.cpu_offload_roles',['student']),
 ('train.optimizer.state_device','cuda'),('checkpoint.ema.device','cuda'),
 ('distributed.sequence_parallel_size',4),('distributed.world_size',8),
 ('train.global_batch_size',1),('model.adapter.rank',192),
 ('train.optimizer.warmup_steps',0),('data.pixel_frames',153),
])
def test_profile_rejects_semantics_or_placement_changes(name,path,value):
 c=profile(config(name));target=c
 for k in path.split('.')[:-1]:target=target[k]
 target[path.split('.')[-1]]=value
 with pytest.raises(ConfigurationError):validate_h3_config(c)
def test_stage2_rejected():
 c=config('causal-few-rola-d2-dmd-cd.yaml');c['train']['fsdp']['execution_profile']='training_cpu_state_v1'
 with pytest.raises(ConfigurationError):validate_h3_config(c)

def test_released_stage2_default_storage_normalization():
 c=config('causal-few-rola-d2-dmd-cd.yaml')
 a=_checkpoint_contract(config=c,encoder_profile={},silence_profile={},base_model={})
 c['train']['optimizer']['state_device']='cuda'
 c['train']['critic_optimizer']['state_device']='cuda'
 c['train']['fsdp'].update(execution_profile='released',prefetch=True)
 before=copy.deepcopy(c)
 assert _checkpoint_contract(config=c,encoder_profile={},silence_profile={},base_model={})==a
 assert c==before
