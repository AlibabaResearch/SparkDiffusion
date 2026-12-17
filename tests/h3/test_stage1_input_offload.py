# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

import copy
from contextlib import contextmanager
import pytest
import torch
from sparkstreamer.errors import ConfigurationError
from sparkstreamer.backends.minimax_h3.config import validate_h3_config
from sparkstreamer.backends.minimax_h3.runtime import _checkpoint_contract
from sparkstreamer.backends.minimax_h3.fsdp import _checkpoint_input_wrapper
from sparkstreamer.backends.minimax_h3.ema import SparkARShardedEMA
from pathlib import Path
from sparkstreamer.config import load_config
ROOT=Path(__file__).resolve().parents[2]
NAMES=['stage0p5-av.yaml','causal-multi-dense-fm.yaml']


@pytest.fixture(autouse=True)
def _run_roots(monkeypatch):
 monkeypatch.setenv('SPARKSTREAMER_RUN_ROOT','/shared/run')
 monkeypatch.setenv('SPARKSTREAMER_VALIDATION_ROOT','/local/validation')


def config(name):
 c=load_config(ROOT/'sparkstreamer' / 'configs'/name).mutable_copy()
 c['train']['gradient_accumulation_steps']=1
 c['train']['global_batch_size']=c['distributed']['world_size']//c['distributed']['sequence_parallel_size']
 return c
def profile(c):
 c['distributed']['world_size']=4;c['train']['global_batch_size']=2
 c['train']['fsdp'].update(execution_profile='training_cpu_state_v1',prefetch=False)
 c['train']['optimizer']['state_device']='cpu';c['checkpoint']['ema']['device']='cpu'
 return c


def offloaded():
 c=profile(config(NAMES[1]));c['train']['fsdp'].update(execution_profile='stage1_cpu_input_offload_v1',activation_input_offload_blocks=8)
 return c


def test_storage_profile_keeps_native_stage1_and_unique_contract():
 c=offloaded();old=profile(config(NAMES[1]))
 assert validate_h3_config(c)==validate_h3_config(old)
 a=_checkpoint_contract(config=c,encoder_profile={},silence_profile={},base_model={})
 b=_checkpoint_contract(config=old,encoder_profile={},silence_profile={},base_model={})
 assert a!=b
 assert a.extras['activation_input_storage']=='cpu_pinned_checkpoint_input'
 assert a.extras['activation_input_offload_blocks']==8

@pytest.mark.parametrize('value',[0,51,-1,True,8.0,'8'])
def test_bad_count_rejected(value):
 c=offloaded();c['train']['fsdp']['activation_input_offload_blocks']=value
 with pytest.raises(ConfigurationError):validate_h3_config(c)

@pytest.mark.parametrize('stage',['stage0p5','stage2'])
def test_other_stages_rejected(stage):
 c=offloaded();c['train']['stage']=stage
 with pytest.raises(ConfigurationError):validate_h3_config(c)


def test_old_cpu_profile_rejects_implicit_offload():
 c=profile(config(NAMES[1]));c['train']['fsdp']['activation_input_offload_blocks']=8
 with pytest.raises(ConfigurationError):validate_h3_config(c)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA exact storage test')
def test_cuda_checkpoint_input_math_rng_names_and_ema(monkeypatch):
 import torch.distributed.algorithms._checkpoint.checkpoint_wrapper as cw
 import importlib
 cw=importlib.import_module('torch.distributed.algorithms._checkpoint.checkpoint_wrapper')
 official=cw.save_on_cpu;packed=[]
 @contextmanager
 def tracked(*args,**kwargs):
  context=official(*args,**kwargs)
  pack=context.pack_hook
  def audit(tensor):
   value=pack(tensor);packed.append((tensor.numel(),tensor.device.type,value[1].device.type))
   return value
  context.pack_hook=audit
  with context:yield
 monkeypatch.setattr(cw,'save_on_cpu',tracked)
 class Block(torch.nn.Module):
  def __init__(self):
   super().__init__();self.base=torch.nn.Linear(32,32);self.base.requires_grad_(False)
   self.lora_A=torch.nn.Linear(32,8,bias=False);self.lora_B=torch.nn.Linear(8,32,bias=False)
   self.drop=torch.nn.Dropout(.25)
  def forward(self,x,*,gain):return (self.base(x)+self.lora_B(self.lora_A(self.drop(x))))*gain
 torch.manual_seed(17)
 base=Block().cuda();off=copy.deepcopy(base)
 p0=[p for p in base.parameters() if p.requires_grad];p1=[p for p in off.parameters() if p.requires_grad]
 reference=_checkpoint_input_wrapper(0)(base);parked=_checkpoint_input_wrapper(1)(off)
 assert list(reference.state_dict())==list(parked.state_dict())
 assert list(reference.named_parameters())[0][0]==list(parked.named_parameters())[0][0]
 assert [id(p) for p in parked.parameters() if p.requires_grad]==[id(p) for p in p1]
 x=torch.randn(64,32,device='cuda');gain=torch.tensor(.7,device='cuda')
 rng=torch.cuda.get_rng_state()
 for model in (reference,parked):
  torch.cuda.set_rng_state(rng)
  with torch.no_grad():
   for _ in range(3):model(x,gain=gain)
 assert packed==[], 'three no-grad calls must not park a backward input graph'
 def execute(model):
  torch.cuda.set_rng_state(rng)
  y=model(x,gain=gain);loss=y.square().mean();loss.backward()
  return loss.detach(),torch.cuda.get_rng_state().clone()
 a,ra=execute(reference);b,rb=execute(parked)
 assert torch.equal(a,b) and torch.equal(ra,rb)
 assert all(torch.equal(a.grad,b.grad) for a,b in zip(p0,p1))
 assert any(n and source=='cuda' and destination=='cpu' for n,source,destination in packed)
 ema=SparkARShardedEMA(parked,device='cpu');before=ema.state_dict()
 with torch.no_grad():p1[0].add_(.01)
 ema.update(parked);after=ema.state_dict();assert after['num_updates']==1
 live=p1[0].detach().clone()
 with ema.swapped_into(parked):assert not torch.equal(live,p1[0])
 assert torch.equal(live,p1[0])
 resumed=SparkARShardedEMA(parked,device='cpu');resumed.load_state_dict(after,parked)
 assert list(resumed.shadow)==list(ema.shadow)
 assert all(torch.equal(resumed.shadow[k],ema.shadow[k]) for k in ema.shadow)
 parked.load_state_dict(reference.state_dict())
 assert all(torch.equal(parked.state_dict()[k],v) for k,v in reference.state_dict().items())

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA H3-shaped input ownership test')
def test_parent_first_n_h3_input_signature_and_state_names(monkeypatch):
 import importlib
 from sparkstreamer.backends.minimax_h3.model import SparkARAttentionControl
 from sparkstreamer.backends.minimax_h3.weights import canonical_lora_key
 from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing,OffloadWrapper
 cw=importlib.import_module('torch.distributed.algorithms._checkpoint.checkpoint_wrapper')
 official=cw.save_on_cpu;packed=[]
 @contextmanager
 def tracked(*args,**kwargs):
  context=official(*args,**kwargs);pack=context.pack_hook
  def audit(t):packed.append(t.data_ptr());return pack(t)
  context.pack_hook=audit
  with context:yield
 monkeypatch.setattr(cw,'save_on_cpu',tracked)
 class Block(torch.nn.Module):
  def __init__(self):
   super().__init__();self.lora_A=torch.nn.Linear(8,2,bias=False);self.lora_B=torch.nn.Linear(2,8,bias=False);self.dropout=torch.nn.Dropout(.2)
  def forward(self,hidden_states,temb,adaln_indices,rotary_emb,attention_mask):
   return hidden_states+self.lora_B(self.lora_A(self.dropout(hidden_states)))+temb+adaln_indices.float()*1e-4+rotary_emb[0]+attention_mask.cam_K
 class Parent(torch.nn.Module):
  def __init__(self):super().__init__();self.transformer_blocks=torch.nn.ModuleList([Block() for _ in range(3)])
  def forward(self,x,*args):
   for b in self.transformer_blocks:x=b(x,*args)
   return x
 torch.manual_seed(19);a=Parent().cuda();b=copy.deepcopy(a)
 original_ids=[id(p) for p in b.parameters()]
 for m,n in [(a,0),(b,2)]:apply_activation_checkpointing(m,checkpoint_wrapper_fn=_checkpoint_input_wrapper(n),check_fn=lambda m:isinstance(m,Block))
 assert [isinstance(m,OffloadWrapper) for m in b.transformer_blocks]==[True,True,False]
 assert [id(p) for p in b.parameters()]==original_ids
 assert [canonical_lora_key(k) for k,_ in a.named_parameters()]==[canonical_lora_key(k) for k,_ in b.named_parameters()]
 assert list(a.state_dict())==list(b.state_dict())
 assert [k for k,_ in a.named_parameters()]!=[k for k,_ in b.named_parameters()]
 x=torch.randn(4,8,device='cuda');temb=torch.randn_like(x);indices=torch.zeros_like(x,dtype=torch.long)
 rotary=(torch.randn_like(x),torch.randn_like(x));camera=torch.randn_like(x)
 control=SparkARAttentionControl(None,None,None,None,None,camera,None)
 rng=torch.cuda.get_rng_state()
 results=[]
 for m in (a,b):
  torch.cuda.set_rng_state(rng);y=m(x,temb,indices,rotary,control);loss=y.square().mean();loss.backward()
  results.append((y.detach(),torch.cuda.get_rng_state()))
 assert torch.equal(results[0][0],results[1][0]) and torch.equal(results[0][1],results[1][1])
 assert all(torch.equal(pa.grad,pb.grad) for pa,pb in zip(a.parameters(),b.parameters()))
 assert x.data_ptr() in packed and temb.data_ptr() in packed and indices.data_ptr() in packed
 assert rotary[0].data_ptr() not in packed and camera.data_ptr() not in packed
 ema=SparkARShardedEMA(b,device='cpu');ema.update(b)
 restored=SparkARShardedEMA(b,device='cpu');restored.load_state_dict(ema.state_dict(),b)
 assert list(restored.shadow)==list(ema.shadow)
 assert len(restored.shadow)==len(original_ids)
 assert all(torch.equal(restored.shadow[k],ema.shadow[k]) for k in ema.shadow)
 b.load_state_dict(a.state_dict())
 assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())

def test_optional_trace_is_allocator_only_and_low_frequency(monkeypatch,capsys):
 import json
 from sparkstreamer.backends.minimax_h3.runtime import _install_block_memory_trace
 monkeypatch.setattr(torch.cuda,'memory_allocated',lambda device:123)
 monkeypatch.setattr(torch.cuda,'memory_reserved',lambda device:456)
 class Block(torch.nn.Module):
  def forward(self,x):return x+1
 model=torch.nn.Sequential(*(Block() for _ in range(50)))
 _install_block_memory_trace(model,Block,rank=2,device='cuda:2')
 x=torch.tensor(0.)
 with torch.no_grad():
  for _ in range(3):assert model(x).item()==50
 for _ in range(2):assert model(x).item()==50
 rows=[json.loads(s) for s in capsys.readouterr().out.splitlines()]
 assert len(rows)==100 and {r['block_index'] for r in rows}==set(range(50))
 assert all(r['rank']==2 and r['allocated_bytes']==123 and r['reserved_bytes']==456 for r in rows)
 assert len({(r['block_index'],r['grad_enabled']) for r in rows})==100
 c=offloaded();c['runtime']['block_memory_trace']=True;validate_h3_config(c)
 c['runtime']['block_memory_trace']='True'
 with pytest.raises(ConfigurationError):validate_h3_config(c)
