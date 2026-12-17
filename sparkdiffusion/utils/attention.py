# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Description:
# Single point of entry for all generic attention ops (self and cross attention), that tries to
# deliver the best performance possible given any use case (GPU and environment).
#
# On Hopper GPUs, prefer Flash Attention 3 when installed. Otherwise, use cuDNN
# attention through PyTorch's SDPA API.
#
# For all other use cases, we will just use PyTorch's SDPA, but we need to specify backends and
# priorities.
# Flash Attention 2, which is one of the backends, is the best choice for Ampere GPUs (both RTX and
# datacenter-class).
#
# For anything pre-Ampere, the only choice is "memory-efficient" (xformers) FMHA.
#
# For Ada and RTX 5090, it is unclear at the moment, so we defer to Flash Attention 2, and
# fallbacks are cuDNN and xformers.
#
#
# Dispatching to the desired backends/paths are done by checking the compute capability (really SM
# number, which is just compute capability * 10) of the GPU device the input tensors are on.
#
# Here's a breakdown of relevant compute capabilities:
#
# | GPU / category | Arch  |
# |================|=======|
# | A100           | SM80  |
# | A40            | SM80  |
# | Ampere RTX     | SM86  |
# |----------------|-------|
# | Ada Lovelace   | SM89  |
# |----------------|-------|
# | RTX 5090       | SM120 |
# |----------------|-------|
#

from functools import partial

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

try:
    from flash_attn_interface import flash_attn_func

    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False


def get_device_cc(device) -> int:
    """
    Returns the compute capability of a given torch device if it's a CUDA device, otherwise returns 0.

    Args:
        device: torch device.

    Returns:
        device_cc (int): compute capability in the SmXXX format (i.e. 90 for Hopper).
    """
    if torch.cuda.is_available() and torch.version.cuda and device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        return major * 10 + minor
    return 0


_SDPA_CONFIG_CACHE = {}


@torch.compiler.disable
def _get_sdpa_config(device, is_half):
    key = (device.type, getattr(device, "index", None), is_half)
    if key in _SDPA_CONFIG_CACHE:
        return _SDPA_CONFIG_CACHE[key]

    cc = get_device_cc(device)
    if cc == 90 and is_half:
        backends = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    elif is_half:
        backends = [
            SDPBackend.FLASH_ATTENTION if cc >= 80 else SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
        ]
    else:
        backends = [SDPBackend.EFFICIENT_ATTENTION]

    try:
        sdpa_kernel(backends=backends, set_priority_order=True)
        kern = partial(sdpa_kernel, set_priority_order=True)
    except TypeError:
        kern = sdpa_kernel
        backends = [backends[0]]

    result = (cc, backends, kern)
    _SDPA_CONFIG_CACHE[key] = result
    return result


def attention(
    q,
    k,
    v,
    dropout_p=0.0,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    deterministic=False,
):
    assert q.dtype == k.dtype and k.dtype == v.dtype
    dtype = q.dtype
    is_half = dtype in (torch.bfloat16, torch.float16)

    if q_scale is not None:
        q = q * q_scale

    # Let Inductor own SDPA dispatch while tracing. Querying CUDA capability
    # and entering a Python backend-selection context would otherwise create
    # a graph break at every self/cross-attention call.
    if torch.compiler.is_compiling() and not deterministic:
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=causal,
            dropout_p=dropout_p,
            scale=softmax_scale,
        )
        return out.transpose(1, 2).contiguous()

    cc, backends, kern = _get_sdpa_config(q.device, is_half)

    if cc == 90 and FLASH_ATTN_3_AVAILABLE and is_half:
        return flash_attn_func(
            q=q,
            k=k,
            v=v,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=deterministic,
        )

    if deterministic:
        raise NotImplementedError("Deterministic mode in attention is only supported when Flash Attention 3 is available.")

    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    with kern(backends=backends):
        out = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=causal,
            dropout_p=dropout_p,
            scale=softmax_scale,
        )

    out = out.transpose(1, 2).contiguous()
    return out
