# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0


import importlib.util

if importlib.util.find_spec("vllm_omni") is None:
    collect_ignore_glob = ["test_*.py"]
else:
    from sparkstreamer.serving.plugin import register

    register()
