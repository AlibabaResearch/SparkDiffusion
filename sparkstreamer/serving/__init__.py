# Copyright (c) 2026 Alibaba Group Holding Limited.
# SPDX-License-Identifier: Apache-2.0

def register():
    from .plugin import register as _register

    return _register()


__all__ = ["register"]
