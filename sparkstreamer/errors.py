# Copyright 2026 SolarWM Contributors.
# Copyright (c) 2026 Alibaba Group Holding Limited. (modifications)
# SPDX-License-Identifier: Apache-2.0
# Modified from SolarWM: https://github.com/Junchao-cs/SolarWM (ce1da4e7705391eda8eeda6016c0fd3f614b975e).


class SparkARError(RuntimeError):
    pass


class ConfigurationError(SparkARError):
    pass


class DataContractError(SparkARError):
    pass


class BackendContractError(SparkARError):
    pass


class CheckpointError(SparkARError):
    pass
