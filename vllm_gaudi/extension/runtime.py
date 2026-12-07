###############################################################################
# Copyright (C) 2024-2025 Intel Corporation
#
# This source code is licensed under the Apache 2.0 license found in the
# LICENSE file in the root directory of this source tree.
###############################################################################

import os

from vllm_gaudi.extension.environment import get_environment
from vllm_gaudi.extension.features import get_features, get_user_flags, get_experimental_flags
from vllm_gaudi.extension.config import Config, boolean
from vllm_gaudi.extension.logger import logger

RUNTIME_CONFIG = None
USER_FLAGS = None
EXPERIMENTAL_FLAGS = None
ENVIRONMENT_VALUES = None
FEATURE_VALUES = None
HIDDEN_PARAMS = ['flex_impl', 'fsdpa_impl', 'naive_impl']


def filter_defined(config, keys):
    return {k: v for k, v in config.get_all(keys).items() if v is not None}


def dump(prefix, values):
    if values:
        padding = ' ' * 4
        logger().info(f'{prefix}:')
        for key, value in values.items():
            if key in HIDDEN_PARAMS:
                continue
            logger().info(f'{padding}{key}: {value}')


def get_config(**overrides):

    global RUNTIME_CONFIG, USER_FLAGS, EXPERIMENTAL_FLAGS, ENVIRONMENT_VALUES, FEATURE_VALUES, HIDDEN_PARAMS

    if RUNTIME_CONFIG:
        assert len(overrides) == 0, 'Overrides cannot be applied when config has been already created!'
        return RUNTIME_CONFIG

    user_flags = get_user_flags()
    experimental_flags = get_experimental_flags()
    environment_values, environment_flags = get_environment()
    feature_values, feature_flags = get_features()

    experimental_flags = experimental_flags | environment_flags | feature_flags

    detected = Config(user_flags | experimental_flags | environment_values | feature_values | overrides)

    RUNTIME_CONFIG = detected
    USER_FLAGS = list(user_flags.keys())
    EXPERIMENTAL_FLAGS = list(experimental_flags.keys())
    ENVIRONMENT_VALUES = list(environment_values.keys())
    FEATURE_VALUES = list(feature_values.keys())
    return RUNTIME_CONFIG


def _reject_unsupported_env_combinations(config):
    """Fail fast on environment combinations observed to break serving.

    Disabling the Habana eager pipeline with the eager PT bridge backend
    can stall generation (see issue 1855) or crash the EngineCore: long
    streamed requests hang mid-generation or the EngineCore dies while
    health signals stay green. The failure lives below the Python layer,
    so the engine refuses to start instead of serving traffic it cannot
    complete. With VLLM_DEVELOPER_MODE set, the refusal is downgraded to
    a warning so developer boots can still reach the combination.
    """
    raw = os.environ.get('PT_HPU_EAGER_PIPELINE_ENABLE')
    if raw in (None, '') or boolean(raw) or config.get('bridge_mode') != 'eager':
        return
    msg = (f'PT_HPU_EAGER_PIPELINE_ENABLE={raw} disables the Habana eager pipeline, '
           'which is not supported on the eager PT bridge backend: long streamed requests '
           'can stall generation (see https://github.com/vllm-project/vllm-gaudi/issues/1855) '
           'or cause EngineCore failure while the engine appears healthy. '
           'Unset PT_HPU_EAGER_PIPELINE_ENABLE (the default, 1, enables the pipeline) '
           'or set it explicitly to 1 and restart.')
    if config.get('VLLM_DEVELOPER_MODE'):
        logger().warning(msg)
        return
    raise RuntimeError(msg)


def finalize_config():
    detected = get_config()
    detected.finalize()

    _reject_unsupported_env_combinations(detected)

    user_flags = filter_defined(detected, USER_FLAGS)
    experimental_flags = filter_defined(detected, EXPERIMENTAL_FLAGS)
    experimental_flags = {k: v for k, v in user_flags.items() if k not in user_flags}
    environment_values = filter_defined(detected, ENVIRONMENT_VALUES)
    feature_values = filter_defined(detected, FEATURE_VALUES)

    if len(experimental_flags) > 0 and not detected.VLLM_DEVELOPER_MODE:
        asterisks = 48 * '*'
        header = f"{asterisks} Warning! {asterisks}"
        footer = '*' * len(header)
        logger().warning(header)
        logger().warning(
            f"Following environment variables are considered experimental: {', '.join(experimental_flags)}")
        logger().warning(
            "From v0.12.0 release using those flags without VLLM_DEVELOPER_MODE will trigger a fatal error.")
        logger().warning(footer)

    dump('Environment', environment_values)
    dump('Features', feature_values)
    dump('User flags', user_flags)
    dump('Experimental flags', experimental_flags)

    return detected


def clear_config():
    global RUNTIME_CONFIG
    RUNTIME_CONFIG = None
