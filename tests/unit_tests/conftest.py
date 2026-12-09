import functools
import gc
import os

import torch
from vllm.distributed import (init_distributed_environment, initialize_model_parallel)
import pytest
import tempfile
import urllib.error
import urllib.request
from huggingface_hub import constants, snapshot_download
from huggingface_hub.errors import RemoteEntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError
from vllm import envs
from vllm.distributed import parallel_state
from vllm.platforms import current_platform
"""Ops-level monkey patches for Gaudi.

Provides the HPU-specific override of distributed cleanup so `_host_emptyCache`
runs when available. This module can be imported from either ops or
distributed; it updates `vllm.distributed.parallel_state.cleanup_dist_env_and_memory`
in place.
"""


def hpu_cleanup_dist_env_and_memory(shutdown_ray: bool = False):
    # Reset environment variable cache
    envs.disable_envs_cache()
    # Ensure all objects are not frozen before cleanup
    gc.unfreeze()

    parallel_state.destroy_model_parallel()
    parallel_state.destroy_distributed_environment()
    if shutdown_ray:
        import ray  # Lazy import Ray

        ray.shutdown()
    gc.collect()

    empty_cache = current_platform.empty_cache
    if empty_cache is not None:
        empty_cache()
    try:
        if not current_platform.is_cpu():
            torch._C._host_emptyCache()
    except AttributeError:
        parallel_state.logger.warning("torch._C._host_emptyCache() only available in Pytorch >=2.5")


# Apply monkey-patch on import
#parallel_state.cleanup_dist_env_and_memory = _hpu_cleanup_dist_env_and_memory


@pytest.fixture
def dist_init():
    temp_file = tempfile.mkstemp()[1]
    init_distributed_environment(
        world_size=1,
        rank=0,
        distributed_init_method=f"file://{temp_file}",
        local_rank=0,
        backend="hccl",
    )
    initialize_model_parallel(1, 1)
    yield
    hpu_cleanup_dist_env_and_memory()


@pytest.fixture(scope="session")
def llama32_lora_files():
    return snapshot_download(repo_id="jeeejeee/llama32-3b-text2sql-spider")


@functools.cache
def _hub_reachable(timeout: float = 10.0) -> bool:
    """One short request to the Hub per session: offline, hub 2.x download retries would stall for a long time."""
    try:
        urllib.request.urlopen(urllib.request.Request(constants.ENDPOINT, method="HEAD"), timeout=timeout).close()
    except urllib.error.HTTPError:
        return True  # the Hub answered
    except (OSError, ValueError):
        return False
    return True


@pytest.fixture(scope="session")
def pinned_remote_tokenizer():
    """Return ``load(repo_id, revision, files)``: a ``trust_remote_code`` tokenizer built from only ``files`` of
    ``repo_id`` at commit ``revision``, downloaded when not cached. Skips when they can be neither found nor fetched.

    Pin ``revision`` to a full commit hash: the repo's tokenizer code is executed.
    """

    def load(repo_id: str, revision: str, files: list[str]):
        from transformers import AutoTokenizer
        try:
            # Cache first: with a commit hash and no cached tree listing, snapshot_download asks the Hub even offline.
            path = snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=files, local_files_only=True)
            # Without a cached tree listing a partial snapshot folder is returned as is: treat it as a miss.
            if not all(os.path.isfile(os.path.join(path, f)) for f in files):
                raise FileNotFoundError(f"{path} lacks some of {files}")
        except (OSError, ValueError):
            if constants.HF_HUB_OFFLINE or not _hub_reachable():
                pytest.skip(f"{repo_id}@{revision} is not cached and the Hub is not reachable")
            try:
                path = snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=files)
            except (RepositoryNotFoundError, RevisionNotFoundError, RemoteEntryNotFoundError):
                raise  # a wrong pin must fail, not skip
            except Exception as e:  # Hub outage, rate limit, network; error types vary by hub version
                pytest.skip(f"{repo_id}@{revision} is not cached and cannot be downloaded: {e}")
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True)

    return load


@pytest.fixture
def default_vllm_config():
    """Set a default VllmConfig for tests that directly test CustomOps or pathways
    that use get_current_vllm_config() outside of a full engine context.
    """
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        yield
