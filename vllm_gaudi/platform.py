# SPDX-License-Identifier: Apache-2.0

import os
from typing import TYPE_CHECKING, Optional, Union

import torch
import habana_frameworks.torch as htorch

from vllm import envs

from vllm.platforms import Platform, PlatformEnum
from vllm_gaudi.extension.runtime import get_config
from vllm_gaudi.extension.logger import logger as init_logger
from vllm_gaudi.kimi_k3_gate import is_kimi_k3_vllm_config, kimi_k3_seen, mark_kimi_k3_seen
from vllm_gaudi.v1.spec_decode.methods import uses_eagle_proposer


class _KimiK3OnlyList:
    """Class attribute that reads as ``values`` once a Kimi-K3 config exists in this process and as ``[]`` before."""

    def __init__(self, values):
        self._values = list(values)

    def __get__(self, obj, owner=None):
        return list(self._values) if kimi_k3_seen() else []


if not hasattr(Platform, "is_hpu"):
    Platform.is_hpu = lambda self: getattr(self, "device_type", None) == "hpu"

if TYPE_CHECKING:
    from vllm.v1.attention.selector import AttentionSelectorConfig
    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
else:
    ModelConfig = None
    VllmConfig = None

logger = init_logger()

HPU_SCHEDULER_CLS = "vllm_gaudi.v1.core.sched.hpu_scheduler.HPUScheduler"
# Hybrids whose recurrent layers are all Mamba2, validated with ngram speculative decoding and pipeline parallelism.
_PP_NGRAM_MAMBA2_HYBRIDS = frozenset({"granitemoehybrid"})


def _is_hpu_scheduler(scheduler_cls: object) -> bool:
    """Whether a scheduler_cls setting, a class or its qualname, is HPUScheduler or a subclass."""
    if scheduler_cls == HPU_SCHEDULER_CLS:
        return True
    if isinstance(scheduler_cls, str):
        from vllm.utils.import_utils import resolve_obj_by_qualname
        try:
            scheduler_cls = resolve_obj_by_qualname(scheduler_cls)
        except (ImportError, AttributeError, ValueError):
            # A name that does not resolve cannot be HPUScheduler.
            return False
    if isinstance(scheduler_cls, type):
        from vllm_gaudi.v1.core.sched.hpu_scheduler import HPUScheduler
        return issubclass(scheduler_cls, HPUScheduler)
    return False


# Monkey-patch torch.accelerator.get_memory_info for HPU compatibility.
# torch.accelerator.get_memory_info() is not implemented for HPU and raises
# RuntimeError. We patch it to use torch.hpu.mem_get_info() instead.
def _hpu_get_memory_info(device=None) -> tuple[int, int]:
    """Get (free, total) memory in bytes for HPU."""
    return torch.hpu.mem_get_info()


torch.accelerator.get_memory_info = _hpu_get_memory_info

QWEN3_5_HYBRID_ARCHS = frozenset({
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
})


def retain_envs(var_name):
    # QUANT_CONFIG must reach Ray workers so INC runs on every node, not only the driver's.
    retain_var_list = ['GLOO_SOCKET_IFNAME', 'HCCL_SOCKET_IFNAME', 'NCCL_SOCKET_IFNAME', 'QUANT_CONFIG']
    return ('HPU' in var_name or 'RAY' in var_name or 'VLLM' in var_name or var_name in retain_var_list)


def is_qwen3_5_hybrid_model(model_config: Optional[ModelConfig]) -> bool:
    if model_config is None or not model_config.is_hybrid:
        return False

    architectures = set(getattr(getattr(model_config, "hf_config", None), "architectures", []) or [])
    architecture = getattr(model_config, "architecture", None)
    if architecture is not None:
        architectures.add(architecture)

    return any(arch in QWEN3_5_HYBRID_ARCHS for arch in architectures)


def _uses_transformers_backend(model_config) -> bool:
    """Whether vLLM resolved the model to a Transformers modeling backend class.

    Checks the class vLLM resolved rather than ModelConfig.using_transformers_backend(): that compares against the
    class name it expects from is_moe and the runner, so it says no for MoE-mapped architectures with a dense config
    and for pooling or classifier checkpoints built from TransformersForCausalLM through the adapters.
    """
    from vllm.model_executor.models.registry import _TRANSFORMERS_BACKEND_MODELS

    model_info = getattr(model_config, "_model_info", None)
    return getattr(model_info, "architecture", None) in _TRANSFORMERS_BACKEND_MODELS


def _transformers_backend_refusal(model_config) -> str:
    archs = ", ".join(getattr(model_config.hf_config, "architectures", None) or [model_config.architecture])
    if model_config.model_impl == "transformers":
        how = "requested with --model-impl transformers"
    else:
        how = "no native HPU model"
    return f"the Transformers modeling backend, which vLLM uses for {model_config.model} ({archs}; {how})"


class HpuPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name: str = "hpu"
    device_type: str = "hpu"
    dispatch_key: str = "HPU"
    ray_device_key: str = "HPU"
    device_control_env_var: str = "HABANA_VISIBLE_MODULES"
    # Kimi-K3 only (TP16 Ray: every worker must see the node's HABANA_VISIBLE_MODULES); empty, i.e. the upstream
    # Platform default, for every other model.
    ray_noset_device_env_vars = _KimiK3OnlyList([
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_HABANA_VISIBLE_MODULES",
    ])
    supported_quantization: list[str] = [
        "compressed-tensors", "fp8", "inc", "awq_hpu", "gptq_hpu", "modelopt", "gpt_oss_mxfp4", "mxfp4"
    ]
    simple_compile_backend = "hpu_backend"
    additional_env_vars = [k for k, v in os.environ.items() if retain_envs(k)]

    # VLLM_* variables read by vllm-gaudi itself. Only used by the fallback below, when the vLLM Platform has no
    # validate_environ. vLLM calls it in EngineArgs.create_engine_config before any ModelConfig exists, so it cannot
    # be gated per model: every model takes the upstream check, and a Kimi-K3 run may log 'Unknown vLLM environment
    # variable' warnings for these names (log only).
    gaudi_env_vars: tuple[str, ...] = (
        "VLLM_BUCKETING_FROM_FILE",
        "VLLM_EXPONENTIAL_BUCKETING",
        "VLLM_FULL_WARMUP",
        "VLLM_GRAPH_RESERVED_MEM",
        "VLLM_HPU_BIND_NUMA",
        "VLLM_MOE_CHUNK",
        "VLLM_MOE_TOKEN_BOUNDARY",
        "VLLM_MULTIMODAL_RESOLUTIONS",
        "VLLM_SKIP_WARMUP",
        "VLLM_WEIGHT_LOAD_FORCE_SYNC",
    )

    @classmethod
    def validate_environ(cls, hard_fail: bool) -> None:
        upstream = getattr(super(), "validate_environ", None)
        if upstream is not None:
            return upstream(hard_fail)
        import vllm_gaudi.envs as gaudi_envs
        known = set(envs.environment_variables) | set(gaudi_envs.environment_variables) | set(cls.gaudi_env_vars)
        for env in os.environ:
            if env.startswith("VLLM_") and env not in known:
                if hard_fail:
                    raise ValueError(f"Unknown vLLM environment variable detected: {env}")
                logger.warning("Unknown vLLM environment variable detected: %s", env)

    @classmethod
    def is_hpu(cls) -> bool:
        return True

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: Optional[int] = None,
    ) -> str:
        from vllm.config import get_current_vllm_config
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        current_vllm_config = get_current_vllm_config()
        if current_vllm_config.device_config.device_type == "cpu":
            logger.info("Using CPU_ATTN backend for CPU-targeted config.")
            return AttentionBackendEnum.CPU_ATTN.get_path()

        if attn_selector_config.use_sparse:
            if not attn_selector_config.use_mla:
                raise NotImplementedError("Sparse Attention is not supported on HPU.")
            logger.info("Using HPU DSA (DeepSeek Sparse Attention) with BF16 indexer.")

        if attn_selector_config.use_mla:
            logger.info("Using HPUAttentionMLA backend.")
            return ("vllm_gaudi.attention.backends.hpu_attn."
                    "HPUMLAAttentionBackend")

        logger.info("Using HPUAttentionV1 backend.")
        return ("vllm_gaudi.v1.attention.backends."
                "hpu_attn.HPUAttentionBackendV1")

    @classmethod
    def check_runner_kv_caches_multi_layer(cls) -> None:
        pass  # DSA (DeepSeek Sparse Attention) indexer cache shares layer index with MLA attention

    @classmethod
    def is_async_output_supported(cls, enforce_eager: Optional[bool]) -> bool:
        return True

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        """
        Set the device for the current platform.
        """
        return

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        torch.hpu.random.manual_seed_all(seed)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return cls.device_name

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        """Get the total memory of a device in bytes."""
        # NOTE: This is a workaround.
        # The correct implementation of the method in this place should look as follows:
        # total_hpu_memory = torch.hpu.mem_get_info()[1]
        # A value of 0 is returned to preserve the current logic in
        # vllm/engine/arg_utils.py → get_batch_defaults() →
        # default_max_num_batched_tokens, in order to avoid the
        # error in hpu_perf_test, while also preventing a
        # NotImplementedError in test_defaults_with_usage_context.
        logger.warning("This is a workaround! Please check the NOTE "
                       "in the get_device_total_memory definition.")

        total_hpu_memory = 0

        return total_hpu_memory

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        # Apply torch.compile/eager-only env defaults here (engine construction
        # time) instead of at plugin registration time, so they cannot leak into
        # a lazy-mode subprocess (GAUDISW-248809) and always respect values the
        # user set explicitly (GAUDISW-249135).
        cls.set_compile_env_defaults()
        if is_kimi_k3_vllm_config(vllm_config):
            mark_kimi_k3_seen()
        cls._maybe_disable_synapse_input_reuse(vllm_config)
        parallel_config = vllm_config.parallel_config

        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = \
                    "vllm_gaudi.v1.worker.hpu_worker.HPUWorker"

        # NOTE(kzawora): default block size for Gaudi should be 128
        # smaller sizes still work, but very inefficiently
        cache_config = vllm_config.cache_config
        if not cache_config.user_specified_block_size:
            cache_config.block_size = 128
        elif is_qwen3_5_hybrid_model(vllm_config.model_config) and cache_config.block_size != 128:
            # Narrow the reset to Qwen3.5 hybrids. Other hybrid models may
            # legitimately use a larger KV-manager block size and rely on
            # virtual block splitting down to 128-token HPU kernels.
            logger.info(
                "Resetting Qwen3.5 hybrid block_size from %d to 128 "
                "before Gaudi hybrid page-size realignment.",
                cache_config.block_size,
            )
            cache_config.block_size = 128
            if cache_config.enable_prefix_caching:
                cache_config.mamba_block_size = 128
        # Hybrid GDN/Mamba models: upstream HybridAttentionMambaModelConfig
        # already ran and computed block_size / mamba_page_size_padded for
        # GPU.  HPU overrode block_size to 128 above, so we must re-align
        # mamba_page_size_padded to be a multiple of the HPU attention page
        # size (block_size * per-token KV bytes).  Without this the upstream
        # unify_kv_cache_spec_page_size() fails because the two page sizes
        # are not divisible.
        #
        # Exception: granitemoehybrid models skip this rescaling here because
        # update_block_size_for_backend() computes the correct block_size
        # (528 or 768 tokens) and re-aligns mamba_page_size_padded to that
        # larger attention page.  If we rescaled here with block_size=128 we
        # would corrupt the value already set by update_block_size_for_backend
        # (e.g. 2162688 → 2621440) on every subsequent check_and_update_config
        # call (config deserialization, reconfigure path, etc.).
        _is_granitemoehybrid = (vllm_config.model_config is not None and getattr(
            getattr(vllm_config.model_config, "hf_config", None), "model_type", None) == "granitemoehybrid")
        if (not _is_granitemoehybrid and cache_config and cache_config.block_size is not None
                and vllm_config.model_config is not None and vllm_config.model_config.is_hybrid
                and cache_config.mamba_page_size_padded is not None):
            # Recompute mamba_page_size_padded so it is a multiple of
            # the HPU attention page size.
            from vllm.utils.torch_utils import get_dtype_size
            from math import ceil
            model_config = vllm_config.model_config
            if cache_config.cache_dtype == "auto":
                kv_dtype = model_config.dtype
            else:
                from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
                kv_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
            num_kv_heads = model_config.get_num_kv_heads(parallel_config)
            head_size = model_config.get_head_size()
            attn_page = (2 * cache_config.block_size * num_kv_heads * head_size * get_dtype_size(kv_dtype))
            if attn_page > 0 and cache_config.mamba_page_size_padded % attn_page != 0:
                old_padded = cache_config.mamba_page_size_padded
                cache_config.mamba_page_size_padded = (ceil(old_padded / attn_page) * attn_page)
                logger.info(
                    "Rescaled mamba_page_size_padded from %d to %d "
                    "to align with HPU attention page size %d "
                    "(block_size=%d).",
                    old_padded,
                    cache_config.mamba_page_size_padded,
                    attn_page,
                    cache_config.block_size,
                )
        if (parallel_config.distributed_executor_backend in ['mp', 'uni']
                and envs.VLLM_WORKER_MULTIPROC_METHOD == 'fork'):
            if os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", None) is not None:
                logger.warning("On HPU, VLLM_WORKER_MULTIPROC_METHOD=fork "
                               "might cause application hangs on exit. Using "
                               "VLLM_WORKER_MULTIPROC_METHOD=fork anyway, "
                               "as it was explicitly requested.")
            else:
                logger.warning("On HPU, VLLM_WORKER_MULTIPROC_METHOD=fork "
                               "might cause application hangs on exit. Setting "
                               "VLLM_WORKER_MULTIPROC_METHOD to 'spawn'. "
                               "To override that behavior, please set "
                               "VLLM_WORKER_MULTIPROC_METHOD=fork explicitly.")
                os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        if (vllm_config.model_config is not None and vllm_config.model_config.dtype in (torch.float16, torch.float32)):
            logger.warning("The HPU backend currently does not support %s. "
                           "Using bfloat16 instead.", vllm_config.model_config.dtype)
            vllm_config.model_config.dtype = torch.bfloat16

        from vllm.config import CompilationMode, CUDAGraphMode
        compilation_config = vllm_config.compilation_config
        # Activate custom ops for v1.
        compilation_config.custom_ops = ["all"]
        compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        compilation_config.cudagraph_capture_sizes = []

        if get_config().VLLM_CONTIGUOUS_PA:
            logger.warning("Using Contiguous PA, disabling prefix caching")
            cls._disable_prefix_caching(vllm_config)
            if vllm_config.model_config.get_sliding_window():
                logger.info("Contiguous paged attention is enabled; sliding-window layers "
                            "will use indexed KV-cache fetches.")
        cls._maybe_disable_partial_prefill_for_pooling(vllm_config)

        if (vllm_config.model_config is not None and vllm_config.model_config.is_hybrid):
            logger.debug(
                "[HPU] Hybrid model cache config: block_size=%s, "
                "mamba_block_size=%s, enable_prefix_caching=%s", cache_config.block_size,
                getattr(cache_config, "mamba_block_size", None), cache_config.enable_prefix_caching)

        if compilation_config.mode != CompilationMode.NONE:
            logger.info("[HPU] Forcing CompilationMode.NONE "
                        "compilation mode")
            compilation_config.mode = CompilationMode.NONE

        # Force CPU loading for INC quantization to prevent OOM during weight loading.
        # INC FP8 quantization requires weights to be loaded to CPU first, then
        # quantized and moved to device. Without this, weights are loaded directly
        # to HPU in BF16 which causes OOM for large models.
        model_config = vllm_config.model_config
        is_inc_quant = (model_config is not None and model_config.quantization == "inc") or os.getenv("QUANT_CONFIG")
        if is_inc_quant and vllm_config.load_config is not None and vllm_config.load_config.device is None:
            logger.info("[HPU] INC quantization detected, loading weights to CPU first")
            vllm_config.load_config.device = "cpu"

        # Disable multi-stream for shared experts as no Stream on CPU
        os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"

        # NOTE: vLLM enables async scheduling by default, also with speculative
        # decoding. The HPU runner supports the two together only for one draft
        # token of an EAGLE-style drafter (EAGLE, EAGLE3, MTP), by default only
        # on Nemotron-H (see _async_spec_decode_enabled); otherwise speculative
        # decoding runs with synchronous scheduling.
        spec_config = vllm_config.speculative_config
        if spec_config is not None and vllm_config.scheduler_config.async_scheduling and not (
                cls._async_spec_decode_enabled(vllm_config) and uses_eagle_proposer(spec_config)
                and spec_config.num_speculative_tokens == 1):
            vllm_config.scheduler_config.async_scheduling = False
        # Since the Model Runner V1 removal (vLLM aac1b2a4f3) vLLM enables async scheduling for pipeline
        # parallelism too; the HPU runner does not support that combination.
        if vllm_config.scheduler_config.async_scheduling and vllm_config.parallel_config.pipeline_parallel_size > 1:
            logger.warning("[HPU] Async scheduling is not supported with pipeline parallelism; disabling it.")
            vllm_config.scheduler_config.async_scheduling = False
        # Runs after the async scheduling decisions above, which it depends on.
        cls._maybe_use_hpu_scheduler(vllm_config)
        cls._reject_unsupported_engine_features(vllm_config)

        cls._maybe_disable_chunked_mm_input(vllm_config)

    @staticmethod
    def _disable_prefix_caching(vllm_config: VllmConfig) -> None:
        vllm_config.cache_config.enable_prefix_caching = False
        if vllm_config.model_config.is_hybrid:
            # The model config hooks ran with prefix caching on and sized
            # Mamba blocks for it; without it vLLM keeps one per sequence.
            vllm_config.cache_config.mamba_block_size = vllm_config.model_config.max_model_len

    @classmethod
    def _maybe_disable_partial_prefill_for_pooling(cls, vllm_config: VllmConfig) -> None:
        """Schedule every pooling prompt whole, in a single step.

        The HPU pooling path (HPUModelRunner._prepare_inputs_for_pooling) runs
        each prompt as one context-free forward and pools its output, so it
        cannot take a prefix-cache hit or a chunked-prefill slice. As upstream
        does for encoder-decoder models, turn off both features and give the
        scheduler a budget that fits the longest prompt.
        """
        model_config = vllm_config.model_config
        # model_config may be None in tests; getattr then yields the default.
        if getattr(model_config, "pooler_config", None) is None:
            return
        cache_config = vllm_config.cache_config
        scheduler_config = vllm_config.scheduler_config
        if cache_config.enable_prefix_caching or scheduler_config.enable_chunked_prefill:
            logger.warning("[HPU] Pooling models do not support prefix caching or chunked prefill; "
                           "disabling both.")
        if cache_config.enable_prefix_caching:
            cls._disable_prefix_caching(vllm_config)
        scheduler_config.enable_chunked_prefill = False
        scheduler_config.long_prefill_token_threshold = 0
        if scheduler_config.max_num_batched_tokens < model_config.max_model_len:
            logger.warning(
                "[HPU] Raising max_num_batched_tokens from %d to max_model_len (%d) so that pooling "
                "prompts are scheduled whole.", scheduler_config.max_num_batched_tokens, model_config.max_model_len)
            scheduler_config.max_num_batched_tokens = model_config.max_model_len

    @classmethod
    def _maybe_use_hpu_scheduler(cls, vllm_config: VllmConfig) -> None:
        """Use HPUScheduler for synchronous speculative decoding on hybrids with prefix caching, or with PP.

        With prefix caching, upstream's synchronous scheduler ends the prefill
        chunks of a hybrid model on KV cache block boundaries. HPUScheduler
        splits them as HPUAsyncScheduler does, on the mamba chunk grid that the
        HPU prefill path and its buckets expect. With pipeline parallelism it
        holds each step's drafts until the step's output is processed.
        """
        scheduler_config = vllm_config.scheduler_config
        hybrid_with_prefix_caching = (vllm_config.cache_config.enable_prefix_caching
                                      and getattr(vllm_config.model_config, 'is_hybrid', False))
        pipeline_parallel = getattr(getattr(vllm_config, "parallel_config", None), "pipeline_parallel_size", 1) > 1
        if (vllm_config.speculative_config is not None and not scheduler_config.async_scheduling
                and scheduler_config.scheduler_cls is None and (hybrid_with_prefix_caching or pipeline_parallel)):
            scheduler_config.scheduler_cls = HPU_SCHEDULER_CLS

    @classmethod
    def _async_spec_decode_enabled(cls, vllm_config: VllmConfig) -> bool:
        """Whether async scheduling may stay on with speculative decoding.

        Mirrors the async_spec_decode feature value, which the worker resolves
        once it knows the model type; the runtime config does not know it yet
        at engine-construction time. On by default for Nemotron-H unless
        contiguous PA is on. An explicitly set VLLM_HPU_ASYNC_SPEC_DECODE takes
        precedence. With prefix caching on a hybrid model, the mamba state
        blocks of a step follow the tokens the previous step accepted, so the
        runner decides them on the device (see
        HPUModelRunner._copy_mamba_spec_boundary_states_async).
        """
        explicit = get_config().VLLM_HPU_ASYNC_SPEC_DECODE
        model_config = getattr(vllm_config, 'model_config', None)
        if explicit is not None:
            return explicit
        return (model_config is not None and getattr(model_config.hf_config, 'model_type', None) == 'nemotron_h'
                and not get_config().VLLM_CONTIGUOUS_PA)

    @classmethod
    def _reject_unsupported_engine_features(cls, vllm_config: "VllmConfig") -> None:
        """Fail at startup on features the HPU model runner would silently ignore.

        Model Runner V1 refused the same features at startup; that check went with it in vLLM aac1b2a4f3.
        """
        unsupported = cls._unsupported_engine_features(vllm_config)
        if unsupported:
            raise ValueError(f"HPU does not support: {', '.join(unsupported)}.")

    @staticmethod
    def _unsupported_engine_features(vllm_config: "VllmConfig") -> list[str]:
        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        unsupported: list[str] = []
        # model_config may be None in tests; getattr then yields the default.
        for option in ("return_sampling_mask", "enable_trace_replay"):
            if getattr(model_config, option, False):
                unsupported.append(option)
        if getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None:
            unsupported.append("HiSparse")
        if getattr(vllm_config, "watermark_config", None) is not None:
            unsupported.append("watermarking")
        if getattr(parallel_config, "prefill_context_parallel_size", 1) > 1:
            unsupported.append("prefill context parallel")
        # The HPU runner passes intermediate tensors between pipeline stages on the generation and pooling paths.
        # The pooling path binds no KV connector metadata, so an earlier stage would wait for a save it was never
        # told about: pooling is refused with a KV connector. --kv-offloading-size creates one only after this
        # hook runs, so it is checked as well. Of the speculative decoding methods only ngram, whose drafter runs on
        # the last stage and needs no model layers, is wired for pipeline parallelism, and only with HPUScheduler,
        # which holds a step's drafts until its output is processed (see HPUScheduler). Of the models with recurrent
        # layers only Granite 4.0-H (all Mamba2) takes it, without prefix caching: its earlier stages learn how
        # many drafts the last stage accepted when the request is next scheduled, too late for the block boundary
        # states that prefix caching shares. On other recurrent layers the earlier stages' state would resume from
        # the wrong token. check_and_update_config runs this after contiguous PA turned prefix caching off. Ernie
        # 4.5 VL MoE builds its visual token mask in embed_input_ids, which only the first stage runs, so later
        # stages would route image tokens to the text experts. Sequence-parallel MoE is refused for every model: no
        # model has been validated with it and pipeline parallelism on HPU.
        if getattr(parallel_config, "pipeline_parallel_size", 1) > 1:
            is_hybrid = getattr(model_config, "is_hybrid", False)
            mamba2_hybrid = is_hybrid and getattr(getattr(model_config, "hf_config", None), "model_type",
                                                  None) in _PP_NGRAM_MAMBA2_HYBRIDS
            if getattr(parallel_config, "use_sequence_parallel_moe", False):
                unsupported.append("sequence-parallel MoE with pipeline parallelism")
            if spec is not None and getattr(spec, "method", None) != "ngram":
                unsupported.append("speculative decoding with pipeline parallelism")
            elif spec is not None and (is_hybrid or getattr(model_config, "is_attention_free", False)) \
                    and not mamba2_hybrid:
                unsupported.append("ngram speculative decoding with pipeline parallelism on hybrid and attention-free "
                                   "models other than Granite 4.0-H")
            elif spec is not None and mamba2_hybrid and getattr(vllm_config.cache_config, "enable_prefix_caching",
                                                                False):
                unsupported.append("ngram speculative decoding with pipeline parallelism and prefix caching on "
                                   "Granite 4.0-H (pass --no-enable-prefix-caching)")
            elif spec is not None and not _is_hpu_scheduler(getattr(vllm_config.scheduler_config, "scheduler_cls",
                                                                    None)):
                unsupported.append("ngram speculative decoding with pipeline parallelism and a custom scheduler")
            kv_connector = getattr(getattr(vllm_config, "kv_transfer_config", None), "kv_connector", None)
            kv_offloading_size = getattr(getattr(vllm_config, "cache_config", None), "kv_offloading_size", None)
            if getattr(model_config, "runner_type", None) == "pooling" and (kv_connector is not None
                                                                            or kv_offloading_size is not None):
                unsupported.append("KV connectors with pooling models and pipeline parallelism")
            if getattr(model_config, "architecture", None) == "Ernie4_5_VLMoeForConditionalGeneration":
                unsupported.append("Ernie 4.5 VL MoE with pipeline parallelism")
        if spec is not None:
            from vllm.v1.worker.gpu.spec_decode.xpress.config import XPressSpeculatorConfig

            if spec.custom_method is not None:
                unsupported.append(f"custom speculative method '{spec.custom_method}'")
            if spec.method == "dspark":
                unsupported.append("dspark speculative decoding")
            elif isinstance(spec.speculator_config, XPressSpeculatorConfig):
                unsupported.append("xpress speculative decoding")
            if spec.enable_adaptive_verification:
                unsupported.append("adaptive draft verification")
            if spec.draft_lm_head_quantization is not None:
                unsupported.append("draft lm_head quantization")
            draft_config = spec.draft_model_config
            draft_archs = set(getattr(draft_config, "architectures", None) or [])
            if "ParseAuxMTPModel" in draft_archs:
                unsupported.append("Parse 3.5 MTP")
            if spec.method == "dflash" and draft_config is not None:
                layer_types = getattr(draft_config.hf_config, "layer_types", None) or []
                num_sliding = sum(lt == "sliding_attention" for lt in layer_types)
                if 0 < num_sliding < len(layer_types):
                    unsupported.append("mixed sliding/full dflash drafts")
                candidate_head_archs = {
                    "DFlash2DraftModel", "DFlash2BeamDraftModel", "DFlash2RicursiveDraftModel", "LiLiCorrDraftModel",
                    "DSpineDraftModel"
                }
                if draft_archs & candidate_head_archs:
                    unsupported.append("DFlash candidate-head drafts")
                # Anchor-first drafts (vLLM PR #68827) run one query per draft token. Only the Model Runner V2
                # speculator implements that layout; the vendored V1 proposer does not, so it would propose wrong
                # drafts.
                if getattr(spec.speculator_config, "sample_from_anchor", False):
                    unsupported.append("anchor-first DFlash drafts")
        if getattr(model_config, "is_diffusion", False):
            unsupported.append("diffusion models")
        if getattr(parallel_config, "enable_batch_sharded_sampling", False):
            unsupported.append("batch-sharded sampling")
        if getattr(model_config, "architecture", None) in ("Step5ForCausalLM", "Step5ForConditionalGeneration"):
            unsupported.append("Step5")
        # The Transformers backend's attention adapter assumes flattened tokens and fails in warmup on the HPU
        # [batch, seq] layout. Architectures upstream moved there that HPU serves get a native class in
        # vllm_gaudi/models.
        if _uses_transformers_backend(model_config):
            unsupported.append(_transformers_backend_refusal(model_config))
        # PaddleOCR-VL is native at the top level but builds its language model as TransformersForCausalLM
        # (vLLM PR #69087), which the check above cannot see.
        if getattr(model_config, "architecture", None) == "PaddleOCRVLForConditionalGeneration":
            unsupported.append("PaddleOCR-VL (its language model runs on the Transformers modeling backend)")
        # Its block-bidirectional PrefixLM mask is built only by the Model Runner V2 model state (vLLM PR #63114);
        # the HPU runner would serve it with causal attention.
        if getattr(model_config, "architecture", None) == "Qwen3_5ForSlotDecision":
            unsupported.append("Qwen3.5 slot decision models")
        # Only the Model Runner V2 and CPU runners mask these tokens out of the logits (vLLM PR #68976); the HPU
        # runner would still sample them.
        if getattr(model_config, "masked_token_ids", None):
            unsupported.append("masked token ids")
        # ReplaySSM keeps extra decode-input rings in the mamba state (vLLM PR #62004 allows it for the Qwen3.5
        # GatedDeltaNet models). The HPU GDN and Mamba2 layers read only the plain state, so the rings would take
        # KV cache memory and never be used.
        if getattr(getattr(vllm_config, "cache_config", None), "use_replayssm", False):
            unsupported.append("ReplaySSM")
        # vLLM PR #64145 lets more than one step run ahead of the one being processed. HPUModelRunner._async_spec_shift
        # takes back the rejected drafts of the previous step only, so with more steps in flight the positions and KV
        # slots of async speculative decoding drift. Without speculative decoding a depth above 2 is not validated.
        scheduler_config = vllm_config.scheduler_config
        depth = getattr(scheduler_config, "async_scheduling_depth", 2)
        if scheduler_config.async_scheduling and depth > 2:
            unsupported.append(f"--async-scheduling-depth {depth} (the async speculative decoding position correction "
                               "covers one in-flight step only, and above 2 is not validated without it; use 2)")
        return unsupported

    @classmethod
    def validate_request(cls, processed_inputs, params) -> None:
        """Reject per-request logprob features the HPU model runner does not implement.

        vLLM refused the prompt-logprob ones for Model Runner V1 itself; without it, they would be accepted and
        ignored. logprobs=-1 (the full vocabulary) has no output path on HPU: alone it crashes the engine, and next
        to a request with a top-k or logprob_token_ids it gets that request's columns instead.
        """
        from vllm.exceptions import VLLMValidationError
        from vllm.sampling_params import SamplingParams

        if not isinstance(params, SamplingParams):
            return
        unsupported = {
            "prompt_logprob_token_ids": getattr(params, "prompt_logprob_token_ids", None) is not None,
            "prompt_logprob_start": getattr(params, "prompt_logprob_start", None) not in (None, 0),
        }
        for name, is_set in unsupported.items():
            if is_set:
                raise VLLMValidationError(f"{name} is not supported on HPU.", parameter=name)
        if params.logprobs == -1:
            raise VLLMValidationError("logprobs=-1 (the full vocabulary) is not supported on HPU.",
                                      parameter="logprobs",
                                      value=-1)

    @classmethod
    def _maybe_disable_chunked_mm_input(cls, vllm_config: "VllmConfig") -> None:
        """Prefill each image span in a single chunk, as CUDA does.

        A prefix-LM image mask lets image tokens attend forward to later tokens
        of the same image. If the scheduler cuts a chunk boundary through an
        image, those keys are not in the KV cache yet when the head of the image
        is computed -- an ordering problem no attention bias can express. So the
        span has to be prefilled atomically.

        Narrower than CUDA's hook (`platforms/cuda.py`), which triggers for every
        `is_mm_prefix_lm` model: HPU only implements the mask for Gemma4, so
        constraining the scheduler for any other prefix-LM model would cost
        scheduling freedom with nothing to show for it.
        """
        model_config = vllm_config.model_config
        scheduler_config = vllm_config.scheduler_config
        # model_config may be None in tests.
        if model_config is None or not getattr(scheduler_config, "is_multimodal_model", False):
            return
        if getattr(model_config.hf_config, "model_type", None) != "gemma4":
            return
        if not getattr(model_config, "is_mm_prefix_lm", False):
            return
        if not scheduler_config.disable_chunked_mm_input:
            logger.info("Forcing --disable_chunked_mm_input for Gemma4 bidirectional image attention.")
            scheduler_config.disable_chunked_mm_input = True

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: "VllmConfig") -> None:

        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config

        # For Granite 4.0-H (granitemoehybrid), we compute the correct
        # block_size in this method using the PC-aware alignment formula
        # (528 without prefix caching, 768 with prefix caching).
        # We set block_size before calling super and mark it as
        # user-specified so Phase 1 preserves it; Phase 2
        # (_align_hybrid_block_size) then validates and sets
        # mamba_page_size_padded.
        is_granite_hybrid = (model_config is not None
                             and getattr(model_config.hf_config, "model_type", None) == "granitemoehybrid")
        if is_granite_hybrid:
            # Compute the correct block_size using the PC-aware formula.
            from vllm.utils.math_utils import cdiv
            from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec
            from vllm.model_executor.models import ModelRegistry
            if cache_config.cache_dtype == "auto":
                kv_dtype = model_config.dtype
            else:
                from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
                kv_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_config.cache_dtype]
            attn_1tok = AttentionSpec(
                block_size=1,
                num_kv_heads=model_config.get_num_kv_heads(vllm_config.parallel_config),
                head_size=model_config.get_head_size(),
                dtype=kv_dtype,
            ).page_size_bytes
            model_cls, _ = ModelRegistry.resolve_model_cls(
                model_config.architecture,
                model_config=model_config,
            )
            mamba_page_size = MambaSpec(
                shapes=model_cls.get_mamba_state_shape_from_config(vllm_config),
                dtypes=model_cls.get_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ).page_size_bytes
            if mamba_page_size > 0:
                if cache_config.enable_prefix_caching:
                    mamba_chunk_size = getattr(model_config.hf_config, 'mamba_d_chunk', 256)
                    alignment = mamba_chunk_size
                else:
                    alignment = 16
                attn_block_size = alignment * cdiv(mamba_page_size, alignment * attn_1tok)
                cache_config.block_size = attn_block_size
                if cache_config.enable_prefix_caching:
                    cache_config.mamba_block_size = attn_block_size
                logger.info(
                    "Setting granitemoehybrid block_size to %d tokens "
                    "(alignment=%d, mamba_page_size=%d bytes, "
                    "prefix_caching=%s).",
                    attn_block_size,
                    alignment,
                    mamba_page_size,
                    cache_config.enable_prefix_caching,
                )
                # Re-align mamba_page_size_padded to the final HPU block size.
                # check_and_update_config aligns mamba_page_size_padded to
                # the HPU default block_size=128, but update_block_size_for_backend
                # then changes block_size to attn_block_size (e.g. 528).
                new_attn_page = attn_1tok * attn_block_size
                if new_attn_page > 0:
                    old_padded = getattr(cache_config, "mamba_page_size_padded", None)
                    new_padded = cdiv(mamba_page_size, new_attn_page) * new_attn_page
                    if old_padded != new_padded:
                        cache_config.mamba_page_size_padded = new_padded
                        logger.info(
                            "Re-aligned mamba_page_size_padded from %s to %d "
                            "to match granitemoehybrid block_size=%d "
                            "(new_attn_page=%d).",
                            old_padded,
                            new_padded,
                            attn_block_size,
                            new_attn_page,
                        )
            # Set user_specified_block_size=True permanently so that
            # check_and_update_config (which runs again on every
            # VllmConfig.__post_init__, including pickle deserialization in
            # MultiprocExecutor IPC) will not reset block_size.
            cache_config.user_specified_block_size = True
        super().update_block_size_for_backend(vllm_config)

    @classmethod
    def is_pin_memory_available(cls):
        logger.warning("Pin memory is not supported on HPU.")
        return False

    @classmethod
    def get_punica_wrapper(cls) -> str:
        return "vllm_gaudi.lora.punica_wrapper.punica_hpu.PunicaWrapperHPU"

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "vllm_gaudi.distributed.device_communicators.hpu_communicator.HpuCommunicator"  # noqa

    @classmethod
    def supports_structured_output(cls) -> bool:
        return True

    @classmethod
    def supports_v1(cls, model_config: ModelConfig) -> bool:
        # V1 support on HPU is experimental
        return True

    @classmethod
    def get_nixl_supported_devices(cls) -> dict[str, tuple[str, ...]]:
        return {"hpu": ("cpu", "hpu")}

    @classmethod
    def get_nixl_memory_type(cls) -> str:
        if os.environ.get("VLLM_NIXL_DEVICE_TO_DEVICE", "0").lower() in ["1", "true"]:
            return "VRAM"
        else:
            return "DRAM"

    def is_sleep_mode_available(cls) -> bool:
        return True

    @classmethod
    def set_torch_compile(cls) -> None:
        # NOTE: PT HPU lazy backend (PT_HPU_LAZY_MODE = 1)
        # does not support torch.compile
        # Eager backend (PT_HPU_LAZY_MODE = 0) must be selected for
        # torch.compile support
        #
        # This runs at plugin-registration / import time (e.g. when vllm_gaudi
        # is loaded as a pytest plugin), which may be a different process and a
        # different execution mode than the engine that ultimately runs. Only
        # set env vars here that are safe to inherit in ANY mode, so they never
        # leak harmful values into a child process running a different mode
        # (see GAUDISW-248809). Compile/eager-only defaults are applied later in
        # check_and_update_config(), which only runs when a real engine is built.
        #
        # Never overwrite a value the user set explicitly (respect user input,
        # see GAUDISW-249135).
        if os.environ.get('PT_HPU_WEIGHT_SHARING') is None:
            os.environ['PT_HPU_WEIGHT_SHARING'] = '0'
        is_lazy = htorch.utils.internal.is_lazy()
        if is_lazy:
            torch._dynamo.config.disable = True
            # NOTE multi-HPU inference with HPUGraphs (lazy-only)
            # requires enabling lazy collectives
            # see https://docs.habana.ai/en/latest/PyTorch/Inference_on_PyTorch/Inference_Using_HPU_Graphs.html  # noqa: E501
            if os.environ.get('PT_HPU_ENABLE_LAZY_COLLECTIVES') is None:
                os.environ['PT_HPU_ENABLE_LAZY_COLLECTIVES'] = 'true'

    @classmethod
    def set_compile_env_defaults(cls) -> None:
        # Apply torch.compile / eager-only env defaults. Called from
        # check_and_update_config() (engine construction time) rather than from
        # set_torch_compile() (import/registration time) so these eager-only
        # values can never leak into a lazy-mode subprocess spawned by a parent
        # that merely imported vllm_gaudi (e.g. a pytest collection process).
        # See GAUDISW-248809.
        #
        # No-op in lazy mode, and never overwrites a user-provided value
        # (respect user input, see GAUDISW-249135).
        if htorch.utils.internal.is_lazy():
            return
        # Enable Runtime Scale Patching by default for torch.compile/FP8.
        if os.environ.get('RUNTIME_SCALE_PATCHING') is None:
            os.environ['RUNTIME_SCALE_PATCHING'] = '1'
        # Allow utilization of the Parallel Compilation feature.
        if os.environ.get('FUSER_ENABLE_MULTI_THREADED_INVOCATIONS') is None:
            os.environ['FUSER_ENABLE_MULTI_THREADED_INVOCATIONS'] = '1'

    @classmethod
    def _compact_gdn_active(cls, vllm_config: VllmConfig) -> bool:
        """Whether compact-GDN will be active for this model.

        Mirrors the auto-detection in HPUModelRunner.__init__, which runs later
        in the worker process (via init_device) and therefore cannot inform env
        defaults applied here at engine-construction time. An explicitly set
        VLLM_COMPACT_GDN always takes precedence over auto-detection.

        Prefix caching is compatible: under prefix caching the compact GDN
        state rows mirror the shared block table instead of per-request
        private slots (see HPUModelRunner.prepare_mamba_state_idxs). Only
        PD disaggregated serving remains an auto-disable.
        """
        explicit = os.environ.get('VLLM_COMPACT_GDN')
        if explicit is not None:
            return explicit.strip().lower() in ('1', 'true')
        model_config = getattr(vllm_config, 'model_config', None)
        if model_config is None:
            return False
        # granitemoehybrid relabels plain mamba layers as "linear_attention"; the
        # model runner excludes it explicitly or num_gdn is misdetected as > 0.
        if getattr(model_config.hf_config, 'model_type', None) == 'granitemoehybrid':
            return False
        try:
            num_gdn = sum(
                model_config.get_num_layers_by_block_type(vllm_config.parallel_config, bt)
                for bt in ('gdn_attention', 'linear_attention'))
        except Exception:
            return False
        if num_gdn <= 0:
            return False
        # Compact-GDN is auto-disabled for PD-disaggregated serving only;
        # prefix caching is compatible (the state rows mirror the shared
        # block table instead of per-request private slots).
        return getattr(vllm_config, 'kv_transfer_config', None) is None

    @classmethod
    def _maybe_disable_synapse_input_reuse(cls, vllm_config: VllmConfig) -> None:
        # Compact-GDN: disable Synapse persistent-input reuse (torch.compile only).
        # With compact-GDN the recurrent-state (conv/ssm) read and write are split
        # across separate torch.compile recipes. Synapse's per-graph persistent-input
        # reuse can then reuse a still-live state buffer's memory as intra-graph
        # scratch (the reading recipe cannot see that another recipe / the next step
        # still needs it), corrupting the state and producing NaN output. The reuse
        # is opt-in per input and decided one recipe at a time, so it cannot detect
        # this cross-recipe case; we turn it off on this path. Disabling it may
        # slightly raise peak memory (a persistent input's memory is no longer reused
        # as scratch) but has no compute/latency impact.
        #
        # Decided from vllm_config here (engine construction), not from the
        # VLLM_COMPACT_GDN env var: the model runner only sets that later, in the
        # worker process, where this default would no longer take effect. A
        # user-provided PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE is never overwritten.
        if htorch.utils.internal.is_lazy():
            return
        if not cls._compact_gdn_active(vllm_config):
            return
        if os.environ.get('PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE') is not None:
            return
        os.environ['PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE'] = '0'
        logger.warning("Compact-GDN detected: defaulting PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE=0 "
                       "to prevent cross-recipe persistent-input reuse from corrupting GDN state.")

    @classmethod
    def adjust_cuda_hooks(cls) -> None:
        torch.cuda.is_available = lambda: False
        # hpu.get_device_properties implementation is weird
        # cuda.get_device_properties implementation is correct
        # replace hpu.get_device_properties with cuda.get_device_properties
        torch.hpu.get_device_properties = torch.cuda.get_device_properties

    @classmethod
    def is_kv_cache_dtype_supported(cls, kv_cache_dtype: str, model_config: ModelConfig) -> bool:
        return kv_cache_dtype == "fp8_inc"

    @classmethod
    def use_sync_weight_loader(cls) -> bool:
        """
        Returns if the current platform needs to sync weight loader.
        """
        force_sync = os.getenv("VLLM_WEIGHT_LOAD_FORCE_SYNC", "true").lower() in ("true", "1")
        return force_sync

    @classmethod
    def make_synced_weight_loader(cls, original_weight_loader):
        """
        Wrap the original weight loader to make it synced.
        """

        def _synced_weight_loader(param, *args, **kwargs):
            out = original_weight_loader(param, *args, **kwargs)
            torch.hpu.synchronize()
            return out

        return _synced_weight_loader

    @classmethod
    def insert_blocks_to_device(
        cls,
        src_cache: torch.Tensor,
        dst_cache: Union[tuple[torch.Tensor], torch.Tensor],
        src_block_indices: torch.Tensor,
        dst_block_indices: torch.Tensor,
    ) -> None:
        """Copy blocks from src_cache to dst_cache on HPU."""
        # WA: https://github.com/pytorch/pytorch/issues/169656
        original_src_dtype = src_cache.dtype
        view_as_uint = original_src_dtype in [torch.float8_e4m3fn, torch.float8_e5m2]
        if view_as_uint:
            src_cache = src_cache.view(torch.uint8)
        if isinstance(dst_cache, tuple):
            _src_cache = src_cache[:, src_block_indices]
            _src_cache = _src_cache.to(dst_cache[0].device)
            dst_cache[0].index_copy_(0, dst_block_indices,
                                     _src_cache[0].view(original_src_dtype) if view_as_uint else _src_cache[0])
            dst_cache[1].index_copy_(0, dst_block_indices,
                                     _src_cache[1].view(original_src_dtype) if view_as_uint else _src_cache[1])
        else:
            indexed_cache = src_cache[src_block_indices]
            if view_as_uint:
                indexed_cache = indexed_cache.view(original_src_dtype)
            dst_cache.index_copy_(0, dst_block_indices, indexed_cache.to(dst_cache.device))
        torch.hpu.synchronize()

    @classmethod
    def swap_out_blocks_to_host(
        cls,
        src_cache: Union[tuple[torch.Tensor], torch.Tensor],
        dst_cache: torch.Tensor,
        src_block_indices: torch.Tensor,
        dst_block_indices: torch.Tensor,
    ) -> None:
        """Copy blocks from HPU to host (CPU)."""
        if isinstance(src_cache, tuple):
            _src_cache = torch.stack([c[src_block_indices] for c in src_cache], dim=0)
            dst_cache[:, dst_block_indices] = _src_cache.cpu()
        else:
            dst_cache[dst_block_indices] = src_cache[src_block_indices].cpu()

    @classmethod
    def patch_for_pt27(cls) -> None:

        from vllm.utils.torch_utils import is_torch_equal_or_newer
        if is_torch_equal_or_newer("2.8.0"):
            return

        from vllm.model_executor import BasevLLMParameter
        parent_class = BasevLLMParameter.__mro__[1]
        parent_torch_function = getattr(parent_class, "__torch_function__", None)

        def torch_function(origin_cls, func, types, args=(), kwargs=None):
            if kwargs is None:
                kwargs = {}
            if parent_torch_function is None:
                return NotImplemented
            return parent_torch_function(func, types, args, kwargs)

        BasevLLMParameter.__torch_function__ = staticmethod(torch_function)  # type: ignore[assignment]
        return
