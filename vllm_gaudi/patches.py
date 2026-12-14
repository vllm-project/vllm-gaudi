"""Runtime monkey-patches applied when the HPU plugin is loaded.

Currently:

* ``torch.accelerator.empty_cache`` — HPU's allocator does not implement the
  ``c10::DeviceAllocator`` interface, so the upstream helper raises
  ``RuntimeError: Allocator for hpu is not a DeviceAllocator``.  We replace
  it with an HPU-safe variant that routes through
  ``current_platform.empty_cache()`` (a no-op on HPU).  This also makes the
  ``cleanup_dist_env_and_memory`` patch resilient to import-order issues.

* ``torch._C._host_emptyCache`` — does not exist on HPU; we install a no-op
  stub to prevent ``AttributeError`` in ``cleanup_dist_env_and_memory``.

* ``torch.accelerator.empty_host_cache`` — vllm PR #51107 switched
  ``cleanup_dist_env_and_memory`` from ``torch._C._host_emptyCache()`` to
  ``torch.accelerator.empty_host_cache()``.  On torch>=2.9 the attribute exists,
  so vllm's ``except AttributeError`` guard no longer catches it; the call
  dispatches to ``at::accelerator::emptyHostCache()``, which has no HPU host-cache
  hook and segfaults at teardown.  We replace it with a no-op (sibling of the
  ``empty_cache`` patch above).  The no-op is also installed when the HPU torch
  build lacks the attribute: vllm PR #69572 dropped the ``except AttributeError``
  guard, so a missing attribute fails EngineCore shutdown.

* ``vllm.distributed.parallel_state.cleanup_dist_env_and_memory`` — upstream
  (since vllm PR #34328) calls ``torch.accelerator.empty_cache()``, which
  requires the device's allocator to be a ``c10::DeviceAllocator``.  We
  replace it with an HPU-safe variant that uses
  ``current_platform.empty_cache()`` instead (see GAUDISW-247825).

* ``batched_count_greater_than`` in the V1 ``sample.ops.logprobs`` and
  ``sample.sampler`` modules — upstream
  decorates this function with ``@torch.compile(dynamic=True, ...)``.
  Habana's ``recipe_compiler`` backend cannot handle the symbolic shapes
  produced by ``dynamic=True`` (and by ``mark_unbacked`` in the caller),
  raising ``TypeError: Cannot convert symbols to int``.  We replace it
  with a plain (uncompiled) version of the same function.  The replacement
  is deferred to ``load_general_plugins`` time to avoid importing the
  sampler during early plugin registration, which would
  trigger a heavy import chain that interferes with platform initialisation.

* ``Sampler.gather_logprobs`` of the V1 sampler — upstream PR #38933
  added two ``mark_unbacked()`` calls inside ``gather_logprobs`` to prevent
  0->1 batch-size specialization recompiles for ``batched_count_greater_than``
  on CUDA.  On HPU, ``torch._dynamo`` marks ``mark_unbacked`` as a forbidden
  callable (``is_forbidden=True``), so tracing a compiled ``Sampler`` raises
  ``AssertionError: Attempt to trace forbidden callable mark_unbacked`` for
  any request with ``logprobs=true``.  We replace ``gather_logprobs`` with an
  identical implementation that omits the two ``mark_unbacked`` calls.  HPU
  handles dynamic batch shapes without this hint.

  These two sampler patches target the vendored copy in
  ``vllm_gaudi.v1._vendored`` (the one the HPU model runner uses) and, on vLLM
  before the Model Runner V1 removal (aac1b2a4f3), also the upstream
  ``vllm.v1.sample`` modules, which upstream models there still import.
  Never target only the upstream modules again.

* ``vllm.distributed.device_communicators.shm_broadcast.check_shm_free_space``
  — upstream PR #48879 ("Fail fast when /dev/shm is too small for the shm ring
  buffer") added a pre-allocation guard that compares the ring buffer's *full
  nominal* size (default ``24 MiB x 10 = 240 MiB`` per ``MessageQueue``) against
  the free space on ``/dev/shm`` and raises ``RuntimeError: Insufficient space
  in /dev/shm`` when it does not fit. HPU CI containers expose the Docker
  default 64 MiB ``/dev/shm``, where the pre-#48879 code path worked fine: the
  segment is created with ``SharedMemory(create=True, size=...)`` (an
  ``ftruncate`` on tmpfs, which allocates pages lazily on write), and the TP2 /
  DP / multi-proc EngineCore workers only ever touch a small fraction of the
  nominal ring. The new eager check aborts EngineCore start-up before any page
  is touched, breaking every shared-memory-broadcast config
  (``run_data_parallel_test``, ``run_tp2_load_generate_test``,
  ``run_deepseek_v2_inc_dynamic_tp2_load_generate_test``,
  ``run_gsm8k_qwen3_30b_test``). Restore the pre-#48879 behaviour on HPU by
  replacing the guard with a no-op so the lazy tmpfs allocation proceeds.

  Upstream ref: https://github.com/vllm-project/vllm/pull/48879

* ``vllm.v1.core.block_pool.BlockPool.free_blocks`` — upstream PR #42656
  ("Apply LRU policy only to proper cache entries") made ``free_blocks``
  partition freed blocks into with-hash / without-hash lists and issue two
  queue ops (``prepend_n`` + ``append_n``) on every engine step.  When prefix
  caching is disabled every block's hash is ``None``, so the split is a no-op
  that only adds per-step CPU overhead — a measurable decode-throughput loss
  on small/low-batch models.  We restore a single-pass free for the
  ``enable_caching=False`` case and delegate to the original implementation
  when prefix caching is on.  Remove once fixed upstream.

* ``vllm.model_executor.layers.mamba.abstract.MambaBase.bind_kv_cache`` —
  upstream PR #44456 unpacks a single packed int8 page via
  ``kv_cache.squeeze(dim=(1, 2))``.  The HPU runner allocates a separate
  tensor per Mamba state and hands the layer a ready-made tuple, so the
  upstream method raises ``AttributeError: 'tuple' object has no attribute
  'squeeze'`` at EngineCore init.  We replace it with a variant that assigns
  the pre-split tuple directly (restoring the pre-#44456 contract).  Regressed
  when the 0.26.0 sliding-window port dropped the original patch.

* ``transformers.integrations.sdpa_attention.sdpa_attention_forward`` — the
  transformers library's SDPA attention uses ``F.scaled_dot_product_attention``
  which routes to suboptimal kernels on HPU. We replace it with an HPU-optimized
  version that uses FusedSDPA when the ``fsdpa_impl`` attention implementation
  is configured, providing 1.4-2x performance improvement for models that use
  transformers SDPA attention (e.g., vision encoders in Gemma4 models).

* ``Gemma4VisionRotaryEmbedding.forward`` — restore the FP32 matmul vision RoPE
  from transformers <= 5.18 (huggingface/transformers#49265 changed it).

* ``apply_flattened`` in ``vllm.model_executor.layers.linear`` and
  ``vllm.lora.layers.base_linear`` — upstream PR #66547 views ``[batch, seq,
  hidden]`` activations as 2D before every linear ``quant_method.apply`` and
  views the output back to 3D.  In ``RowParallelLinear`` that 3D output is a
  view of the 2D GEMM result, and ``HpuCommunicator.all_reduce`` reduces it in
  place.  In lazy mode an in-place collective on a view is materialized and
  written back to its base around every all-reduce, so TP>1 decode is slower
  (~6.5% output throughput on llama3.3-70B TP4 bf16); single-card and
  torch.compile runs are not affected.  We call ``apply`` on the activation as
  passed, as before that PR.  Remove this once in-place collectives on views
  are as fast as on plain tensors in lazy mode on Gaudi, or once upstream lets
  a platform opt out of the 2D view; re-measure TP4 decode throughput first.
"""

import functools
import gc
import importlib
import inspect
import os
from typing import Any, Callable, Optional

from vllm_gaudi.kimi_k3_gate import (KIMI_K3_ARCHITECTURES, current_config_is_kimi_k3, is_kimi_k3_model_config,
                                     kimi_k3_build_context, kimi_k3_seen, mark_kimi_k3_seen)

import torch

from vllm import envs

# NOTE: neither ``vllm.platforms.current_platform`` nor
# ``vllm.distributed.parallel_state`` is imported at module top level — both
# force re-entrant platform resolution *while this module is being imported by
# ``vllm_gaudi.register()``*, leaving ``vllm_gaudi`` partially initialized so
# the HPU platform plugin is silently dropped and vLLM falls back to
# ``UnspecifiedPlatform`` ("RuntimeError: Failed to infer device type / Device
# string must not be empty"). Concretely:
#
# * ``current_platform`` is a lazily-resolved attribute (see
#   ``vllm/platforms/__init__.py.__getattr__``): importing it eagerly runs
#   ``resolve_current_platform_cls_qualname()`` directly.
# * ``parallel_state`` transitively imports ``vllm.utils.torch_utils``, whose
#   module-level ``PIN_MEMORY = is_pin_memory_available()`` (vllm PR #45424)
#   resolves ``current_platform`` at import time — the same re-entry, one hop
#   removed.
#
# Both are therefore imported lazily inside the functions that use them, and
# the ``cleanup_dist_env_and_memory`` patch (which needs ``parallel_state``)
# is deferred to ``load_general_plugins`` time rather than ``apply()``
# (platform-registration time). See GAUDISW-249622.


def _hpu_accelerator_empty_cache() -> None:
    """HPU-safe replacement for ``torch.accelerator.empty_cache()``.

    HPU's allocator does not implement the ``c10::DeviceAllocator``
    interface, so the upstream ``torch.accelerator.empty_cache()`` raises
    ``RuntimeError``.  Route through ``current_platform.empty_cache``
    instead (which is ``None`` on HPU, making this a no-op).
    """
    from vllm.platforms import current_platform

    empty_cache = current_platform.empty_cache
    if empty_cache is not None:
        empty_cache()


def _hpu_accelerator_empty_host_cache() -> None:
    """HPU-safe replacement for ``torch.accelerator.empty_host_cache()``.

    HPU has no host-cache-release hook; the upstream C++ path
    (``at::accelerator::emptyHostCache()``) segfaults at teardown. vLLM PR
    #51107 swapped ``torch._C._host_emptyCache()`` for
    ``torch.accelerator.empty_host_cache()`` in ``cleanup_dist_env_and_memory``,
    and on torch>=2.9 the attribute exists so the upstream
    ``except AttributeError`` guard no longer catches it.  Make it a no-op.
    """
    return


def _patch_hf3fs_mock_client_for_cpu_only() -> None:
    """Patch HF3FS mock client to avoid CUDA stream waits on CPU-only builds.

    Upstream mock client unconditionally calls
    ``torch.cuda.current_stream().wait_event(event)`` in ``batch_write``.
    In environments where PyTorch is not compiled with CUDA, that path throws
    and the method returns ``-1`` for writes, causing connector unit tests to
    fail. This patch keeps the same behavior but skips CUDA synchronization when
    CUDA is unavailable.
    """
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.utils import hf3fs_mock_client as _mock_mod
    except Exception:
        # Keep plugin load resilient if the module path changes or is missing.
        return

    client_cls = getattr(_mock_mod, "Hf3fsClient", None)
    if client_cls is None:
        return

    original_batch_write = getattr(client_cls, "batch_write", None)
    if original_batch_write is None:
        return

    if getattr(original_batch_write, "_vllm_gaudi_cpu_safe_patch", False):
        return

    def _batch_write_cpu_safe(self, offsets, tensors, event):
        if torch.cuda.is_available():
            return original_batch_write(self, offsets, tensors, event)

        results = []
        try:
            data_bytes_list = [self._tensor_to_bytes(tensor) for tensor in tensors]

            with open(self._file_path, "r+b") as f:
                for offset, data_bytes in zip(offsets, data_bytes_list):
                    if offset < 0 or offset + len(data_bytes) > self._size:
                        results.append(-1)
                        continue

                    f.seek(offset)
                    bytes_written = f.write(data_bytes)

                    if bytes_written == len(data_bytes) == self._bytes_per_page:
                        results.append(self._bytes_per_page)
                    else:
                        _mock_mod.logger.error(
                            "Write size mismatch: wrote %d, expected %d",
                            bytes_written,
                            self._bytes_per_page,
                        )
                        results.append(-1)
        except Exception as e:
            _mock_mod.logger.error("Batch write error: %s", e)
            results.extend([-1] * (len(offsets) - len(results)))

        return results

    _batch_write_cpu_safe._vllm_gaudi_cpu_safe_patch = True  # type: ignore[attr-defined]
    client_cls.batch_write = _batch_write_cpu_safe


def _hpu_cleanup_dist_env_and_memory(shutdown_ray: bool = False) -> None:
    """HPU-safe replacement for ``cleanup_dist_env_and_memory``.

    Mirrors the upstream implementation but routes the device-side cache
    release through ``current_platform.empty_cache()`` instead of
    ``torch.accelerator.empty_cache()`` (which is incompatible with the
    HPU allocator).
    """
    from vllm.distributed import parallel_state
    from vllm.platforms import current_platform

    # Re-apply lazy runtime patches that may depend on import timing.
    _patch_hf3fs_mock_client_for_cpu_only()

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


def _v1_sample_modules(name: str) -> list[Any]:
    """Return the vendored V1 module ``sample.<name>`` and, if it still exists, its upstream twin.

    vLLM before aac1b2a4f3 still ships ``vllm.v1.sample`` and its own models
    import it, so both copies must carry the same HPU patches until the
    vLLM pin moves past the V1 removal.
    """
    vendored = importlib.import_module(f"vllm_gaudi.v1._vendored.sample.{name}")
    try:
        upstream = importlib.import_module(f"vllm.v1.sample.{name}")
    except ImportError:  # removed upstream in aac1b2a4f3
        return [vendored]
    return [vendored, upstream]


def _hpu_gather_logprobs(
    logprobs: torch.Tensor,
    num_logprobs: int,
    token_ids: torch.Tensor,
):
    """HPU-safe replacement for ``Sampler.gather_logprobs``.

    Same logic as the upstream implementation (vllm PR #38933), with two
    HPU-specific differences:

    * The two ``mark_unbacked()`` calls are removed.  On HPU, ``mark_unbacked``
      is a forbidden callable in ``torch._dynamo`` (``is_forbidden=True``).
      When the compiled ``Sampler`` traces ``gather_logprobs``, hitting
      ``mark_unbacked`` raises ``AssertionError: Attempt to trace forbidden
      callable``.  HPU does not need this CUDA-specific recompile hint.
    * The token ids are cast to int32 before the ``cat``, not after it (see
      the comment below).  Keep this cast if the replacement is ever dropped
      on a vLLM bump: upstream's int64 cat followed by the int32 cast is the
      code that reads back wrong on HPU.

    Upstream ref: https://github.com/vllm-project/vllm/pull/38933
    """
    from vllm.v1.outputs import LogprobsTensors
    import vllm_gaudi.v1._vendored.sample.sampler as _sampler_mod

    assert token_ids.dtype == torch.int64
    topk_logprobs, topk_indices = torch.topk(logprobs, num_logprobs, dim=-1)
    token_ids = token_ids.unsqueeze(-1)
    token_logprobs = logprobs.gather(-1, token_ids)
    # mark_unbacked calls intentionally omitted — forbidden on HPU dynamo.
    token_ranks = _sampler_mod.batched_count_greater_than(logprobs, token_logprobs)
    # Cast to int32 before the concatenation, not after it. Upstream builds
    # the int64 ``cat`` first and casts the result; on HPU (lazy mode) that
    # int64 cat -> int32 cast chain is read back with wrong contents: token
    # ids outside the vocabulary, and column 0 not equal to the sampled id it
    # was copied from, while the float ``logprobs`` cat next to it and the
    # int32 ``sampled_token_ids`` from the same tensor are always right.
    # Casting each operand first sidesteps the int64 path entirely and is
    # numerically identical (vocabulary ids fit in int32).
    indices = torch.cat((token_ids.to(torch.int32), topk_indices.to(torch.int32)), dim=1)
    logprobs = torch.cat((token_logprobs, topk_logprobs), dim=1)
    return LogprobsTensors(indices, logprobs, token_ranks)


def _patch_gather_logprobs() -> None:
    """Replace ``Sampler.gather_logprobs`` with the HPU-safe variant.

    Called from the ``load_general_plugins`` hook (same as
    ``_patch_batched_count_greater_than``) so that the sampler
    imports run after platform initialisation.

    Guarded by ``inspect.getsource`` so a copy whose ``gather_logprobs``
    predates PR #38933 (does not call ``mark_unbacked``) is left alone.
    """
    import inspect

    for _sampler_mod in _v1_sample_modules("sampler"):
        if "mark_unbacked" not in inspect.getsource(_sampler_mod.Sampler.gather_logprobs):
            # Copy without PR #38933: no mark_unbacked to remove, so the
            # stock gather_logprobs is kept. Note that it still builds the ids
            # with the int64 cat -> int32 cast described in _hpu_gather_logprobs.
            continue
        _sampler_mod.Sampler.gather_logprobs = staticmethod(  # type: ignore[method-assign]
            _hpu_gather_logprobs)


def _hpu_batched_count_greater_than(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """HPU-safe replacement for ``batched_count_greater_than``.

    Identical logic to the upstream implementation but *not* wrapped in
    ``torch.compile``.  The upstream decorator uses ``dynamic=True`` whose
    symbolic shapes are incompatible with Habana's ``recipe_compiler``
    backend, and ``mark_unbacked`` in the caller prevents ``dynamic=False``
    from helping.
    """
    return (x >= values).sum(-1)


def _patch_batched_count_greater_than() -> None:
    """Replace ``batched_count_greater_than`` in the sampler & logprobs modules.

    Called from the ``load_general_plugins`` hook so that the heavy
    sampler import chain runs *after* platform initialisation.
    """
    for _mod in _v1_sample_modules("ops.logprobs") + _v1_sample_modules("sampler"):
        _mod.batched_count_greater_than = _hpu_batched_count_greater_than


def _hpu_apply_unflattened(fn: Callable[[Any], torch.Tensor], x: Any) -> torch.Tensor:
    """HPU replacement for ``apply_flattened``: call ``fn`` on ``x`` as passed."""
    return fn(x)


def _patch_linear_apply_flattened() -> None:
    """Replace ``apply_flattened`` in the modules that call it.

    Deferred to ``load_general_plugins`` time so the ``vllm.model_executor``
    import runs after platform initialisation.  The LoRA module imports the
    function by name, so it is replaced there as well.
    """
    for _name in ("vllm.model_executor.layers.linear", "vllm.lora.layers.base_linear"):
        try:
            _mod = importlib.import_module(_name)
        except ImportError:
            continue
        if hasattr(_mod, "apply_flattened"):
            _mod.apply_flattened = _hpu_apply_unflattened  # type: ignore[attr-defined]


_GRANITE_LEGACY_LAYER_ALIASES = {
    "full_attention": "attention",
    "linear_attention": "mamba",
}


def _patch_granite_hybrid_layer_types() -> None:
    """Accept transformers>=5 remapped hybrid layer-type names for GraniteMoeHybrid.

    transformers>=5 rewrites the legacy hybrid ``layer_types`` values on config
    load ("attention" -> "full_attention", "mamba" -> "linear_attention"; see
    ``remap_legacy_layer_types`` in transformers ``configuration_utils.py``).
    Hub checkpoints still store the legacy names, so the rename happens in
    memory. vLLM's ``ALL_DECODER_LAYER_TYPES`` in ``granitemoehybrid.py`` only
    keys the legacy names, so the remapped values raise
    ``KeyError: 'linear_attention'`` at ``get_layer`` during model construction
    (before any HPU kernel runs).

    Guarded so this is a no-op once the value is already keyed (e.g. upstream
    vLLM PR #47634 merged, or the module shape changed).

    Upstream ref: https://github.com/vllm-project/vllm/pull/47634
    """
    import vllm.model_executor.models.granitemoehybrid as _granite_mod

    layer_types = getattr(_granite_mod, "ALL_DECODER_LAYER_TYPES", None)
    if not isinstance(layer_types, dict):
        return  # Module shape changed — nothing to patch.
    if "linear_attention" in layer_types or "full_attention" in layer_types:
        return  # Already handles the remapped names (e.g. PR #47634 merged).
    if "attention" not in layer_types or "mamba" not in layer_types:
        return  # Legacy keys absent — not the shape this patch targets.

    layer_types["full_attention"] = layer_types["attention"]
    layer_types["linear_attention"] = layer_types["mamba"]


def _hpu_mamba_bind_kv_cache(self, kv_cache) -> None:
    """HPU-safe replacement for ``MambaBase.bind_kv_cache``.

    Upstream vLLM PR #44456 ("[3/N][KV-Cache Layout Refactor] Standardize
    Mamba cache") replaced the old direct assignment
    (``forward_context[layer_name].kv_cache = kv_cache`` in
    ``vllm.v1.worker.utils.bind_kv_cache``) with a per-layer
    ``MambaBase.bind_kv_cache`` that unpacks a single packed ``[B, 1, 1, C]``
    int8 page view via ``kv_cache.squeeze(dim=(1, 2))``.

    The HPU model runner never packs the Mamba state into one int8 page:
    ``HPUModelRunner.initialize_kv_cache`` allocates a separate tensor per
    state (conv/ssm) and always stores a ``tuple``/``list`` in the ``kv_caches``
    dict for every MambaSpec layer (see the standard, hybrid and
    naive-cache-sharing branches — each ends in ``kv_caches[...] = tuple(...)``
    or ``= state_tensors``). ``bind_kv_cache`` therefore only ever receives that
    pre-split sequence on HPU; the upstream ``.squeeze`` path would raise
    ``AttributeError: 'tuple' object has no attribute 'squeeze'`` at EngineCore
    init (crashes ``run_granite_4_h_load_generate_test`` for
    ibm-granite/granite-4.0-h-small).

    Restore the pre-#44456 contract by assigning the pre-split sequence
    directly. This patch is HPU-only (installed from the HPU plugin), so the
    single-int8-page allocation never reaches it; ``tuple(kv_cache)`` would
    silently iterate a raw tensor's leading dim, so guard the contract instead
    of coercing.

    Upstream ref: https://github.com/vllm-project/vllm/pull/44456
    """
    assert isinstance(
        kv_cache,
        (tuple,
         list)), (f"HPU MambaBase.bind_kv_cache expects a pre-split conv/ssm sequence, got {type(kv_cache).__name__}")
    self.kv_cache = tuple(kv_cache)


def _patch_mamba_bind_kv_cache() -> None:
    """Install the HPU-safe ``MambaBase.bind_kv_cache`` replacement.

    Guarded so this is a no-op unless the target actually exists and still
    uses the ``squeeze``-based unpacking introduced by PR #44456:

    * If ``vllm.model_executor.layers.mamba.abstract.MambaBase`` cannot be
      imported or has no ``bind_kv_cache`` attribute (import-path or API
      change), skip silently — nothing to patch.
    * If the upstream method neither calls ``.squeeze(`` (PR #44456) nor
      ``.split_states(`` (the later byte-page ``MambaSpec.split_states``
      unpacking), skip — upstream went back to a direct assignment, the
      AttributeError this patch works around can no longer occur, and
      overwriting would only risk masking a future upstream change.

    Deferred to ``load_general_plugins`` time so the ``vllm.model_executor``
    import chain runs after the platform is ready.

    Upstream ref: https://github.com/vllm-project/vllm/pull/44456
    """
    try:
        from vllm.model_executor.layers.mamba.abstract import MambaBase
    except ImportError:
        return  # Import path changed/removed upstream — nothing to patch.

    upstream = getattr(MambaBase, "bind_kv_cache", None)
    if upstream is None:
        return  # Method dropped upstream — nothing to patch.

    if upstream is _hpu_mamba_bind_kv_cache:
        return  # Already installed (idempotent within this process).

    # Only patch when the upstream body still unpacks a single byte page
    # (squeeze, then split_states), which trips on HPU's pre-split tuple;
    # otherwise leave upstream untouched.
    try:
        source = inspect.getsource(upstream)
    except (OSError, TypeError):
        source = ""  # Builtin/C or source unavailable — assume it needs the patch.
    if source and ".squeeze(" not in source and ".split_states(" not in source:
        return  # Upstream no longer unpacks a byte page — the tuple crash cannot occur.

    MambaBase.bind_kv_cache = _hpu_mamba_bind_kv_cache


_UPSTREAM_MLA_BIND_KV_CACHE = None


def _hpu_mla_bind_kv_cache(self, kv_cache) -> None:
    """Store the HPU per-layer KV-cache tuple unchanged; tensors go through the upstream method.

    Gated by data type, not by model: workers call this without a config context.

    Upstream MLAAttention.bind_kv_cache executes `self.kv_cache = kv_cache.squeeze(1)`,
    assuming a single 4D CUDA tensor [B, 1, N, C]. On HPU, kv_cache is allocated as a
    tuple (key_cache, value_cache, key_scales, value_scales), which raises
    `AttributeError: 'tuple' object has no attribute 'squeeze'`.
    """
    if isinstance(kv_cache, (tuple, list)):
        self.kv_cache = tuple(kv_cache)
    elif _UPSTREAM_MLA_BIND_KV_CACHE is not None:
        _UPSTREAM_MLA_BIND_KV_CACHE(self, kv_cache)
    else:
        self.kv_cache = kv_cache.squeeze(1)


def _patch_mla_bind_kv_cache() -> None:
    """Install the HPU-safe ``MLAAttention.bind_kv_cache`` replacement."""
    try:
        from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    except ImportError:
        return

    upstream = getattr(MLAAttention, "bind_kv_cache", None)
    if upstream is None or upstream is _hpu_mla_bind_kv_cache:
        return

    global _UPSTREAM_MLA_BIND_KV_CACHE
    _UPSTREAM_MLA_BIND_KV_CACHE = upstream
    MLAAttention.bind_kv_cache = _hpu_mla_bind_kv_cache
    MLAAttention._patched_hpu_bind = True


def _hpu_get_num_layers_by_block_type(self, parallel_config, block_type="attention"):
    """HPU-safe replacement for ``ModelConfig.get_num_layers_by_block_type``.

    Identical to the upstream implementation, but normalizes both sides of the
    ``layers_block_type`` comparison so either naming convention matches. Under
    transformers>=5 ``layers_block_type`` aliases the remapped ``layer_types``
    ("attention" -> "full_attention", "mamba" -> "linear_attention"), while the
    HPU model runner queries with the legacy names ("attention", "mamba"). Left
    unpatched, the counts collapse to zero and the hybrid KV-cache setup breaks.

    Upstream ref: https://github.com/vllm-project/vllm/pull/47634
    """
    attn_block_type = block_type == "attention"
    is_transformer = not self.is_hybrid and not self.has_noops and not self.is_attention_free
    start, end = self.get_layers_start_end_indices(parallel_config)

    if is_transformer:
        return end - start if attn_block_type else 0
    elif self.is_attention_free:
        return 0 if attn_block_type else end - start
    elif self.has_noops:
        block_configs = self.hf_config.block_configs
        return sum(not bc.attention.no_op for bc in block_configs[start:end])
    else:
        # Hybrid model Jamba
        layers_block_type_value = getattr(self.hf_text_config, "layers_block_type", None)
        if layers_block_type_value is not None:
            if self.model_arch_config.text_model_type == "zamba2":
                if attn_block_type:
                    return sum(t == "hybrid" for t in layers_block_type_value[start:end])
                else:
                    return self.get_num_layers(parallel_config)
            aliases = _GRANITE_LEGACY_LAYER_ALIASES
            normalized_block_type = aliases.get(block_type, block_type)
            return sum(aliases.get(t, t) == normalized_block_type for t in layers_block_type_value[start:end])

        # Hybrid model Minimax
        attn_type_list = getattr(self.hf_config, "attn_type_list", None)
        if attn_type_list:
            return sum(t == 1 for t in attn_type_list[start:end])

        # Hybrid model Qwen3Next Qwen3.5 Series
        layer_types_value = getattr(self.hf_text_config, "layer_types", None)
        if layer_types_value is not None:
            if block_type == "attention":
                return sum(t == "full_attention" for t in layer_types_value[start:end])
            elif block_type == "linear_attention":
                return sum(t == "linear_attention" for t in layer_types_value[start:end])
            else:
                return sum(t == block_type for t in layer_types_value[start:end])

        # Hybrid model Kimi-K3 / Kimi Linear
        linear_attn_config = None
        if is_kimi_k3_model_config(self):
            linear_attn_config = getattr(self.hf_text_config, "linear_attn_config", None) or getattr(
                self.hf_config, "linear_attn_config", None)
        if linear_attn_config is not None:
            if isinstance(linear_attn_config, dict):
                full_attn = set(linear_attn_config.get("full_attn_layers", []))
                kda = set(linear_attn_config.get("kda_layers", []))
            else:
                full_attn = set(getattr(linear_attn_config, "full_attn_layers", []))
                kda = set(getattr(linear_attn_config, "kda_layers", []))
            if block_type == "attention":
                return sum((idx + 1) in full_attn for idx in range(start, end))
            elif block_type == "linear_attention":
                return sum((idx + 1) in kda for idx in range(start, end))
            else:
                return 0

        if (layers_block_type_value is None and attn_type_list is None and layer_types_value is None
                and linear_attn_config is None):
            raise ValueError("The model is an hybrid without a layers_block_type or an "
                             "attn_type_list, or a layer_types in the hf_config, "
                             f"cannot determine the num of {block_type} layers")
        raise AssertionError(f"Unsupported block type: {block_type}")


def _patch_get_num_layers_by_block_type() -> None:
    """Install the HPU-safe ``get_num_layers_by_block_type`` replacement.

    Guarded by ``inspect.getsource`` so this is a no-op once upstream vLLM
    normalizes the ``layers_block_type`` comparison itself (PR #47634).
    """
    import inspect

    from vllm.config import ModelConfig

    try:
        source = inspect.getsource(ModelConfig.get_num_layers_by_block_type)
    except (OSError, TypeError):
        return  # Source unavailable — leave upstream in place.

    if "get_num_layers_by_block_type" not in source or "layers_block_type" not in source:
        return  # Method shape changed — do not risk an incompatible override.
    if "linear_attn_config" in source and ("_GRANITE_LEGACY_LAYER_ALIASES" in source
                                           or "normalized_block_type" in source):
        return  # Already normalizes and supports linear_attn_config.

    ModelConfig.get_num_layers_by_block_type = _hpu_get_num_layers_by_block_type


def _patch_use_sequence_parallel_moe() -> None:
    """Keep the ``data_parallel_size > 1`` guard on ``use_sequence_parallel_moe``.

    vllm PR #48036 removed ``and self.data_parallel_size > 1`` from
    ``ParallelConfig.use_sequence_parallel_moe`` to enable SP-MoE for DSv3.2 +
    MTP on a single node; at the time that crashed plain EP + TP>1 + DP==1 runs
    on HPU (e.g. Kimi-K2.6 / DeepSeek MLA). Upstream has the guard again, so
    this is a no-op at the current pin; it stays as a fallback should the guard
    go away again. The HPU DeepSeek-V2 forward handles the SP-MoE layout; the
    HPU Qwen3-Next and Qwen3.5 forwards do not yet.

    Guarded by ``inspect.getsource`` so this becomes a no-op if upstream
    keeps the guard or the property's shape changes.
    """
    import inspect

    from vllm.config.parallel import ParallelConfig

    prop = ParallelConfig.__dict__.get("use_sequence_parallel_moe")
    if not isinstance(prop, property) or prop.fget is None:
        return  # Not a property anymore — do not risk an incompatible override.

    try:
        source = inspect.getsource(prop.fget)
    except (OSError, TypeError):
        return  # Source unavailable — leave upstream in place.

    if "use_sequence_parallel_moe" not in source or "enable_expert_parallel" not in source:
        return  # Shape changed — do not risk an incompatible override.
    if "data_parallel_size" in source:
        return  # Guard already present (upstream restored it) — no-op.

    _original_fget = prop.fget

    def _hpu_use_sequence_parallel_moe(self) -> bool:
        return _original_fget(self) and self.data_parallel_size > 1

    ParallelConfig.use_sequence_parallel_moe = property(_hpu_use_sequence_parallel_moe)


def _patch_cleanup_dist_env_and_memory() -> None:
    """Install the HPU-safe ``cleanup_dist_env_and_memory`` replacement.

    Deferred to ``load_general_plugins`` time (rather than ``apply()`` at
    platform-registration time) so the ``vllm.distributed.parallel_state``
    import chain runs *after* the platform is initialised and *after*
    ``vllm.utils.torch_utils`` has finished importing (see ``apply()`` and
    the module-level NOTE — GAUDISW-249622).
    """
    from vllm.distributed import parallel_state
    import vllm.distributed as _vllm_distributed

    parallel_state.cleanup_dist_env_and_memory = _hpu_cleanup_dist_env_and_memory
    _vllm_distributed.cleanup_dist_env_and_memory = _hpu_cleanup_dist_env_and_memory


def _hpu_check_shm_free_space(*args, **kwargs) -> None:
    """No-op replacement for ``shm_broadcast.check_shm_free_space``.

    Upstream vLLM PR #48879 added an eager guard that rejects creating the shm
    ring buffer when its *nominal* size (default 240 MiB per ``MessageQueue``)
    exceeds the free space on ``/dev/shm``. HPU CI containers expose the Docker
    default 64 MiB ``/dev/shm``, on which the pre-#48879 path worked: the
    segment is backed by tmpfs and only the pages actually written are
    allocated, and the broadcast workers touch a small fraction of the ring.
    The guard aborts EngineCore start-up before any page is touched, so restore
    the prior behaviour by skipping the check on HPU.

    Accepts ``*args, **kwargs`` rather than mirroring the upstream signature so
    that a future signature change (an added positional/keyword parameter) does
    not raise ``TypeError`` at the (single, bare-name) call site in
    ``ShmRingBuffer.__init__``. All arguments are ignored.

    Upstream ref: https://github.com/vllm-project/vllm/pull/48879
    """
    return None


def _patch_check_shm_free_space() -> None:
    """Neutralize the eager ``/dev/shm`` size guard added by vLLM PR #48879.

    ``ShmRingBuffer.__init__`` calls ``check_shm_free_space`` by bare name, so
    replacing the module-level attribute intercepts every ring-buffer creation.

    We always override the symbol when it exists, rather than inspecting its
    source to confirm it still raises: the no-op is harmless even if upstream
    later softens the guard to size-to-fit (nothing would have raised anyway),
    whereas a source-string heuristic is brittle — upstream could keep failing
    fast while raising a different exception type, wrapping the logic in a
    helper, or rewording the message, any of which would silently stop the
    patch from applying and reintroduce the ``Insufficient space in /dev/shm``
    startup crash on HPU. The attribute-presence check below still self-retires
    the patch if upstream removes or renames the function (e.g. lands a proper
    fix).

    Deferred to ``load_general_plugins`` time so the
    ``vllm.distributed.device_communicators`` import chain runs after platform
    initialisation.

    Upstream ref: https://github.com/vllm-project/vllm/pull/48879
    """
    try:
        import vllm.distributed.device_communicators.shm_broadcast as _shm_mod
    except ImportError:
        return  # Import path changed/removed upstream — nothing to patch.

    upstream = getattr(_shm_mod, "check_shm_free_space", None)
    if upstream is None:
        return  # Guard absent (pre-#48879 or renamed) — nothing to patch.

    if upstream is _hpu_check_shm_free_space:
        return  # Already installed (idempotent within this process).

    _shm_mod.check_shm_free_space = _hpu_check_shm_free_space


def _hpu_free_blocks(self, ordered_blocks) -> None:
    """Single-pass ``BlockPool.free_blocks`` for ``enable_caching=False``.

    Upstream vLLM PR #42656 rewrote ``free_blocks`` to partition freed blocks
    into with-hash / without-hash lists and issue two queue ops
    (``prepend_n`` + ``append_n``) on every engine step.  When prefix caching
    is disabled, every block's hash is ``None``, so that split is a no-op that
    only adds per-step CPU work; on short decode steps (small model / low
    batch) it is a measurable fixed overhead (~3.5% output-token throughput on
    llama-3.1-8B FP8, 1 card, 4096/1024, mc=8 — see GAUDISW-250180).  Free in
    a single pass in that case; delegate to the original (upstream)
    implementation when prefix caching is enabled so #42656's LRU ordering is
    preserved.  Remove this patch once the fix lands upstream.
    """
    if self.enable_caching:
        assert _ORIGINAL_FREE_BLOCKS is not None  # set by _patch_free_blocks before install
        return _ORIGINAL_FREE_BLOCKS(self, ordered_blocks)

    freed_blocks = []
    for block in ordered_blocks:
        block.ref_cnt -= 1
        if block.ref_cnt == 0 and not block.is_null:
            freed_blocks.append(block)
    self.free_block_queue.append_n(freed_blocks)


_ORIGINAL_FREE_BLOCKS: Optional[Callable] = None


def _patch_free_blocks() -> None:
    """Install the single-pass ``free_blocks`` fast path for APC-disabled runs.

    Deferred to ``load_general_plugins`` time (same as the other patches) so
    the ``vllm.v1.core`` import runs after platform initialisation.
    Idempotent: only wraps the original ``free_blocks`` once.
    """
    global _ORIGINAL_FREE_BLOCKS
    from vllm.v1.core.block_pool import BlockPool

    if _ORIGINAL_FREE_BLOCKS is not None:
        return  # already patched
    _ORIGINAL_FREE_BLOCKS = BlockPool.free_blocks
    BlockPool.free_blocks = _hpu_free_blocks


# Global cache for FusedSDPA operator to avoid recreation overhead
_CACHED_FSDPA_OP = None


def _ensure_fsdpa_cached() -> None:
    """Eagerly initialize the FusedSDPA operator cache.

    Must be called BEFORE torch.compile traces _hpu_sdpa_attention_forward,
    otherwise dynamo creates a guard on `_CACHED_FSDPA_OP is None` which
    fails at runtime and triggers recompilation.

    Called from hpu_model_runner.py during model initialization.
    """
    global _CACHED_FSDPA_OP
    if _CACHED_FSDPA_OP is not None:
        return
    try:
        from vllm_gaudi.extension.utils import ModuleFusedSDPA
        import vllm_gaudi.extension.kernels as kernels
        HPUFusedSDPA = kernels.fsdpa()
        _CACHED_FSDPA_OP = ModuleFusedSDPA(HPUFusedSDPA)
    except Exception:
        pass


def _hpu_sdpa_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    position_bias: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """HPU-optimized replacement for transformers' ``sdpa_attention_forward``.

    Based on ``transformers.integrations.sdpa_attention.sdpa_attention_forward``
    from transformers v5.14.1. Uses HPU FusedSDPA kernel when running on HPU
    with fsdpa_impl config, providing better performance for models that use
    transformers SDPA attention (e.g., vision encoders in multimodal models).

    The FusedSDPA operator is cached globally to avoid recreation overhead
    on each call, which would otherwise cause significant slowdown.
    """
    from transformers.integrations.sdpa_attention import (repeat_kv, use_gqa_in_sdpa, create_position_bias_mask,
                                                          _is_torch_npu_available, logger)

    if kwargs.get("output_attentions", False):
        logger.warning_once("`sdpa` attention does not support `output_attentions=True`."
                            " Please set your attention to `eager` if you want any of these features.")
    sdpa_kwargs = {}
    if hasattr(module, "num_key_value_groups") and module.num_key_value_groups > 1:
        if not use_gqa_in_sdpa(attention_mask, key, value):
            key = repeat_kv(key, module.num_key_value_groups)
            value = repeat_kv(value, module.num_key_value_groups)
        else:
            sdpa_kwargs = {"enable_gqa": True}

    q_length = query.shape[2]
    kv_length = key.shape[2]

    is_causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
    is_causal = q_length > 1 and attention_mask is None and is_causal

    if torch.jit.is_tracing() and isinstance(is_causal, torch.Tensor):
        is_causal = is_causal.item()

    if _is_torch_npu_available and attention_mask is not None and attention_mask.dtype != torch.bool:
        attention_mask = torch.logical_not(attention_mask.bool()).to(query.device)

    if is_causal and attention_mask is None and q_length > 1 and kv_length > q_length:
        key = key[:, :, :q_length, :]
        value = value[:, :, :q_length, :]
        if position_bias is not None:
            position_bias = position_bias[:, :, :, :q_length]

    if position_bias is not None:
        attention_mask = create_position_bias_mask(position_bias, attention_mask, is_causal, query, key)
        is_causal = False

    # Check if we should use HPU FusedSDPA
    _use_hpu_fsdpa = False
    _config = None
    if query.device.type == "hpu":
        try:
            from vllm_gaudi.extension.runtime import get_config
            _config = get_config()
            if _config.prompt_attn_impl == "fsdpa_impl":
                _use_hpu_fsdpa = True
        except Exception:
            pass

    if _use_hpu_fsdpa and _config is not None:
        # _CACHED_FSDPA_OP is initialized eagerly by _ensure_fsdpa_cached()
        # before torch.compile traces this function. This avoids the dynamo
        # guard on `_CACHED_FSDPA_OP is None` that would trigger recompilation.
        _ensure_fsdpa_cached()
        if _CACHED_FSDPA_OP is None:
            raise RuntimeError("FSDPA op failed to initialize")

        softmax_mode = "fp32" if _config.fp32_softmax else "fast"
        attn_output = _CACHED_FSDPA_OP(
            query,
            key,
            value,
            attention_mask,
            dropout_p=dropout,
            is_causal=is_causal,
            scale=scaling,
            softmax_mode=softmax_mode,
            recompute_mode=True,
            valid_sequence_lengths=None,
        )
    else:
        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=is_causal,
            **sdpa_kwargs,
        )

    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None


@torch.no_grad()
def _hpu_gemma4_vision_rope_forward(self, x: torch.Tensor, position_ids: torch.Tensor):
    """Gemma4 vision RoPE as in transformers <= 5.18."""
    inv_freq_expanded = self.inv_freq[None, ...].to(device=x.device, dtype=torch.float32)
    position_ids_expanded = position_ids[..., None].float()
    with torch.autocast(device_type=x.device.type, enabled=False):
        freqs = position_ids_expanded @ inv_freq_expanded
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling
    cos = self.recomposition_frequencies(cos)
    sin = self.recomposition_frequencies(sin)
    return cos.to(x.dtype), sin.to(x.dtype)


def _patch_gemma4_vision_rotary_embedding() -> None:
    try:
        from transformers.models.gemma4 import modeling_gemma4
    except ImportError:
        return
    rope_cls = getattr(modeling_gemma4, "Gemma4VisionRotaryEmbedding", None)
    if rope_cls is None or not hasattr(rope_cls, "recomposition_frequencies"):
        return
    rope_cls.forward = _hpu_gemma4_vision_rope_forward


def _transformers_backend_build_refusal(backend_cls: str, vllm_config) -> str:
    model_config = vllm_config.model_config
    archs = ", ".join(getattr(model_config.hf_config, "architectures", None) or ["?"])
    if getattr(model_config, "is_submodel_config", False):
        what = f"the inner {archs} model of {model_config.model} ({model_config.architecture})"
    else:
        what = f"{model_config.model} ({archs})"
    return f"HPU does not support: the Transformers modeling backend ({backend_cls}), which vLLM builds for {what}."


def _hpu_refuse_transformers_backend(self, *, vllm_config, prefix: str = "") -> None:
    raise ValueError(_transformers_backend_build_refusal(type(self).__name__, vllm_config))


def _patch_transformers_backend_guard() -> None:
    """Refuse to build any Transformers modeling backend model, before its weights load.

    Its attention adapter assumes flattened tokens and fails on the HPU [batch, seq] layout. The platform refuses
    top-level backend models at startup; this also catches inner models a native composite model builds on the
    backend (e.g. a Gemma 1 text config inside PaliGemma). Every backend class (causal, MoE, multimodal, pooling,
    MTP) runs Base.__init__ first, however the class was reached.
    """
    try:
        from vllm.model_executor.models.transformers import base
    except ImportError:
        return
    base.Base.__init__ = _hpu_refuse_transformers_backend


def _patch_sdpa_attention_forward() -> None:
    """Replace transformers' ``sdpa_attention_forward`` with HPU-optimized version.

    This patch enables the HPU FusedSDPA kernel for models that use transformers
    SDPA attention, providing 1.4-2x performance improvement.

    The patch is only applied when running on HPU and when the fsdpa_impl
    attention implementation is configured.
    """
    try:
        import transformers.integrations.sdpa_attention as _sdpa_mod
        _sdpa_mod.sdpa_attention_forward = _hpu_sdpa_attention_forward

        # Also update ALL_ATTENTION_FUNCTIONS which caches function references
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        if "sdpa" in ALL_ATTENTION_FUNCTIONS:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = _hpu_sdpa_attention_forward
    except ImportError:
        pass  # transformers version without this module

    # Eagerly initialize the operator cache at patch-registration time,
    # before torch.compile traces the function. Same pattern as hpu_attn.py
    # which calls kernels.fsdpa() in __init__.
    _ensure_fsdpa_cached()


_KIMI_PATCHES_INSTALLED: list[str] = []
_KIMI_PATCHES_FAILED: dict[str, str] = {}


def _kimi_patch_logger():
    """Logger under the 'vllm.' namespace (loggers outside it are silent), created lazily."""
    import logging
    return logging.getLogger("vllm.gaudi.kimi_patches")


def _kimi_patch_failed(name: str) -> None:
    """Call from an ``except`` block: remember the failed Kimi-K3 patch.

    The patches are installed in several attempts (plugin apply, then ``load_general_plugins``) and early attempts
    legitimately hit partially initialised vllm modules, so a failure is only logged at DEBUG (with traceback).
    ``_kimi_patches_log_failed`` warns about the patches that are still missing after the final attempt.
    """
    import sys
    exc = sys.exc_info()[1]
    # A failed attempt invalidates an earlier "installed": it may have patched a module object that a failed
    # circular import later dropped from sys.modules, so the summary must not list the patch.
    if name in _KIMI_PATCHES_INSTALLED:
        _KIMI_PATCHES_INSTALLED.remove(name)
    _KIMI_PATCHES_FAILED[name] = f"{type(exc).__name__}: {exc}" if exc is not None else "unknown error"
    _kimi_patch_logger().debug("Kimi-K3 patch '%s' failed in this attempt", name, exc_info=True)


def _kimi_patch_ok(name: str) -> None:
    """Clear an earlier failure of a patch that is not listed in the 'installed' summary."""
    _KIMI_PATCHES_FAILED.pop(name, None)


def _kimi_patch_installed(name: str) -> None:
    _kimi_patch_ok(name)
    if name not in _KIMI_PATCHES_INSTALLED:
        _KIMI_PATCHES_INSTALLED.append(name)


def _kimi_patch_not_applicable(name: str) -> None:
    """The patch targets something this vllm build does not have: neither installed nor missing."""
    _KIMI_PATCHES_FAILED.pop(name, None)
    _kimi_patch_logger().debug("Kimi-K3 patch '%s' is not applicable here", name, exc_info=True)


def _kimi_patches_log_installed() -> None:
    _kimi_patch_logger().debug("Kimi-K3 patches installed: %s", ", ".join(_KIMI_PATCHES_INSTALLED))


def _kimi_patches_log_failed(only=None) -> None:
    """One WARNING (no traceback) per patch that is still missing and was not reported yet.

    ``only`` restricts the report to the patches that matter to the calling process.
    """
    for name, reason in list(_KIMI_PATCHES_FAILED.items()):
        if name in _KIMI_PATCHES_WARNED or (only is not None and name not in only):
            continue
        _KIMI_PATCHES_WARNED.add(name)
        _kimi_patch_logger().warning("Kimi-K3 patch '%s' was not installed (%s)", name, reason)


_KIMI_PATCHES_REPORTED = False
_KIMI_CONFIG_REPORTED = False
_KIMI_PATCHES_WARNED: set[str] = set()
# vllm.models.kimi_k3 holds all K3 classes (KimiK3ForConditionalGeneration, KimiLinearForCausalLM, MTP, DSpark);
# Kimi-VL, Kimi-K2.5 and Kimi-Audio live in vllm.model_executor.models.kimi_* and are not K3.
_KIMI_K3_MODULE = "vllm.models.kimi_k3"
_KIMI_K3_ARCHITECTURES = KIMI_K3_ARCHITECTURES
# Patches that act in the process which builds the config (APIServer, EngineCore), not only in model workers.
_KIMI_CONFIG_PATCHES = ("hybrid_config", "k3_arch", "video_frame_cap")


def _is_kimi_k3_model(model) -> bool:
    return any(c.__module__.startswith(_KIMI_K3_MODULE) for c in type(model).__mro__)


def _is_kimi_k3_config(model_config) -> bool:
    return is_kimi_k3_model_config(model_config)


def _current_config_is_kimi_k3() -> bool:
    """True when the vllm config being built/used right now is for a Kimi-K3 model (False when there is none)."""
    return current_config_is_kimi_k3()


def _kimi_patches_live() -> dict[str, bool]:
    """Whether the patches that matter to a model worker are on the objects the model will really use.

    The bookkeeping lists say what an attempt did, not what is live: an early attempt can patch a module object that
    a failed circular import later drops from ``sys.modules`` (``kda_forward`` was then listed as installed and also
    warned about as not installed, and the upstream KDA forward ran). So look the classes up in ``sys.modules``.
    """
    import sys

    def attr(mod_name, *names):
        obj = sys.modules.get(mod_name)
        for name in names:
            obj = getattr(obj, name, None)
        return obj

    pkg = "vllm.models.kimi_k3.amd"
    try:
        from vllm_gaudi.ops.hpu_kda_pytorch import attn_res_torch
    except Exception:
        attn_res_torch = None  # type: ignore[assignment]
    kda_cls = attr(f"{pkg}.kda", "KimiK3DeltaAttention")
    return {
        "kda_forward": bool(getattr(getattr(kda_cls, "forward", None), "_hpu_kda_forward", False)),
        "attn_res_op": attn_res_torch is not None and attr(f"{pkg}.ops.attn_res", "attn_res") is attn_res_torch,
        "attn_res_linear": bool(getattr(attr(f"{pkg}.linear", "_apply_attn_res"), "_hpu_attn_res", False)),
        "linear_weights": bool(vars(attr(f"{pkg}.linear", "KimiMoE") or object).get("_patched_weights", False)),
    }


def ensure_kimi_k3_patches(model_config) -> None:
    """Retry the failed Kimi-K3 patches right before the model is built, and fail loudly if kda_forward is not live.

    The patches are attempted at plugin load, when ``vllm.models`` may still be partially initialised (circular
    import: "cannot import name 'kimi_k3' from 'vllm.models'"), and ``load_general_plugins`` is wrapped only once
    per process, so there can be a single deferred attempt. By the time the model runner builds the model the
    import chain is complete, so the patches are retried here. The decision uses the live classes (see
    ``_kimi_patches_live``), not the bookkeeping lists. Without a live ``kda_forward`` the upstream KDA forward would
    run on HPU and crash in a worker (``assert isinstance(attn_metadata_raw, dict)``), so that case raises.
    Non-Kimi-K3 configs are not touched.
    """
    if not _is_kimi_k3_config(model_config):
        return
    if not _KIMI_PATCHES_FAILED and all(_kimi_patches_live().values()):
        return
    import importlib
    try:
        importlib.import_module("vllm.models.kimi_k3")
    except Exception as e:  # reported below through the failed list
        _kimi_patch_logger().debug("Kimi-K3 package import failed before the patch retry: %s", e)
    _patch_kimi_k3_arch()
    # Idempotent (marked) patches that can have failed in an early attempt. _patch_compressed_tensors_mxfp4 is only
    # re-run when its class patch failed: re-running it after a success would wrap its own wrappers.
    _patch_kimi_k3_hybrid_config()
    _patch_mla_prefill_selector()
    _patch_latent_moe_runner_forward()
    if "compressed_tensors_mxfp4" not in _KIMI_PATCHES_INSTALLED:
        _patch_compressed_tensors_mxfp4()

    live = _kimi_patches_live()
    for name, ok in live.items():
        if not ok:
            if name in _KIMI_PATCHES_INSTALLED:
                _KIMI_PATCHES_INSTALLED.remove(name)
            _KIMI_PATCHES_FAILED.setdefault(name, "not live on the vllm.models.kimi_k3 classes after the retry")
    log = _kimi_patch_logger()
    log.debug("Kimi-K3 patches installed (retry before get_model): %s", ", ".join(_KIMI_PATCHES_INSTALLED))
    missing = [name for name, ok in live.items() if not ok]
    if missing:
        log.warning("Kimi-K3 patches not live after the retry: %s", ", ".join(missing))
    if not live["kda_forward"]:
        raise RuntimeError("Kimi-K3 patch 'kda_forward' is not live, the upstream KDA forward cannot run on HPU "
                           f"(failed patches: {dict(_KIMI_PATCHES_FAILED)})")


def report_kimi_patches(model) -> None:
    """Log the Kimi-K3 patch status once per process, after the model has been built.

    The patches are installed in several attempts, in every process (APIServer, EngineCore, workers), and an
    attempt cannot tell whether it is the last one, so nothing above DEBUG is logged while installing. The model
    runner calls this right after ``get_model``: only a process that really built a Kimi-K3 model reports, once,
    with the INFO summary and one WARNING per patch that is still missing.
    """
    global _KIMI_PATCHES_REPORTED
    if _KIMI_PATCHES_REPORTED or not _is_kimi_k3_model(model):
        return
    _KIMI_PATCHES_REPORTED = True
    _kimi_patches_log_installed()
    _kimi_patches_log_failed()


def report_kimi_patches_on_load_failure(model_config) -> None:
    """``get_model`` raised: no model exists, so say which patches are missing (the likely cause) before re-raising."""
    global _KIMI_PATCHES_REPORTED
    if _KIMI_PATCHES_REPORTED or not _is_kimi_k3_config(model_config):
        return
    _KIMI_PATCHES_REPORTED = True
    _kimi_patches_log_failed()


def _report_kimi_config_patches(model_config) -> None:
    """Warn once per process about missing config-side patches, right after a Kimi-K3 ModelConfig was built.

    APIServer and EngineCore never build the model, but they build the config, which needs ``k3_arch`` (architecture
    resolution) and ``hybrid_config`` (this hook). The patched ``ModelConfig.__post_init__`` is a definite late
    point: the patches are installed by then, so a name still in the failed list is really missing. Patches that
    only matter to model workers (kda_forward, attn_res_*, ...) are left to ``report_kimi_patches``.
    """
    global _KIMI_CONFIG_REPORTED
    if _KIMI_CONFIG_REPORTED or not _is_kimi_k3_config(model_config):
        return
    _KIMI_CONFIG_REPORTED = True
    _kimi_patches_log_failed(only=_KIMI_CONFIG_PATCHES)


def _patch_kimi_kda() -> None:
    """Pure PyTorch fallback for KDA on HPU (disabling GPU Triton kernels and dict metadata assertion).

    Each target module is imported and patched on its own, so one that fails to import does not skip the others
    (every failure is recorded under its own name and logged through the ``vllm.*`` kimi_patches logger).
    """
    import importlib

    # The fused KDA checks query vllm.platforms.rocm (amdsmi), which fails on HPU. They are the only users of
    # that module in kimi_k3/amd, so answer False where they are defined and where amd.kda imported them by name.
    all_fused_ok = True
    chunk, decode = "is_fused_kda_chunk_supported", "is_fused_kda_decode_supported"
    targets = {"ops.kda_chunk": [chunk], "ops.kda_decode": [decode], "kda": [chunk, decode]}
    for short, attrs in targets.items():
        name = f"kda_fused_checks[{short}]"
        try:
            mod = importlib.import_module(f"vllm.models.kimi_k3.amd.{short}")
            for attr in attrs:
                setattr(mod, attr, lambda *args, **kwargs: False)
            _kimi_patch_ok(name)
        except Exception:
            all_fused_ok = False
            _kimi_patch_failed(name)
    if all_fused_ok:
        _kimi_patch_installed("kda_fused_checks")

    def _kda_forward(self, hidden_states, positions=None):
        # Imported on first use: importing vllm_gaudi.models here (plugin-apply time) hits a circular
        # import with vllm.distributed in processes where it is still being initialised.
        from vllm_gaudi.models.kimi_k3_kda import hpu_kda_forward
        return hpu_kda_forward(self, hidden_states, positions)

    _kda_forward._hpu_kda_forward = True  # type: ignore[attr-defined]  # checked by _kimi_patches_live on the class that the model will use

    try:
        import vllm.models.kimi_k3.amd.kda as _amd_kda
        if hasattr(_amd_kda, "KimiK3DeltaAttention"):
            _amd_kda.KimiK3DeltaAttention.forward = _kda_forward
            _amd_kda.KimiK3DeltaAttention._forward = lambda *args, **kwargs: None
        _kimi_patch_installed("kda_forward")
    except Exception:
        _kimi_patch_failed("kda_forward")


def _patch_mla_prefill_selector() -> None:
    """Return _DummyPrefillBackend for MLA prefill on HPU for Kimi-K3 configs; others keep the original selector."""
    try:
        import vllm.v1.attention.backends.mla.prefill.selector as sel_mod
        from vllm_gaudi.attention.oot_mla import _DummyPrefillBackend
        orig_fn = getattr(sel_mod, "get_mla_prefill_backend", None)
        # re-run (retry before get_model): wrap the upstream selector again, not our own wrapper
        orig_fn = getattr(orig_fn, "_hpu_orig_selector", orig_fn)

        def hpu_get_prefill(vllm_config):
            from vllm.platforms import current_platform
            if orig_fn and not _is_kimi_k3_config(getattr(vllm_config, "model_config", None)):
                return orig_fn(vllm_config)
            if getattr(current_platform, "device_type", None) == "hpu" or getattr(current_platform, "device_name",
                                                                                  None) == "hpu":
                return _DummyPrefillBackend
            if orig_fn:
                return orig_fn(vllm_config)
            return _DummyPrefillBackend

        hpu_get_prefill._hpu_orig_selector = orig_fn  # type: ignore[attr-defined]
        sel_mod.get_mla_prefill_backend = hpu_get_prefill
        try:
            import vllm.model_executor.layers.attention.mla_attention as mla_mod
            mla_mod.get_mla_prefill_backend = hpu_get_prefill
            _kimi_patch_ok("mla_prefill_selector_attention_module")
        except Exception:
            _kimi_patch_failed("mla_prefill_selector_attention_module")
        _kimi_patch_installed("mla_prefill_selector")
    except Exception:
        _kimi_patch_failed("mla_prefill_selector")


def _patch_kimi_k3_hybrid_config() -> None:
    """Populate layer_types from linear_attn_config for hybrid models like Kimi-K3.

    Also disables expert intermediate padding on EP.
    """
    try:
        from vllm.config import ModelConfig
        orig_post_init = getattr(ModelConfig, "__post_init__", None)
        if orig_post_init is not None and not getattr(orig_post_init, "_hpu_kimi_post_init", False):

            def _hpu_post_init(self, *args, **kwargs):
                orig_post_init(self, *args, **kwargs)
                if _is_kimi_k3_config(self):
                    try:
                        from vllm_gaudi.models.kimi_k3_video import limit_video_loader_frames
                        limit_video_loader_frames(self)
                        _kimi_patch_ok("video_frame_cap")
                    except Exception:  # the frame cap must not fail the config build
                        _kimi_patch_failed("video_frame_cap")
                _report_kimi_config_patches(self)
                if _is_kimi_k3_config(self):
                    mark_kimi_k3_seen()
                    _log_kimi_k3_settings()
                # Ensure KimiMoE does not pad moe_intermediate_size from 3072 to 4096 under EP
                # (saves device memory on every card)
                if _is_kimi_k3_config(self):
                    for cfg_obj in (getattr(self, "hf_text_config", None), getattr(self, "hf_config", None)):
                        if cfg_obj is not None:
                            cfg_obj.min_moe_intermediate_per_partition = 1
                lac = None
                if _is_kimi_k3_config(self):
                    lac = getattr(self.hf_text_config, "linear_attn_config", None) or getattr(
                        self.hf_config, "linear_attn_config", None)
                if lac is not None and not getattr(self.hf_text_config, "layer_types", None):
                    full_set = set(
                        lac.get("full_attn_layers", []) if isinstance(lac, dict
                                                                      ) else getattr(lac, "full_attn_layers", []))
                    num_layers = getattr(self.hf_text_config, "num_hidden_layers", 93)
                    l_types = [
                        "full_attention" if (i + 1) in full_set else "linear_attention" for i in range(num_layers)
                    ]
                    self.hf_text_config.layer_types = l_types
                    if hasattr(self.hf_config, "text_config"):
                        self.hf_config.text_config.layer_types = l_types

            _hpu_post_init._hpu_kimi_post_init = True  # type: ignore[attr-defined]
            ModelConfig.__post_init__ = _hpu_post_init
        _kimi_patch_ok("hybrid_config")
    except Exception:
        _kimi_patch_failed("hybrid_config")


_K3_RUNNER_CLASSES: dict[type, type] = {}


def _kimi_k3_runner_class(base: type) -> type:
    """The Kimi-K3 subclass of a MoE runner class: unknown attributes fall through to ``routed_experts``.

    One subclass per base class (cached), so runners of the same class share a type. The subclass is the only
    place that has the delegating ``__getattr__``; the upstream runner classes stay untouched.
    """
    cls = _K3_RUNNER_CLASSES.get(base)
    if cls is not None:
        return cls

    def __getattr__(self, name: str):
        # nn.Module.__getattr__ first: parameters, buffers and submodules of the runner itself win
        try:
            return base.__getattr__(self, name)  # type: ignore[attr-defined]
        except AttributeError:
            if name == "quant_method":
                raise  # loaders would process the runner as if it owned the expert weights
            # __dict__ lookup (a submodule lives in _modules): no recursion into __getattr__ while the runner is built
            routed = self.__dict__.get("_modules", {}).get("routed_experts", self.__dict__.get("routed_experts"))
            if routed is not None and hasattr(routed, name):
                return getattr(routed, name)
            raise

    def __reduce__(self):
        # The subclass is created at runtime and cannot be found by name, so pickle/deepcopy rebuild it from the base.
        return _rebuild_kimi_k3_runner, (base, ), self.__dict__

    cls = type(base.__name__ + "KimiK3", (base, ), {
        "__getattr__": __getattr__,
        "__reduce__": __reduce__,
        "__module__": base.__module__,
        "_hpu_kimi_k3_runner": True,
    })
    _K3_RUNNER_CLASSES[base] = cls
    return cls


def _rebuild_kimi_k3_runner(base: type):
    return object.__new__(_kimi_k3_runner_class(base))


def _patch_moe_runner_delegation() -> None:
    """Delegate missing attribute lookups of Kimi-K3 MoE runners to ``routed_experts``, without touching other models.

    The patch is installed for every model (load_general_plugins runs before any ModelConfig exists), so it only
    wraps ``MoERunner.__init__`` (``ROCmLatentMoERunner`` reaches it through ``super().__init__``). There the runner
    is swapped to a Kimi-K3-only subclass while a Kimi-K3 model is being built (including its Kimi-Linear language
    model, which sees a submodel config without the K3 architecture) or when the current vllm config is a Kimi-K3 one.
    A standalone Kimi-Linear model is not swapped even if its runner class lives in vllm.models.kimi_k3.
    Any other runner keeps exactly the upstream type, and ``MoERunner`` gets no ``__getattr__``,
    so ``hasattr(runner, "w13_weight_packed")`` stays False for other models (their ``register_parameter`` on the
    runner would raise ``KeyError: attribute '...' already exists``) and attribute reads pay no extra cost.
    """
    name = "moe_runner_delegation"
    try:
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
        if "_patched_delegation" in vars(MoERunner):
            _kimi_patch_installed(name)
            return
        orig_init = MoERunner.__init__

        @functools.wraps(orig_init)
        def _init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            cls = type(self)
            if cls.__dict__.get("_hpu_kimi_k3_runner") or any(
                    getattr(c, "_hpu_kimi_k3_runner", False) for c in cls.__mro__):
                return  # already a Kimi-K3 runner: no double swap
            if _current_config_is_kimi_k3():
                self.__class__ = _kimi_k3_runner_class(cls)

        MoERunner.__init__ = _init
        MoERunner._patched_delegation = True
        _kimi_patch_installed(name)
    except Exception:
        _kimi_patch_failed(name)


def _patch_latent_moe_runner_forward() -> None:
    """Run the Kimi-K3 latent-MoE runner through the inline HPU MoE path (no opaque custom op).

    ``ROCmLatentMoERunner._fused_forward`` calls ``torch.ops.vllm.moe_forward_shared`` which the HPU compile
    backend executes eagerly ("Fallback required"), breaking the graph at every MoE layer. Replace it with the
    dp_size==1 inline implementation used for the other MoE models. Disable with HPU_FUSED_MOE=0.
    """
    from vllm_gaudi.extension.logger import logger as init_logger

    logger = init_logger()
    try:
        from vllm.models.kimi_k3.amd.latent_moe_runner import ROCmLatentMoERunner
        from vllm_gaudi.ops.hpu_fused_moe import _MOE_COMPILE, patched_latent_moe_fused_forward
    except Exception as exc:
        logger.warning_once("Kimi-K3 latent MoE runner patch skipped, import failed: %r", exc)
        _kimi_patch_failed("latent_moe_runner_forward")
        return
    _kimi_patch_ok("latent_moe_runner_forward")
    if not _MOE_COMPILE:
        logger.warning_once("Kimi-K3 latent MoE runner patch skipped because HPU_FUSED_MOE=0")
        return
    if getattr(ROCmLatentMoERunner, "_patched_hpu_fused_forward", False):
        return

    upstream_fused_forward = ROCmLatentMoERunner._fused_forward

    def _hpu_fused_forward(self, hidden_states, router_logits, input_ids, shared_experts_input):
        if self.moe_config.dp_size != 1 or getattr(self.moe_config, "pcp_size", 1) > 1:
            return upstream_fused_forward(self, hidden_states, router_logits, input_ids, shared_experts_input)
        return patched_latent_moe_fused_forward(self, hidden_states, router_logits, input_ids, shared_experts_input)

    ROCmLatentMoERunner._fused_forward = _hpu_fused_forward
    ROCmLatentMoERunner._patched_hpu_fused_forward = True
    logger.debug("Patched %s._fused_forward with the inline HPU MoE path, pid %d", ROCmLatentMoERunner.__name__,
                 os.getpid())


def _configure_situ_aliases() -> str:
    """Validate HPU_KIMI_SITU_IMPL and return the effective implementation (debug note for "silu").

    SiTU (Kimi-K3 routed experts): the fused Habana op only knows silu/gelu. "exact" (default) computes the
    experts unfused (ops/hpu_situ_moe.py); "silu" maps "situ" to silu in the activation normalizers
    (situ_fused_alias, evaluated at use time: no module is imported here because the plugin load is circular). An
    invalid value is logged as an error and treated as "exact"; this runs outside of the broad try/except of
    the other Kimi patches so that it can neither be skipped by nor skip them.
    """
    import vllm_gaudi.envs as gaudi_envs
    from vllm_gaudi.extension.logger import logger as _ext_logger
    from vllm_gaudi.ops.hpu_situ_moe import situ_impl_or_exact

    situ_impl = situ_impl_or_exact(gaudi_envs.HPU_KIMI_SITU_IMPL, _ext_logger().error)
    if situ_impl == "silu":
        _ext_logger().debug("HPU_KIMI_SITU_IMPL=silu: the Kimi-K3 routed experts use silu instead of SiTU "
                            "(beta*tanh(gate/beta)*sigmoid(gate)*up); model outputs are APPROXIMATE")
    return situ_impl


def _patch_kimi_linear_weights() -> None:
    """Ensure KimiMoE safely accesses w13_weight and w2_weight without evaluating bool(Tensor)."""
    _configure_situ_aliases()
    try:
        import vllm.models.kimi_k3.amd.linear as k3_linear

        orig_moe_init = getattr(k3_linear.KimiMoE, "__init__", None)
        if orig_moe_init is not None and not getattr(k3_linear.KimiMoE, "_patched_weights", False):

            def _safe_moe_init(self, *args, **kwargs):
                if not current_config_is_kimi_k3():  # standalone Kimi-Linear: upstream constructor as is
                    orig_moe_init(self, *args, **kwargs)
                    return
                try:
                    orig_moe_init(self, *args, **kwargs)
                except AttributeError as e:
                    if "w13_weight_packed" in str(e) or "w2_weight_packed" in str(e):
                        target = getattr(self.experts, "routed_experts", self.experts)
                        w13_candidates = (
                            getattr(target, "w13_weight", None),
                            getattr(target, "w13_weight_packed", None),
                            getattr(self.experts, "w13_weight", None),
                            getattr(self.experts, "w13_weight_packed", None),
                        )
                        w13_w = next((w for w in w13_candidates if w is not None), None)
                        w2_candidates = (
                            getattr(target, "w2_weight", None),
                            getattr(target, "w2_weight_packed", None),
                            getattr(self.experts, "w2_weight", None),
                            getattr(self.experts, "w2_weight_packed", None),
                        )
                        w2_w = next((w for w in w2_candidates if w is not None), None)
                        if w13_w is not None and hasattr(w13_w, "data"):
                            w13_w.data.zero_()
                        if w2_w is not None and hasattr(w2_w, "data"):
                            w2_w.data.zero_()
                        moe_cfg = getattr(self.experts, "moe_config", None) or getattr(target, "moe_config", None)
                        if moe_cfg is not None and hasattr(self, "padded_moe_intermediate_size"):
                            moe_intermediate_size = getattr(moe_cfg, "intermediate_size_per_partition", None)
                            if moe_intermediate_size:
                                moe_cfg.intermediate_size_per_partition_unpadded = (moe_intermediate_size //
                                                                                    self.tp_size)
                    else:
                        raise

            k3_linear.KimiMoE.__init__ = _safe_moe_init
            k3_linear.KimiMoE._patched_weights = True

        _kimi_patch_installed("linear_weights")
    except Exception:
        _kimi_patch_failed("linear_weights")


def _patch_kimi_attn_res() -> None:
    """Pure PyTorch fallback for Kimi-K3 attn_res when Triton is disabled on HPU."""
    try:
        from vllm_gaudi.ops.hpu_kda_pytorch import attn_res_bank, attn_res_torch as _torch_attn_res

        try:
            import vllm.models.kimi_k3.amd.ops.attn_res as _attn_res_mod
            _attn_res_mod.attn_res = _torch_attn_res
            _kimi_patch_installed("attn_res_op")
        except Exception:
            _kimi_patch_failed("attn_res_op")
        try:
            import vllm.models.kimi_k3.amd.linear as _linear_mod
            _linear_mod.attn_res = _torch_attn_res

            def _apply_attn_res_torch(prefix_sum,
                                      block_residual,
                                      proj,
                                      norm,
                                      num_valid_blocks,
                                      delta=None,
                                      output_norm=None,
                                      block_write_idx=-1,
                                      quant_key=None):
                # vLLM 28a5fba06+ passes quant_key to fuse an fp8 activation quant into attn_res. The HPU decoder
                # layer never asks for it (get_input_quant_key() is None), so a value here is a wiring bug.
                if quant_key is not None:
                    raise NotImplementedError(f"Kimi-K3 attn_res on HPU does not support quant_key={quant_key}")
                return _torch_attn_res(
                    prefix_sum,
                    delta,
                    attn_res_bank(block_residual),
                    norm.weight,
                    proj.weight.squeeze(0),
                    None if output_norm is None else output_norm.weight,
                    num_valid_blocks,
                    block_write_idx,
                    norm.variance_epsilon,
                    0.0 if output_norm is None else output_norm.variance_epsilon,
                )

            _apply_attn_res_torch._hpu_attn_res = True  # type: ignore[attr-defined]
            _linear_mod._apply_attn_res = _apply_attn_res_torch
            _kimi_patch_installed("attn_res_linear")
        except Exception:
            _kimi_patch_failed("attn_res_linear")
        _kimi_patch_ok("attn_res")
    except Exception:
        _kimi_patch_failed("attn_res")


_kimi_k3_settings_logged = False


def _log_kimi_k3_settings() -> None:
    """Log the Kimi-K3 KDA prefill and video settings once per process, only when the served model is Kimi-K3."""
    global _kimi_k3_settings_logged
    if _kimi_k3_settings_logged:
        return
    _kimi_k3_settings_logged = True
    try:
        from vllm_gaudi.models.kimi_k3_kda import log_prefill_settings
        from vllm_gaudi.models.kimi_k3_video import log_video_settings
        log_prefill_settings()
        log_video_settings()
    except Exception:  # a settings log must not fail the config build
        from vllm_gaudi.extension.logger import logger
        logger().debug("Kimi-K3 settings log failed", exc_info=True)


def _mark_kimi_k3_construction(model_cls: type, shared_layer_classes: tuple[type, ...]) -> None:
    """Build ``model_cls`` inside the Kimi-K3 build context and tag its instances of ``shared_layer_classes``.

    The tag (``_hpu_kimi_k3``) lets the patched forward of those classes fall through to upstream for a standalone
    Kimi-Linear model, which is built outside the context and stays untagged.
    """
    if "_hpu_kimi_k3_init" in vars(model_cls):
        return
    orig_init = model_cls.__init__  # type: ignore[misc]

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        with kimi_k3_build_context():
            orig_init(self, *args, **kwargs)
        for module in self.modules():
            if isinstance(module, shared_layer_classes):
                module._hpu_kimi_k3 = True  # type: ignore[attr-defined]

    model_cls.__init__ = __init__  # type: ignore[misc]
    model_cls._hpu_kimi_k3_init = True  # type: ignore[attr-defined]


def _patch_kimi_k3_arch() -> None:
    """Route Kimi-K3 models to the platform-independent AMD implementation on HPU."""
    try:
        _patch_kimi_kda()
        _patch_moe_runner_delegation()
        _patch_kimi_attn_res()
        _patch_kimi_linear_weights()
        _patch_mla_bind_kv_cache()
        from vllm.model_executor.models import config as _model_config
        k3_config_cls = getattr(_model_config, "KimiK3ForConditionalGenerationConfig", None)
        if k3_config_cls is not None:
            # K3.1 shares the K3 quantization hook (MXFP4 experts instead of compressed-tensors)
            _model_config.MODELS_CONFIG_MAP.setdefault("KimiK31ForConditionalGeneration", k3_config_cls)
        import vllm.models.kimi_k3 as k3_pkg
        import vllm.models.kimi_k3.amd.linear as _amd_linear
        import vllm.models.kimi_k3.amd.mla as _amd_mla
        import vllm.models.kimi_k3.amd.model as _amd_model
        import vllm.models.kimi_k3.amd.mtp as _amd_mtp
        from vllm_gaudi.attention.oot_mla import HPUMultiHeadLatentAttentionWrapper

        _amd_linear.KimiK3MultiHeadLatentAttentionWrapper = HPUMultiHeadLatentAttentionWrapper
        _amd_mla.KimiK3MultiHeadLatentAttentionWrapper = HPUMultiHeadLatentAttentionWrapper

        k3_pkg.KimiLinearForCausalLM = _amd_linear.KimiLinearForCausalLM
        k3_pkg.KimiK3ForConditionalGeneration = _amd_model.KimiK3ForConditionalGeneration
        k3_pkg.KimiK3MTP = _amd_mtp.KimiK3MTP

        from vllm.model_executor.models.registry import ModelRegistry
        ModelRegistry.register_model("KimiLinearForCausalLM", _amd_linear.KimiLinearForCausalLM)
        ModelRegistry.register_model("KimiK3ForConditionalGeneration", _amd_model.KimiK3ForConditionalGeneration)
        ModelRegistry.register_model("KimiK31ForConditionalGeneration", _amd_model.KimiK3ForConditionalGeneration)
        ModelRegistry.register_model("KimiK3MTP", _amd_mtp.KimiK3MTP)
        _kimi_patch_installed("model_registration")

        # The K3 models build their language model under a submodel config that looks like a standalone Kimi-Linear
        # one: mark the construction and the Kimi-K3 instances of the classes shared with Kimi-Linear.
        from vllm_gaudi.ops.hpu_kda_pytorch import find_kimi_decoder_layer_class
        shared_classes = tuple(c for c in (_amd_linear.KimiLinearModel, _amd_linear.KimiMoE,
                                           find_kimi_decoder_layer_class(_amd_linear)) if c is not None)
        for k3_cls in (_amd_model.KimiK3ForConditionalGeneration, _amd_mtp.KimiK3MTP):
            _mark_kimi_k3_construction(k3_cls, shared_classes)

        # Monkey-patch KimiLinearModel.forward to ensure tokens/positions are 1D/2D
        # so block_residual is allocated with shape [num_tokens, attn_res_block_num, hidden_size].
        orig_linear_model_forward = getattr(_amd_linear.KimiLinearModel, "forward", None)
        if orig_linear_model_forward is not None and not getattr(_amd_linear.KimiLinearModel, "_patched_hpu_tokens",
                                                                 False):

            def _safe_kimi_linear_model_forward(
                self,
                input_ids=None,
                positions=None,
                intermediate_tensors=None,
                inputs_embeds=None,
                step=None,
                **kwargs,
            ):
                if not getattr(self, "_hpu_kimi_k3", False):  # standalone Kimi-Linear: upstream forward
                    if step is not None:
                        kwargs["step"] = step
                    return orig_linear_model_forward(
                        self,
                        input_ids=input_ids,
                        positions=positions,
                        intermediate_tensors=intermediate_tensors,
                        inputs_embeds=inputs_embeds,
                        **kwargs,
                    )
                if input_ids is not None and input_ids.dim() == 2:
                    input_ids = input_ids.view(-1)
                if inputs_embeds is not None and inputs_embeds.dim() == 3:
                    inputs_embeds = inputs_embeds.view(-1, inputs_embeds.size(-1))
                if positions is not None and positions.dim() == 2:
                    positions = positions.view(-1)

                # imported on first use (circular import with vllm.distributed at plugin-apply time)
                from vllm_gaudi.models.kimi_k3_kda import run_with_deferred_kda_state
                if step is not None:
                    # vLLM 28a5fba06+ passes `step` (5th positional argument) and reads step.layer(idx) per layer;
                    # ac7f3e11e has no such parameter, so it is forwarded only when given.
                    kwargs["step"] = step
                output = run_with_deferred_kda_state(
                    self,
                    orig_linear_model_forward,
                    self,
                    input_ids=input_ids,
                    positions=positions,
                    intermediate_tensors=intermediate_tensors,
                    inputs_embeds=inputs_embeds,
                    **kwargs,
                )
                # pipeline parallel: send the plain block bank, not the (bank, bank_ms) layer state
                residual = output.tensors.get("residual") if hasattr(output, "tensors") else None
                if isinstance(residual, tuple):
                    output["residual"] = residual[0]
                return output

            _amd_linear.KimiLinearModel.forward = _safe_kimi_linear_model_forward
            _amd_linear.KimiLinearModel._patched_hpu_tokens = True
        _kimi_patch_installed("linear_model_tokens_1d")

        # Kimi-K3.1 checkpoints carry DSA indexer tensors that the dense MLA built on HPU has no parameters for.
        orig_linear_load_weights = getattr(_amd_linear.KimiLinearModel, "load_weights", None)
        if orig_linear_load_weights is not None and not getattr(_amd_linear.KimiLinearModel, "_patched_skip_indexer",
                                                                False):

            def _load_weights_skip_indexer(self, weights):
                if not getattr(self, "_hpu_kimi_k3", False):  # standalone Kimi-Linear: upstream loader
                    return orig_linear_load_weights(self, weights)

                def _without_indexer():
                    warned = False
                    for item in weights:
                        if ".self_attn.indexer." in item[0]:
                            if not warned:
                                warned = True
                                _kimi_patch_logger().warning(
                                    "Kimi-K3: DSA is not supported on HPU, skipping the DSA indexer weights "
                                    "(dense MLA attention is used)")
                            continue
                        yield item

                return orig_linear_load_weights(self, _without_indexer())

            _amd_linear.KimiLinearModel.load_weights = _load_weights_skip_indexer
            _amd_linear.KimiLinearModel._patched_skip_indexer = True
        _kimi_patch_installed("skip_dsa_indexer_weights")

        # out-of-place attn_res on the decoder layer (2D inputs, bank shape check): the in-place updates of the
        # upstream version do not survive the per-layer graph boundaries of torch.compile mode
        from vllm_gaudi.extension.logger import logger as _ext_logger
        from vllm_gaudi.ops.hpu_kda_pytorch import KIMI_DECODER_LAYER_CLASSES, install_functional_attn_res
        if install_functional_attn_res(_amd_linear) is None:
            _ext_logger().warning(
                "Kimi-K3: none of %s with forward_attn_residual in %s, the in-place upstream "
                "attn_res stays active", KIMI_DECODER_LAYER_CLASSES, _amd_linear.__name__)
        else:
            _kimi_patch_installed("functional_attn_res")

        # Monkey-patch KimiMoE.forward to ensure inputs are safely 2D
        orig_moe_forward = getattr(_amd_linear.KimiMoE, "forward", None)
        if orig_moe_forward is not None and not getattr(_amd_linear.KimiMoE, "_patched_moe_2d", False):

            def _safe_moe_forward(self, hidden_states):
                if getattr(self, "_hpu_kimi_k3", False) and hidden_states.dim() == 3:
                    hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
                return orig_moe_forward(self, hidden_states)

            _amd_linear.KimiMoE.forward = _safe_moe_forward
            _amd_linear.KimiMoE._patched_moe_2d = True
        _kimi_patch_installed("kimi_moe_2d")
        _patch_kimi_k3_video()
        _kimi_patch_ok("k3_arch")
    except Exception:
        _kimi_patch_failed("k3_arch")


def _patch_kimi_k3_video() -> None:
    """Add the video modality to the Kimi-K3 model (K3 only, see ``vllm_gaudi/models/kimi_k3_video.py``).

    Depends on the K3 model registration of ``_patch_kimi_k3_arch``. Also hooks the K3 renderer, which the API server
    builds after the plugin patches have run.
    """
    from vllm_gaudi.models.kimi_k3_video import install_kimi_k3_video
    install_kimi_k3_video()


def _hpu_mxfp4_routed_apply(layer, x, topk_weights, topk_ids, group_size):
    """Run the routed experts of an MXFP4 MoE layer on HPU (exact SiTU when needed, else the fused MXFP4 op)."""
    # imported at call time: these modules are not importable yet while the patches are applied
    import vllm_gaudi.envs as gaudi_envs
    from vllm_gaudi.ops.hpu_fused_moe import _normalize_moe_activation
    from vllm_gaudi.ops.hpu_situ_moe import maybe_situ_moe, situ_impl_or_exact

    input_shape = x.shape
    x = x.view(-1, x.shape[-1])

    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    topk_weights = topk_weights.to(x.dtype)

    if layer.moe_config.dp_size > 1:
        from vllm_gaudi.v1.worker.hpu_dp_utils import get_hpu_dp_metadata, dispatch_tensor
        dp_metadata = get_hpu_dp_metadata()
        hidden_states_across_dp = dp_metadata.hidden_states_across_dp if dp_metadata is not None else None
        x = dispatch_tensor(x, hidden_states_across_dp, layer.moe_config.is_sequence_parallel)

        topk_ids_across_dp = dp_metadata.topk_ids_across_dp if dp_metadata is not None else None
        topk_ids = dispatch_tensor(topk_ids, topk_ids_across_dp, layer.moe_config.is_sequence_parallel)

        topk_weights_across_dp = dp_metadata.topk_weights_across_dp if dp_metadata is not None else None
        topk_weights = dispatch_tensor(topk_weights, topk_weights_across_dp, layer.moe_config.is_sequence_parallel)

    topk_ids = topk_ids.view(-1, topk_ids.shape[-1])
    topk_weights = topk_weights.view(-1, topk_weights.shape[-1])

    # no SiTU in the fused kernel: exact unfused experts over the same packed MXFP4 tensors
    output = maybe_situ_moe(layer, x, topk_ids, topk_weights, situ_impl_or_exact(gaudi_envs.HPU_KIMI_SITU_IMPL),
                            group_size, gaudi_envs.VLLM_MINIMAX_M3_MOE_TOKEN_TILE)
    if output is None:
        # the layer's own activation (was hard-coded "silu"); a name the fused op does not know fails
        # loudly. "situ" only gets here with HPU_KIMI_SITU_IMPL=silu, where the alias maps it to silu.
        output = layer.moe_op(
            x,
            topk_ids,
            topk_weights,
            permuted_weights=True,
            activation=_normalize_moe_activation(layer.activation),
        )

    if layer.moe_config.dp_size > 1:
        return output.view(*(output.size(0), *input_shape[1:]))
    else:
        return output.view(*input_shape)


def _patch_compressed_tensors_mxfp4() -> None:
    """Enable Gaudi native TPC kernel (VllmMixtureOfExpertsOpMXFP4) for CompressedTensorsW4A4Mxfp4MoEMethod."""
    try:
        import importlib
        mod = importlib.import_module(
            "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe."
            "compressed_tensors_moe_w4a4_mxfp4")
        from vllm.platforms import current_platform
        cls = mod.CompressedTensorsW4A4Mxfp4MoEMethod

        orig_init = cls.__init__

        def hpu_init(self, moe):
            orig_init(self, moe)
            # only Kimi-K3 takes the HPU kernel; other compressed-tensors MXFP4 models (e.g. Kimi-K2.6) keep upstream
            self._hpu_kimi_k3 = current_config_is_kimi_k3()
            if self._hpu_kimi_k3 and getattr(current_platform, "device_type", None) == "hpu":
                self.mxfp4_backend = None
                self.experts_cls = None
                self.use_cutlass_mxfp4 = False
                self.moe_quant_config = object()

        orig_process = getattr(cls, "process_weights_after_loading", None)

        def hpu_process_weights(self, layer):
            if not getattr(self, "_hpu_kimi_k3", False) or getattr(current_platform, "device_type", None) != "hpu":
                if orig_process:
                    return orig_process(self, layer)
                return

            if hasattr(layer, "w13_weight_packed"):
                layer.w13_weight = torch.nn.Parameter(layer.w13_weight_packed.data, requires_grad=False)
                delattr(layer, "w13_weight_packed")
            if hasattr(layer, "w2_weight_packed"):
                layer.w2_weight = torch.nn.Parameter(layer.w2_weight_packed.data, requires_grad=False)
                delattr(layer, "w2_weight_packed")

            num_experts = layer.local_num_experts
            ep_shift = layer.moe_config.ep_rank * num_experts
            experts_min, experts_max = ep_shift, num_experts + ep_shift - 1

            try:
                from vllm_gaudi.extension.runtime import get_config
                use_dispatch_fn = get_config().use_dispatch_fn
            except Exception:
                use_dispatch_fn = False

            if layer.moe_config.dp_size > 1 and use_dispatch_fn:
                from functools import partial
                from vllm_gaudi.v1.worker.hpu_dp_utils import dispatch_hidden_states
                dispatch_fn = partial(
                    dispatch_hidden_states,
                    is_sequence_parallel=layer.moe_config.is_sequence_parallel,
                )
            else:
                dispatch_fn = None

            has_bias = hasattr(layer, "w13_bias") and hasattr(layer, "w2_bias")

            from vllm_gaudi.extension.ops import VllmMixtureOfExpertsOpMXFP4
            layer.moe_op = VllmMixtureOfExpertsOpMXFP4(
                layer.global_num_experts,
                num_experts,
                experts_min,
                experts_max,
                block_size=self.group_size,
                has_bias=has_bias,
                dispatch_fn=dispatch_fn,  # type: ignore[arg-type]
                in_graph_call=_current_config_is_kimi_k3(),
            )

            for expert_id in range(num_experts):
                layer.moe_op.w13_list[expert_id].set_weight(layer.w13_weight.data[expert_id])
                layer.moe_op.w13_list[expert_id].set_scale(layer.w13_weight_scale.data[expert_id])
                layer.moe_op.w2_list[expert_id].set_weight(layer.w2_weight.data[expert_id])
                layer.moe_op.w2_list[expert_id].set_scale(layer.w2_weight_scale.data[expert_id])
                if has_bias:
                    layer.moe_op.w13_list[expert_id].set_bias(layer.w13_bias.data[expert_id])
                    layer.moe_op.w2_list[expert_id].set_bias(layer.w2_bias.data[expert_id])

            layer.moe_op._cache_weight_lists()
            self.moe_quant_config = object()

        orig_apply = getattr(cls, "apply", None)

        def hpu_apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
            if not getattr(self, "_hpu_kimi_k3", False) or getattr(current_platform, "device_type", None) != "hpu":
                if orig_apply:
                    return orig_apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
                raise RuntimeError("Non-HPU platform without orig_apply")

            return _hpu_mxfp4_routed_apply(layer, x, topk_weights, topk_ids, self.group_size)

        cls.__init__ = hpu_init
        cls.process_weights_after_loading = hpu_process_weights
        cls.apply = hpu_apply

        try:
            import vllm.model_executor.layers.fused_moe.oracle.mxfp4 as oracle_mod
            orig_oracle = getattr(oracle_mod, "select_deepseek_v4_mxfp4_moe_backend", None)

            def hpu_select_backend(*args, **kwargs):
                if current_config_is_kimi_k3() and getattr(current_platform, "device_type", None) == "hpu":
                    return (None, None)
                if orig_oracle:
                    return orig_oracle(*args, **kwargs)
                return (None, None)

            oracle_mod.select_deepseek_v4_mxfp4_moe_backend = hpu_select_backend
            _kimi_patch_ok("compressed_tensors_mxfp4_oracle")
        except Exception:
            _kimi_patch_failed("compressed_tensors_mxfp4_oracle")
        _kimi_patch_installed("compressed_tensors_mxfp4")
    except Exception:
        _kimi_patch_failed("compressed_tensors_mxfp4")


def _patch_inc_quantization_config() -> None:
    """Register the HPU ``_FakeINCConfig`` as the resolver for ``inc``.

    The Gaudi runtime-INC (Intel Neural Compressor) flow calibrates fp8 scales
    at runtime and ships no on-disk config, so resolving ``inc`` to vLLM's
    native ``INCConfig`` (whose ``get_config_filenames()`` expects
    ``quantization_config.json``) makes ``get_quant_config`` raise ``Cannot find
    the config file for inc`` — surfacing as a ``VllmConfig`` ValidationError
    during ``create_engine_config`` (exposed by upstream vllm#51695). The
    existing ``ops`` shim on ``get_quantization_config`` is order-sensitive;
    registering via the public ``register_quantization_config`` API is immune to
    import order because ``get_quantization_config`` merges the registry on
    every call. ``inc`` is already in ``QUANTIZATION_METHODS``, so this only
    overrides the config class and does not touch ``current_platform``.
    """
    from vllm.model_executor.layers.quantization import register_quantization_config

    from vllm_gaudi.extension.quant import _FakeINCConfig

    register_quantization_config("inc")(_FakeINCConfig)


def _patch_engine_core_sleep_host_guard() -> None:
    """Refuse ``EngineCore.sleep`` before it pauses scheduling when the model would not fit in host memory.

    HPU sleep moves the weights to CPU, so this is where the container can be OOM-killed.
    The check runs in the engine process on the reports of all workers: a worker raising
    inside the ``sleep`` RPC would leave the other workers' replies queued in
    MultiprocExecutor and shift every later collective RPC by one. All reports are
    collected before any worker moves its shard, so they share one headroom measurement.
    """
    from vllm.v1.engine.core import EngineCore

    from vllm_gaudi.v1.worker.host_headroom import collect_host_headroom_reports, guard_host_headroom

    original_sleep = EngineCore.sleep
    if getattr(original_sleep, "_hpu_host_guard", False):
        return

    @functools.wraps(original_sleep)
    def _hpu_sleep(self, level: int = 1, *args, **kwargs):
        if level >= 1:
            guard_host_headroom(lambda trim: collect_host_headroom_reports(self, trim),
                                action="Sleep",
                                outcome="the model stays on HPU")
        return original_sleep(self, level, *args, **kwargs)

    _hpu_sleep._hpu_host_guard = True  # type: ignore[attr-defined]
    EngineCore.sleep = _hpu_sleep


def _patch_sampling_params_spec_decode() -> None:
    """Reject ``min_p`` and ``logit_bias`` with speculative decoding again.

    vLLM #67061 deleted ``SamplingParams._validate_spec_decode`` because Model Runner V2 now applies both to drafts.
    The HPU runner does not: with speculative decoding its logits processors are min_tokens only, so such a request
    would be accepted and the two parameters silently ignored. This restores the deleted check where it ran.

    ``logprob_token_ids`` is rejected there too: the HPU rejection sampler returns only top-k logprobs.
    """
    from vllm.exceptions import VLLMValidationError
    from vllm.sampling_params import _SAMPLING_EPS, SamplingParams

    original_verify = SamplingParams.verify
    if getattr(original_verify, "_hpu_spec_decode_check", False):
        return

    @functools.wraps(original_verify)
    def _hpu_verify(self, model_config, speculative_config, *args, **kwargs):
        original_verify(self, model_config, speculative_config, *args, **kwargs)
        if speculative_config is None:
            return
        if self.min_p > _SAMPLING_EPS or self.logit_bias:
            raise VLLMValidationError("The min_p and logit_bias sampling parameters are not supported with "
                                      "speculative decoding on HPU.")
        if self.logprob_token_ids:
            # Callers may not have set it themselves.
            raise VLLMValidationError(
                "logprob_token_ids is not supported with speculative decoding on HPU (beam search "
                "allowed_token_ids and generative scoring label_token_ids set it).",
                parameter="logprob_token_ids")

    _hpu_verify._hpu_spec_decode_check = True  # type: ignore[attr-defined]
    SamplingParams.verify = _hpu_verify


class _RemoteTokenizerNoticeFilter:
    """Drop the 'Calling super().encode with ...' notice of the Kimi remote tokenizer (tokenization_kimi.py).

    The remote module logs through a ``transformers_modules.*`` logger that has no handler, so the record reaches
    ``logging.lastResort`` (stderr) once per tokenization. Only this message of that namespace is dropped.
    """

    _PREFIX = "Calling super().encode with"

    def filter(self, record) -> bool:
        if record.name.startswith("transformers_modules") and kimi_k3_seen():
            return not str(record.getMessage()).startswith(self._PREFIX)
        return True


def _silence_remote_tokenizer_notice() -> None:
    import logging
    handler = logging.lastResort
    if handler is not None and not any(isinstance(f, _RemoteTokenizerNoticeFilter) for f in handler.filters):
        handler.addFilter(_RemoteTokenizerNoticeFilter())


def apply() -> None:
    """Install all HPU runtime monkey-patches."""
    _silence_remote_tokenizer_notice()
    # --- torch.accelerator.empty_cache ---
    torch.accelerator.empty_cache = _hpu_accelerator_empty_cache

    # --- torch.accelerator.empty_host_cache ---
    # Installed even when absent: upstream now calls it without an AttributeError guard.
    torch.accelerator.empty_host_cache = _hpu_accelerator_empty_host_cache

    # --- torch._C._host_emptyCache ---
    if not hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache = lambda: None

    _patch_hf3fs_mock_client_for_cpu_only()
    _patch_kimi_kda()
    _patch_kimi_attn_res()
    _patch_mla_prefill_selector()
    _patch_moe_runner_delegation()
    _patch_kimi_k3_hybrid_config()
    _patch_kimi_k3_arch()

    # --- Deferred patches (cleanup_dist_env_and_memory + sampler) ---
    # We cannot import ``vllm.distributed.parallel_state`` or the sampler
    # modules here, at platform-registration time.  Their import chain
    # re-enters ``vllm.utils.torch_utils`` while it is still initialising
    # (vllm PR #45424 made ``PIN_MEMORY`` resolve the current platform at
    # ``torch_utils`` import time, and that platform resolution is exactly
    # what triggers this plugin's registration).  The re-entry aborts HPU
    # platform detection ("Failed to infer device type").  Instead we hook
    # into ``load_general_plugins`` which runs in every process (parent +
    # EngineCore subprocess) after the platform is ready.
    import vllm.plugins as _plugins_mod

    if getattr(_plugins_mod.load_general_plugins, "_hpu_patches_wrapper", False):
        # apply() ran before in this process: wrapping again would run every deferred patch twice per call
        return

    _original_load_general = _plugins_mod.load_general_plugins

    def _load_general_with_hpu_patches():
        _original_load_general()
        _patch_cleanup_dist_env_and_memory()
        _patch_batched_count_greater_than()
        _patch_linear_apply_flattened()
        _patch_gather_logprobs()
        _patch_granite_hybrid_layer_types()
        _patch_get_num_layers_by_block_type()
        _patch_use_sequence_parallel_moe()
        _patch_check_shm_free_space()
        _patch_mamba_bind_kv_cache()
        _patch_mla_bind_kv_cache()
        _patch_free_blocks()
        _patch_sdpa_attention_forward()
        _patch_gemma4_vision_rotary_embedding()
        _patch_inc_quantization_config()
        _patch_engine_core_sleep_host_guard()
        _patch_sampling_params_spec_decode()
        _patch_mla_prefill_selector()
        _patch_moe_runner_delegation()
        _patch_latent_moe_runner_forward()
        _patch_kimi_k3_hybrid_config()
        _patch_kimi_k3_arch()
        _patch_compressed_tensors_mxfp4()
        _patch_transformers_backend_guard()

    _load_general_with_hpu_patches._hpu_patches_wrapper = True  # type: ignore[attr-defined]
    _plugins_mod.load_general_plugins = _load_general_with_hpu_patches


def patch_hf3fs_mock_client():
    """Guard CUDA sync in the HF3FS mock client on non-CUDA platforms.

    The upstream mock client's ``batch_write`` unconditionally calls
    ``torch.cuda.current_stream().wait_event(event)``, which raises
    ``RuntimeError`` on platforms without CUDA (e.g. HPU). This helper
    installs the CPU-safe replacement for ``batch_write``.

    Called from ``register_utils()`` (general plugin) rather than
    ``apply()`` (platform plugin) to avoid circular imports — the mock
    client transitively imports ``vllm.config`` which is not yet fully
    initialized during platform registration.
    """
    _patch_hf3fs_mock_client_for_cpu_only()
