# SPDX-License-Identifier: Apache-2.0
"""Unit tests for HpuPlatform config normalization and platform behavior.

Covers:

* Compile env var defaults (GAUDISW-248809, GAUDISW-249135): eager-mode
  defaults must not leak from import time into lazy-mode subprocesses, and
  user-set values must never be overwritten.
* Block-size and mamba-page-size alignment: ``check_and_update_config`` and
  ``update_block_size_for_backend`` must produce consistent KV-cache page sizes
  for granitemoehybrid models across cold-start, deserialization, and
  reconfigure paths.
* Compact-GDN gating: auto-detection stays active with prefix caching (the
  state rows mirror the shared block table), stays disabled for PD
  disaggregation, excludes granitemoehybrid, and always honors an explicit
  VLLM_COMPACT_GDN override.
"""
import functools
import weakref
import gc
import os
import re
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import pytest
import torch

from vllm_gaudi.platform import HpuPlatform

_EAGER_ONLY_VARS = (
    "RUNTIME_SCALE_PATCHING",
    "FUSER_ENABLE_MULTI_THREADED_INVOCATIONS",
)


@pytest.fixture(autouse=True)
def _clean_env():
    """Isolate the env vars and global torch state this test touches."""
    touched = (
        "PT_HPU_WEIGHT_SHARING",
        "PT_HPU_ENABLE_LAZY_COLLECTIVES",
        "VLLM_COMPACT_GDN",
        "PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE",
        *_EAGER_ONLY_VARS,
    )
    # set_torch_compile() flips torch._dynamo.config.disable in lazy mode;
    # snapshot it so the change does not leak into other tests.
    saved_dynamo_disable = torch._dynamo.config.disable
    with mock.patch.dict(os.environ, clear=False):
        for var in touched:
            os.environ.pop(var, None)
        try:
            yield
        finally:
            torch._dynamo.config.disable = saved_dynamo_disable


def _set_lazy(is_lazy: bool):
    return mock.patch("vllm_gaudi.platform.htorch.utils.internal.is_lazy", return_value=is_lazy)


@pytest.mark.parametrize("is_lazy", [True, False])
def test_set_torch_compile_never_sets_eager_only_vars(is_lazy):
    """Import-time hook must not set eager-only vars in ANY mode (no leak)."""
    with _set_lazy(is_lazy):
        HpuPlatform.set_torch_compile()
    for var in _EAGER_ONLY_VARS:
        assert var not in os.environ, f"{var} leaked from set_torch_compile (is_lazy={is_lazy})"


def test_set_compile_env_defaults_eager_sets_defaults():
    with _set_lazy(False):
        HpuPlatform.set_compile_env_defaults()
    assert os.environ.get("RUNTIME_SCALE_PATCHING") == "1"
    assert os.environ.get("FUSER_ENABLE_MULTI_THREADED_INVOCATIONS") == "1"


def test_set_compile_env_defaults_lazy_is_noop():
    with _set_lazy(True):
        HpuPlatform.set_compile_env_defaults()
    for var in _EAGER_ONLY_VARS:
        assert var not in os.environ


def test_set_compile_env_defaults_respects_user_values():
    """User-set values must not be overwritten (GAUDISW-249135)."""
    os.environ["RUNTIME_SCALE_PATCHING"] = "0"
    os.environ["FUSER_ENABLE_MULTI_THREADED_INVOCATIONS"] = "0"
    with _set_lazy(False):
        HpuPlatform.set_compile_env_defaults()
    assert os.environ["RUNTIME_SCALE_PATCHING"] == "0"
    assert os.environ["FUSER_ENABLE_MULTI_THREADED_INVOCATIONS"] == "0"


def test_no_leak_from_eager_parent_into_lazy_child():
    """End-to-end of the GAUDISW-248809 scenario.

    An eager parent process (e.g. pytest collection) imports vllm_gaudi and runs
    set_torch_compile(). A lazy child then builds an engine. The eager-only var
    must not be present for the lazy engine.
    """
    # Eager parent merely imports / registers the plugin.
    with _set_lazy(False):
        HpuPlatform.set_torch_compile()
    assert "RUNTIME_SCALE_PATCHING" not in os.environ

    # Lazy child builds an engine.
    with _set_lazy(True):
        HpuPlatform.set_torch_compile()
        HpuPlatform.set_compile_env_defaults()
    assert "RUNTIME_SCALE_PATCHING" not in os.environ


def test_user_value_survives_lazy_engine_build():
    """A user-set eager-only var is preserved even in a lazy engine build."""
    os.environ["RUNTIME_SCALE_PATCHING"] = "1"
    with _set_lazy(True):
        HpuPlatform.set_torch_compile()
        HpuPlatform.set_compile_env_defaults()
    assert os.environ["RUNTIME_SCALE_PATCHING"] == "1"


def test_pt_hpu_weight_sharing_default_and_respect():
    # Default-set when absent.
    with _set_lazy(True):
        HpuPlatform.set_torch_compile()
    assert os.environ["PT_HPU_WEIGHT_SHARING"] == "0"

    # User value respected.
    os.environ["PT_HPU_WEIGHT_SHARING"] = "1"
    with _set_lazy(False):
        HpuPlatform.set_torch_compile()
    assert os.environ["PT_HPU_WEIGHT_SHARING"] == "1"


def test_pt_hpu_enable_lazy_collectives_default_and_respect():
    # Default-set in lazy mode when absent.
    with _set_lazy(True):
        HpuPlatform.set_torch_compile()
    assert os.environ["PT_HPU_ENABLE_LAZY_COLLECTIVES"] == "true"

    # User value respected in lazy mode (GAUDISW-249135).
    os.environ["PT_HPU_ENABLE_LAZY_COLLECTIVES"] = "false"
    with _set_lazy(True):
        HpuPlatform.set_torch_compile()
    assert os.environ["PT_HPU_ENABLE_LAZY_COLLECTIVES"] == "false"


def _fake_vllm_config(*,
                      model_type="qwen3_next",
                      gdn_layers=0,
                      kv_transfer=None,
                      prefix_caching=False,
                      is_hybrid=False):
    """Minimal vllm_config stub for the compact-GDN detection helpers."""

    def get_num_layers_by_block_type(parallel_config, block_type):
        return gdn_layers if block_type == "gdn_attention" else 0

    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type=model_type),
        get_num_layers_by_block_type=get_num_layers_by_block_type,
        is_hybrid=is_hybrid,
    )
    return SimpleNamespace(
        model_config=model_config,
        parallel_config=SimpleNamespace(),
        kv_transfer_config=kv_transfer,
        cache_config=SimpleNamespace(enable_prefix_caching=prefix_caching),
    )


def test_compact_gdn_active_auto_detected_from_config():
    """GDN layers present, single-serving -> active without VLLM_COMPACT_GDN set."""
    assert HpuPlatform._compact_gdn_active(_fake_vllm_config(gdn_layers=4)) is True
    assert "VLLM_COMPACT_GDN" not in os.environ


def test_compact_gdn_inactive_without_gdn_layers():
    assert HpuPlatform._compact_gdn_active(_fake_vllm_config(gdn_layers=0)) is False


@pytest.mark.parametrize("model_type", ["granitemoehybrid", "jamba"])
def test_compact_gdn_excludes_relabeled_mamba_hybrids(model_type):
    cfg = _fake_vllm_config(model_type=model_type, gdn_layers=4)
    assert HpuPlatform._compact_gdn_active(cfg) is False


def test_compact_gdn_disabled_for_pd_disaggregation():
    cfg = _fake_vllm_config(gdn_layers=4, kv_transfer=SimpleNamespace())
    assert HpuPlatform._compact_gdn_active(cfg) is False


def test_compact_gdn_active_with_prefix_caching():
    """Prefix caching is compatible: the state rows mirror the shared block table."""
    cfg = _fake_vllm_config(gdn_layers=4, prefix_caching=True)
    assert HpuPlatform._compact_gdn_active(cfg) is True


def test_compact_gdn_active_when_prefix_caching_off():
    cfg = _fake_vllm_config(gdn_layers=4, prefix_caching=False)
    assert HpuPlatform._compact_gdn_active(cfg) is True


def test_compact_gdn_explicit_env_overrides_prefix_caching():
    os.environ["VLLM_COMPACT_GDN"] = "1"  # explicit force-on wins over auto-disable
    cfg = _fake_vllm_config(gdn_layers=4, prefix_caching=True)
    assert HpuPlatform._compact_gdn_active(cfg) is True


def test_compact_gdn_explicit_env_overrides_auto_detection():
    os.environ["VLLM_COMPACT_GDN"] = "1"  # force on where auto would be off
    assert HpuPlatform._compact_gdn_active(_fake_vllm_config(gdn_layers=0)) is True
    os.environ["VLLM_COMPACT_GDN"] = "0"  # force off where auto would be on
    assert HpuPlatform._compact_gdn_active(_fake_vllm_config(gdn_layers=4)) is False


def _runtime_flags(*, async_spec_decode=None, contiguous_pa=None):
    flags = SimpleNamespace(VLLM_HPU_ASYNC_SPEC_DECODE=async_spec_decode, VLLM_CONTIGUOUS_PA=contiguous_pa)
    return patch("vllm_gaudi.platform.get_config", return_value=flags)


def test_async_spec_decode_on_by_default_only_for_nemotron_h():
    with _runtime_flags():
        assert HpuPlatform._async_spec_decode_enabled(_fake_vllm_config(model_type="nemotron_h")) is True
        assert HpuPlatform._async_spec_decode_enabled(_fake_vllm_config(model_type="llama")) is False


def test_async_spec_decode_off_by_default_with_contiguous_pa():
    with _runtime_flags(contiguous_pa=True):
        assert HpuPlatform._async_spec_decode_enabled(_fake_vllm_config(model_type="nemotron_h")) is False


def test_async_spec_decode_explicit_env_overrides_default():
    with _runtime_flags(async_spec_decode=True):  # force on where the default is off
        assert HpuPlatform._async_spec_decode_enabled(_fake_vllm_config(model_type="llama")) is True
    with _runtime_flags(async_spec_decode=False):  # force off where the default is on
        assert HpuPlatform._async_spec_decode_enabled(_fake_vllm_config(model_type="nemotron_h")) is False


def test_async_spec_decode_stays_on_with_prefix_caching_on_hybrid_models():
    # The runner decides the mamba state blocks on the device (see
    # HPUModelRunner._copy_mamba_spec_boundary_states_async).
    cfg = _fake_vllm_config(model_type="nemotron_h", prefix_caching=True, is_hybrid=True)
    with _runtime_flags():
        assert HpuPlatform._async_spec_decode_enabled(cfg) is True
    with _runtime_flags(async_spec_decode=False):
        assert HpuPlatform._async_spec_decode_enabled(cfg) is False


@pytest.mark.parametrize("change", [
    dict(),
    dict(prefix_caching=False),
    dict(is_hybrid=False),
    dict(async_scheduling=True),
    dict(speculative=False),
    dict(scheduler_cls="my.Scheduler"),
])
def test_sync_spec_decode_with_prefix_caching_on_hybrids_uses_hpu_scheduler(change):
    """HPUScheduler keeps HPUAsyncScheduler's prefill chunks when speculative decoding schedules synchronously."""
    settings = dict(prefix_caching=True, is_hybrid=True, async_scheduling=False, speculative=True, scheduler_cls=None)
    settings.update(change)
    cfg = _fake_vllm_config(model_type="nemotron_h",
                            prefix_caching=settings["prefix_caching"],
                            is_hybrid=settings["is_hybrid"])
    cfg.speculative_config = SimpleNamespace() if settings["speculative"] else None
    cfg.scheduler_config = SimpleNamespace(async_scheduling=settings["async_scheduling"],
                                           scheduler_cls=settings["scheduler_cls"])

    HpuPlatform._maybe_use_hpu_scheduler(cfg)

    expected = "vllm_gaudi.v1.core.sched.hpu_scheduler.HPUScheduler" if not change else settings["scheduler_cls"]
    assert cfg.scheduler_config.scheduler_cls == expected


def test_disables_synapse_input_reuse_on_auto_detected_compact_gdn():
    """The auto path (no VLLM_COMPACT_GDN exported) must still default the flag off."""
    with _set_lazy(False):
        HpuPlatform._maybe_disable_synapse_input_reuse(_fake_vllm_config(gdn_layers=4))
    assert os.environ["PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE"] == "0"
    assert "VLLM_COMPACT_GDN" not in os.environ


def test_synapse_input_reuse_respects_user_value():
    """A user-set PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE must not be overwritten."""
    os.environ["PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE"] = "1"
    with _set_lazy(False):
        HpuPlatform._maybe_disable_synapse_input_reuse(_fake_vllm_config(gdn_layers=4))
    assert os.environ["PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE"] == "1"


def test_synapse_input_reuse_untouched_without_compact_gdn():
    with _set_lazy(False):
        HpuPlatform._maybe_disable_synapse_input_reuse(_fake_vllm_config(gdn_layers=0))
    assert "PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE" not in os.environ


def test_synapse_input_reuse_lazy_is_noop():
    with _set_lazy(True):
        HpuPlatform._maybe_disable_synapse_input_reuse(_fake_vllm_config(gdn_layers=4))
    assert "PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE" not in os.environ


# ---------------------------------------------------------------------------
# Block-size and mamba-page-size alignment
# ---------------------------------------------------------------------------


def test_update_block_size_for_backend_realigns_mamba_page_size(monkeypatch):
    """Regression: update_block_size_for_backend must re-align mamba_page_size_padded
    after computing the granitemoehybrid block_size.

    check_and_update_config runs first and aligns mamba_page_size_padded to
    block_size=128 (the HPU default).  update_block_size_for_backend then bumps
    block_size to a larger value (e.g. 32 with these toy numbers, 528 for real
    granite-4.0-h-small).  Without the fix, mamba_page_size_padded is left
    aligned to the old attn_page, making attn_page and mamba_page non-divisible
    and causing unify_kv_cache_spec_page_size to raise NotImplementedError
    (observed as granite-guardian-3.3 -> granite-4.0-h-small switch failure).
    """
    from vllm_gaudi.platform import HpuPlatform
    from vllm.platforms import Platform

    # --- Fake model/spec helpers ---

    class _FakeModelCls:

        @staticmethod
        def get_mamba_state_shape_from_config(_c):
            return [(1, )]

        @staticmethod
        def get_mamba_state_dtype_from_config(_c):
            return [torch.uint8]

    # attn_1tok = 2 (K+V) * num_kv_heads=1 * head_size=1 * 2 bytes (bf16) * block_size
    # => page_size_bytes(block_size=1) = 4
    class _FakeAttentionSpec:

        def __init__(self, block_size=1, **_kw):
            self.page_size_bytes = block_size * 4

    # raw mamba state = 100 bytes
    class _FakeMambaSpec:

        def __init__(self, **_kw):
            self.page_size_bytes = 100

    # With these toy values (no prefix caching -> alignment=16):
    #   attn_1tok = 4
    #   attn_block_size = 16 * cdiv(100, 16*4) = 16 * cdiv(100, 64) = 16*2 = 32
    #   new_attn_page  = 4 * 32 = 128
    #   new_padded     = ceil(100 / 128) * 128 = 128
    #
    # Before the fix, mamba_page_size_padded was 512 (= ceil(100/512)*512, aligned
    # to the old block_size=128 attn_page of 4*128=512), leaving attn_page=128 and
    # mamba_page=512 non-divisible (512 % 128 == 0 but 128 % 512 != 0 and they
    # represent different layers in kv_cache_utils.unify_kv_cache_spec_page_size).
    model_config = SimpleNamespace(
        is_hybrid=True,
        architecture="GraniteMoeHybridForCausalLM",
        hf_config=SimpleNamespace(model_type="granitemoehybrid"),
        dtype=torch.bfloat16,
        get_num_kv_heads=lambda _p: 1,
        get_head_size=lambda: 1,
    )
    cache_config = SimpleNamespace(
        block_size=128,
        user_specified_block_size=False,
        mamba_block_size=128,
        mamba_page_size_padded=512,  # wrongly aligned to old block_size=128
        cache_dtype="auto",
        enable_prefix_caching=False,
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=SimpleNamespace(),
    )

    monkeypatch.setattr("vllm.v1.kv_cache_interface.AttentionSpec", _FakeAttentionSpec)
    monkeypatch.setattr("vllm.v1.kv_cache_interface.MambaSpec", _FakeMambaSpec)
    monkeypatch.setattr(
        "vllm.model_executor.models.ModelRegistry.resolve_model_cls",
        staticmethod(lambda *_a, **_kw: (_FakeModelCls, None)),
    )
    # Stub out the Platform base-class call to avoid unrelated dependencies.
    with patch.object(Platform, "update_block_size_for_backend"):
        HpuPlatform.update_block_size_for_backend(vllm_config)

    assert cache_config.block_size == 32, ("block_size should be updated to the granitemoehybrid-aligned value")
    assert cache_config.mamba_page_size_padded == 128, (
        "mamba_page_size_padded must be re-aligned to the new attn_page (128), "
        "not the stale value (512) aligned to the old block_size=128")


def test_update_block_size_keeps_128_for_llama4_multi_backend_selection():
    """Llama-4 keeps two backends that both prefer 128.

    Only the backend list is patched and the real Platform selection runs.
    Since vllm-project/vllm#60892, upstream selects 128 because both
    backends prefer it. Prompt attention on HPU unflattens the cache with
    128, so any other size fails warmup.
    """
    from vllm.platforms import Platform
    from vllm_gaudi.v1.attention.backends.hpu_attn import HPUAttentionBackendV1

    class _ChunkedLocalHPUAttentionBackendV1(HPUAttentionBackendV1):
        pass

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="llama4"),
            is_hybrid=False,
        ),
        cache_config=SimpleNamespace(
            block_size=128,
            user_specified_block_size=False,
            kv_cache_dtype_skip_layers=None,
        ),
    )

    with patch.object(
            Platform,
            "_find_non_ssm_backends",
            return_value=[HPUAttentionBackendV1, _ChunkedLocalHPUAttentionBackendV1],
    ):
        HpuPlatform.update_block_size_for_backend(vllm_config)

    assert vllm_config.cache_config.block_size == 128


@pytest.mark.parametrize("chunk_attr, chunk, block_size, expected", [
    ("mamba_chunk_size", 256, 896, 1024),
    ("chunk_size", 256, 896, 1024),
    ("mamba_chunk_size", 256, 208, 256),
    ("mamba_chunk_size", 256, 768, 768),
    ("mamba_chunk_size", 64, 160, 256),
    ("mamba_chunk_size", 64, 192, 256),
    ("mamba_chunk_size", 64, 256, 256),
    (None, 256, 896, 896),
])
def test_update_block_size_aligns_mamba_block_to_chunk_size(chunk_attr, chunk, block_size, expected):
    from vllm.platforms import Platform

    attn_1tok = 512
    cache_config = SimpleNamespace(
        block_size=128,
        user_specified_block_size=False,
        mamba_cache_mode="align",
        mamba_block_size=block_size,
        mamba_page_size_padded=block_size * attn_1tok,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="falcon_h1"),
            hf_text_config=SimpleNamespace(**({
                chunk_attr: chunk
            } if chunk_attr else {})),
            is_hybrid=True,
        ),
        cache_config=cache_config,
    )

    def _align_hybrid(vllm_config):
        vllm_config.cache_config.block_size = block_size

    with patch.object(Platform, "update_block_size_for_backend", _align_hybrid):
        HpuPlatform.update_block_size_for_backend(vllm_config)

    assert cache_config.block_size == expected
    assert cache_config.mamba_block_size == expected
    assert cache_config.mamba_page_size_padded == expected * attn_1tok


@pytest.mark.parametrize("block_size, expected", [
    (208, 256),
    (768, 768),
])
def test_update_block_size_aligns_mamba_block_without_mamba_cache_mode_field(block_size, expected):
    # New vLLM CacheConfig has no mamba_cache_mode; the mamba-aligned case is
    # enable_prefix_caching=True.
    from vllm.platforms import Platform

    attn_1tok = 512
    cache_config = SimpleNamespace(
        block_size=128,
        user_specified_block_size=False,
        enable_prefix_caching=True,
        mamba_block_size=block_size,
        mamba_page_size_padded=block_size * attn_1tok,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="falcon_h1"),
            hf_text_config=SimpleNamespace(mamba_chunk_size=256),
            is_hybrid=True,
        ),
        cache_config=cache_config,
    )

    def _align_hybrid(vllm_config):
        vllm_config.cache_config.block_size = block_size

    with patch.object(Platform, "update_block_size_for_backend", _align_hybrid):
        HpuPlatform.update_block_size_for_backend(vllm_config)

    assert cache_config.block_size == expected
    assert cache_config.mamba_block_size == expected
    assert cache_config.mamba_page_size_padded == expected * attn_1tok


def test_update_block_size_no_align_without_prefix_caching():
    # Without the mamba_cache_mode field and without prefix caching, the
    # mamba block must not be re-aligned.
    from vllm.platforms import Platform

    attn_1tok = 512
    cache_config = SimpleNamespace(
        block_size=128,
        user_specified_block_size=False,
        enable_prefix_caching=False,
        mamba_block_size=208,
        mamba_page_size_padded=208 * attn_1tok,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="falcon_h1"),
            hf_text_config=SimpleNamespace(mamba_chunk_size=256),
            is_hybrid=True,
        ),
        cache_config=cache_config,
    )

    def _align_hybrid(vllm_config):
        vllm_config.cache_config.block_size = 208

    with patch.object(Platform, "update_block_size_for_backend", _align_hybrid):
        HpuPlatform.update_block_size_for_backend(vllm_config)

    assert cache_config.block_size == 208
    assert cache_config.mamba_block_size == 208
    assert cache_config.mamba_page_size_padded == 208 * attn_1tok


def test_check_and_update_config_does_not_rescale_granitemoehybrid_mamba_page_size(monkeypatch):
    """Regression: check_and_update_config must NOT rescale mamba_page_size_padded
    for granitemoehybrid models.

    update_block_size_for_backend() computes the correct block_size (528 tokens
    for granite-4.0-h-small) and aligns mamba_page_size_padded to that larger
    attention page (2162688).  If check_and_update_config() ran the rescaling
    with block_size=128 it would corrupt the value to 2621440:

      attn_page(128) = 2*128*8*128*2 = 524288
      ceil(2162688 / 524288) * 524288 = 5 * 524288 = 2621440

    This happens every time VllmConfig is deserialized (pydantic-v2 dataclass
    __reduce__ calls __init__/__post_init__ during pickle reconstruction), e.g.
    in the EngineCore subprocess or via gaudi_reconfigure_engine's
    cloudpickle.loads path.
    """
    from vllm_gaudi.platform import HpuPlatform
    from vllm.platforms import Platform

    # Correct value set by update_block_size_for_backend:
    #   attn_page(528) = 2 * 528 * 8 * 128 * 2 = 2162688
    #   mamba_page_size_padded = ceil(raw / 2162688) * 2162688 = 2162688
    CORRECT_MAMBA_PAGE_SIZE_PADDED = 2162688

    # What check_and_update_config would corrupt it to with block_size=128:
    #   attn_page(128) = 2 * 128 * 8 * 128 * 2 = 524288
    #   ceil(2162688 / 524288) * 524288 = 5 * 524288 = 2621440
    CORRUPTED_MAMBA_PAGE_SIZE_PADDED = 2621440

    model_config = SimpleNamespace(
        model="ibm-granite/granite-4.0-h-small",
        is_hybrid=True,
        architecture="GraniteMoeHybridForCausalLM",
        hf_config=SimpleNamespace(model_type="granitemoehybrid"),
        dtype=torch.bfloat16,
        quantization=None,
        get_num_kv_heads=lambda _parallel: 8,
        get_head_size=lambda: 128,
    )
    cache_config = SimpleNamespace(
        # block_size=128 as would be set by check_and_update_config's default
        # before update_block_size_for_backend overwrites it to 528.
        block_size=128,
        user_specified_block_size=False,
        mamba_block_size=528,
        mamba_page_size_padded=CORRECT_MAMBA_PAGE_SIZE_PADDED,
        cache_dtype="auto",
        enable_prefix_caching=False,
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=SimpleNamespace(
            worker_cls="auto",
            distributed_executor_backend="mp",
        ),
        compilation_config=SimpleNamespace(
            custom_ops=[],
            cudagraph_mode=None,
            cudagraph_capture_sizes=[],
            mode=None,
        ),
        load_config=SimpleNamespace(device=None),
        scheduler_config=SimpleNamespace(async_scheduling=False, ),
        speculative_config=None,
    )

    # Stub out the Platform base-class call to avoid unrelated dependencies,
    # and set_compile_env_defaults to keep the test hermetic (no env mutation).
    with patch.object(Platform, "check_and_update_config"), \
         patch.object(HpuPlatform, "set_compile_env_defaults"):
        HpuPlatform.check_and_update_config(vllm_config)

    assert cache_config.mamba_page_size_padded == CORRECT_MAMBA_PAGE_SIZE_PADDED, (
        f"check_and_update_config must NOT rescale mamba_page_size_padded for "
        f"granitemoehybrid models. Expected {CORRECT_MAMBA_PAGE_SIZE_PADDED}, "
        f"got {cache_config.mamba_page_size_padded} "
        f"(would be {CORRUPTED_MAMBA_PAGE_SIZE_PADDED} if rescaled with block_size=128).")


@pytest.mark.parametrize("field, value", [
    ("prompt_logprob_token_ids", [[1, 2]]),
    ("prompt_logprob_start", 1),
    ("logprob_token_ids", [1, 2]),
])
def test_validate_request_rejects_features_the_runner_ignores(field, value):
    from vllm.exceptions import VLLMValidationError
    from vllm.sampling_params import SamplingParams

    params = SamplingParams(max_tokens=4)
    setattr(params, field, value)
    with pytest.raises(VLLMValidationError, match=f"{field} is not supported on HPU") as excinfo:
        HpuPlatform.validate_request(None, params)
    assert excinfo.value.parameter == field


def test_validate_request_accepts_prompt_logprobs_start_zero_and_thinking_budget():
    from vllm.sampling_params import SamplingParams

    params = SamplingParams(max_tokens=4, prompt_logprobs=1)
    # Scoring from the first row is the default, so it stays accepted.
    params.prompt_logprob_start = 0
    # Accepted (and not enforced) on HPU before the Model Runner V1 removal too.
    params.thinking_token_budget = 8
    HpuPlatform.validate_request(None, params)


def _engine_config(*, async_scheduling=False, pipeline_parallel_size=1, speculative_config=None, watermark_config=None):
    """A minimal non-hybrid config that check_and_update_config accepts."""
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model="meta-llama/Llama-3.1-8B-Instruct",
            is_hybrid=False,
            architecture="LlamaForCausalLM",
            hf_config=SimpleNamespace(model_type="llama"),
            dtype=torch.bfloat16,
            quantization=None,
        ),
        cache_config=SimpleNamespace(block_size=128, user_specified_block_size=False, enable_prefix_caching=False),
        parallel_config=SimpleNamespace(worker_cls="auto",
                                        distributed_executor_backend="mp",
                                        pipeline_parallel_size=pipeline_parallel_size),
        compilation_config=SimpleNamespace(custom_ops=[], cudagraph_mode=None, cudagraph_capture_sizes=[], mode=None),
        load_config=SimpleNamespace(device=None),
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling, scheduler_cls=None),
        speculative_config=speculative_config,
        watermark_config=watermark_config,
    )


def _spec_config(**overrides):
    fields = dict(method="eagle",
                  custom_method=None,
                  speculator_config=object(),
                  enable_adaptive_verification=False,
                  draft_lm_head_quantization=None,
                  draft_model_config=SimpleNamespace(architectures=["EagleLlamaForCausalLM"],
                                                     hf_config=SimpleNamespace()))
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _run_check_and_update_config(vllm_config):
    from vllm.platforms import Platform

    with patch.object(Platform, "check_and_update_config"), \
         patch.object(HpuPlatform, "set_compile_env_defaults"):
        HpuPlatform.check_and_update_config(vllm_config)


def _xpress_spec():
    from vllm.v1.worker.gpu.spec_decode.xpress.config import XPressSpeculatorConfig

    # XPress subclasses DFlash, so the spec'd mock would answer sample_from_anchor with a truthy Mock.
    speculator_config = mock.Mock(spec=XPressSpeculatorConfig, sample_from_anchor=False)
    return _spec_config(method="dflash", speculator_config=speculator_config)


def _dflash_spec(architectures, layer_types=None):
    return _spec_config(method="dflash",
                        draft_model_config=SimpleNamespace(architectures=architectures,
                                                           hf_config=SimpleNamespace(layer_types=layer_types)))


# Model Runner V1 refused each of these at startup; the HPU platform keeps refusing them.
_UNSUPPORTED_ENGINE_FEATURES = [
    ("return_sampling_mask", lambda c: setattr(c.model_config, "return_sampling_mask", True)),
    ("enable_trace_replay", lambda c: setattr(c.model_config, "enable_trace_replay", True)),
    ("watermarking with speculative decoding", lambda c:
     (setattr(c, "watermark_config", object()), setattr(c, "speculative_config", _spec_config()))),
    ("prefill context parallel", lambda c: setattr(c.parallel_config, "prefill_context_parallel_size", 2)),
    ("custom speculative method 'mine'",
     lambda c: setattr(c, "speculative_config", _spec_config(custom_method="mine"))),
    ("dspark speculative decoding", lambda c: setattr(c, "speculative_config", _spec_config(method="dspark"))),
    ("xpress speculative decoding", lambda c: setattr(c, "speculative_config", _xpress_spec())),
    ("adaptive draft verification",
     lambda c: setattr(c, "speculative_config", _spec_config(enable_adaptive_verification=True))),
    ("draft lm_head quantization",
     lambda c: setattr(c, "speculative_config", _spec_config(draft_lm_head_quantization="fp8"))),
    ("Parse 3.5 MTP", lambda c: setattr(c, "speculative_config", _dflash_spec(["ParseAuxMTPModel"]))),
    ("mixed sliding/full dflash drafts", lambda c: setattr(
        c, "speculative_config", _dflash_spec(["DFlashDraftModel"], ["sliding_attention", "full_attention"]))),
    ("DFlash candidate-head drafts", lambda c: setattr(c, "speculative_config", _dflash_spec(["DFlash2DraftModel"]))),
    ("diffusion models", lambda c: setattr(c.model_config, "is_diffusion", True)),
    ("batch-sharded sampling", lambda c: setattr(c.parallel_config, "enable_batch_sharded_sampling", True)),
    ("Step5", lambda c: setattr(c.model_config, "architecture", "Step5ForCausalLM")),
]

# Added upstream after Model Runner V1 was removed and served there only by Model Runner V2: (id, feature, enable).
_UNSUPPORTED_MRV2_ONLY_FEATURES = [
    ("DSpine drafts", "DFlash candidate-head drafts",
     lambda c: setattr(c, "speculative_config", _dflash_spec(["DSpineDraftModel"]))),
    ("Qwen3.5 slot decision", "Qwen3.5 slot decision models",
     lambda c: setattr(c.model_config, "architecture", "Qwen3_5ForSlotDecision")),
    ("masked token ids", "masked token ids", lambda c: setattr(c.model_config, "masked_token_ids", [7])),
    ("anchor-first DFlash", "anchor-first DFlash drafts",
     lambda c: setattr(c, "speculative_config",
                       _spec_config(method="dflash", speculator_config=SimpleNamespace(sample_from_anchor=True)))),
]


def _assert_refused_at_startup(feature, enable):
    vllm_config = _engine_config()
    enable(vllm_config)
    with pytest.raises(ValueError, match=f"HPU does not support: {re.escape(feature)}\\."):
        _run_check_and_update_config(vllm_config)


@pytest.mark.parametrize("feature, enable",
                         _UNSUPPORTED_ENGINE_FEATURES,
                         ids=[f for f, _ in _UNSUPPORTED_ENGINE_FEATURES])
def test_unsupported_engine_features_fail_at_startup(feature, enable):
    _assert_refused_at_startup(feature, enable)


@pytest.mark.parametrize("feature, enable", [(f, e) for _, f, e in _UNSUPPORTED_MRV2_ONLY_FEATURES],
                         ids=[i for i, _, _ in _UNSUPPORTED_MRV2_ONLY_FEATURES])
def test_mrv2_only_features_fail_at_startup(feature, enable):
    _assert_refused_at_startup(feature, enable)


def test_watermarking_without_speculative_decoding_passes_startup():
    _run_check_and_update_config(_engine_config(watermark_config=object()))


def test_hisparse_is_rejected_by_upstream_platform_check():
    assert HpuPlatform.get_hisparse_backend_cls() is None


@pytest.mark.parametrize(
    "speculative_config",
    [None, _spec_config(), _dflash_spec(["DFlashDraftModel"], ["full_attention"])])
def test_supported_engine_config_passes_startup(speculative_config):
    _run_check_and_update_config(_engine_config(speculative_config=speculative_config))


def test_empty_masked_token_ids_pass_startup():
    """An empty list masks nothing upstream, so it is not refused."""
    vllm_config = _engine_config()
    vllm_config.model_config.masked_token_ids = []
    _run_check_and_update_config(vllm_config)


@pytest.mark.parametrize("use_replayssm", [True, False])
def test_replayssm_is_refused_at_startup(use_replayssm):
    """The HPU mamba layers never read the ReplaySSM rings, so --use-replayssm is refused; the default passes."""
    vllm_config = _engine_config()
    vllm_config.cache_config.use_replayssm = use_replayssm
    if use_replayssm:
        with pytest.raises(ValueError, match="HPU does not support: ReplaySSM\\."):
            _run_check_and_update_config(vllm_config)
    else:
        _run_check_and_update_config(vllm_config)


@pytest.mark.parametrize("pipeline_parallel_size, expected", [(1, True), (2, False)])
def test_async_scheduling_is_disabled_with_pipeline_parallelism(pipeline_parallel_size, expected):
    vllm_config = _engine_config(async_scheduling=True, pipeline_parallel_size=pipeline_parallel_size)
    _run_check_and_update_config(vllm_config)
    assert vllm_config.scheduler_config.async_scheduling is expected


@pytest.mark.parametrize("allowed_token_ids, refused", [(None, False), ([1, 2], True)])
def test_beam_search_step_with_allowlist_is_refused(allowed_token_ids, refused):
    from vllm.exceptions import VLLMValidationError
    from vllm.sampling_params import BeamSearchParams, SamplingParams

    # The per-step params beam search builds, as upstream's configure_logprobs sets them.
    params = SamplingParams(logprobs=4, max_tokens=1)
    config = SimpleNamespace(speculative_config=None, model_config=SimpleNamespace(is_diffusion=False))
    BeamSearchParams(beam_width=2, max_tokens=4, allowed_token_ids=allowed_token_ids).configure_logprobs(params, config)
    if not refused:
        HpuPlatform.validate_request(None, params)
        return
    with pytest.raises(VLLMValidationError, match="logprob_token_ids is not supported on HPU"):
        HpuPlatform.validate_request(None, params)


def test_make_synced_weight_loader_preserves_self():
    """Verify that bound and plain loaders are wrapped correctly and retain self."""

    class _Layer:

        def __init__(self):
            self.called = False

        def load(self, param, w, shard_id=None):
            self.called = True
            return (param, w, shard_id)

    layer = _Layer()
    original = layer.load
    wrapped = HpuPlatform.make_synced_weight_loader(original)

    # Bound method case
    assert hasattr(wrapped, "__self__"), "Wrapped loader should be a bound method"
    assert wrapped.__self__ is layer
    res = wrapped("P", "W", shard_id=3)
    assert res == ("P", "W", 3)
    assert layer.called is True

    # Plain function case
    def fn(param, loaded_weight, shard_id=None):
        return (param, loaded_weight, shard_id)

    wrapped_plain = HpuPlatform.make_synced_weight_loader(fn)
    assert not hasattr(wrapped_plain, "__self__")
    assert wrapped_plain("P", "W", shard_id=3) == ("P", "W", 3)

    # Partial case
    def fn2(a, param, w):
        return (a, param, w)

    wrapped_partial = HpuPlatform.make_synced_weight_loader(functools.partial(fn2, 7))
    assert wrapped_partial("P", "W") == (7, "P", "W")


def test_make_synced_weight_loader_release_layer():
    """Verify that wrapped loader allows layer release via sanitize_layer_refs."""
    from vllm.model_executor.model_loader.reload.sanitize import sanitize_layer_refs, restore_layer_refs

    class _Layer(torch.nn.Module):

        def __init__(self):
            super().__init__()

        def load(self, param, w):
            return self

    layer = _Layer()
    t = torch.empty(1)
    t.weight_loader = HpuPlatform.make_synced_weight_loader(layer.load)

    ref = weakref.ref(layer)
    sanitize_layer_refs(t, layer)

    del layer
    gc.collect()
    assert ref() is None, "Layer should have been released after sanitation"

    # Test restoration
    new_layer = _Layer()
    restore_layer_refs(t, new_layer)
    assert t.weight_loader.__self__ is new_layer, "Restored loader should be bound to new layer"
