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
* Startup refusals: engine features the HPU runner would ignore, and models
  vLLM resolves to the Transformers modeling backend.
"""
import os
import re
import sys
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import pytest
import torch

from vllm_gaudi.platform import HpuPlatform, retain_envs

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
        "VLLM_ALLOW_GDN_SPEC",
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
                      is_hybrid=False,
                      spec=None):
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
        speculative_config=spec,
        scheduler_config=SimpleNamespace(async_scheduling=False),
    )


def test_compact_gdn_active_auto_detected_from_config():
    """GDN layers present, single-serving -> active without VLLM_COMPACT_GDN set."""
    assert HpuPlatform._compact_gdn_active(_fake_vllm_config(gdn_layers=4)) is True
    assert "VLLM_COMPACT_GDN" not in os.environ


def test_compact_gdn_inactive_without_gdn_layers():
    assert HpuPlatform._compact_gdn_active(_fake_vllm_config(gdn_layers=0)) is False


def test_compact_gdn_excludes_granitemoehybrid():
    cfg = _fake_vllm_config(model_type="granitemoehybrid", gdn_layers=4)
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
# Hybrid-GDN speculative guard (startup error in _unsupported_engine_features)
# ---------------------------------------------------------------------------


def test_num_gdn_layers_counts_gdn_block_types():
    assert HpuPlatform._num_gdn_layers(_fake_vllm_config(gdn_layers=48)) == 48
    assert HpuPlatform._num_gdn_layers(_fake_vllm_config(gdn_layers=0)) == 0


def test_num_gdn_layers_excludes_granitemoehybrid():
    cfg = _fake_vllm_config(model_type="granitemoehybrid", gdn_layers=4)
    assert HpuPlatform._num_gdn_layers(cfg) == 0


def test_num_gdn_layers_defensive_zero_on_unusable_config():
    assert HpuPlatform._num_gdn_layers(SimpleNamespace(model_config=None, parallel_config=SimpleNamespace())) == 0

    def boom(parallel_config, block_type):
        raise RuntimeError("no layer types in config")

    model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_next"),
                                   get_num_layers_by_block_type=boom)
    cfg = SimpleNamespace(model_config=model_config, parallel_config=SimpleNamespace())
    assert HpuPlatform._num_gdn_layers(cfg) == 0


def _fake_spec_config():
    """Minimal SpeculativeConfig stub: the fields _unsupported_engine_features reads."""
    return SimpleNamespace(
        method="ngram",
        custom_method=None,
        speculator_config=None,
        enable_adaptive_verification=False,
        draft_lm_head_quantization=None,
        draft_model_config=None,
    )


def _gdn_spec_rejections(vllm_config):
    return [u for u in HpuPlatform._unsupported_engine_features(vllm_config) if "hybrid-GDN" in u]


def test_unsupported_engine_features_rejects_spec_on_gdn_model():
    cfg = _fake_vllm_config(gdn_layers=48, spec=_fake_spec_config())
    rejections = _gdn_spec_rejections(cfg)
    assert len(rejections) == 1
    assert rejections[0].startswith("speculative decoding on hybrid-GDN models")
    assert "VLLM_ALLOW_GDN_SPEC=1" in rejections[0]
    with pytest.raises(ValueError, match="hybrid-GDN"):
        HpuPlatform._reject_unsupported_engine_features(cfg)


def test_no_gdn_spec_rejection_without_gdn_layers():
    cfg = _fake_vllm_config(gdn_layers=0, spec=_fake_spec_config())
    assert _gdn_spec_rejections(cfg) == []


def test_no_gdn_spec_rejection_without_speculative_config():
    cfg = _fake_vllm_config(gdn_layers=48, spec=None)
    assert _gdn_spec_rejections(cfg) == []


def test_no_gdn_spec_rejection_for_granitemoehybrid():
    # Plain mamba hybrids relabeled by transformers must not trip the guard.
    cfg = _fake_vllm_config(model_type="granitemoehybrid", gdn_layers=4, spec=_fake_spec_config())
    assert _gdn_spec_rejections(cfg) == []


def test_no_gdn_spec_rejection_for_nemotron_h():
    # Mamba2 hybrid whose mamba layers the HPU layer counter also reports as linear_attention.
    cfg = _fake_vllm_config(model_type="nemotron_h", gdn_layers=4, spec=_fake_spec_config())
    cfg.model_config.hf_text_config = cfg.model_config.hf_config
    assert _gdn_spec_rejections(cfg) == []


@pytest.mark.parametrize("value", ["1", "true"])
def test_gdn_spec_escape_hatch_env_values_allow_spec(value):
    os.environ["VLLM_ALLOW_GDN_SPEC"] = value
    cfg = _fake_vllm_config(gdn_layers=48, spec=_fake_spec_config())
    assert _gdn_spec_rejections(cfg) == []


def test_gdn_spec_escape_hatch_default_zero_stays_rejected():
    os.environ["VLLM_ALLOW_GDN_SPEC"] = "0"
    cfg = _fake_vllm_config(gdn_layers=48, spec=_fake_spec_config())
    assert len(_gdn_spec_rejections(cfg)) == 1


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
            sliding_window_cache_dtype=None,
        ),
    )

    with patch.object(
            Platform,
            "_find_non_ssm_backends",
            return_value=[HPUAttentionBackendV1, _ChunkedLocalHPUAttentionBackendV1],
    ):
        HpuPlatform.update_block_size_for_backend(vllm_config)

    assert vllm_config.cache_config.block_size == 128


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
])
def test_validate_request_rejects_features_the_runner_ignores(field, value):
    from vllm.exceptions import VLLMValidationError
    from vllm.sampling_params import SamplingParams

    params = SamplingParams(max_tokens=4)
    setattr(params, field, value)
    with pytest.raises(VLLMValidationError, match=f"{field} is not supported on HPU") as excinfo:
        HpuPlatform.validate_request(None, params)
    assert excinfo.value.parameter == field


def test_validate_request_rejects_full_vocabulary_logprobs():
    from vllm.exceptions import VLLMValidationError
    from vllm.sampling_params import SamplingParams

    with pytest.raises(VLLMValidationError,
                       match=r"logprobs=-1 \(the full vocabulary\) is not supported on HPU") as excinfo:
        HpuPlatform.validate_request(None, SamplingParams(max_tokens=4, logprobs=-1))
    assert excinfo.value.parameter == "logprobs"
    # A top-k and exact ids stay accepted.
    HpuPlatform.validate_request(None, SamplingParams(max_tokens=4, logprobs=5))
    HpuPlatform.validate_request(None, SamplingParams(max_tokens=4, logprob_token_ids=[1, 2]))


def test_validate_request_accepts_prompt_logprobs_start_zero_and_thinking_budget():
    from vllm.sampling_params import SamplingParams

    params = SamplingParams(max_tokens=4, prompt_logprobs=1)
    # Scoring from the first row is the default, so it stays accepted.
    params.prompt_logprob_start = 0
    # Accepted (and not enforced) on HPU before the Model Runner V1 removal too.
    params.thinking_token_budget = 8
    HpuPlatform.validate_request(None, params)


def _engine_config(*, async_scheduling=False, pipeline_parallel_size=1, speculative_config=None):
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
    ("HiSparse", lambda c: setattr(c, "attention_config", SimpleNamespace(hisparse_config=object()))),
    ("watermarking", lambda c: setattr(c, "watermark_config", object())),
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


# Features the HPU runner does not wire for pipeline parallelism: (feature, enable).
_UNSUPPORTED_WITH_PIPELINE_PARALLELISM = [
    ("speculative decoding with pipeline parallelism", lambda c: setattr(c, "speculative_config", _spec_config())),
    ("Ernie 4.5 VL MoE with pipeline parallelism",
     lambda c: setattr(c.model_config, "architecture", "Ernie4_5_VLMoeForConditionalGeneration")),
    ("sequence-parallel MoE with pipeline parallelism",
     lambda c: setattr(c.parallel_config, "use_sequence_parallel_moe", True)),
]


@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
@pytest.mark.parametrize("feature, enable",
                         _UNSUPPORTED_WITH_PIPELINE_PARALLELISM,
                         ids=[f for f, _ in _UNSUPPORTED_WITH_PIPELINE_PARALLELISM])
def test_features_without_pipeline_parallel_support_fail_at_startup(feature, enable, pipeline_parallel_size):
    vllm_config = _engine_config(pipeline_parallel_size=pipeline_parallel_size)
    enable(vllm_config)
    if pipeline_parallel_size == 1:
        _run_check_and_update_config(vllm_config)
        return
    with pytest.raises(ValueError, match=f"HPU does not support: {re.escape(feature)}\\."):
        _run_check_and_update_config(vllm_config)


def _ngram_spec():
    return _spec_config(method="ngram", speculator_config=None, draft_model_config=None)


@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
def test_ngram_with_pipeline_parallelism_passes_startup_with_hpu_scheduler(pipeline_parallel_size):
    """Ngram drafts need HPUScheduler's draft deferral with PP; without PP the upstream scheduler stays."""
    from vllm_gaudi.platform import HPU_SCHEDULER_CLS

    vllm_config = _engine_config(pipeline_parallel_size=pipeline_parallel_size, speculative_config=_ngram_spec())
    _run_check_and_update_config(vllm_config)
    expected = HPU_SCHEDULER_CLS if pipeline_parallel_size > 1 else None
    assert vllm_config.scheduler_config.scheduler_cls == expected


def test_ngram_with_pipeline_parallelism_and_a_custom_scheduler_fails_at_startup():
    vllm_config = _engine_config(pipeline_parallel_size=2, speculative_config=_ngram_spec())
    vllm_config.scheduler_config.scheduler_cls = "my.Scheduler"
    feature = "ngram speculative decoding with pipeline parallelism and a custom scheduler"
    with pytest.raises(ValueError, match=f"HPU does not support: {re.escape(feature)}\\."):
        _run_check_and_update_config(vllm_config)


def test_ngram_with_pipeline_parallelism_accepts_an_hpu_scheduler_subclass():
    from vllm_gaudi.v1.core.sched.hpu_scheduler import HPUScheduler

    class MyScheduler(HPUScheduler):
        pass

    vllm_config = _engine_config(pipeline_parallel_size=2, speculative_config=_ngram_spec())
    vllm_config.scheduler_config.scheduler_cls = MyScheduler
    _run_check_and_update_config(vllm_config)
    assert vllm_config.scheduler_config.scheduler_cls is MyScheduler


@pytest.mark.parametrize("subclass, refused", [(True, False), (False, True)])
def test_ngram_with_pipeline_parallelism_resolves_a_scheduler_qualname(monkeypatch, subclass, refused):
    """--scheduler-cls is a qualname: an HPUScheduler subclass named so passes, an upstream scheduler does not."""
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_gaudi.v1.core.sched.hpu_scheduler import HPUScheduler

    scheduler_cls = type("MyScheduler", (HPUScheduler if subclass else Scheduler, ), {})
    # import_module returns what sys.modules holds.
    monkeypatch.setitem(sys.modules, "my_schedulers", SimpleNamespace(MyScheduler=scheduler_cls))
    vllm_config = _engine_config(pipeline_parallel_size=2, speculative_config=_ngram_spec())
    vllm_config.scheduler_config.scheduler_cls = "my_schedulers.MyScheduler"
    if not refused:
        _run_check_and_update_config(vllm_config)
        return
    feature = "ngram speculative decoding with pipeline parallelism and a custom scheduler"
    with pytest.raises(ValueError, match=f"HPU does not support: {re.escape(feature)}\\."):
        _run_check_and_update_config(vllm_config)


@pytest.mark.parametrize("flag, model_type", [("is_hybrid", "qwen3_next"), ("is_hybrid", "qwen3_5_moe"),
                                              ("is_hybrid", "nemotron_h"), ("is_attention_free", "mamba2")])
@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
def test_ngram_with_pipeline_parallelism_fails_at_startup_on_models_with_recurrent_layers(
        flag, model_type, pipeline_parallel_size):
    """Earlier stages learn the accepted drafts only for Mamba2 layers: other recurrent state would resume from the
    wrong token. Only Granite 4.0-H is validated, so other Mamba2 hybrids (Nemotron-H) are refused too."""
    vllm_config = _engine_config(pipeline_parallel_size=pipeline_parallel_size, speculative_config=_ngram_spec())
    setattr(vllm_config.model_config, flag, True)
    vllm_config.model_config.hf_config.model_type = model_type
    vllm_config.cache_config.mamba_page_size_padded = None
    if pipeline_parallel_size == 1:
        _run_check_and_update_config(vllm_config)
        return
    feature = ("ngram speculative decoding with pipeline parallelism on hybrid and attention-free models other than "
               "Granite 4.0-H")
    with pytest.raises(ValueError, match=f"HPU does not support: {re.escape(feature)}"):
        _run_check_and_update_config(vllm_config)


def _granite_hybrid_ngram_config(pipeline_parallel_size, enable_prefix_caching):
    vllm_config = _engine_config(pipeline_parallel_size=pipeline_parallel_size, speculative_config=_ngram_spec())
    vllm_config.model_config.is_hybrid = True
    vllm_config.model_config.hf_config.model_type = "granitemoehybrid"
    vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    vllm_config.cache_config.mamba_page_size_padded = None
    return vllm_config


@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
def test_ngram_with_pipeline_parallelism_passes_startup_on_granite_hybrids_without_prefix_caching(
        pipeline_parallel_size):
    """Earlier stages of a Mamba2 hybrid learn the accepted drafts when the request is next scheduled."""
    from vllm_gaudi.platform import HPU_SCHEDULER_CLS

    vllm_config = _granite_hybrid_ngram_config(pipeline_parallel_size, enable_prefix_caching=False)
    _run_check_and_update_config(vllm_config)
    expected = HPU_SCHEDULER_CLS if pipeline_parallel_size > 1 else None
    assert vllm_config.scheduler_config.scheduler_cls == expected


@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
def test_ngram_with_pipeline_parallelism_and_prefix_caching_fails_at_startup_on_granite_hybrids(pipeline_parallel_size):
    """The earlier stages would learn the accepted drafts too late for the boundary states prefix caching shares."""
    vllm_config = _granite_hybrid_ngram_config(pipeline_parallel_size, enable_prefix_caching=True)
    if pipeline_parallel_size == 1:
        _run_check_and_update_config(vllm_config)
        return
    feature = ("ngram speculative decoding with pipeline parallelism and prefix caching on Granite 4.0-H "
               "(pass --no-enable-prefix-caching)")
    with pytest.raises(ValueError, match=f"HPU does not support: {re.escape(feature)}\\."):
        _run_check_and_update_config(vllm_config)


def test_ngram_with_pipeline_parallelism_on_granite_hybrids_reads_the_final_prefix_caching_setting():
    """Contiguous PA turns prefix caching off before the check, so the engine starts."""
    vllm_config = _granite_hybrid_ngram_config(2, enable_prefix_caching=True)
    vllm_config.model_config.max_model_len = 2048
    vllm_config.model_config.get_sliding_window = lambda: None
    with _runtime_flags(contiguous_pa=True):
        _run_check_and_update_config(vllm_config)
    assert vllm_config.cache_config.enable_prefix_caching is False


def test_multimodal_models_pass_startup_with_pipeline_parallelism():
    vllm_config = _engine_config(pipeline_parallel_size=2)
    vllm_config.model_config.is_multimodal_model = True
    _run_check_and_update_config(vllm_config)


def _set_kv_connector(vllm_config, source):
    if source == "kv_transfer_config":
        vllm_config.kv_transfer_config = SimpleNamespace(kv_connector="OffloadingConnector")
    else:
        # --kv-offloading-size creates the connector config only after the platform hook.
        vllm_config.kv_transfer_config = None
        vllm_config.cache_config.kv_offloading_size = 4.0


@pytest.mark.parametrize("source", ["kv_transfer_config", "kv_offloading_size"])
@pytest.mark.parametrize("runner_type, pipeline_parallel_size, refused", [("pooling", 2, True), ("pooling", 1, False),
                                                                          ("generate", 2, False)])
def test_kv_connectors_with_pooling_and_pipeline_parallelism_fail_at_startup(source, runner_type,
                                                                             pipeline_parallel_size, refused):
    """The pooling path binds no connector metadata, so an earlier PP stage would wait for an unbound save."""
    vllm_config = _engine_config(pipeline_parallel_size=pipeline_parallel_size)
    vllm_config.model_config.runner_type = runner_type
    _set_kv_connector(vllm_config, source)
    if not refused:
        _run_check_and_update_config(vllm_config)
        return
    feature = "KV connectors with pooling models and pipeline parallelism"
    with pytest.raises(ValueError, match=f"HPU does not support: {re.escape(feature)}\\."):
        _run_check_and_update_config(vllm_config)


def test_pooling_models_pass_startup_with_pipeline_parallelism():
    vllm_config = _engine_config(pipeline_parallel_size=2)
    vllm_config.model_config.runner_type = "pooling"
    _run_check_and_update_config(vllm_config)


@pytest.mark.parametrize("pipeline_parallel_size, expected", [(1, True), (2, False)])
def test_async_scheduling_is_disabled_with_pipeline_parallelism(pipeline_parallel_size, expected):
    vllm_config = _engine_config(async_scheduling=True, pipeline_parallel_size=pipeline_parallel_size)
    _run_check_and_update_config(vllm_config)
    assert vllm_config.scheduler_config.async_scheduling is expected


@pytest.mark.parametrize(
    "async_scheduling, pipeline_parallel_size, depth, refused",
    [
        (True, 1, 3, True),
        (True, 1, 2, False),
        (False, 1, 3, False),
        # Pipeline parallelism turns async scheduling off, and the depth with it.
        (True, 2, 3, False),
    ])
def test_async_scheduling_depth_above_2_is_refused(async_scheduling, pipeline_parallel_size, depth, refused):
    """The HPU runner corrects async speculative decoding for one step in flight only."""
    vllm_config = _engine_config(async_scheduling=async_scheduling, pipeline_parallel_size=pipeline_parallel_size)
    vllm_config.scheduler_config.async_scheduling_depth = depth
    if refused:
        with pytest.raises(ValueError, match=f"HPU does not support: --async-scheduling-depth {depth} "):
            _run_check_and_update_config(vllm_config)
    else:
        _run_check_and_update_config(vllm_config)


@pytest.mark.parametrize("allowed_token_ids", [None, [1, 2]])
def test_beam_search_step_with_allowlist_is_accepted(allowed_token_ids):
    from vllm.sampling_params import BeamSearchParams, SamplingParams

    # The per-step params beam search builds, as upstream's configure_logprobs sets them.
    params = SamplingParams(logprobs=4, max_tokens=1)
    config = SimpleNamespace(speculative_config=None, model_config=SimpleNamespace(is_diffusion=False))
    BeamSearchParams(beam_width=2, max_tokens=4, allowed_token_ids=allowed_token_ids).configure_logprobs(params, config)
    # An allowlist turns the step's top-k into exact-ID logprobs.
    assert params.logprob_token_ids == allowed_token_ids
    HpuPlatform.validate_request(None, params)


def _tiny_hf_config(config_cls, architecture, **overrides):
    fields = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4)
    fields.update(overrides)
    config = config_cls(**fields)
    config.architectures = [architecture]
    return config


def _transformers_backend_cases():
    from transformers import DeepseekV3Config, GemmaConfig, GPTJConfig, LlamaConfig, Olmo2Config, Qwen2MoeConfig

    moe = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=64)
    mla = dict(n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, first_k_dense_replace=1)
    # SarvamMoE, SarvamMLA and A.X-K1 ship remote-code configs at the plugin's transformers cap; resolution only
    # looks at the architecture, so a stock config of the same family stands in for them.
    return {
        "GPT-J": (_tiny_hf_config(GPTJConfig, "GPTJForCausalLM", n_embd=64, n_layer=2, n_head=4, rotary_dim=8), {}),
        "SarvamMoE": (_tiny_hf_config(Qwen2MoeConfig, "SarvamMoEForCausalLM", **moe), {}),
        "SarvamMLA": (_tiny_hf_config(DeepseekV3Config, "SarvamMLAForCausalLM", **mla), {}),
        "A.X-K1": (_tiny_hf_config(DeepseekV3Config, "AXK1ForCausalLM", **mla), {}),
        "Llama with --model-impl transformers": (_tiny_hf_config(LlamaConfig, "LlamaForCausalLM"), {
            "model_impl": "transformers"
        }),
        # Pooling and classifier checkpoints of backend families: vLLM builds them from TransformersForCausalLM
        # through its adapters, so using_transformers_backend() (which expects the pooling class) says no.
        "GemmaModel": (_tiny_hf_config(GemmaConfig, "GemmaModel", head_dim=16), {}),
        "GemmaForSequenceClassification": (_tiny_hf_config(GemmaConfig,
                                                           "GemmaForSequenceClassification",
                                                           head_dim=16,
                                                           num_labels=1), {}),
        "Olmo2ForSequenceClassification": (_tiny_hf_config(Olmo2Config, "Olmo2ForSequenceClassification",
                                                           num_labels=1), {}),
        "Gemma with --convert embed": (_tiny_hf_config(GemmaConfig, "GemmaForCausalLM", head_dim=16), {
            "runner": "pooling",
            "convert": "embed"
        }),
    }


def _engine_config_for(tmp_path, hf_config, **model_kwargs):
    from vllm.config import ModelConfig

    from vllm_gaudi.models import register_model

    register_model()
    hf_config.save_pretrained(tmp_path)
    vllm_config = _engine_config()
    vllm_config.model_config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True, **model_kwargs)
    return vllm_config


@pytest.mark.parametrize("case", [
    "GPT-J", "SarvamMoE", "SarvamMLA", "A.X-K1", "Llama with --model-impl transformers", "GemmaModel",
    "GemmaForSequenceClassification", "Olmo2ForSequenceClassification", "Gemma with --convert embed"
])
def test_transformers_backend_is_refused_at_startup(tmp_path, case):
    hf_config, model_kwargs = _transformers_backend_cases()[case]
    vllm_config = _engine_config_for(tmp_path, hf_config, **model_kwargs)
    arch = hf_config.architectures[0]
    with pytest.raises(ValueError, match=f"HPU does not support: the Transformers modeling backend, .*{arch}"):
        _run_check_and_update_config(vllm_config)


def test_transformers_backend_moe_class_is_refused_with_a_dense_config(tmp_path):
    """using_transformers_backend() expects the dense class when is_moe is False; the resolved class still counts."""
    from transformers import LlamaConfig

    vllm_config = _engine_config_for(tmp_path, _tiny_hf_config(LlamaConfig, "SarvamMoEForCausalLM"))
    assert not vllm_config.model_config.using_transformers_backend()
    with pytest.raises(ValueError, match="HPU does not support: the Transformers modeling backend, .*SarvamMoE"):
        _run_check_and_update_config(vllm_config)


@pytest.mark.parametrize("config_name, architecture", [("LlamaConfig", "LlamaForCausalLM"),
                                                       ("Qwen2MoeConfig", "Qwen2MoeForCausalLM"),
                                                       ("LlamaConfig", "LlamaForSequenceClassification")])
def test_native_model_passes_transformers_backend_check(tmp_path, config_name, architecture):
    import transformers

    overrides = dict(num_experts=4, moe_intermediate_size=32) if "Moe" in config_name else {}
    if "Sequence" in architecture:
        overrides["num_labels"] = 1
    vllm_config = _engine_config_for(tmp_path,
                                     _tiny_hf_config(getattr(transformers, config_name), architecture, **overrides))
    assert not vllm_config.model_config.using_transformers_backend()
    _run_check_and_update_config(vllm_config)


def test_paddleocr_vl_is_refused_at_startup():
    """Its top-level class is native, so only the explicit check sees the backend language model."""
    _assert_refused_at_startup("PaddleOCR-VL (its language model runs on the Transformers modeling backend)",
                               lambda c: setattr(c.model_config, "architecture", "PaddleOCRVLForConditionalGeneration"))


@pytest.mark.parametrize("name", ["QUANT_CONFIG", "HCCL_SOCKET_IFNAME", "PT_HPU_LAZY_MODE", "VLLM_SKIP_WARMUP"])
def test_retain_envs_forwards_ray_worker_vars(name):
    assert retain_envs(name)


@pytest.mark.parametrize("name", ["HOME", "QUANT_CONFIG_BACKUP", "PATH"])
def test_retain_envs_skips_unrelated_vars(name):
    assert not retain_envs(name)
