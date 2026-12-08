# SPDX-License-Identifier: Apache-2.0
"""The MoE runner delegation patch of the Kimi-K3 support must not change any other model.

The patch is installed for every model (load_general_plugins runs before a ModelConfig exists), so it decides per
runner. A delegating ``__getattr__`` on a non-K3 runner makes ``hasattr(runner, "w13_weight_packed")`` true and a
``register_parameter`` on it raise ``KeyError: attribute 'w13_weight_packed' already exists``.

Runs without vllm: the vllm modules the patch touches are stubbed.
"""
import importlib
import sys
import types

import pytest
import torch


class _Config:

    def __init__(self, architectures):
        self.model_config = types.SimpleNamespace(architectures=architectures)


@pytest.fixture
def patches(monkeypatch):
    """vllm_gaudi.patches with stubbed vllm: a bare MoERunner, a K3 latent runner and a switchable current config."""
    current = {"config": None}

    class MoERunner(torch.nn.Module):

        def __init__(self, routed_experts):
            super().__init__()
            self.routed_experts = routed_experts

    class ROCmLatentMoERunner(MoERunner):
        pass

    ROCmLatentMoERunner.__module__ = "vllm.models.kimi_k3.amd.latent_moe_runner"

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    module("vllm", envs=module("vllm.envs"))
    module("vllm.config", get_current_vllm_config_or_none=lambda: current["config"])
    for name in ("vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.fused_moe",
                 "vllm.model_executor.layers.fused_moe.runner", "vllm.models", "vllm.models.kimi_k3",
                 "vllm.models.kimi_k3.amd"):
        module(name)
    module("vllm.model_executor.layers.fused_moe.runner.moe_runner", MoERunner=MoERunner)
    module("vllm.models.kimi_k3.amd.latent_moe_runner", ROCmLatentMoERunner=ROCmLatentMoERunner)

    monkeypatch.delitem(sys.modules, "vllm_gaudi.patches", raising=False)
    mod = importlib.import_module("vllm_gaudi.patches")
    monkeypatch.setattr(mod, "_KIMI_PATCHES_INSTALLED", [])
    monkeypatch.setattr(mod, "_KIMI_PATCHES_FAILED", {})
    mod._patch_moe_runner_delegation()
    mod.test_current = current
    mod.test_classes = (MoERunner, ROCmLatentMoERunner)
    yield mod
    sys.modules.pop("vllm_gaudi.patches", None)


def _experts_with_packed_weights():
    experts = torch.nn.Module()
    experts.register_parameter("w13_weight_packed", torch.nn.Parameter(torch.zeros(1), requires_grad=False))
    return experts


def _build(patches, runner_cls_index, architectures):
    patches.test_current["config"] = _Config(architectures)
    return patches.test_classes[runner_cls_index](_experts_with_packed_weights())


def test_delegation_patch_is_recorded_as_installed(patches):
    assert patches._KIMI_PATCHES_INSTALLED == ["moe_runner_delegation"]
    assert not patches._KIMI_PATCHES_FAILED


def test_k3_video_patch_installs_the_video_modality(patches, monkeypatch):
    calls = []
    video = types.ModuleType("vllm_gaudi.models.kimi_k3_video")
    video.install_kimi_k3_video = lambda: calls.append("install")
    monkeypatch.setitem(sys.modules, "vllm_gaudi.models.kimi_k3_video", video)
    patches._patch_kimi_k3_video()
    assert calls == ["install"]


def test_upstream_runner_classes_get_no_getattr(patches):
    base, latent = patches.test_classes

    assert "__getattr__" not in vars(base)
    assert "__getattr__" not in vars(latent)
    # nn.Module's own lookup is what a MoERunner uses
    assert base.__getattr__ is torch.nn.Module.__getattr__


@pytest.mark.parametrize("architectures",
                         [["Kimi_K25ForConditionalGeneration"], ["GptOssForCausalLM"], ["KimiLinearForCausalLM"], []])
def test_non_k3_runner_has_exactly_the_upstream_type(patches, architectures):
    runner = _build(patches, 0, architectures)

    assert type(runner) is patches.test_classes[0]


def test_k3_runners_share_one_cached_subclass(patches):
    first = _build(patches, 0, ["KimiK3ForConditionalGeneration"])
    second = _build(patches, 0, ["KimiK3MTPModel"])
    base = patches.test_classes[0]

    assert type(first) is type(second)
    assert type(first) is not base
    assert issubclass(type(first), base)
    assert type(first) is patches._kimi_k3_runner_class(base)
    assert "__getattr__" not in vars(base)


def test_k3_runner_subclass_has_a_distinguishable_name(patches):
    runner = _build(patches, 0, ["KimiK3ForConditionalGeneration"])

    assert type(runner).__name__ == patches.test_classes[0].__name__ + "KimiK3"


def test_runner_built_during_k3_construction_is_swapped_under_the_nested_kimi_linear_config(patches):
    from vllm_gaudi.kimi_k3_gate import kimi_k3_build_context
    patches.test_current["config"] = _Config(["KimiLinearForCausalLM"])  # submodel config of the K3 language model

    with kimi_k3_build_context():
        inside = patches.test_classes[0](_experts_with_packed_weights())
    outside = patches.test_classes[0](_experts_with_packed_weights())

    assert type(inside) is patches._kimi_k3_runner_class(patches.test_classes[0])
    assert type(outside) is patches.test_classes[0]


def test_k3_module_runner_class_alone_does_not_make_a_standalone_kimi_linear_runner_k3(patches):
    runner = _build(patches, 1, ["KimiLinearForCausalLM"])  # latent runner class lives in vllm.models.kimi_k3

    assert type(runner) is patches.test_classes[1]


def test_k3_latent_runner_is_swapped_to_a_subclass_of_its_own_class(patches):
    runner = _build(patches, 1, ["KimiK3ForConditionalGeneration"])
    latent = patches.test_classes[1]

    assert type(runner) is not latent
    assert issubclass(type(runner), latent)
    assert type(runner) is not type(_build(patches, 0, ["KimiK3ForConditionalGeneration"]))


def test_k3_runner_is_not_swapped_twice(patches):
    runner = _build(patches, 0, ["KimiK3ForConditionalGeneration"])
    k3_cls = type(runner)
    base_init = patches.test_classes[0].__init__

    base_init(runner, runner.routed_experts)  # a second construction pass over the same instance

    assert type(runner) is k3_cls
    assert k3_cls.__mro__.count(k3_cls) == 1
    assert not any(c.__dict__.get("_hpu_kimi_k3_runner") for c in k3_cls.__mro__[1:])


def test_patching_twice_wraps_init_once(patches):
    base = patches.test_classes[0]
    init = base.__init__

    patches._patch_moe_runner_delegation()

    assert base.__init__ is init


def test_k3_runner_survives_deepcopy(patches):
    import copy
    runner = _build(patches, 0, ["KimiK3ForConditionalGeneration"])

    clone = copy.deepcopy(runner)

    assert type(clone) is type(runner)
    assert clone.routed_experts is not runner.routed_experts
    assert clone.w13_weight_packed is clone.routed_experts.w13_weight_packed


def test_k3_runner_survives_pickle(patches):
    import pickle
    runner = _build(patches, 0, ["KimiK3ForConditionalGeneration"])
    # the stub class lives in a fixture, so make it findable the way a real module-level class is
    base = patches.test_classes[0]
    base.__qualname__ = "_PickleMoERunner"
    monkey_module = sys.modules[base.__module__]
    monkey_module._PickleMoERunner = base
    try:
        clone = pickle.loads(pickle.dumps(runner))
    finally:
        del monkey_module._PickleMoERunner

    assert type(clone) is type(runner)
    assert clone.w13_weight_packed is clone.routed_experts.w13_weight_packed


@pytest.mark.parametrize(
    "architectures",
    [["Kimi_K25ForConditionalGeneration"], ["Llama4ForConditionalGeneration"], ["GptOssForCausalLM"], []])
def test_non_k3_runner_registers_its_own_weight_without_key_error(patches, architectures):
    runner = _build(patches, 0, architectures)

    assert not hasattr(runner, "w13_weight_packed")
    with pytest.raises(AttributeError):
        runner.w13_weight_packed  # noqa: B018
    # what an upstream create_weights does on the layer it is given
    runner.register_parameter("w13_weight_packed", torch.nn.Parameter(torch.ones(1), requires_grad=False))
    assert runner.w13_weight_packed.item() == 1


def test_non_k3_runner_without_current_config_does_not_delegate(patches):
    patches.test_current["config"] = None
    runner = patches.test_classes[0](_experts_with_packed_weights())

    assert not hasattr(runner, "w13_weight_packed")


@pytest.mark.parametrize("architectures", [["KimiK3ForConditionalGeneration"], ["KimiK3MTPModel"]])
def test_k3_runner_still_delegates_to_routed_experts(patches, architectures):
    runner = _build(patches, 0, architectures)

    assert runner.w13_weight_packed is runner.routed_experts.w13_weight_packed
    with pytest.raises(AttributeError):
        runner.no_such_attribute  # noqa: B018


def test_k3_latent_runner_delegates(patches):
    runner = _build(patches, 1, ["KimiK3ForConditionalGeneration"])

    assert runner.w13_weight_packed is runner.routed_experts.w13_weight_packed


def test_runner_attributes_set_by_the_runner_itself_win(patches):
    runner = _build(patches, 0, ["KimiK3ForConditionalGeneration"])
    runner.w13_weight_packed_note = "own"

    assert runner.w13_weight_packed_note == "own"
    assert runner.routed_experts is not None


def test_attribute_miss_during_init_does_not_recurse(patches):

    class Probing(patches.test_classes[0]):

        def __init__(self, routed_experts):
            torch.nn.Module.__init__(self)
            # before routed_experts exists: must be a plain AttributeError, not a RecursionError
            assert not hasattr(self, "routed_experts")
            self.routed_experts = routed_experts

    patches.test_current["config"] = _Config(["KimiK3ForConditionalGeneration"])
    assert Probing(_experts_with_packed_weights()).routed_experts is not None


@pytest.fixture
def config_patches(monkeypatch):
    """vllm_gaudi.patches with stubbed ModelConfig, MLA prefill selector and platform for the config patches."""

    class ModelConfig:

        def __init__(self, architectures):
            self.architectures = architectures
            self.hf_config = types.SimpleNamespace(architectures=architectures)
            self.hf_text_config = self.hf_config
            self.__post_init__()

        def __post_init__(self):
            pass

    original_selector = lambda vllm_config: "original"  # noqa: E731
    dummy_backend = type("_DummyPrefillBackend", (), {})
    selector = types.ModuleType("vllm.v1.attention.backends.mla.prefill.selector")
    selector.get_mla_prefill_backend = original_selector
    mla_attention = types.ModuleType("vllm.model_executor.layers.attention.mla_attention")
    mla_attention.get_mla_prefill_backend = original_selector

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    module("vllm", envs=module("vllm.envs"))
    module("vllm.config", ModelConfig=ModelConfig)
    for name in ("vllm.v1", "vllm.v1.attention", "vllm.v1.attention.backends", "vllm.v1.attention.backends.mla",
                 "vllm.v1.attention.backends.mla.prefill", "vllm.model_executor", "vllm.model_executor.layers",
                 "vllm.model_executor.layers.attention", "vllm_gaudi.attention"):
        module(name)
    module("vllm.platforms", current_platform=types.SimpleNamespace(device_type="hpu"))
    module("vllm_gaudi.attention.oot_mla", _DummyPrefillBackend=dummy_backend)
    module("vllm_gaudi.models")
    video = module("vllm_gaudi.models.kimi_k3_video", limit_video_loader_frames=lambda cfg: None)
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.mla.prefill.selector", selector)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.attention.mla_attention", mla_attention)

    monkeypatch.delitem(sys.modules, "vllm_gaudi.patches", raising=False)
    mod = importlib.import_module("vllm_gaudi.patches")
    monkeypatch.setattr(mod, "_KIMI_PATCHES_INSTALLED", [])
    monkeypatch.setattr(mod, "_KIMI_PATCHES_FAILED", {})
    mod._patch_kimi_k3_hybrid_config()
    mod._patch_mla_prefill_selector()
    mod.test_model_config = ModelConfig
    mod.test_video = video
    mod.test_selector = selector
    mod.test_dummy = dummy_backend
    yield mod
    sys.modules.pop("vllm_gaudi.patches", None)


def test_config_patches_install(config_patches):
    assert not config_patches._KIMI_PATCHES_FAILED
    assert "mla_prefill_selector" in config_patches._KIMI_PATCHES_INSTALLED


@pytest.mark.parametrize(
    "architectures", [["Kimi_K25ForConditionalGeneration"], ["Llama4ForConditionalGeneration"], ["GptOssForCausalLM"]])
def test_non_k3_config_keeps_moe_padding_attribute_unset(config_patches, architectures):
    cfg = config_patches.test_model_config(architectures)

    assert not hasattr(cfg.hf_config, "min_moe_intermediate_per_partition")


@pytest.mark.parametrize("architectures", [["KimiK3ForConditionalGeneration"], ["KimiK3MTPModel"]])
def test_k3_config_disables_moe_padding(config_patches, architectures):
    cfg = config_patches.test_model_config(architectures)

    assert cfg.hf_config.min_moe_intermediate_per_partition == 1


def _capture_kimi_warnings(config_patches, monkeypatch):
    warnings = []
    stub = types.SimpleNamespace(warning=lambda msg, *args: warnings.append(msg % args), debug=lambda *a, **k: None)
    monkeypatch.setattr(config_patches, "_kimi_patch_logger", lambda: stub)
    return warnings


def test_k3_config_build_survives_a_failing_video_frame_cap(config_patches, monkeypatch):

    def failing_cap(cfg):
        raise RuntimeError("no multimodal config")

    config_patches.test_video.limit_video_loader_frames = failing_cap
    warnings = _capture_kimi_warnings(config_patches, monkeypatch)

    cfg = config_patches.test_model_config(["KimiK3ForConditionalGeneration"])

    assert cfg.hf_config.min_moe_intermediate_per_partition == 1
    assert "RuntimeError" in config_patches._KIMI_PATCHES_FAILED["video_frame_cap"]
    assert any("'video_frame_cap' was not installed" in w for w in warnings)


def test_k3_config_build_applies_the_video_frame_cap_and_reports_nothing(config_patches, monkeypatch):
    capped = []
    config_patches.test_video.limit_video_loader_frames = capped.append
    warnings = _capture_kimi_warnings(config_patches, monkeypatch)

    cfg = config_patches.test_model_config(["KimiK3ForConditionalGeneration"])

    assert capped == [cfg]
    assert "video_frame_cap" not in config_patches._KIMI_PATCHES_FAILED
    assert not warnings


def test_non_k3_config_build_does_not_apply_the_video_frame_cap(config_patches, monkeypatch):
    capped = []
    config_patches.test_video.limit_video_loader_frames = capped.append
    warnings = _capture_kimi_warnings(config_patches, monkeypatch)

    config_patches.test_model_config(["Llama4ForConditionalGeneration"])

    assert not capped
    assert not warnings


@pytest.mark.parametrize("architectures", [["Kimi_K25ForConditionalGeneration"], ["DeepseekV3ForCausalLM"]])
def test_non_k3_mla_model_uses_the_original_prefill_selector(config_patches, architectures):
    vllm_config = _Config(architectures)

    assert config_patches.test_selector.get_mla_prefill_backend(vllm_config) == "original"


def test_k3_mla_model_gets_the_dummy_prefill_backend(config_patches):
    vllm_config = _Config(["KimiK3ForConditionalGeneration"])

    assert config_patches.test_selector.get_mla_prefill_backend(vllm_config) is config_patches.test_dummy


def test_hybrid_config_patch_does_not_wrap_post_init_twice(config_patches):
    wrapped = config_patches.test_model_config.__post_init__
    config_patches._patch_kimi_k3_hybrid_config()

    assert config_patches.test_model_config.__post_init__ is wrapped


def _stub_gdn_module(monkeypatch):
    """Stub of the Kimi-Linear GDN attention module, never the real one (whether or not vllm is installed).

    ``import a.b.c as m`` reads attribute ``c`` of the parent package before ``sys.modules``, so a real, already
    imported module would win: the whole parent chain is stubbed and linked by attribute as well.
    """

    class KimiGatedDeltaNetAttention:

        def forward(self):
            return "original"

    names = ("vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.mamba",
             "vllm.model_executor.layers.mamba.gdn", "vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn")
    parent = None
    for name in names:
        mod = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        if parent is not None:
            monkeypatch.setattr(parent, name.rsplit(".", 1)[1], mod, raising=False)
        parent = mod
    mod.KimiGatedDeltaNetAttention = KimiGatedDeltaNetAttention
    return KimiGatedDeltaNetAttention, KimiGatedDeltaNetAttention.forward


@pytest.fixture
def kda_modules(config_patches, monkeypatch):
    """Stubbed vllm.models.kimi_k3.amd KDA modules whose fused checks would query vllm.platforms.rocm."""
    real_rocm = types.ModuleType("vllm.platforms.rocm")
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", real_rocm)

    def fused_check(*args, **kwargs):
        raise AssertionError("queried vllm.platforms.rocm")

    mods = {}
    for name in ("vllm.models", "vllm.models.kimi_k3", "vllm.models.kimi_k3.amd", "vllm.models.kimi_k3.amd.ops"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for name, attrs in (("kda", ("is_fused_kda_chunk_supported", "is_fused_kda_decode_supported")),
                        ("ops.kda_chunk", ("is_fused_kda_chunk_supported", )), ("ops.kda_decode",
                                                                                ("is_fused_kda_decode_supported", ))):
        full = f"vllm.models.kimi_k3.amd.{name}"
        mod = types.ModuleType(full)
        for attr in attrs:
            setattr(mod, attr, fused_check)
        monkeypatch.setitem(sys.modules, full, mod)
        mods[name] = mod
    config_patches.test_kda_modules = mods
    config_patches.test_rocm = real_rocm
    config_patches.test_gdn_cls, config_patches.test_gdn_original = _stub_gdn_module(monkeypatch)
    return config_patches


def test_k3_kda_patch_makes_both_fused_checks_return_false_everywhere(kda_modules):
    kda_modules._patch_kimi_kda()

    mods = kda_modules.test_kda_modules
    assert mods["ops.kda_chunk"].is_fused_kda_chunk_supported() is False
    assert mods["ops.kda_decode"].is_fused_kda_decode_supported(1, 2, x=3) is False
    assert mods["kda"].is_fused_kda_chunk_supported() is False
    assert mods["kda"].is_fused_kda_decode_supported() is False


def test_k3_arch_patch_does_not_replace_the_rocm_module(kda_modules):
    kda_modules._patch_kimi_k3_arch()

    assert sys.modules["vllm.platforms.rocm"] is kda_modules.test_rocm
    assert not hasattr(kda_modules.test_rocm, "on_gfx9")
    assert not hasattr(kda_modules, "_patch_rocm_platform_for_hpu")
    assert not hasattr(kda_modules, "_patch_triton_for_hpu")


def _prepare_apply(kda_modules, monkeypatch):
    """Stubs everything apply() touches except the Kimi-K3 patches; returns (plugins, importing) stub modules."""
    importing = types.ModuleType("vllm.triton_utils.importing")
    importing.HAS_TRITON = True
    monkeypatch.setitem(sys.modules, "vllm.triton_utils.importing", importing)
    plugins = types.ModuleType("vllm.plugins")
    plugins.load_general_plugins = lambda: None
    monkeypatch.setitem(sys.modules, "vllm.plugins", plugins)
    monkeypatch.setattr(torch.accelerator, "empty_cache", torch.accelerator.empty_cache)
    if hasattr(torch.accelerator, "empty_host_cache"):
        monkeypatch.setattr(torch.accelerator, "empty_host_cache", torch.accelerator.empty_host_cache)
    monkeypatch.setattr(torch._C,
                        "_host_emptyCache",
                        getattr(torch._C, "_host_emptyCache", lambda: None),
                        raising=False)

    # the non-Kimi patches import real vllm; keep only the ones that belong to the Kimi-K3 support
    kimi_related = ("kimi", "moe_runner_delegation", "mla_prefill", "mla_bind")
    for name in [n for n in vars(kda_modules) if n.startswith("_patch_") and not any(k in n for k in kimi_related)]:
        monkeypatch.setattr(kda_modules, name, lambda *args, **kwargs: None)

    return plugins, importing


def test_apply_and_plugin_loader_wrapper_leave_rocm_module_and_triton_flag_alone(kda_modules, monkeypatch):
    rocm = kda_modules.test_rocm
    plugins, importing = _prepare_apply(kda_modules, monkeypatch)

    kda_modules.apply()
    plugins.load_general_plugins()

    assert sys.modules["vllm.platforms.rocm"] is rocm
    assert not hasattr(rocm, "on_gfx9")
    assert importing.HAS_TRITON is True


def test_apply_twice_wraps_load_general_plugins_once(kda_modules, monkeypatch):
    plugins, _ = _prepare_apply(kda_modules, monkeypatch)
    original_calls = []
    plugins.load_general_plugins = lambda: original_calls.append(1)
    deferred_calls = []
    monkeypatch.setattr(kda_modules, "_patch_cleanup_dist_env_and_memory", lambda: deferred_calls.append(1))

    kda_modules.apply()
    wrapper = plugins.load_general_plugins
    kda_modules.apply()

    assert plugins.load_general_plugins is wrapper
    plugins.load_general_plugins()
    assert original_calls == [1]  # not nested: the vllm loader ran once
    assert deferred_calls == [1]  # and the deferred patches ran once per call


def test_kda_patch_import_failure_of_one_module_does_not_skip_the_others(kda_modules, monkeypatch):
    # the chunk ops module cannot be imported; the rest must still be patched
    gdn_cls, gdn_original = kda_modules.test_gdn_cls, kda_modules.test_gdn_original
    monkeypatch.setitem(sys.modules, "vllm.models.kimi_k3.amd.ops.kda_chunk", None)
    monkeypatch.setattr(kda_modules, "_KIMI_PATCHES_INSTALLED", [])
    monkeypatch.setattr(kda_modules, "_KIMI_PATCHES_FAILED", {})

    kda_modules._patch_kimi_kda()

    mods = kda_modules.test_kda_modules
    assert mods["ops.kda_decode"].is_fused_kda_decode_supported() is False
    assert mods["kda"].is_fused_kda_chunk_supported() is False
    assert mods["kda"].is_fused_kda_decode_supported() is False
    assert "kda_forward" in kda_modules._KIMI_PATCHES_INSTALLED
    assert "kda_fused_checks" not in kda_modules._KIMI_PATCHES_INSTALLED
    assert "kimi_gdn_forward" not in kda_modules._KIMI_PATCHES_INSTALLED
    assert list(kda_modules._KIMI_PATCHES_FAILED) == ["kda_fused_checks[ops.kda_chunk]"]
    # the shared Kimi-Linear GDN layer keeps its own forward (its low-rank gate layout is not the K3 one)
    assert gdn_cls.forward is gdn_original


def test_kda_patch_failure_is_logged_through_the_vllm_logger_tree(kda_modules, monkeypatch, caplog):
    import logging
    monkeypatch.setitem(sys.modules, "vllm.models.kimi_k3.amd.kda", None)
    monkeypatch.setattr(kda_modules, "_KIMI_PATCHES_FAILED", {})

    with caplog.at_level(logging.DEBUG, logger="vllm"):
        kda_modules._patch_kimi_kda()

    records = [r for r in caplog.records if "'kda_forward' failed" in r.getMessage()]
    assert records and records[0].name.startswith("vllm.")
    assert "kda_forward" in kda_modules._KIMI_PATCHES_FAILED


# The "only the gpt-oss alias is installed upstream" check is behavioural and lives in test_kimi_mxfp4_routing.py
# (test_hpu_gpt_oss_alias_is_still_the_only_upstream_replacement).

# --- vLLM 28a5fba06 compatibility of the Kimi-K3 patches (step argument, attn_res quant_key, fused MLA gate) ---


@pytest.fixture
def arch_modules(kda_modules, monkeypatch):
    """Stubbed amd.linear / amd.ops.attn_res for the attn_res and KimiLinearModel.forward patches."""
    calls = []

    class KimiLinearModel(torch.nn.Module):

        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, step=None):
            calls.append({"input_ids": input_ids, "positions": positions, "step": step})
            return "hidden"

    class KimiMoE(torch.nn.Module):

        def forward(self, hidden_states):
            return hidden_states

    class KimiDecoderLayer(torch.nn.Module):
        pass

    class KimiK3ForConditionalGeneration(torch.nn.Module):

        def __init__(self, *args, **kwargs):
            super().__init__()
            self.model = KimiLinearModel()
            self.moe = KimiMoE()
            self.layer = KimiDecoderLayer()

    class KimiK3MTP(KimiK3ForConditionalGeneration):
        pass

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    linear = module("vllm.models.kimi_k3.amd.linear",
                    KimiLinearModel=KimiLinearModel,
                    KimiMoE=KimiMoE,
                    KimiDecoderLayer=KimiDecoderLayer,
                    KimiLinearForCausalLM=object,
                    KimiK3MultiHeadLatentAttentionWrapper=object)
    module("vllm.models.kimi_k3.amd.mla", KimiK3MultiHeadLatentAttentionWrapper=object)
    module("vllm.models.kimi_k3.amd.model", KimiK3ForConditionalGeneration=KimiK3ForConditionalGeneration)
    module("vllm.models.kimi_k3.amd.mtp", KimiK3MTP=KimiK3MTP)
    registry = types.SimpleNamespace(register_model=lambda *args: None)
    module("vllm.model_executor.models")
    module("vllm.model_executor.models.registry", ModelRegistry=registry)
    k3_config = type("KimiK3ForConditionalGenerationConfig", (), {})
    models_config = module("vllm.model_executor.models.config",
                           MODELS_CONFIG_MAP={"KimiK3ForConditionalGeneration": k3_config},
                           KimiK3ForConditionalGenerationConfig=k3_config)
    sys.modules["vllm.model_executor.models"].config = models_config
    sys.modules["vllm_gaudi.attention.oot_mla"].HPUMultiHeadLatentAttentionWrapper = object
    module("vllm.models.kimi_k3.amd.ops.attn_res", attn_res=None)
    deferred = types.ModuleType("vllm_gaudi.models.kimi_k3_kda")
    deferred.run_with_deferred_kda_state = lambda model, forward, *args, **kwargs: forward(*args, **kwargs)
    monkeypatch.setitem(sys.modules, "vllm_gaudi.models.kimi_k3_kda", deferred)
    kda_modules.test_linear = linear
    kda_modules.test_k3_model = KimiK3ForConditionalGeneration
    kda_modules.test_calls = calls
    return kda_modules


def _forward_wrapper(arch_modules):
    """Runs _patch_kimi_k3_arch; its patches that need real vllm are skipped by their own try blocks."""
    arch_modules._patch_kimi_k3_arch()
    assert "linear_model_tokens_1d" in arch_modules._KIMI_PATCHES_INSTALLED
    return arch_modules.test_linear.KimiLinearModel


def test_linear_model_forward_wrapper_passes_the_fifth_positional_step_on(arch_modules):
    _forward_wrapper(arch_modules)
    ids = torch.arange(4).view(2, 2)
    positions = torch.arange(4)

    # vLLM 28a5fba06: KimiLinearForCausalLM.forward calls self.model(input_ids, positions, it, embeds, step)
    k3_model = arch_modules.test_k3_model().model
    assert k3_model.forward(ids, positions, None, None, "plan") == "hidden"
    assert arch_modules.test_calls[-1]["step"] == "plan"
    assert arch_modules.test_calls[-1]["input_ids"].dim() == 1


def test_standalone_kimi_linear_model_keeps_the_upstream_forward_path(arch_modules):
    model_cls = _forward_wrapper(arch_modules)
    ids = torch.arange(4).view(2, 2)

    assert model_cls().forward(ids, torch.arange(4), None, None, "plan") == "hidden"
    assert arch_modules.test_calls[-1]["step"] == "plan"
    assert arch_modules.test_calls[-1]["input_ids"].dim() == 2  # not flattened: the K3 wrapper did not run


def test_k3_construction_tags_shared_layers_and_runs_in_the_build_context(arch_modules):
    from vllm_gaudi.kimi_k3_gate import building_kimi_k3
    seen = []
    k3_cls = arch_modules.test_k3_model
    orig = k3_cls.__init__

    def init(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        seen.append(building_kimi_k3())

    k3_cls.__init__ = init
    _forward_wrapper(arch_modules)
    wrapped = k3_cls.__init__
    arch_modules._patch_kimi_k3_arch()  # retry: no second wrapping

    model = k3_cls()

    assert k3_cls.__init__ is wrapped
    assert seen == [True] and not building_kimi_k3()
    assert model.model._hpu_kimi_k3 and model.moe._hpu_kimi_k3 and model.layer._hpu_kimi_k3
    assert not hasattr(arch_modules.test_linear.KimiMoE(), "_hpu_kimi_k3")
    assert not hasattr(arch_modules.test_linear.KimiDecoderLayer(), "_hpu_kimi_k3")


def test_k3_tagged_decoder_layer_returns_the_bank_state_and_a_standalone_one_a_plain_bank(arch_modules):
    from vllm_gaudi.ops import hpu_kda_pytorch as kda
    _forward_wrapper(arch_modules)
    k3_layer = arch_modules.test_k3_model().layer
    standalone_layer = arch_modules.test_linear.KimiDecoderLayer()
    for layer in (k3_layer, standalone_layer):
        layer.is_block_write_layer, layer.block_write_idx, layer.prev_valid_blocks = False, -1, 1
        layer.self_attention_res_proj = layer.mlp_res_proj = types.SimpleNamespace(weight=torch.ones(1, 4))
        layer.self_attention_res_norm = layer.mlp_res_norm = types.SimpleNamespace(weight=torch.ones(4),
                                                                                   variance_epsilon=1e-6)
        layer.input_layernorm = layer.post_attention_layernorm = None
        layer._run_self_attn = lambda positions, h: h
        layer.mlp = lambda h: h
    hidden, blocks, delta = torch.randn(3, 4), torch.randn(3, 2, 4), torch.randn(3, 4)

    assert isinstance(kda.forward_attn_residual_functional(k3_layer, None, hidden, blocks, delta)[1], tuple)
    assert isinstance(
        kda.forward_attn_residual_functional(standalone_layer, None, hidden, blocks, delta)[1], torch.Tensor)


def _install_with_loader(arch_modules):
    """Gives the stub KimiLinearModel a recording load_weights, then runs _patch_kimi_k3_arch."""
    loaded = []

    def load_weights(self, weights):
        loaded.extend(weights)
        return {name for name, _ in loaded}

    arch_modules.test_linear.KimiLinearModel.load_weights = load_weights
    arch_modules._patch_kimi_k3_arch()
    return loaded


_WEIGHTS = [("model.layers.0.self_attn.q_proj.weight", torch.zeros(1)),
            ("model.layers.0.self_attn.indexer.wq_b.weight", torch.ones(1)),
            ("model.layers.1.mlp.up_proj.weight", torch.zeros(2)),
            ("model.layers.1.self_attn.indexer.k_norm.weight", torch.ones(2))]


def test_k3_load_weights_skips_the_dsa_indexer_tensors_and_warns_once(arch_modules, monkeypatch):
    warnings = _capture_kimi_warnings(arch_modules, monkeypatch)
    loaded = _install_with_loader(arch_modules)

    model = arch_modules.test_k3_model().model
    model.load_weights(iter(_WEIGHTS))

    assert [name for name, _ in loaded] == [_WEIGHTS[0][0], _WEIGHTS[2][0]]
    assert loaded[0][1] is _WEIGHTS[0][1] and loaded[1][1] is _WEIGHTS[2][1]
    assert len(warnings) == 1 and "DSA indexer" in warnings[0]


def test_k3_load_weights_without_indexer_tensors_does_not_warn(arch_modules, monkeypatch):
    warnings = _capture_kimi_warnings(arch_modules, monkeypatch)
    loaded = _install_with_loader(arch_modules)

    arch_modules.test_k3_model().model.load_weights(iter([_WEIGHTS[0], _WEIGHTS[2]]))

    assert [name for name, _ in loaded] == [_WEIGHTS[0][0], _WEIGHTS[2][0]]
    assert warnings == []


def test_standalone_kimi_linear_load_weights_gets_the_untouched_iterable(arch_modules, monkeypatch):
    warnings = _capture_kimi_warnings(arch_modules, monkeypatch)
    received = []

    def load_weights(self, weights):
        received.append(weights)
        return set()

    arch_modules.test_linear.KimiLinearModel.load_weights = load_weights
    arch_modules._patch_kimi_k3_arch()
    weights = iter(_WEIGHTS)

    arch_modules.test_linear.KimiLinearModel().load_weights(weights)

    assert received == [weights] and received[0] is weights
    assert list(weights) == _WEIGHTS
    assert warnings == []


def test_patching_twice_wraps_load_weights_once(arch_modules):
    _install_with_loader(arch_modules)
    wrapped = arch_modules.test_linear.KimiLinearModel.load_weights
    arch_modules._patch_kimi_k3_arch()

    assert arch_modules.test_linear.KimiLinearModel.load_weights is wrapped
    assert arch_modules.test_linear.KimiLinearModel._patched_skip_indexer


def test_kimi_moe_forward_flattens_only_for_k3_layers(arch_modules):
    _forward_wrapper(arch_modules)
    x = torch.zeros(2, 3, 4)

    assert arch_modules.test_k3_model().moe(x).dim() == 2
    assert arch_modules.test_linear.KimiMoE()(x).dim() == 3


def test_k31_shares_the_k3_quantization_config_hook(arch_modules):
    config = sys.modules["vllm.model_executor.models.config"]
    arch_modules._patch_kimi_k3_arch()
    arch_modules._patch_kimi_k3_arch()

    assert config.MODELS_CONFIG_MAP["KimiK31ForConditionalGeneration"] is config.KimiK3ForConditionalGenerationConfig


def test_linear_model_forward_wrapper_works_without_step(arch_modules):
    # vLLM ac7f3e11e: the original forward has no step parameter, so nothing may be passed on
    class NoStep:

        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
            return "hidden"

    arch_modules.test_linear.KimiLinearModel = NoStep
    arch_modules._patch_kimi_k3_arch()

    model = NoStep()
    model._hpu_kimi_k3 = True
    assert model.forward(torch.arange(2), torch.arange(2)) == "hidden"


def test_apply_attn_res_replacement_accepts_quant_key_none_and_rejects_a_quant_key(arch_modules):
    arch_modules._patch_kimi_attn_res()
    apply_attn_res = arch_modules.test_linear._apply_attn_res
    dim = 8
    prefix = torch.randn(3, dim)
    blocks = torch.randn(3, 2, dim)
    proj = types.SimpleNamespace(weight=torch.randn(1, dim))
    norm = types.SimpleNamespace(weight=torch.ones(dim), variance_epsilon=1e-6)
    args = (prefix, blocks, proj, norm, 2)

    baseline = apply_attn_res(*args)
    assert apply_attn_res(*args, quant_key=None).shape == baseline.shape
    with pytest.raises(NotImplementedError, match="quant_key"):
        apply_attn_res(*args, quant_key="fp8_dynamic_token_sym")


class _KimiK3MergedQKVGateLinear(torch.nn.Module):
    """Stands for vllm.model_executor.layers.linear.KimiK3MergedQKVGateLinear (28a5fba06+)."""


@pytest.fixture
def oot_mla(monkeypatch):
    """vllm_gaudi.attention.oot_mla imported against stubbed vllm / Habana modules."""

    class _Anything(torch.nn.Module):

        def __init__(self, *args, **kwargs):
            super().__init__()

    class PluggableLayer:

        @classmethod
        def register_oot(cls, name=None):
            return lambda klass: klass

    class MultiHeadLatentAttentionWrapper(torch.nn.Module):

        def forward(self, positions, hidden_states, llama_4_scaling=None):
            return "base_forward"

    class _Stub(types.ModuleType):

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return _Anything

    def stub(name, **attrs):
        mod = _Stub(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    stub("vllm", )
    stub("vllm.config", get_current_vllm_config=lambda: None)
    stub("vllm.model_executor")
    stub("vllm.model_executor.custom_op", PluggableLayer=PluggableLayer)
    stub("vllm.model_executor.layers")
    stub("vllm.model_executor.layers.attention")
    stub("vllm.model_executor.layers.mla", MultiHeadLatentAttentionWrapper=MultiHeadLatentAttentionWrapper)
    stub("vllm.model_executor.utils")
    stub("vllm.forward_context")
    stub("vllm.logger", init_logger=lambda name: types.SimpleNamespace(info_once=lambda *a, **k: None))
    stub("vllm.model_executor.layers.linear", KimiK3MergedQKVGateLinear=_KimiK3MergedQKVGateLinear)
    stub("vllm_gaudi.extension")
    stub("vllm_gaudi.extension.utils")
    stub("vllm_gaudi.extension.kernels")
    stub("vllm_gaudi.attention")
    stub("vllm_gaudi.attention.backends")
    stub("vllm_gaudi.attention.backends.hpu_attn")
    monkeypatch.delitem(sys.modules, "vllm_gaudi.attention.oot_mla", raising=False)
    import pathlib
    spec = importlib.util.spec_from_file_location(
        "vllm_gaudi_oot_mla_under_test",
        pathlib.Path(__file__).resolve().parents[2] / "vllm_gaudi" / "attention" / "oot_mla.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class MergedQKVGate(_KimiK3MergedQKVGateLinear):
    """A KimiK3MergedQKVGateLinear (the wrapper detects the fused gate with isinstance)."""

    def __init__(self, hidden, out):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(out, hidden))

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight), None


def _bare_wrapper(oot_mla, fused):
    hidden, q_lora, kv_lora, rope, heads, v_dim, nope = 8, 4, 6, 2, 2, 3, 5
    w = object.__new__(oot_mla.HPUMultiHeadLatentAttentionWrapper)
    torch.nn.Module.__init__(w)
    w.q_lora_rank, w.kv_lora_rank, w.qk_rope_head_dim = q_lora, kv_lora, rope
    w.num_heads, w.v_head_dim, w.qk_nope_head_dim = heads, v_dim, nope
    w.qk_head_dim = nope + rope
    out = q_lora + kv_lora + rope + (heads * v_dim if fused else 0)
    w.fused_qkv_a_proj = MergedQKVGate(hidden, out) if fused else torch.nn.Linear(hidden, out)
    w._qkv_gate_fused = fused
    w.q_a_layernorm = torch.nn.Identity()
    w.kv_a_layernorm = torch.nn.Identity()
    w.q_b_proj = lambda x: (torch.ones(x.shape[0], heads * (nope + rope)), None)
    w.rotary_emb = None
    seen = {}

    def mla_attn(q, kv_c, k_pe, output_shape):
        seen["output_shape"] = output_shape
        seen["k_pe_shape"] = tuple(k_pe.shape)
        return torch.ones(output_shape)

    w.mla_attn = mla_attn
    w.o_proj = lambda x: (x, None)
    return w, seen


def test_hpu_mla_wrapper_fused_gate_forward_applies_the_sigmoid_gate(oot_mla):
    wrapper, seen = _bare_wrapper(oot_mla, fused=True)
    hidden_states = torch.randn(5, 8)

    out = wrapper.forward(torch.arange(5), hidden_states)

    gate = wrapper.fused_qkv_a_proj(hidden_states)[0][:, -6:]
    assert seen["output_shape"] == (5, 6)
    assert seen["k_pe_shape"] == (5, 1, 2)
    torch.testing.assert_close(out, gate.sigmoid())


def test_hpu_mla_wrapper_without_fused_gate_uses_the_base_forward(oot_mla):
    wrapper, _ = _bare_wrapper(oot_mla, fused=False)

    assert wrapper.forward(torch.arange(2), torch.randn(2, 8)) == "base_forward"


def test_hpu_mla_wrapper_provides_the_28a5_model_hooks(oot_mla):
    wrapper, _ = _bare_wrapper(oot_mla, fused=True)

    assert wrapper.get_input_quant_key() is None
    assert wrapper.process_weights_after_loading() is None


def test_hpu_mla_wrapper_detects_the_fused_gate_by_class_not_by_name(oot_mla):
    assert oot_mla._KimiK3MergedQKVGateLinear is _KimiK3MergedQKVGateLinear
    assert isinstance(MergedQKVGate(8, 8), oot_mla._KimiK3MergedQKVGateLinear)
    assert not isinstance(torch.nn.Linear(8, 8), oot_mla._KimiK3MergedQKVGateLinear)


def _wrapper_ctor_args(fused_proj, **modules):
    mla_modules = types.SimpleNamespace(
        fused_qkv_a_proj=fused_proj,
        kv_a_proj_with_mqa=None,
        q_a_layernorm=None,
        q_b_proj=types.SimpleNamespace(),
        q_proj=None,
        kv_a_layernorm=None,
        kv_b_proj=None,
        rotary_emb=None,
        o_proj=None,
        indexer=None,
        indexer_rotary_emb=None,
        is_sparse=False,
        g_proj=None,
        topk_indices_buffer=None,
    )
    for key, value in modules.items():
        setattr(mla_modules, key, value)
    return dict(hidden_size=8,
                num_heads=2,
                scale=1.0,
                qk_nope_head_dim=5,
                qk_rope_head_dim=2,
                v_head_dim=3,
                q_lora_rank=4,
                kv_lora_rank=6,
                mla_modules=mla_modules,
                prefix="layers.0.self_attn")


@pytest.fixture
def ctor(oot_mla, monkeypatch):
    """Builds an HPU MLA wrapper with the vllm config / HPUMLAAttention stubbed; records debug_once calls."""
    logged = []
    monkeypatch.setattr(oot_mla, "logger", types.SimpleNamespace(debug_once=lambda *a, **k: logged.append(a)))
    monkeypatch.setattr(
        oot_mla, "get_current_vllm_config",
        lambda: types.SimpleNamespace(compilation_config=types.SimpleNamespace(static_forward_context={})))
    monkeypatch.setattr(oot_mla, "HPUMLAAttention", lambda **kwargs: object())

    def build(fused_proj, **modules):
        return oot_mla.HPUMultiHeadLatentAttentionWrapper(**_wrapper_ctor_args(fused_proj, **modules))

    build.logged = logged
    return build


def test_fused_gate_wrapper_logs_once_the_kimi_path_is_taken(ctor):
    wrapper = ctor(MergedQKVGate(8, 8))

    assert wrapper._qkv_gate_fused is True
    assert len(ctor.logged) == 1 and "fused QKV-gate" in ctor.logged[0][0]


def test_wrapper_without_fused_gate_logs_nothing(ctor):
    wrapper = ctor(torch.nn.Linear(8, 8))

    assert wrapper._qkv_gate_fused is False
    assert ctor.logged == []


@pytest.mark.parametrize(("modules", "message"), [
    ({
        "g_proj": object()
    }, "mutually exclusive"),
    ({
        "indexer": types.SimpleNamespace(topk_tokens=1)
    }, "Sparse MLA"),
    ({
        "is_sparse": True
    }, "Sparse MLA"),
    ({
        "skip_o_proj": True
    }, "skip_o_proj"),
])
def test_fused_gate_wrapper_rejects_unsupported_combinations_with_value_error(ctor, modules, message):
    with pytest.raises(ValueError, match=message):
        ctor(MergedQKVGate(8, 8), **modules)
    assert ctor.logged == []


def test_fused_gate_wrapper_rejects_dcp_query_replication(ctor):
    with pytest.raises(ValueError, match="DCP"):
        ctor(MergedQKVGate(8, 8), q_b_proj=types.SimpleNamespace(qrep_active=True))
