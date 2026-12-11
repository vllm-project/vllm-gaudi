# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
import os
import weakref

import pytest
import torch
import habana_frameworks.torch as htorch
from types import SimpleNamespace
from utils import get_data_path, create_row_parallel_linear, create_fused_moe
from unittest.mock import MagicMock
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
from vllm_gaudi.ops.hpu_compressed_tensors import (HPUCompressedTensorsLinearMethod, HPUCompressedTensorsW8A8Fp8,
                                                   HPUCompressedTensorsWNA16, HPUCompressedTensorsWNA16MoEMethod,
                                                   HPUCompressedTensorsW8A8Int8_BF16Fallback,
                                                   HPUCompressedTensorsW8A8Fp8MoEMethod)
from vllm_gaudi.utils import HPUCompileConfig
import vllm_gaudi.extension.ops as hpu_ext_ops
import vllm_gaudi.ops.hpu_compressed_tensors as hpu_ct
from vllm_gaudi.extension.ops import int4_moe_native_available, rebias_uint4b8_to_int4_
from vllm.model_executor.layers.quantization.utils.quant_utils import pack_quantized_values_into_int32
from vllm.scalar_type import scalar_types
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.config import get_current_vllm_config
from safetensors import safe_open


def test_compressed_tensors_linear_method_w8a8fp8_static_per_tensor(default_vllm_config: None, dist_init):
    """weight per-tensor, activation per-tensor
    """
    config = {
        'config_groups': {
            'group_0': {
                'input_activations': {
                    'block_structure': None,
                    'dynamic': False,
                    'group_size': None,
                    'num_bits': 8,
                    'observer': 'memoryless',
                    'observer_kwargs': {},
                    'strategy': 'tensor',
                    'symmetric': True,
                    'type': 'float'
                },
                'output_activations': None,
                'targets': ['Linear'],
                'weights': {
                    'block_structure': None,
                    'dynamic': False,
                    'group_size': None,
                    'num_bits': 8,
                    'observer': 'minmax',
                    'observer_kwargs': {},
                    'strategy': 'tensor',
                    'symmetric': True,
                    'type': 'float'
                }
            }
        },
        'format': 'float-quantized',
        'global_compression_ratio': 1.239290831149584,
        'ignore': [],
        'kv_cache_scheme': None,
        'quant_method': 'compressed-tensors',
        'quantization_status': 'compressed'
    }
    oot_quant_config = CompressedTensorsConfig.from_config(config)

    # Prepare linear layer with oot CompressedTensorsLinearMethod
    # with HPUCompressedTensorsW8A8Fp8 scheme
    oot_op = create_row_parallel_linear(input_size=2048, output_size=8, quant_config=oot_quant_config).to("hpu")
    assert isinstance(oot_op.quant_method, HPUCompressedTensorsLinearMethod)
    assert isinstance(oot_op.scheme, HPUCompressedTensorsW8A8Fp8)

    # Weight and weight_scale_inv were extracted from first o_proj layer of Intel/Qwen3-0.6B-FP8-Test-Only
    # which is RowParallelLinear
    # (with adjusted shapes, to make tensors smaller)
    with safe_open(get_data_path("data/compressed_tensors/linear_w8a8fp8_static_per_tensor.safetensors"),
                   framework="pt",
                   device="hpu") as f:
        oot_op.weight.copy_(f.get_tensor("weight"))
        oot_op.weight_scale.copy_(f.get_tensor("weight_scale"))
        oot_op.input_scale.copy_(f.get_tensor("input_scale"))

    oot_op.quant_method.process_weights_after_loading(oot_op)
    """
    if not htorch.utils.internal.is_lazy():
        compile_config = HPUCompileConfig()
        oot_op = torch.compile(oot_op, **compile_config.get_compile_args())
    """

    # Input and expected output
    # Output tensor holds data that was returned by cuda impl of CompressedTensorsLinearMethod for given input
    # (CompressedTensorsLinearMethod was triggered offline with the same input as below to get the ref_output)
    with safe_open(get_data_path("data/compressed_tensors/linear_w8a8fp8_static_per_tensor.safetensors"),
                   framework="pt",
                   device="hpu") as f:
        input = f.get_tensor("input")
        ref_output = f.get_tensor("ref_output")

    # Execute layer
    out = oot_op(input)

    # Check correctness
    torch.testing.assert_close(ref_output, out, atol=1e-3, rtol=1e-3)


def test_compressed_tensors_linear_method_w8a8fp8_static_per_channel(default_vllm_config: None, dist_init):
    """weight per-channel, activation per-tensor
    """
    config = {
        'config_groups': {
            'group_0': {
                'input_activations': {
                    'block_structure': None,
                    'dynamic': False,
                    'group_size': None,
                    'num_bits': 8,
                    'observer': 'memoryless',
                    'observer_kwargs': {},
                    'strategy': 'tensor',
                    'symmetric': True,
                    'type': 'float'
                },
                'output_activations': None,
                'targets': ['Linear'],
                'weights': {
                    'block_structure': None,
                    'dynamic': False,
                    'group_size': None,
                    'num_bits': 8,
                    'observer': 'minmax',
                    'observer_kwargs': {},
                    'strategy': 'channel',
                    'symmetric': True,
                    'type': 'float'
                }
            }
        },
        'format': 'float-quantized',
        'global_compression_ratio': 1.239290831149584,
        'ignore': [],
        'kv_cache_scheme': None,
        'quant_method': 'compressed-tensors',
        'quantization_status': 'compressed'
    }
    oot_quant_config = CompressedTensorsConfig.from_config(config)

    # Prepare linear layer with oot CompressedTensorsLinearMethod
    # with HPUCompressedTensorsW8A8Fp8 scheme
    oot_op = create_row_parallel_linear(input_size=2048, output_size=8, quant_config=oot_quant_config).to("hpu")
    assert isinstance(oot_op.quant_method, HPUCompressedTensorsLinearMethod)
    assert isinstance(oot_op.scheme, HPUCompressedTensorsW8A8Fp8)

    # Weight and weight_scale_inv were extracted from first o_proj layer of Intel/Qwen3-0.6B-FP8-Static-Test-Only
    # which is RowParallelLinear
    # (with adjusted shapes, to make tensors smaller)
    with safe_open(get_data_path("data/compressed_tensors/linear_w8a8fp8_static_per_channel.safetensors"),
                   framework="pt",
                   device="hpu") as f:
        oot_op.weight.copy_(f.get_tensor("weight"))
        oot_op.weight_scale.copy_(f.get_tensor("weight_scale"))
        oot_op.input_scale.copy_(f.get_tensor("input_scale"))

    oot_op.quant_method.process_weights_after_loading(oot_op)
    """
    if not htorch.utils.internal.is_lazy():
        compile_config = HPUCompileConfig()
        oot_op = torch.compile(oot_op, **compile_config.get_compile_args())
    """

    # Input and expected output
    # Output tensor holds data that was returned by cuda impl of CompressedTensorsLinearMethod for given input
    # (CompressedTensorsLinearMethod was triggered offline with the same input as below to get the ref_output)
    with safe_open(get_data_path("data/compressed_tensors/linear_w8a8fp8_static_per_channel.safetensors"),
                   framework="pt",
                   device="hpu") as f:
        input = f.get_tensor("input")
        ref_output = f.get_tensor("ref_output")

    # Execute layer
    out = oot_op(input)

    # Check correctness
    torch.testing.assert_close(ref_output, out, atol=1e-3, rtol=1e-3)


def test_compressed_tensors_linear_method_w8a8fp8(default_vllm_config: None, dist_init):
    config = {
        'config_groups': {
            'group_0': {
                'input_activations': {
                    'block_structure': None,
                    'dynamic': True,
                    'group_size': None,
                    'num_bits': 8,
                    'observer': 'memoryless',
                    'observer_kwargs': {},
                    'strategy': 'token',
                    'symmetric': True,
                    'type': 'float'
                },
                'output_activations': None,
                'targets': ['Linear'],
                'weights': {
                    'block_structure': None,
                    'dynamic': False,
                    'group_size': None,
                    'num_bits': 8,
                    'observer': 'minmax',
                    'observer_kwargs': {},
                    'strategy': 'channel',
                    'symmetric': True,
                    'type': 'float'
                }
            }
        },
        'format': 'naive-quantized',
        'global_compression_ratio': 1.239290831149584,
        'ignore': [],
        'kv_cache_scheme': None,
        'quant_method': 'compressed-tensors',
        'quantization_status': 'frozen'
    }
    oot_quant_config = CompressedTensorsConfig.from_config(config)

    # Prepare linear layer with oot CompressedTensorsLinearMethod
    # with HPUCompressedTensorsW8A8Fp8 scheme
    oot_op = create_row_parallel_linear(input_size=256, output_size=256, quant_config=oot_quant_config).to("hpu")
    assert isinstance(oot_op.quant_method, HPUCompressedTensorsLinearMethod)
    assert isinstance(oot_op.scheme, HPUCompressedTensorsW8A8Fp8)

    # Weight and weight_scale_inv were extracted from first RowParallelLinear
    # layer of RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic
    # (with adjusted shapes, to make tensors smaller)
    with safe_open(get_data_path("data/compressed_tensors/linear_w8a8fp8.safetensors"), framework="pt",
                   device="hpu") as f:
        oot_op.weight.copy_(f.get_tensor("weight"))
        oot_op.weight_scale.copy_(f.get_tensor("weight_scale"))
    oot_op.quant_method.process_weights_after_loading(oot_op)

    if not htorch.utils.internal.is_lazy():
        compile_config = HPUCompileConfig()
        oot_op = torch.compile(oot_op, **compile_config.get_compile_args())

    # Input and expected output
    # Output tensor holds data that was returned by cuda impl of CompressedTensorsLinearMethod for given input
    # (CompressedTensorsLinearMethod was triggered offline with the same input as below to get the ref_output)
    with safe_open(get_data_path("data/compressed_tensors/linear_w8a8fp8.safetensors"), framework="pt",
                   device="hpu") as f:
        input = f.get_tensor("input")
        ref_output = f.get_tensor("ref_output")

    # Execute layer
    out = oot_op(input)

    # Check correctness
    torch.testing.assert_close(ref_output, out, atol=1e-3, rtol=1e-3)


def test_compressed_tensors_linear_method_wna16(default_vllm_config: None, dist_init):
    config = {
        'config_groups': {
            'group_0': {
                'input_activations': None,
                'output_activations': None,
                'targets': ['Linear'],
                'weights': {
                    'actorder': 'weight',
                    'block_structure': None,
                    'dynamic': False,
                    'group_size': 128,
                    'num_bits': 4,
                    'observer': 'minmax',
                    'observer_kwargs': {},
                    'strategy': 'group',
                    'symmetric': False,
                    'type': 'int'
                }
            }
        },
        'format': 'pack-quantized',
        'global_compression_ratio': None,
        'ignore': [],
        'kv_cache_scheme': None,
        'quant_method': 'compressed-tensors',
        'quantization_status': 'compressed'
    }
    oot_quant_config = CompressedTensorsConfig.from_config(config)

    # Prepare linear layer with oot CompressedTensorsLinearMethod
    # with HPUCompressedTensorsWNA16 scheme
    oot_op = create_row_parallel_linear(input_size=256, output_size=256, quant_config=oot_quant_config).to("hpu")
    assert isinstance(oot_op.quant_method, HPUCompressedTensorsLinearMethod)
    assert isinstance(oot_op.scheme, HPUCompressedTensorsWNA16)

    # Weights were extracted from first RowParallelLinear layer of RedHatAI/Qwen3-8B-quantized.w4a16
    # (with adjusted shapes, to make tensors smaller)
    with safe_open(get_data_path("data/compressed_tensors/linear_wna16.safetensors"), framework="pt",
                   device="hpu") as f:
        oot_op.weight_packed.copy_(f.get_tensor("weight_packed"))
        oot_op.weight_scale.copy_(f.get_tensor("weight_scale"))
        oot_op.weight_zero_point.copy_(f.get_tensor("weight_zero_point"))
        oot_op.weight_shape.data = torch.tensor([256, 256], device='hpu:0')
    oot_op.quant_method.process_weights_after_loading(oot_op)

    if not htorch.utils.internal.is_lazy():
        compile_config = HPUCompileConfig()
        oot_op = torch.compile(oot_op, **compile_config.get_compile_args())

    # Input and expected output
    # Output tensor holds data that was returned by cuda impl of CompressedTensorsLinearMethod for given input
    # (CompressedTensorsLinearMethod was triggered offline with the same input as below to get the ref_output)
    with safe_open(get_data_path("data/compressed_tensors/linear_wna16.safetensors"), framework="pt",
                   device="hpu") as f:
        input = f.get_tensor("input")
        ref_output = f.get_tensor("ref_output")

    # Execute layer
    out = oot_op(input)

    # Check correctness
    torch.testing.assert_close(ref_output, out, atol=1e-3, rtol=1e-3)


def _wna16_moe_quant_config(actorder=None):
    """compressed-tensors config of a symmetric, group-128 w4a16 MoE checkpoint."""
    return CompressedTensorsConfig.from_config({
        'config_groups': {
            'group_0': {
                'input_activations': None,
                'output_activations': None,
                'targets': ['Linear'],
                'weights': {
                    'actorder': actorder,
                    'block_structure': None,
                    'dynamic': False,
                    'group_size': 128,
                    'num_bits': 4,
                    'observer': 'minmax',
                    'observer_kwargs': {},
                    'strategy': 'group',
                    'symmetric': True,
                    'type': 'int'
                }
            }
        },
        'format': 'pack-quantized',
        'global_compression_ratio': None,
        'ignore': [],
        'kv_cache_scheme': None,
        'quant_method': 'compressed-tensors',
        'quantization_status': 'compressed'
    })


def _load_moe_wna16_reference_weights(experts):
    # Weights were extracted from first FusedMoE layer of RedHatAI/Qwen3-30B-A3B-quantized.w4a16
    # (with adjusted shapes, to make tensors smaller)
    with safe_open(get_data_path("data/compressed_tensors/moe_wna16.safetensors"), framework="pt", device="hpu") as f:
        w2_weight_packed = f.get_tensor("w2_weight_packed")
        w2_weight_packed = torch.swapaxes(w2_weight_packed, 0, 1).repeat(128, 1, 1)
        experts.w2_weight_packed.copy_(w2_weight_packed)

        w13_weight_packed = f.get_tensor("w13_weight_packed")
        w13_weight_packed = torch.swapaxes(w13_weight_packed, 0, 1).repeat(128, 1, 1)
        experts.w13_weight_packed.copy_(w13_weight_packed)

        w2_weight_scale = f.get_tensor("w2_weight_scale")
        w2_weight_scale = torch.swapaxes(w2_weight_scale, 0, 1).repeat(128, 1, 1)
        experts.w2_weight_scale.copy_(w2_weight_scale)

        w13_weight_scale = f.get_tensor("w13_weight_scale")
        w13_weight_scale = torch.swapaxes(w13_weight_scale, 0, 1).repeat(128, 1, 1)
        experts.w13_weight_scale.copy_(w13_weight_scale)

        w2_weight_shape = torch.tensor([512, 256], dtype=torch.bfloat16, device="hpu")
        experts.w2_weight_shape.copy_(w2_weight_shape.repeat(128, 1))

        w13_weight_shape = torch.tensor([256, 512], dtype=torch.bfloat16, device="hpu")
        experts.w13_weight_shape.copy_(w13_weight_shape.repeat(128, 1))


def _load_moe_wna16_reference_io():
    # Output tensor holds data that was returned by cuda impl of CompressedTensorsWNA16MarlinMoEMethod for given input
    # (CompressedTensorsWNA16MarlinMoEMethod was triggered offline with the same input as below to get the ref_output)
    with safe_open(get_data_path("data/compressed_tensors/moe_wna16.safetensors"), framework="pt", device="hpu") as f:
        return f.get_tensor("hidden_states"), f.get_tensor("router_logits"), f.get_tensor("ref_output")


def _run_fused_moe(oot_op, hidden_states, router_logits):
    if not htorch.utils.internal.is_lazy():
        compile_config = HPUCompileConfig()
        oot_op = torch.compile(oot_op, **compile_config.get_compile_args())
    ctx = ForwardContext(
        no_compile_layers={oot_op.layer_name: oot_op},
        attn_metadata={},
        slot_mapping={},
    )
    with override_forward_context(ctx):
        return oot_op.forward(hidden_states, router_logits)


def _dequant_uint4b8(codes, scales, group_size):
    """[E, out, in] uint4b8 codes (value + 8) and [E, out, in / group] scales -> float32 weights."""
    return (codes.float() - 8) * scales.float().repeat_interleave(group_size, dim=-1)


def test_compressed_tensors_wna16_moe_method(default_vllm_config: None, dist_init):
    # Prepare FusedMoE layer with oot HPUCompressedTensorsWNA16MoEMethod
    oot_op = create_fused_moe(_wna16_moe_quant_config(actorder='weight')).to("hpu")
    assert isinstance(oot_op.routed_experts.quant_method, HPUCompressedTensorsWNA16MoEMethod)

    _load_moe_wna16_reference_weights(oot_op.routed_experts)
    oot_op.routed_experts.quant_method.process_weights_after_loading(oot_op.routed_experts)

    hidden_states, router_logits, ref_output = _load_moe_wna16_reference_io()
    out = _run_fused_moe(oot_op, hidden_states, router_logits)

    # Check correctness
    torch.testing.assert_close(ref_output, out, atol=1e-4, rtol=1e-4)


def test_compressed_tensors_wna16_moe_method_native_int4(default_vllm_config: None, dist_init, monkeypatch):
    """The native int4 kernel reproduces the dequant-path reference, and the dequant path then refuses to run."""
    if not int4_moe_native_available():
        pytest.skip("this Habana PyTorch bridge has no mixture_of_experts.int4_fused_weights")
    monkeypatch.setattr(hpu_ct, "get_config", lambda: SimpleNamespace(wna16_native_int4_moe=True))

    oot_op = create_fused_moe(_wna16_moe_quant_config(actorder='weight')).to("hpu")
    experts = oot_op.routed_experts
    _load_moe_wna16_reference_weights(experts)
    experts.quant_method.process_weights_after_loading(experts)
    assert experts.moe_op.native_int4
    assert experts.moe_op.codes_signed

    hidden_states, router_logits, ref_output = _load_moe_wna16_reference_io()
    out = _run_fused_moe(oot_op, hidden_states, router_logits)
    # Same tolerance as the dequant path (measured max abs diff 3e-5).
    torch.testing.assert_close(ref_output, out, atol=1e-4, rtol=1e-4)

    # The codes are signed nibbles now: convert_from_uint4 would decode them wrongly.
    experts.moe_op.native_int4 = False
    topk_ids = torch.zeros(hidden_states.shape[0], 8, dtype=torch.int64, device="hpu")
    topk_weights = torch.full((hidden_states.shape[0], 8), 1 / 8, dtype=torch.bfloat16, device="hpu")
    with pytest.raises(RuntimeError, match="rebiased"):
        experts.moe_op(hidden_states, topk_ids, topk_weights, permuted_weights=False, activation="silu")


def _run_load_model_with_drafter(drafter_model, monkeypatch):
    """Run the real HPUModelRunner.load_model on a stub runner; return its drafter's model.

    No INC, load device "cpu". get_model returns an empty target, the drafter's
    load_model installs drafter_model as built on the host, and the
    model-specific patches and the HPU graph wrapping are stubbed out, so only
    load_model's own drafter branch moves drafter_model to HPU.
    """
    import vllm_gaudi.v1.worker.hpu_model_runner as hpu_runner

    target = torch.nn.Module()
    target.model = torch.nn.Module()

    class _Drafter:

        def load_model(self, target_model):
            assert target_model is target.model
            self.model = drafter_model

    monkeypatch.setattr(hpu_runner, "get_model", lambda **kwargs: target)
    monkeypatch.setattr(hpu_runner, "apply_model_specific_patches", lambda model_runner: None)
    monkeypatch.setattr(hpu_runner, "_maybe_wrap_in_hpu_graph", lambda model, **kwargs: model)
    runner = MagicMock(spec=hpu_runner.HPUModelRunner)
    runner._is_quant_with_inc.return_value = False
    runner.model_config = SimpleNamespace(model="stub-target", quantization=None)
    runner.vllm_config = SimpleNamespace(load_config=SimpleNamespace(device="cpu"))
    runner.lora_config = None
    runner.is_pooling_model = False
    runner.use_aux_hidden_state_outputs = False
    runner.drafter = _Drafter()
    hpu_runner.HPUModelRunner.load_model(runner)
    return runner.drafter.model


@pytest.mark.parametrize("runner_path", ["inc", "drafter"])
@pytest.mark.parametrize("native_int4", [False, True], ids=["dequant", "native_int4"])
def test_compressed_tensors_wna16_moe_method_cpu_first_migration(default_vllm_config: None, dist_init, monkeypatch,
                                                                 native_int4, runner_path):
    """A CPU-first (or INC) load keeps a single device copy of the WNA16 expert weights.

    Processes the weights on the host, then moves the layer to HPU the way the
    model runner does: on the INC path by replaying model.to("hpu"),
    _rebind_moe_expert_weights and the _move_remaining_tensors_to_device sweep,
    as the drafter through the real HPUModelRunner.load_model, whose drafter
    branch has no sweep. Every per-expert view, zero point and _cached_int4
    entry must alias the moved Parameters (one storage each) instead of being
    copied to the device separately or left on the host, and the layer must
    still reproduce the reference output.
    """
    from vllm_gaudi.v1.worker.hpu_model_runner import (_model_has_moe_experts, _move_remaining_tensors_to_device,
                                                       _rebind_moe_expert_weights)
    if native_int4 and not int4_moe_native_available():
        pytest.skip("this Habana PyTorch bridge has no mixture_of_experts.int4_fused_weights")
    monkeypatch.setattr(hpu_ct, "get_config", lambda: SimpleNamespace(wna16_native_int4_moe=native_int4))

    def storage(t):
        try:
            return t.untyped_storage().data_ptr()
        except Exception:
            return t.data_ptr()

    oot_op = create_fused_moe(_wna16_moe_quant_config(actorder='weight'))  # stays on the host
    experts = oot_op.routed_experts
    _load_moe_wna16_reference_weights(experts)
    experts.quant_method.process_weights_after_loading(experts)
    assert experts.w13_weight_packed.device.type == "cpu"
    assert experts.moe_op.native_int4 is native_int4
    assert _model_has_moe_experts(oot_op)

    if runner_path == "inc":
        oot_op = oot_op.to("hpu")
        _rebind_moe_expert_weights(oot_op)
        _move_remaining_tensors_to_device(oot_op, "hpu")
    else:
        assert _run_load_model_with_drafter(oot_op, monkeypatch) is oot_op

    op = experts.moe_op
    for weights, packed, scale, zero_point in ((op.w13_list, experts.w13_weight_packed, experts.w13_weight_scale,
                                                experts.w13_zero_point),
                                               (op.w2_list, experts.w2_weight_packed, experts.w2_weight_scale,
                                                experts.w2_zero_point)):
        assert packed.device.type == "hpu"
        for m in weights:
            assert storage(m.weight_packed) == storage(packed)
            assert storage(m.weight_scale) == storage(scale)
            assert storage(m.zero_point) == storage(zero_point)
    if native_int4:
        w13_p, w2_p, w13_s, w2_s = op._cached_int4
        assert {storage(t) for t in w13_p} == {storage(experts.w13_weight_packed)}
        assert {storage(t) for t in w2_p} == {storage(experts.w2_weight_packed)}
        assert {storage(t) for t in w13_s} == {storage(experts.w13_weight_scale)}
        assert {storage(t) for t in w2_s} == {storage(experts.w2_weight_scale)}

    hidden_states, router_logits, ref_output = _load_moe_wna16_reference_io()
    out = _run_fused_moe(oot_op, hidden_states, router_logits)
    torch.testing.assert_close(ref_output, out, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", ["cpu", "hpu"])
def test_wna16_rebias_uint4b8_to_int4(device):
    """uint4b8 codes (value + 8) become the two's-complement nibbles int4_fused_weights reads.

    Runs on both devices the load can rebias on (a CPU-first load does it on the host).
    """
    values = torch.arange(-8, 8, dtype=torch.int32).repeat(2, 1)  # every int4 value
    packed = pack_quantized_values_into_int32(values + 8, scalar_types.uint4b8, packed_dim=1).to(device)
    original = packed.clone()

    rebias_uint4b8_to_int4_(packed)
    codes = packed.cpu()
    nibbles = torch.stack([(codes >> (4 * i)) & 0xF for i in range(8)], dim=-1).reshape(values.shape)
    torch.testing.assert_close(torch.where(nibbles >= 8, nibbles - 16, nibbles), values)

    rebias_uint4b8_to_int4_(packed)  # self-inverse
    torch.testing.assert_close(packed, original)


@pytest.mark.parametrize(
    "gemm, wscale, mode, expected",
    [
        (None, "0.00390625", None, None),  # FP8 path off: the graph compiler ignores the constant scale
        ("0", "0.00390625", None, None),
        ("1", None, None, "layer"),  # default: one w per layer, computed at load
        ("1", None, "model", "model"),
        ("1", None, "Off", None),  # per-expert weight scales in the graph
        ("1", "0", None, None),  # w <= 0 turns the constant scale off in the graph compiler too
        ("1", "0.00390625", "model", 2.0**-8),  # set by hand: wins over the mode
        ("true", "0.25", None, 0.25),
    ])
def test_int4_moe_fp8_weight_scale_mode(monkeypatch, gemm, wscale, mode, expected):
    """The load reads the W4A8 flags the way the graph compiler does, and picks how w is chosen."""
    monkeypatch.setattr(hpu_ext_ops, "_AUTO_WSCALE_EXPORTED", None)
    for name, value in (("PT_HPU_MOE_INT4_FP8_GEMM", gemm), ("PT_HPU_MOE_INT4_FP8_WSCALE", wscale),
                        ("VLLM_HPU_INT4_FP8_WSCALE_MODE", mode)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert hpu_ext_ops.int4_moe_fp8_weight_scale_mode() == expected


@pytest.mark.parametrize("wscale, mode, match", [("0.003", None, "power of two"), (None, "per_expert", "expected")])
def test_int4_moe_fp8_weight_scale_mode_rejects(monkeypatch, wscale, mode, match):
    """Only a power of two divides the bf16 group scales exactly; unknown modes are refused."""
    monkeypatch.setattr(hpu_ext_ops, "_AUTO_WSCALE_EXPORTED", None)
    monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_GEMM", "1")
    for name, value in (("PT_HPU_MOE_INT4_FP8_WSCALE", wscale), ("VLLM_HPU_INT4_FP8_WSCALE_MODE", mode)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=match):
        hpu_ext_ops.int4_moe_fp8_weight_scale_mode()


def test_int4_moe_fp8_weight_scale_mode_ignores_own_export(monkeypatch):
    """The w vllm-gaudi exported for the graph compiler is not mistaken for a hand-set value."""
    monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_GEMM", "1")
    monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_WSCALE", repr(2.0**-9))
    monkeypatch.delenv("VLLM_HPU_INT4_FP8_WSCALE_MODE", raising=False)
    monkeypatch.setattr(hpu_ext_ops, "_AUTO_WSCALE_EXPORTED", 2.0**-9)
    assert hpu_ext_ops.int4_moe_fp8_weight_scale_mode() == "layer"


@pytest.mark.parametrize(
    "amax, expected",
    [
        (0.0884, 2.0**-9),  # 8 * 0.0884 / 448 = 0.00158 -> 2^-9
        (448 / 8 * 2.0**-9, 2.0**-9),  # exactly at the limit: the largest value is 448
        (448 / 8 * 2.0**-9 * 1.001, 2.0**-8),
        (0.003, 2.0**-14),
    ])
def test_int4_moe_fp8_weight_scale_for(amax, expected):
    """w is the smallest power of two that keeps 8 * amax / w within FP8."""
    w = hpu_ext_ops.int4_moe_fp8_weight_scale_for(amax)
    assert w == expected
    assert 8 * amax / w <= 448 < 8 * amax / (w / 2)


@pytest.mark.parametrize("amax", [0.0, float("inf"), float("nan")])
def test_int4_moe_fp8_weight_scale_for_rejects(amax):
    with pytest.raises(ValueError, match="finite positive"):
        hpu_ext_ops.int4_moe_fp8_weight_scale_for(amax)


def test_int4_moe_check_fp8_weight_scale():
    """A w under which the largest dequantized weight exceeds 448 is refused, with the safe value in the message."""
    hpu_ext_ops.int4_moe_check_fp8_weight_scale(0.0884, 2.0**-8, "test")  # 181 of 448
    with pytest.raises(ValueError, match=r"saturates FP8.*smallest safe power of two is 0\.00195312"):
        hpu_ext_ops.int4_moe_check_fp8_weight_scale(0.0884, 2.0**-10, "test")  # 724


def _int4_fp8_moe_layer(monkeypatch, hw="gaudi3", fresh=False):
    """A WNA16 MoE layer with reference weights, before process_weights_after_loading."""
    if not int4_moe_native_available():
        pytest.skip("this Habana PyTorch bridge has no mixture_of_experts.int4_fused_weights")
    monkeypatch.setattr(hpu_ct, "get_config", lambda: SimpleNamespace(wna16_native_int4_moe=True, hw=hw))
    monkeypatch.setattr(hpu_ext_ops, "_AUTO_WSCALE_EXPORTED", None)
    monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_GEMM", "1")
    monkeypatch.delenv("PT_HPU_MOE_INT4_FP8_WSCALE", raising=False)  # restored after the test, also if exported
    if fresh:
        # A second MoE layer in the same test: vLLM registers each under its (empty) name.
        get_current_vllm_config().compilation_config.static_forward_context.clear()
    oot_op = create_fused_moe(_wna16_moe_quant_config(actorder='weight')).to("hpu")
    experts = oot_op.routed_experts
    _load_moe_wna16_reference_weights(experts)
    # process transposes the scales to [E, groups, out]
    w13 = experts.w13_weight_scale.data.transpose(1, 2).clone()
    w2 = experts.w2_weight_scale.data.transpose(1, 2).clone()
    amax = max(w13.abs().max().item(), w2.abs().max().item())
    return oot_op, experts, w13, w2, amax


@pytest.mark.parametrize("hw", ["gaudi3", "gaudi2"])
def test_compressed_tensors_wna16_moe_method_native_int4_fp8_weight_scale(default_vllm_config: None, dist_init,
                                                                          monkeypatch, hw):
    """With the W4A8 constant weight scale set, the load divides the group scales by it, and only on Gaudi3."""
    if not int4_moe_native_available():
        pytest.skip("this Habana PyTorch bridge has no mixture_of_experts.int4_fused_weights")
    monkeypatch.setattr(hpu_ct, "get_config", lambda: SimpleNamespace(wna16_native_int4_moe=True, hw=hw))
    monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_GEMM", "1")
    monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_WSCALE", "0.00390625")

    oot_op = create_fused_moe(_wna16_moe_quant_config(actorder='weight')).to("hpu")
    experts = oot_op.routed_experts
    _load_moe_wna16_reference_weights(experts)
    # process transposes the scales to [E, groups, out]; the division by 2^-8 is exact in bf16.
    expected_w13 = experts.w13_weight_scale.data.transpose(1, 2) * 256
    expected_w2 = experts.w2_weight_scale.data.transpose(1, 2) * 256
    if hw != "gaudi3":
        with pytest.raises(RuntimeError, match="Gaudi3 only"):
            experts.quant_method.process_weights_after_loading(experts)
        return
    experts.quant_method.process_weights_after_loading(experts)

    assert experts.moe_op.native_int4
    assert experts.moe_op.fp8_weight_scale == 2.0**-8
    torch.testing.assert_close(experts.w13_weight_scale.data, expected_w13, atol=0, rtol=0)
    torch.testing.assert_close(experts.w2_weight_scale.data, expected_w2, atol=0, rtol=0)
    # The per-expert views the op passes to the kernel see the divided scales too.
    torch.testing.assert_close(experts.moe_op.w13_list[0].weight_scale, expected_w13[0], atol=0, rtol=0)


@pytest.mark.parametrize("per_call", [True, False])
def test_compressed_tensors_wna16_moe_method_native_int4_fp8_weight_scale_layer(default_vllm_config: None, dist_init,
                                                                                monkeypatch, per_call):
    """Layer mode: w from this layer's scales, passed per call; without bridge support, one w for the model."""
    oot_op, experts, w13, w2, amax = _int4_fp8_moe_layer(monkeypatch)
    monkeypatch.delenv("VLLM_HPU_INT4_FP8_WSCALE_MODE", raising=False)
    monkeypatch.setattr(hpu_ct, "int4_moe_supports_fp8_weight_scale", lambda: per_call)
    monkeypatch.setattr(hpu_ext_ops, "int4_moe_supports_fp8_weight_scale", lambda: per_call)
    w = hpu_ext_ops.int4_moe_fp8_weight_scale_for(amax)
    experts.quant_method.process_weights_after_loading(experts)
    if per_call:
        assert experts.moe_op._int4_fp8_pending is None
    else:
        # Undivided until the model is loaded, then the same result through the model-wide path.
        assert experts.moe_op._int4_fp8_pending is not None and experts.moe_op.fp8_weight_scale == 0.0
        torch.testing.assert_close(experts.w13_weight_scale.data, w13, atol=0, rtol=0)
        assert hpu_ext_ops.finalize_int4_moe_fp8_weight_scale(oot_op) == w
        assert os.environ["PT_HPU_MOE_INT4_FP8_WSCALE"] == repr(w)
    assert experts.moe_op.fp8_weight_scale == w
    torch.testing.assert_close(experts.w13_weight_scale.data, w13 / w, atol=0, rtol=0)  # exact: w = 2^k
    torch.testing.assert_close(experts.w2_weight_scale.data, w2 / w, atol=0, rtol=0)
    torch.testing.assert_close(experts.moe_op.w13_list[0].weight_scale, (w13 / w)[0], atol=0, rtol=0)


def test_compressed_tensors_wna16_moe_method_native_int4_fp8_weight_scale_auto_refusal(
        default_vllm_config: None, dist_init, monkeypatch):
    """A computed w skips layers the FP8 path cannot run (scales untouched); only a hand-set w is refused."""
    oot_op, experts, w13, _, _ = _int4_fp8_moe_layer(monkeypatch, hw="gaudi2")
    monkeypatch.delenv("VLLM_HPU_INT4_FP8_WSCALE_MODE", raising=False)
    experts.quant_method.process_weights_after_loading(experts)
    assert experts.moe_op.fp8_weight_scale == 0.0 and experts.moe_op._int4_fp8_pending is None
    torch.testing.assert_close(experts.w13_weight_scale.data, w13, atol=0, rtol=0)


def _pending_wna16_op(amax, monkeypatch):
    op = hpu_ext_ops.VllmMixtureOfExpertsOpWNA16(2, 0, 1, native_int4=True)
    monkeypatch.setattr(op, "_cache_weight_lists", lambda: None)
    w13 = torch.full((2, 4, 8), amax / 2, dtype=torch.bfloat16)
    w13[0, 0, 0] = amax
    w2 = torch.full((2, 4, 8), amax / 4, dtype=torch.bfloat16)
    op._int4_fp8_pending = (amax, w13, w2)
    return op, (w13, w13.clone()), (w2, w2.clone())


@pytest.mark.parametrize("per_call", [True, False])
def test_finalize_int4_moe_fp8_weight_scale_model(monkeypatch, per_call):
    """Model mode: one w from the largest scale of all pending layers, every layer divided by it."""
    monkeypatch.setattr(hpu_ext_ops, "_AUTO_WSCALE_EXPORTED", None)
    monkeypatch.delenv("PT_HPU_MOE_INT4_FP8_WSCALE", raising=False)
    monkeypatch.setattr(hpu_ext_ops, "int4_moe_supports_fp8_weight_scale", lambda: per_call)
    (a, a13, a2), (b, b13, b2) = _pending_wna16_op(0.0884, monkeypatch), _pending_wna16_op(0.0039, monkeypatch)
    model = torch.nn.ModuleList([a, b])
    w = hpu_ext_ops.finalize_int4_moe_fp8_weight_scale(model)
    assert w == 2.0**-9  # set by the larger layer
    for op, s13, s2 in ((a, a13, a2), (b, b13, b2)):
        assert op.fp8_weight_scale == w and op._int4_fp8_pending is None
        for divided, before in (s13, s2):
            torch.testing.assert_close(divided, before / w, atol=0, rtol=0)  # in place, exact
    assert ("PT_HPU_MOE_INT4_FP8_WSCALE" in os.environ) != per_call
    assert hpu_ext_ops.finalize_int4_moe_fp8_weight_scale(model) is None  # nothing pending any more


def test_finalize_int4_moe_fp8_weight_scale_shares_exported(monkeypatch):
    """Without per-call support, a later model (a drafter) shares the exported w, and raises it when it needs more."""
    monkeypatch.setattr(hpu_ext_ops, "_AUTO_WSCALE_EXPORTED", None)
    monkeypatch.setattr(hpu_ext_ops, "_AUTO_WSCALE_EXPORTED_OPS", [])
    monkeypatch.setattr(hpu_ext_ops, "int4_moe_supports_fp8_weight_scale", lambda: False)
    monkeypatch.delenv("PT_HPU_MOE_INT4_FP8_WSCALE", raising=False)
    main, (m13, m13_0), _ = _pending_wna16_op(0.03, monkeypatch)  # 2^-10
    assert hpu_ext_ops.finalize_int4_moe_fp8_weight_scale(torch.nn.ModuleList([main])) == 2.0**-10
    small, _, _ = _pending_wna16_op(0.0039, monkeypatch)  # fits under 2^-10: reuses it
    assert hpu_ext_ops.finalize_int4_moe_fp8_weight_scale(torch.nn.ModuleList([small])) == 2.0**-10
    big, (b13, b13_0), _ = _pending_wna16_op(0.0586, monkeypatch)  # needs 2^-9: raises it for everyone
    assert hpu_ext_ops.finalize_int4_moe_fp8_weight_scale(torch.nn.ModuleList([big])) == 2.0**-9
    assert os.environ["PT_HPU_MOE_INT4_FP8_WSCALE"] == repr(2.0**-9)
    for op in (main, small, big):
        assert op.fp8_weight_scale == 2.0**-9
    torch.testing.assert_close(m13, m13_0 / 2.0**-9, atol=0, rtol=0)  # rescaled exactly, as if divided by 2^-9
    torch.testing.assert_close(b13, b13_0 / 2.0**-9, atol=0, rtol=0)


def _packed_parts(experts, name):
    """Split a packed [E, K + 4 * G, N / 8] weight into its code rows and its scales as [E, G, N] bf16."""
    packed = getattr(experts, f"{name}_weight_packed").data
    scale = getattr(experts, f"{name}_weight_scale").data
    e, g, n = scale.shape
    k = packed.shape[1] - 4 * g
    tail = packed[:, k:, :].cpu().contiguous().view(torch.bfloat16).reshape(e, g, n)
    return packed[:, :k, :], tail


@pytest.mark.parametrize("per_call", [True, False])
def test_compressed_tensors_wna16_moe_method_packed_scales(default_vllm_config: None, dist_init, monkeypatch, per_call):
    """PT_HPU_MOE_INT4_FP8_PACKED_SCALES: the divided scales follow the codes in one tensor per expert, once w is final.
    """
    monkeypatch.delenv("VLLM_HPU_INT4_FP8_WSCALE_MODE", raising=False)
    monkeypatch.setattr(hpu_ct, "int4_moe_supports_fp8_weight_scale", lambda: per_call)
    monkeypatch.setattr(hpu_ext_ops, "int4_moe_supports_fp8_weight_scale", lambda: per_call)
    monkeypatch.setattr(hpu_ext_ops, "_AUTO_WSCALE_EXPORTED_OPS", [])
    # Reference: the same layer without packing.
    monkeypatch.delenv("PT_HPU_MOE_INT4_FP8_PACKED_SCALES", raising=False)
    ref_op, ref, _, _, _ = _int4_fp8_moe_layer(monkeypatch)
    ref.quant_method.process_weights_after_loading(ref)
    hpu_ext_ops.finalize_int4_moe_fp8_weight_scale(ref_op)
    monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_PACKED_SCALES", "1")
    oot_op, experts, _, _, _ = _int4_fp8_moe_layer(monkeypatch, fresh=True)
    # Code rows after the load-time repack ([E, K, N / 8]), as in the reference layer.
    k13, k2 = ref.w13_weight_packed.shape[1], ref.w2_weight_packed.shape[1]
    experts.quant_method.process_weights_after_loading(experts)
    if not per_call:
        # Model mode: packed only after finalize divided the scales.
        assert experts.w13_weight_packed.shape[1] == k13
        hpu_ext_ops.finalize_int4_moe_fp8_weight_scale(oot_op)
    assert experts.moe_op.fp8_weight_scale == ref.moe_op.fp8_weight_scale > 0
    for name, k in (("w13", k13), ("w2", k2)):
        codes, tail = _packed_parts(experts, name)
        assert codes.shape[1] == k
        torch.testing.assert_close(codes, getattr(ref, f"{name}_weight_packed").data, atol=0, rtol=0)
        torch.testing.assert_close(tail, getattr(ref, f"{name}_weight_scale").data.cpu(), atol=0, rtol=0)
    # The per-expert views the op hands to the kernel are the packed rows.
    assert experts.moe_op.w13_list[0].weight_packed.shape[0] == experts.w13_weight_packed.shape[1]
    assert experts.moe_op._cached_int4[0][0].data_ptr() == experts.w13_weight_packed.data[0].data_ptr()


def test_finalize_int4_moe_fp8_weight_scale_raise_refreshes_packed(default_vllm_config: None, dist_init, monkeypatch):
    """A later model that raises the shared w rescales the scales already packed, too."""
    monkeypatch.setattr(hpu_ext_ops, "_AUTO_WSCALE_EXPORTED_OPS", [])
    monkeypatch.setattr(hpu_ct, "int4_moe_supports_fp8_weight_scale", lambda: False)
    monkeypatch.setattr(hpu_ext_ops, "int4_moe_supports_fp8_weight_scale", lambda: False)
    monkeypatch.setenv("VLLM_HPU_INT4_FP8_WSCALE_MODE", "model")
    monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_PACKED_SCALES", "1")
    oot_op, experts, _, _, amax = _int4_fp8_moe_layer(monkeypatch)
    experts.quant_method.process_weights_after_loading(experts)
    w = hpu_ext_ops.finalize_int4_moe_fp8_weight_scale(oot_op)
    big, _, _ = _pending_wna16_op(amax * 4, monkeypatch)  # a drafter that needs a 4x larger w
    assert hpu_ext_ops.finalize_int4_moe_fp8_weight_scale(torch.nn.ModuleList([big])) == 4 * w
    assert experts.moe_op.fp8_weight_scale == 4 * w
    for name in ("w13", "w2"):
        _, tail = _packed_parts(experts, name)
        torch.testing.assert_close(tail, getattr(experts, f"{name}_weight_scale").data.cpu(), atol=0, rtol=0)


class _PackableLayer(torch.nn.Module):
    """w13/w2 codes [E, K, N / 8] int32 and scales [E, K / 128, N] bf16, as after the load-time repack."""

    def __init__(self, n13, n2, k13=512, k2=256, group=128, experts=2):
        super().__init__()
        for name, k, n in (("w13", k13, n13), ("w2", k2, n2)):
            codes = torch.randint(-2**31, 2**31 - 1, (experts, k, n // 8), dtype=torch.int32)
            setattr(self, f"{name}_weight_packed", torch.nn.Parameter(codes, requires_grad=False))
            scale = (torch.rand(experts, k // group, n) + 0.5).to(torch.bfloat16)
            setattr(self, f"{name}_weight_scale", torch.nn.Parameter(scale, requires_grad=False))


class _Records(logging.Handler):

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.mark.parametrize(
    "n13, n2, align, packed",
    [
        (256, 512, None, False),  # non-gated w1 at I = 256 (create_fused_moe sizes): the failing shape
        (512, 512, None, True),  # gated w13 (2I) at I = 256
        (768, 512, None, False),  # N % 256 == 0 is not enough for the *_hf8_packed ISA
        (512, 768, None, False),  # w2 alone keeps the whole layer plain too
        (1024, 512, "512", True),
        (256, 512, "128", True),  # tpc_kernels with the *_hf8_packedq ISAs
        (640, 896, "128", True),
        (192, 512, "128", False),
    ])
def test_wna16_packed_scales_n_align(monkeypatch, n13, n2, align, packed):
    """A layer is packed only when the output width N of both w13 and w2 fits the packed dequant ISA."""
    if align is None:
        monkeypatch.delenv("PT_HPU_MOE_INT4_FP8_PACKED_SCALES_N_ALIGN", raising=False)
    else:
        monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_PACKED_SCALES_N_ALIGN", align)
    monkeypatch.setattr(hpu_ext_ops.VllmMixtureOfExpertsOpWNA16, "_packed_logged", True)
    monkeypatch.setattr(hpu_ext_ops.VllmMixtureOfExpertsOpWNA16, "_packed_skip_logged", False)
    records = _Records()
    log = logging.getLogger("vllm.gaudi.int4_moe")
    log.addHandler(records)
    try:
        for _ in range(2):  # two layers of the same shape: one warning per process
            op = hpu_ext_ops.VllmMixtureOfExpertsOpWNA16(2, 0, 1, native_int4=True)
            monkeypatch.setattr(op, "bind_expert_weights", lambda layer: None)
            layer = _PackableLayer(n13, n2)
            before = {name: getattr(layer, f"{name}_weight_packed").data.clone() for name in ("w13", "w2")}
            op.fp8_weight_scale = 2.0**-8
            op._pack_layer = weakref.ref(layer)
            op.pack_scales_into_codes()
            op.refresh_packed_scales()
            if packed:
                assert op._packed_code_rows == (512, 256)
                for name, groups in (("w13", 4), ("w2", 2)):
                    codes, tail = _packed_parts(layer, name)
                    assert getattr(layer, f"{name}_weight_packed").shape[1] == before[name].shape[1] + 4 * groups
                    torch.testing.assert_close(codes, before[name], atol=0, rtol=0)
                    torch.testing.assert_close(tail, getattr(layer, f"{name}_weight_scale").data, atol=0, rtol=0)
            else:
                assert op._packed_code_rows is None
                for name in ("w13", "w2"):
                    torch.testing.assert_close(getattr(layer, f"{name}_weight_packed").data,
                                               before[name],
                                               atol=0,
                                               rtol=0)
    finally:
        log.removeHandler(records)
    skipped = [m for m in records.messages if "NOT packed" in m]
    assert len(skipped) == (0 if packed else 1), records.messages
    if not packed:
        assert f"w13 N={n13}, w2 N={n2}" in skipped[0]


def test_wna16_packed_scales_n_align_rejects_other_values(monkeypatch):
    monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_PACKED_SCALES_N_ALIGN", "64")
    with pytest.raises(ValueError, match="expected 128, 256 or 512"):
        hpu_ext_ops.int4_moe_packed_scales_n_align()


@pytest.mark.parametrize("gated", [True, False], ids=["gated", "non_gated"])
def test_compressed_tensors_wna16_moe_method_packed_scales_small_n(default_vllm_config: None, dist_init, monkeypatch,
                                                                   gated):
    """At create_fused_moe sizes (H=512, I=256) a gated layer is packed (w13 N = 2I = 512), a non-gated one is not
    (w1 N = I = 256, which the packed dequant glue refuses), and the non-gated one keeps its plain code rows."""
    monkeypatch.setattr(hpu_ext_ops, "int4_moe_native_available", lambda: True)
    monkeypatch.setattr(hpu_ct, "int4_moe_supports_non_gated", lambda: True)
    monkeypatch.setattr(hpu_ct, "get_config", lambda: SimpleNamespace(wna16_native_int4_moe=True, hw="gaudi3"))
    monkeypatch.setattr(hpu_ext_ops, "MAX_EXPERTS_PER_SLICE", -1)
    monkeypatch.setattr(hpu_ext_ops, "_AUTO_WSCALE_EXPORTED_OPS", [])
    monkeypatch.delenv("VLLM_HPU_INT4_FP8_WSCALE_MODE", raising=False)
    monkeypatch.delenv("PT_HPU_MOE_INT4_FP8_PACKED_SCALES_N_ALIGN", raising=False)
    monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_GEMM", "1")
    monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_WSCALE", "0.00390625")
    monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_PACKED_SCALES", "1")
    hidden, intermediate, group = 512, 256, 128  # create_fused_moe sizes
    if gated:
        oot_op = create_fused_moe(_wna16_moe_quant_config()).to("hpu")
    else:
        oot_op = create_fused_moe(_wna16_moe_quant_config(),
                                  activation="relu2_no_mul",
                                  ckpt_names=("up_proj", "down_proj", None)).to("hpu")
    experts = oot_op.routed_experts
    w13_rows = 2 * intermediate if gated else intermediate
    assert experts.w13_weight_packed.shape[1] == w13_rows
    experts.w13_weight_packed.data.copy_(
        torch.randint(-2**31, 2**31 - 1, experts.w13_weight_packed.shape, dtype=torch.int32))
    experts.w13_weight_scale.data.fill_(0.01)
    experts.w2_weight_packed.data.copy_(
        torch.randint(-2**31, 2**31 - 1, experts.w2_weight_packed.shape, dtype=torch.int32))
    experts.w2_weight_scale.data.fill_(0.01)
    experts.quant_method.process_weights_after_loading(experts)

    op = experts.moe_op
    assert op.native_int4 and op.fp8_weight_scale == 2.0**-8
    # After the repack: [E, K, N / 8] (+ 4 * K / group scale rows when packed).
    assert experts.w13_weight_packed.shape[2] * 8 == w13_rows
    assert experts.w2_weight_packed.shape[2] * 8 == hidden
    extra13, extra2 = (4 * hidden // group, 4 * intermediate // group) if gated else (0, 0)
    assert experts.w13_weight_packed.shape[1] == hidden + extra13
    assert experts.w2_weight_packed.shape[1] == intermediate + extra2
    assert op._packed_code_rows == ((hidden, intermediate) if gated else None)
    assert op.w13_list[0].weight_packed.shape[0] == hidden + extra13
    if gated:
        _, tail = _packed_parts(experts, "w13")
        torch.testing.assert_close(tail, experts.w13_weight_scale.data.cpu(), atol=0, rtol=0)


@pytest.mark.skipif(os.environ.get("VLLM_TEST_INT4_PACKED_KERNELS") != "1",
                    reason="needs a graph compiler and tpc_kernels with the packed-scales W4A8 dequant")
def test_compressed_tensors_wna16_moe_method_packed_scales_matches_unpacked(default_vllm_config: None, dist_init,
                                                                            monkeypatch):
    """With the packed-scales kernels installed, the packed layer gives bitwise the output of the unpacked one."""
    monkeypatch.delenv("VLLM_HPU_INT4_FP8_WSCALE_MODE", raising=False)
    monkeypatch.setattr(hpu_ext_ops, "_AUTO_WSCALE_EXPORTED_OPS", [])
    hidden_states, router_logits, _ = _load_moe_wna16_reference_io()
    # The graph compiler variables (W4A8 path, FP8 weight scale) are not part of the bridge's
    # recipe cache key, so a graph of the same shapes compiled by an earlier test (the bf16-dequant
    # int4 path) would be reused here. Other token counts compile fresh graphs.
    hidden_states, router_logits = hidden_states[:-3], router_logits[:-3]
    outs = []
    for packed in ("0", "1"):
        monkeypatch.setenv("PT_HPU_MOE_INT4_FP8_PACKED_SCALES", packed)
        oot_op, experts, _, _, _ = _int4_fp8_moe_layer(monkeypatch, fresh=packed == "1")
        experts.quant_method.process_weights_after_loading(experts)
        hpu_ext_ops.finalize_int4_moe_fp8_weight_scale(oot_op)
        outs.append(_run_fused_moe(oot_op, hidden_states, router_logits).cpu())
    torch.testing.assert_close(outs[1], outs[0], atol=0, rtol=0)


@pytest.mark.parametrize("w, per_call, expected", [(2.0**-9, True, 2.0**-9), (2.0**-9, False, None), (0.0, True, None)])
def test_wna16_native_int4_passes_fp8_weight_scale(monkeypatch, w, per_call, expected):
    """The kernel gets fp8_weight_scale only when one is set and the bridge takes it."""
    seen = {}

    def fake_int4_fused_weights(**kwargs):
        seen.update(kwargs)
        return kwargs["hidden_states"]

    monkeypatch.setattr(torch.ops.hpu, "mixture_of_experts",
                        SimpleNamespace(int4_fused_weights=fake_int4_fused_weights))
    monkeypatch.setattr(hpu_ext_ops, "int4_moe_supports_fp8_weight_scale", lambda: per_call)
    op = hpu_ext_ops.VllmMixtureOfExpertsOpWNA16(2, 0, 1, native_int4=True)
    op.fp8_weight_scale = w
    op._cached_int4 = ((torch.zeros(1), ) * 2, ) * 4
    op._forward_native_int4(torch.zeros(4, 8), torch.zeros(4, 1, dtype=torch.int64), torch.ones(4, 1), False, "relu2")
    assert seen.get("fp8_weight_scale") == expected
    op._int4_fp8_pending = (0.1, None, None)
    with pytest.raises(RuntimeError, match="finalize_int4_moe_fp8_weight_scale"):
        op._forward_native_int4(torch.zeros(4, 8), torch.zeros(4, 1, dtype=torch.int64), torch.ones(4, 1), False,
                                "relu2")


def test_int4_moe_schema_miss_is_not_cached(monkeypatch):
    """A failed int4_fused_weights lookup is retried, so an early probe cannot disable the native path for good."""
    monkeypatch.setattr(hpu_ext_ops, "_CACHED_INT4_MOE_SCHEMA", None)
    monkeypatch.setattr(torch.ops.hpu, "mixture_of_experts", SimpleNamespace())  # overload not registered yet
    assert not hpu_ext_ops.int4_moe_native_available()

    schema = SimpleNamespace(arguments=[SimpleNamespace(name="is_gated")])
    monkeypatch.setattr(torch.ops.hpu, "mixture_of_experts",
                        SimpleNamespace(int4_fused_weights=SimpleNamespace(_schema=schema)))
    assert hpu_ext_ops.int4_moe_native_available()
    assert hpu_ext_ops.int4_moe_supports_non_gated()


@pytest.mark.parametrize("reason", ["g_idx", "w8a16", "no_overload"])
def test_compressed_tensors_wna16_moe_method_native_int4_refusals(default_vllm_config: None, dist_init, monkeypatch,
                                                                  reason):
    """Checkpoints the int4 kernel cannot run fall back to the dequant path with their codes untouched."""
    monkeypatch.setattr(hpu_ct, "get_config", lambda: SimpleNamespace(wna16_native_int4_moe=True))
    if reason == "no_overload":
        monkeypatch.setattr(hpu_ext_ops, "int4_moe_native_available", lambda: False)

    oot_op = create_fused_moe(_wna16_moe_quant_config()).to("hpu")
    experts = oot_op.routed_experts
    if reason == "g_idx":
        # vLLM's config parser now rejects actorder="group" checkpoints, so set it on
        # the method to exercise the op's own guard (process attaches the g_idx).
        experts.quant_method.actorder = "group"
    elif reason == "w8a16":
        # Only the bit width matters for this decision; the 4-bit layer keeps the shapes simple.
        experts.quant_method.num_bits = 8
    for param in (experts.w13_weight_packed, experts.w2_weight_packed):
        param.data.copy_(torch.randint(-2**31, 2**31 - 1, param.shape, dtype=torch.int32))
    expected_w13 = experts.quant_method.gptq_hpu_moe_repack(experts.w13_weight_packed)

    experts.quant_method.process_weights_after_loading(experts)

    assert not experts.moe_op.native_int4
    assert not experts.moe_op.codes_signed
    torch.testing.assert_close(experts.w13_weight_packed.data, expected_w13)  # not rebiased


@pytest.mark.parametrize("native_int4", [False, True], ids=["dequant", "native_int4"])
def test_compressed_tensors_wna16_moe_method_non_gated_matches_dense_reference(default_vllm_config: None, dist_init,
                                                                               monkeypatch, native_int4):
    """Squared-ReLU (non-gated) experts on the real kernels against y = sum_k p_k * W2 relu(W1 x)^2.

    The dequant path and a gated-only int4 kernel run the w1 -> w3 mirror; an int4
    kernel with is_gated runs non-gated directly. All must match the dense reference.
    """
    if native_int4 and not int4_moe_native_available():
        pytest.skip("this Habana PyTorch bridge has no mixture_of_experts.int4_fused_weights")
    monkeypatch.setattr(hpu_ct, "get_config", lambda: SimpleNamespace(wna16_native_int4_moe=native_int4))
    torch.manual_seed(0)
    num_experts, hidden, intermediate, group, top_k = 128, 512, 256, 128, 8  # create_fused_moe sizes

    # Non-gated experts have no up projection; use the checkpoint names nemotron_h passes.
    oot_op = create_fused_moe(_wna16_moe_quant_config(),
                              activation="relu2_no_mul",
                              ckpt_names=("up_proj", "down_proj", None)).to("hpu")
    experts = oot_op.routed_experts
    up_codes = torch.randint(0, 16, (num_experts, intermediate, hidden), dtype=torch.int32)
    down_codes = torch.randint(0, 16, (num_experts, hidden, intermediate), dtype=torch.int32)
    up_scales = (torch.rand(num_experts, intermediate, hidden // group) * 0.01 + 0.005).to(torch.bfloat16)
    down_scales = (torch.rand(num_experts, hidden, intermediate // group) * 0.01 + 0.005).to(torch.bfloat16)
    # Checkpoint layout, packed along the input dim. For non-gated experts the
    # loader fills only the first I rows of w13.
    experts.w13_weight_packed.data[:, :intermediate].copy_(
        pack_quantized_values_into_int32(up_codes, scalar_types.uint4b8, packed_dim=2))
    experts.w13_weight_scale.data[:, :intermediate].copy_(up_scales)
    experts.w2_weight_packed.data.copy_(pack_quantized_values_into_int32(down_codes, scalar_types.uint4b8,
                                                                         packed_dim=2))
    experts.w2_weight_scale.data.copy_(down_scales)
    experts.quant_method.process_weights_after_loading(experts)
    assert experts.moe_op.native_int4 is native_int4

    hidden_states = torch.randn(4, hidden, dtype=torch.bfloat16)
    router_logits = torch.randn(4, num_experts, dtype=torch.bfloat16)
    out = _run_fused_moe(oot_op, hidden_states.to("hpu"), router_logits.to("hpu")).float().cpu()

    w1 = _dequant_uint4b8(up_codes, up_scales, group)
    w2 = _dequant_uint4b8(down_codes, down_scales, group)
    topk_p, topk_ids = torch.softmax(router_logits.float(), dim=-1).topk(top_k, dim=-1)
    topk_p = topk_p / topk_p.sum(dim=-1, keepdim=True)
    x = hidden_states.float()
    ref = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for p, e in zip(topk_p[t], topk_ids[t]):
            ref[t] += p * (w2[e] @ torch.relu(w1[e] @ x[t]).square())
    rel_err = ((out - ref).norm() / ref.norm()).item()
    assert rel_err < 2e-2, f"relative error vs the dense reference: {rel_err:.4f}"


@pytest.mark.parametrize("bridge_has_is_gated", [True, False], ids=["native_non_gated", "mirrored"])
def test_compressed_tensors_wna16_moe_method_non_gated(default_vllm_config: None, dist_init, monkeypatch,
                                                       bridge_has_is_gated):
    """Non-gated (squared-ReLU) experts on the native int4 WNA16 MoE path.

    With a bridge whose int4_fused_weights takes is_gated, w13 holds only the
    I-wide up-projection and the kernel gets is_gated=False with the real
    activation. Without it, w1 is mirrored into a 2I-wide w13 and the gated
    kernel runs relu, which equals relu2 there. The kernel is replaced by a
    recorder, so this checks the plumbing and calling convention on any bridge.
    """
    monkeypatch.setattr(hpu_ext_ops, "int4_moe_native_available", lambda: True)
    monkeypatch.setattr(hpu_ct, "int4_moe_supports_non_gated", lambda: bridge_has_is_gated)
    monkeypatch.setattr(hpu_ct, "get_config", lambda: SimpleNamespace(wna16_native_int4_moe=True))
    # The assertions below expect one kernel call over all experts. The op fixes
    # its slicing when process_weights_after_loading builds it, so pin it here
    # instead of inheriting MAX_EXPERTS_PER_SLICE from the environment.
    monkeypatch.setattr(hpu_ext_ops, "MAX_EXPERTS_PER_SLICE", -1)

    # Non-gated experts have no up projection; use the checkpoint names nemotron_h passes.
    oot_op = create_fused_moe(_wna16_moe_quant_config(),
                              activation="relu2_no_mul",
                              ckpt_names=("up_proj", "down_proj", None)).to("hpu")
    experts = oot_op.routed_experts
    assert isinstance(experts.quant_method, HPUCompressedTensorsWNA16MoEMethod)

    num_experts, intermediate = 128, 256  # create_fused_moe sizes
    w13_rows = intermediate if bridge_has_is_gated else 2 * intermediate
    assert experts.w13_weight_packed.shape[1] == w13_rows
    assert experts.w13_weight_scale.shape[1] == w13_rows

    # Fill only the up-projection, as vLLM's loader does for a non-gated checkpoint.
    packed_cols = experts.w13_weight_packed.shape[2]
    experts.w13_weight_packed.data[:, :intermediate].copy_(
        torch.randint(-2**31, 2**31 - 1, (num_experts, intermediate, packed_cols), dtype=torch.int32))
    experts.w13_weight_scale.data[:, :intermediate].fill_(0.01)
    experts.w2_weight_packed.data.zero_()
    experts.w2_weight_scale.data.fill_(0.01)
    experts.quant_method.process_weights_after_loading(experts)

    assert experts.moe_op.native_int4
    assert experts.moe_op.is_gated is not bridge_has_is_gated
    # Repacked w13 is [experts, hidden, rows / 8].
    assert experts.w13_weight_packed.shape[2] == w13_rows // 8
    if not bridge_has_is_gated:
        half = intermediate // 8
        torch.testing.assert_close(experts.w13_weight_packed[:, :, half:], experts.w13_weight_packed[:, :, :half])

    calls = []

    class _RecordingMoeOps:

        @staticmethod
        def int4_fused_weights(**kwargs):
            calls.append(kwargs)
            return torch.zeros_like(kwargs["hidden_states"])

    monkeypatch.setattr(torch.ops.hpu, "mixture_of_experts", _RecordingMoeOps)
    hidden_states = torch.randn(4, 512, dtype=torch.bfloat16, device="hpu")
    router_logits = torch.randn(4, num_experts, dtype=torch.bfloat16, device="hpu")
    experts.quant_method.apply_monolithic(experts, hidden_states, router_logits)

    assert len(calls) == 1
    call = calls[0]
    assert len(call["w12"]) == len(call["w3"]) == len(call["d_scale_w12"]) == len(call["d_scale_w3"]) == num_experts
    assert call["w12"][0].shape[1] == w13_rows // 8
    # Signed nibbles after the load-time rebias, and no zero point for symmetric int4.
    assert call["is_signed"] is True
    assert call["zero_point_w12"] is None and call["zero_point_w3"] is None
    assert call["permuted_weights"] is False
    assert (call["experts_min"], call["experts_max"]) == (0, num_experts - 1)
    if bridge_has_is_gated:
        assert call["is_gated"] is False
        assert call["activation"] == "relu2"
    else:
        # Older bridges reject an unknown is_gated keyword, so it must be absent.
        assert "is_gated" not in call
        assert call["activation"] == "relu"


@pytest.mark.parametrize("activation", ["silu_no_mul", "gelu_no_mul", "gelu_tanh_no_mul"])
def test_compressed_tensors_wna16_moe_method_non_gated_unsupported_activation(default_vllm_config: None, dist_init,
                                                                              monkeypatch, activation):
    """A non-gated activation the native int4 kernel isn't validated for is refused at load, even with is_gated.

    The layer must not take the native non-gated path (I-wide w13, activation
    passed to the kernel unchecked) but the mirror layout, whose fix-up raises
    because the gated kernels cannot express the activation either.
    """
    monkeypatch.setattr(hpu_ext_ops, "int4_moe_native_available", lambda: True)
    monkeypatch.setattr(hpu_ct, "int4_moe_supports_non_gated", lambda: True)
    monkeypatch.setattr(hpu_ct, "get_config", lambda: SimpleNamespace(wna16_native_int4_moe=True))

    oot_op = create_fused_moe(_wna16_moe_quant_config(),
                              activation=activation,
                              ckpt_names=("up_proj", "down_proj", None))
    experts = oot_op.routed_experts
    assert isinstance(experts.quant_method, HPUCompressedTensorsWNA16MoEMethod)
    assert not experts.hpu_wna16_native_non_gated
    assert experts.w13_weight_packed.shape[1] == 2 * 256  # mirror layout, 2 * create_fused_moe's intermediate size

    with pytest.raises(NotImplementedError, match=f"'{activation}' is not supported"):
        experts.quant_method.process_weights_after_loading(experts)


def test_compressed_tensors_linear_method_w8a8int8_bf16fallback_static_per_channel(default_vllm_config: None,
                                                                                   dist_init):

    config = {
        "config_groups": {
            "group_0": {
                "input_activations": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": True,
                    "group_size": None,
                    "num_bits": 8,
                    "observer": None,
                    "observer_kwargs": {},
                    "strategy": "token",
                    "symmetric": True,
                    "type": "int"
                },
                "output_activations": None,
                "targets": ["Linear"],
                "weights": {
                    "actorder": None,
                    "block_structure": None,
                    "dynamic": False,
                    "group_size": None,
                    "num_bits": 8,
                    "observer": "mse",
                    "observer_kwargs": {},
                    "strategy": "channel",
                    "symmetric": True,
                    "type": "int"
                }
            }
        },
        "format": "int-quantized",
        "global_compression_ratio": 1.5302466391371097,
        "ignore": ["lm_head"],
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed"
    }

    oot_quant_config = CompressedTensorsConfig.from_config(config)
    oot_op = create_row_parallel_linear(input_size=128, output_size=64, quant_config=oot_quant_config).to("hpu")

    assert isinstance(oot_op.quant_method, HPUCompressedTensorsLinearMethod)
    assert isinstance(oot_op.scheme, HPUCompressedTensorsW8A8Int8_BF16Fallback)
    """
    The fixture was made by sampling BF16 random weight/input, per-row quantizing weight to INT8
    with a per-output-channel weight_scale, then computing ref_output = input @ dequant(weight, weight_scale)^T
    (saved alongside all tensors in a .safetensors).
    """
    with safe_open(get_data_path("data/compressed_tensors/linear_w8a8int8_bf16fallback_static_per_channel.safetensors"),
                   framework="pt",
                   device="hpu") as f:
        # Load through the real weight_loader (not param.copy_()) so the full
        # served-model path is exercised. See issue #1612: the INT8 scheme must
        # not wrap this loader with the FP8-only gaudi_weight_wrapper.
        oot_op.weight.weight_loader(oot_op.weight, f.get_tensor("weight"))
        oot_op.weight_scale.weight_loader(oot_op.weight_scale, f.get_tensor("weight_scale"))
        input = f.get_tensor("input")
        ref_output = f.get_tensor("ref_output")

    oot_op.quant_method.process_weights_after_loading(oot_op)

    sut_output = oot_op(input)

    torch.testing.assert_close(ref_output, sut_output.float(), atol=1e-3, rtol=1e-3)


def test_compressed_tensors_w8a8int8_weight_loader_does_not_corrupt_int8(default_vllm_config: None, dist_init):
    """Regression test for #1612.

    Load INT8 weights and their fp32 scales through the *real* `weight_loader`
    stored on each parameter (the path a served model actually takes), not via
    `param.copy_()`. On Gaudi2 the INT8 scheme used to wrap that loader with the
    FP8-only `gaudi_weight_wrapper`, which doubled every non-fp8 tensor (INT8
    weight overflowed +/-127, fp32 scale scaled by 2x) -> garbage output.

    Prior unit tests missed this because they copied straight into the params,
    bypassing the wrapper entirely.
    """
    config = {
        "config_groups": {
            "group_0": {
                "input_activations": {
                    "dynamic": True,
                    "num_bits": 8,
                    "strategy": "token",
                    "symmetric": True,
                    "type": "int"
                },
                "output_activations": None,
                "targets": ["Linear"],
                "weights": {
                    "dynamic": False,
                    "num_bits": 8,
                    "observer": "mse",
                    "strategy": "channel",
                    "symmetric": True,
                    "type": "int"
                }
            }
        },
        "format": "int-quantized",
        "ignore": ["lm_head"],
        "kv_cache_scheme": None,
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed"
    }

    oot_quant_config = CompressedTensorsConfig.from_config(config)
    oot_op = create_row_parallel_linear(input_size=128, output_size=64, quant_config=oot_quant_config).to("hpu")
    assert isinstance(oot_op.scheme, HPUCompressedTensorsW8A8Int8_BF16Fallback)

    # Deliberately include a near-int8-max value: if the loader doubles the
    # weight it overflows int8 and wraps around, which torch.int8.copy_ would
    # also clamp -> the corruption is unmistakable.
    src_weight = torch.zeros(64, 128, dtype=torch.int8)
    src_weight.fill_(3)
    src_weight[0, 0] = 100  # 100 * 2 = 200 overflows int8 (max 127)
    src_weight[1, 1] = -100
    src_weight = src_weight.to("hpu")
    src_scale = torch.full((64, 1), 0.02093, dtype=torch.float32, device="hpu")

    # Drive the real loader bound to each param.
    oot_op.weight.weight_loader(oot_op.weight, src_weight)
    oot_op.weight_scale.weight_loader(oot_op.weight_scale, src_scale)

    # The loader must not mutate INT8 weights or fp32 scales.
    torch.testing.assert_close(oot_op.weight.data.cpu(), src_weight.cpu())
    torch.testing.assert_close(oot_op.weight_scale.data.cpu(), src_scale.cpu())


def test_compressed_tensors_linear_method_w8a8fp8_block(default_vllm_config: None, dist_init):
    """weight per-block, activation dynamic per-group
    Config based on mistralai/Mistral-Large-3-675B-Instruct-2512 params.json
    """
    block_structure = [128, 128]
    config = {
        'config_groups': {
            'FP8_BLOCK': {
                'format': 'float-quantized',
                'input_activations': {
                    'actorder': None,
                    'block_structure': None,
                    'dynamic': True,
                    'group_size': 128,
                    'num_bits': 8,
                    'observer': None,
                    'observer_kwargs': {},
                    'strategy': 'group',
                    'symmetric': True,
                    'type': 'float'
                },
                'output_activations': None,
                'targets': ['Linear'],
                'weights': {
                    'actorder': None,
                    'block_structure': block_structure,
                    'dynamic': False,
                    'group_size': None,
                    'num_bits': 8,
                    'observer': 'static_minmax',
                    'observer_kwargs': {},
                    'strategy': 'block',
                    'symmetric': True,
                    'type': 'float'
                }
            }
        },
        'format': 'float-quantized',
        'global_compression_ratio': None,
        'ignore': [],
        'kv_cache_scheme': None,
        'quant_method': 'compressed-tensors',
        'quantization_status': 'compressed'
    }
    oot_quant_config = CompressedTensorsConfig.from_config(config)
    input_size = 256
    output_size = 256
    block_n, block_k = block_structure

    oot_op = create_row_parallel_linear(input_size=input_size, output_size=output_size,
                                        quant_config=oot_quant_config).to("hpu")
    assert isinstance(oot_op.quant_method, HPUCompressedTensorsLinearMethod)
    assert isinstance(oot_op.scheme, HPUCompressedTensorsW8A8Fp8)

    # Create synthetic FP8 block-quantized weights
    weight_fp32 = torch.randn(output_size, input_size, dtype=torch.bfloat16, device="hpu")
    weight_fp8 = weight_fp32.to(torch.float8_e4m3fn)
    scale_rows = (output_size + block_n - 1) // block_n
    scale_cols = (input_size + block_k - 1) // block_k
    weight_scale = torch.ones(scale_rows, scale_cols, dtype=torch.float32, device="hpu")
    oot_op.weight.data.copy_(weight_fp8)
    oot_op.weight_scale.data.copy_(weight_scale)

    oot_op.quant_method.process_weights_after_loading(oot_op)

    # Verify blockwise post-processing created the expected attributes
    assert hasattr(oot_op, "weight_scale_inv"), "weight_scale_inv should be created for block strategy"
    assert not hasattr(oot_op, "weight_scale"), "weight_scale should be removed after aliasing"

    # Execute layer with synthetic input
    x = torch.randn(1, 4, input_size, dtype=torch.bfloat16, device="hpu")
    out = oot_op.scheme.apply_weights(oot_op, x)
    assert out.shape == (1, 4, output_size)
    assert out.dtype == torch.bfloat16


def test_compressed_tensors_w8a8fp8_block_moe_method(default_vllm_config: None, dist_init):
    """FP8 block-quantized MoE: weight per-block, activation dynamic per-group
    Config based on mistralai/Mistral-Large-3-675B-Instruct-2512 params.json
    """
    block_structure = [128, 128]
    config = {
        'config_groups': {
            'FP8_BLOCK': {
                'format': 'float-quantized',
                'input_activations': {
                    'actorder': None,
                    'block_structure': None,
                    'dynamic': True,
                    'group_size': 128,
                    'num_bits': 8,
                    'observer': None,
                    'observer_kwargs': {},
                    'strategy': 'group',
                    'symmetric': True,
                    'type': 'float'
                },
                'output_activations': None,
                'targets': ['Linear'],
                'weights': {
                    'actorder': None,
                    'block_structure': block_structure,
                    'dynamic': False,
                    'group_size': None,
                    'num_bits': 8,
                    'observer': 'static_minmax',
                    'observer_kwargs': {},
                    'strategy': 'block',
                    'symmetric': True,
                    'type': 'float'
                }
            }
        },
        'format': 'float-quantized',
        'global_compression_ratio': None,
        'ignore': [],
        'kv_cache_scheme': None,
        'quant_method': 'compressed-tensors',
        'quantization_status': 'compressed'
    }
    oot_quant_config = CompressedTensorsConfig.from_config(config)

    oot_op = create_fused_moe(oot_quant_config).to("hpu")
    assert isinstance(oot_op.routed_experts.quant_method, HPUCompressedTensorsW8A8Fp8MoEMethod)

    num_experts = 128
    hidden_size = 512
    intermediate_size = 256
    block_n, block_k = block_structure

    # Create synthetic FP8 block-quantized MoE weights
    w13_weight = torch.randn(num_experts, 2 * intermediate_size, hidden_size, dtype=torch.bfloat16,
                             device="hpu").to(torch.float8_e4m3fn)
    w2_weight = torch.randn(num_experts, hidden_size, intermediate_size, dtype=torch.bfloat16,
                            device="hpu").to(torch.float8_e4m3fn)

    w13_scale_rows = (2 * intermediate_size + block_n - 1) // block_n
    w13_scale_cols = (hidden_size + block_k - 1) // block_k
    w2_scale_rows = (hidden_size + block_n - 1) // block_n
    w2_scale_cols = (intermediate_size + block_k - 1) // block_k

    w13_weight_scale = torch.ones(num_experts, w13_scale_rows, w13_scale_cols, dtype=torch.float32, device="hpu")
    w2_weight_scale = torch.ones(num_experts, w2_scale_rows, w2_scale_cols, dtype=torch.float32, device="hpu")

    oot_op.routed_experts.w13_weight.data.copy_(w13_weight)
    oot_op.routed_experts.w2_weight.data.copy_(w2_weight)
    oot_op.routed_experts.w13_weight_scale.data.copy_(w13_weight_scale)
    oot_op.routed_experts.w2_weight_scale.data.copy_(w2_weight_scale)

    oot_op.routed_experts.quant_method.process_weights_after_loading(oot_op.routed_experts)

    # Verify blockwise post-processing created the expected attributes
    assert hasattr(oot_op.routed_experts,
                   "w13_weight_scale_inv"), ("w13_weight_scale_inv should be created for block MoE")
    assert hasattr(oot_op.routed_experts, "w2_weight_scale_inv"), "w2_weight_scale_inv should be created for block MoE"
    assert not hasattr(oot_op.routed_experts, "w13_weight_scale"), "w13_weight_scale should be removed after aliasing"
    assert not hasattr(oot_op.routed_experts, "w2_weight_scale"), "w2_weight_scale should be removed after aliasing"

    # Execute layer with synthetic input
    hidden_states = torch.randn(4, hidden_size, dtype=torch.bfloat16, device="hpu")
    router_logits = torch.randn(4, num_experts, dtype=torch.bfloat16, device="hpu")

    mock_ctx = MagicMock(spec=["dp_metadata"])
    mock_ctx.dp_metadata = None
    with override_forward_context(mock_ctx):
        out = oot_op._forward_impl(hidden_states, router_logits, hidden_states)

    assert out.shape == hidden_states.shape
    assert out.dtype == torch.bfloat16
