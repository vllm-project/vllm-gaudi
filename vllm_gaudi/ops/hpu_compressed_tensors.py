from typing import Callable, Optional, Union, Any, TYPE_CHECKING
import habana_frameworks.torch as htorch
import torch
import weakref

from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.linear import WEIGHT_LOADER_V2_SUPPORTED
from vllm.model_executor.layers.fused_moe.layer import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from compressed_tensors.quantization import (QuantizationArgs, QuantizationStrategy)

from vllm.model_executor.layers.quantization.utils.w8a8_utils import convert_to_channelwise, all_close_1d
from vllm.model_executor.parameter import (ChannelQuantScaleParameter, ModelWeightParameter, PerTensorScaleParameter,
                                           BasevLLMParameter, GroupQuantScaleParameter, PackedColumnParameter,
                                           PackedvLLMParameter, BlockQuantScaleParameter)
from vllm.model_executor.layers.quantization.compressed_tensors import (compressed_tensors)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsLinearMethod as OrigCompressedTensorsLinearMethod)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsMoEMethod,
    CompressedTensorsKVCacheMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors import (compressed_tensors_moe)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
    compressed_tensors_moe_w8a8_fp8,
    compressed_tensors_moe_wna16,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (  # noqa: E501
    CompressedTensorsScheme, CompressedTensorsWNA16)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import (  # noqa
    WNA16_SUPPORTED_TYPES_MAP)
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (find_matched_target)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (  # noqa: E501
    CompressedTensorsW8A8Fp8MoEMethod)
# PR #44941 removed the dedicated WNA16 Marlin MoE method/module; the OOT HPU
# method now derives from the unified ``CompressedTensorsWNA16MoEMethod``.
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (  # noqa: E501
    CompressedTensorsWNA16MoEMethod as CompressedTensorsWNA16MarlinMoEMethod)
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import WNA16MoEBackend
from vllm.model_executor.kernels.linear.mixed_precision import (
    MPLinearKernel,
    MPLinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (pack_quantized_values_into_int32,
                                                                       unpack_quantized_values_into_int32, GroupShape)
from vllm.model_executor.layers.quantization.utils.fp8_utils import validate_fp8_block_shape

from vllm.model_executor.layers.quantization.utils.marlin_utils import (marlin_repeat_scales_on_all_ranks)
from vllm.model_executor.utils import set_weight_attrs
import vllm_gaudi.extension.ops as hpu_ops
from vllm_gaudi import envs
from vllm_gaudi.extension.scales import ConvertScaleToHwAligned
from vllm_gaudi.extension.ops import (VllmMixtureOfExpertsOpFP8, VllmMixtureOfExpertsOpFP8PerChannel,
                                      VllmMixtureOfExpertsOpWNA16, int4_moe_check_fp8_weight_scale,
                                      int4_moe_fp8_weight_scale_for, int4_moe_fp8_weight_scale_mode,
                                      int4_moe_supports_fp8_weight_scale, int4_moe_supports_non_gated,
                                      rebias_uint4b8_to_int4_, int4_moe_packed_scales_enabled)
from vllm_gaudi.extension.runtime import get_config
from vllm_gaudi.ops.hpu_fused_moe import (
    _normalize_moe_activation,
    is_plain_softmax_topk,
    select_experts_from_routed,
)
from vllm_gaudi.v1.worker.hpu_dp_utils import dispatch_tensor
from vllm.model_executor.layers.quantization.base_config import (
    QuantizeMethodBase, )
import vllm.model_executor.model_loader.weight_utils as vllm_weight_utils

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

SUPPORTED_STRATEGIES = [QuantizationStrategy.CHANNEL, QuantizationStrategy.TENSOR, QuantizationStrategy.BLOCK]


def _hpu_weight_scale_alias(layer: torch.nn.Module, scale_name: str, hpu_scale_name: str) -> None:
    """Rename weight scale name to convention expected by HPU ops

    For example, for block quantization, HPU ops expect `weight_scale` to be named `weight_scale_inv`.

    This preserves compatibility across checkpoints/codepaths that use either
    naming convention.
    """
    if hasattr(layer, hpu_scale_name) or not hasattr(layer, scale_name):
        return

    # Rename weight_scale to convention expected by HPU ops
    scale = getattr(layer, scale_name)
    scale = scale.data if isinstance(scale, torch.nn.Parameter) else scale
    layer.register_parameter(hpu_scale_name, torch.nn.Parameter(scale, requires_grad=False))
    delattr(layer, scale_name)


@CustomOp.register_oot(name='CompressedTensorsLinearMethod')
class HPUCompressedTensorsLinearMethod(OrigCompressedTensorsLinearMethod):

    def __init__(self, quantization_config: CompressedTensorsConfig):
        super().__init__(quantization_config)
        torch.hpu.synchronize()

    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int, output_partition_sizes: list[int],
                       input_size: int, output_size: int, params_dtype: torch.dtype, **extra_weight_attrs):
        """
        Use the CompressedTensorsScheme associated with each layer to create
        the necessary parameters for the layer. See LinearMethodBase for param
        details
        """
        weight_loader = extra_weight_attrs.get("weight_loader")

        # Explicitly override scheme since register_oot and monkey-patching not working
        layer.scheme = self.get_hpu_scheme(layer)
        layer.scheme.create_weights(layer=layer,
                                    input_size=input_size,
                                    input_size_per_partition=input_size_per_partition,
                                    output_partition_sizes=output_partition_sizes,
                                    output_size=output_size,
                                    params_dtype=params_dtype,
                                    weight_loader=weight_loader)

    def get_hpu_scheme(self, layer: torch.nn.Module):
        scheme = layer.scheme
        if scheme is None:
            raise ValueError("A scheme must be defined for each layer")
        scheme_classname = scheme.__class__.__name__
        if (scheme_classname in ("CompressedTensorsW8A8Fp8", "CompressedTensorsW8A16Fp8")):
            scheme_dict = self.quantization_config.get_scheme_dict(layer, layer.prefix)
            weight_quant = None
            if scheme_dict:
                weight_quant = scheme_dict.get("weights")
            hpu_scheme = HPUCompressedTensorsW8A8Fp8(scheme.strategy, scheme.is_static_input_scheme, weight_quant)
        elif (scheme_classname == "CompressedTensorsW8A8Int8"):
            scheme_dict = self.quantization_config.get_scheme_dict(layer, layer.prefix)
            weight_quant = None
            if scheme_dict:
                weight_quant = scheme_dict.get("weights")
            hpu_scheme = HPUCompressedTensorsW8A8Int8_BF16Fallback(scheme.strategy, scheme.is_static_input_scheme,
                                                                   weight_quant)
        elif (scheme_classname == "CompressedTensorsWNA16"):
            matched_target = find_matched_target(layer_name=layer.prefix,
                                                 module=layer,
                                                 targets=self.quantization_config.target_scheme_map.keys(),
                                                 fused_mapping=self.quantization_config.packed_modules_mapping)

            scheme_dict = self.quantization_config.target_scheme_map[matched_target]
            weight_quant = scheme_dict.get("weights")

            # vllm#54809 removed GPTQ group/dynamic activation ordering (and the
            # `actorder` constructor kwarg) from CompressedTensorsWNA16 upstream;
            # any checkpoint still declaring actorder=group/dynamic is now
            # rejected earlier during config parsing, so this kwarg is dead.
            hpu_scheme = HPUCompressedTensorsWNA16(num_bits=weight_quant.num_bits,
                                                   strategy=scheme.strategy,
                                                   symmetric=scheme.symmetric,
                                                   group_size=scheme.group_size)
        else:
            raise ValueError(f"{scheme_classname} compressed format is not supported on HPU")
        return hpu_scheme

    def dequant_fp8_weight(self, layer: torch.nn.Module) -> torch.Tensor:
        if layer.scheme.strategy == QuantizationStrategy.CHANNEL:  # weights were quantized per-channel
            weight_scale = layer.weight_scale_inv if hasattr(layer, "weight_scale_inv") else layer.weight_scale
            dequant_weight = layer.weight.to(weight_scale.dtype) * weight_scale.squeeze()
            return dequant_weight.to(torch.bfloat16).t()
        elif layer.scheme.strategy == QuantizationStrategy.BLOCK:
            if hasattr(layer, "updated_fp8_weight") and layer.updated_fp8_weight:
                return layer.weight
            dequant_weight = hpu_ops.dequant_block_fp8_weight_naive(
                layer.weight,
                layer.weight_scale_inv.data,
                layer.weight_block_size,
                original_M=layer.orig_M,
                original_N=layer.orig_N,
                do_unpad=True,
            )
            return dequant_weight.to(torch.bfloat16)
        else:
            raise NotImplementedError("Dequant implemented per-channel and per-block dequantization only")


@CustomOp.register_oot(name='CompressedTensorsW8A8Fp8')
class HPUCompressedTensorsW8A8Fp8(CompressedTensorsScheme):

    def __init__(self, strategy: str, is_static_input_scheme: bool, weight_quant: QuantizationArgs):
        self.strategy = strategy
        self.is_static_input_scheme = is_static_input_scheme
        self.weight_quant = weight_quant
        self.weight_block_size = self.weight_quant.block_structure if weight_quant is not None else None
        if self.weight_block_size is not None:
            self.act_q_group_shape = GroupShape(1, self.weight_block_size[0])
        else:
            self.act_q_group_shape = (GroupShape.PER_TENSOR if is_static_input_scheme else GroupShape.PER_TOKEN)

    @classmethod
    def get_min_capability(cls) -> int:
        return -1

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:

        # If channelwise, scales are already lined up
        if layer.scheme.strategy == QuantizationStrategy.TENSOR:
            ws_channelwise = convert_to_channelwise(layer.weight_scale, layer.logical_widths)
            layer.weight_scale = torch.nn.Parameter(ws_channelwise, requires_grad=False)
        elif layer.scheme.strategy == QuantizationStrategy.BLOCK:
            # Rename blockwise quantization scales to match fp8_block_linear_postprocess_weights
            # Needed for models like Mistral-Large-3-675B
            assert self.is_static_input_scheme is False
            _hpu_weight_scale_alias(layer, "weight_scale", "weight_scale_inv")
            layer.quant_config.weight_block_size = self.weight_block_size
            layer = hpu_ops.fp8_block_linear_postprocess_weights(layer, envs.VLLM_HPU_FORCE_CHANNEL_FP8)
            input_scale = None
            return
        else:
            # required by torch.compile to be torch.nn.Parameter
            layer.weight_scale = torch.nn.Parameter(layer.weight_scale.data, requires_grad=False)

        layer.weight = torch.nn.Parameter(layer.weight.t(), requires_grad=False)

        # see the reference: https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8.py#L169-L173
        if layer.scheme.is_static_input_scheme and hasattr(layer, "input_scale"):
            # required by torch.compile to be torch.nn.Parameter, only per-tensor supported
            input_scale = layer.input_scale.max()
            # hw aligned
            if get_config().use_hpu_aligned_scale:
                input_scale = ConvertScaleToHwAligned().calc(input_scale)
            layer.input_scale = torch.nn.Parameter(input_scale, requires_grad=False)
        else:
            layer.input_scale = None

        # postprocess weights for perchannel strategy
        if layer.scheme.strategy == QuantizationStrategy.CHANNEL:
            hpu_ops.fp8_perchannel_linear_postprocess_weights(layer)

    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int, output_partition_sizes: list[int],
                       input_size: int, output_size: int, params_dtype: torch.dtype, **extra_weight_attrs):
        """
        Use the CompressedTensorsScheme associated with each layer to create
        the necessary parameters for the layer. See LinearMethodBase for param
        details
        """
        weight_loader = extra_weight_attrs.get("weight_loader")
        if hpu_ops.is_hpu_gaudi2:
            weight_loader = hpu_ops.gaudi_weight_wrapper(weight_loader)
        output_size_per_partition = sum(output_partition_sizes)
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype
        layer.weight_block_size = None

        # WEIGHT
        weight = ModelWeightParameter(data=torch.empty(output_size_per_partition,
                                                       input_size_per_partition,
                                                       dtype=torch.float8_e4m3fn),
                                      input_dim=1,
                                      output_dim=0,
                                      weight_loader=weight_loader)
        layer.register_parameter("weight", weight)

        # WEIGHT SCALE
        if layer.scheme.strategy == QuantizationStrategy.CHANNEL:
            weight_scale = ChannelQuantScaleParameter(data=torch.empty((sum(output_partition_sizes), 1),
                                                                       dtype=torch.float32),
                                                      output_dim=0,
                                                      weight_loader=weight_loader)
        elif layer.scheme.strategy == QuantizationStrategy.TENSOR:
            weight_scale = PerTensorScaleParameter(data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                                                   weight_loader=weight_loader)
        elif self.strategy == QuantizationStrategy.BLOCK:
            assert self.weight_block_size is not None
            layer.weight_block_size = self.weight_block_size
            # Validate block quantization shapes
            validate_fp8_block_shape(
                layer,
                input_size,
                output_size,
                input_size_per_partition,
                output_partition_sizes,
                self.weight_block_size,
            )
            block_n, block_k = self.weight_block_size[0], self.weight_block_size[1]
            output_size_per_partition = sum(output_partition_sizes)
            weight_scale = BlockQuantScaleParameter(
                data=torch.empty(
                    (output_size_per_partition + block_n - 1) // block_n,
                    (input_size_per_partition + block_k - 1) // block_k,
                    dtype=torch.float32,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
        else:
            raise ValueError(f"Unsupported weight strategy={layer.scheme.strategy}, "
                             f"supported strategies are {SUPPORTED_STRATEGIES}")

        weight_scale[:] = torch.finfo(torch.float32).min
        layer.register_parameter("weight_scale", weight_scale)

        # INPUT SCALE (to deal with converted checkpoints)
        if layer.scheme.is_static_input_scheme:
            input_scale = PerTensorScaleParameter(data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                                                  weight_loader=weight_loader)
            layer.register_parameter("input_scale", input_scale)

    def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None):
        if self.weight_block_size is not None and layer.weight.dtype == torch.float8_e4m3fn:
            return hpu_ops.apply_block_fp8_linear_hpu(
                input=x,
                layer=layer,
                block_size=self.weight_block_size,
                bias=bias,
                do_unpad=True,
                force_channel_fp8=envs.VLLM_HPU_FORCE_CHANNEL_FP8,
            )
        weight_scale = layer.weight_scale_inv if hasattr(layer, "weight_scale_inv") else layer.weight_scale
        weight_scale = weight_scale.transpose(0, 1) if weight_scale.dim() > 1 else weight_scale
        input_scale = getattr(layer, 'input_scale', None)
        input_2d = x.view(-1, x.shape[-1])
        output = hpu_ops.apply_fp8_linear_hpu(input=input_2d,
                                              weight=layer.weight,
                                              weight_scale=weight_scale,
                                              input_scale=input_scale,
                                              bias=bias,
                                              trans_B=False)
        return output.view(*x.shape[:-1], -1)


@CustomOp.register_oot(name='CompressedTensorsW8A8Int8')
class HPUCompressedTensorsW8A8Int8_BF16Fallback(CompressedTensorsScheme):
    """
    Note: BF16 weights are used instead of INT8 because an INT8 GEMM kernel is not available.
    """

    def __init__(self, strategy: str, is_static_input_scheme: bool, weight_quant: QuantizationArgs):
        self.strategy = strategy
        self.is_static_input_scheme = is_static_input_scheme
        self.weight_quant = weight_quant

    @classmethod
    def get_min_capability(cls) -> int:
        return -1

    def create_weights(self, layer: torch.nn.Module, input_size_per_partition: int, output_partition_sizes: list[int],
                       input_size: int, output_size: int, params_dtype: torch.dtype, **extra_weight_attrs):

        weight_loader = extra_weight_attrs.get("weight_loader")
        output_size_per_partition = sum(output_partition_sizes)
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype
        layer.weight_block_size = None

        weight = ModelWeightParameter(data=torch.empty(output_size_per_partition,
                                                       input_size_per_partition,
                                                       dtype=torch.int8),
                                      input_dim=1,
                                      output_dim=0,
                                      weight_loader=weight_loader)
        layer.register_parameter("weight", weight)

        if layer.scheme.strategy == QuantizationStrategy.CHANNEL:
            weight_scale = ChannelQuantScaleParameter(data=torch.empty((output_size_per_partition, 1),
                                                                       dtype=torch.float32),
                                                      output_dim=0,
                                                      weight_loader=weight_loader)
        else:
            raise ValueError(f"Weight strategy={layer.scheme.strategy} not implemented for int8 weights dequantization")

        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:

        weight_bf16 = (layer.weight.to(torch.float32) * layer.weight_scale).to(torch.bfloat16)

        layer.register_parameter("weight", None)
        layer.register_parameter("weight_scale", None)

        weight = torch.nn.Parameter(weight_bf16, requires_grad=False)
        layer.register_parameter("weight", weight)

    def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None):

        return torch.nn.functional.linear(x, layer.weight, bias)


@CustomOp.register_oot(name='CompressedTensorsW8A8Fp8MoEMethod')
class HPUCompressedTensorsW8A8Fp8MoEMethod(CompressedTensorsW8A8Fp8MoEMethod):
    """MoE method without quantization."""

    def __init__(
        self,
        weight_quant: QuantizationArgs,
        input_quant: QuantizationArgs,
        moe: FusedMoEConfig,
    ):
        """
        Copied from CompressedTensorsW8A8Fp8MoEMethod.__init__: https://github.com/vllm-project/vllm/blob/34b780fe66bdf3df173358774eb4f29f684b8368/vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_w8a8_fp8.py#L55
        The only differences are:
            - remove some useless code.
            - extend per-channel weight and per-tensor activation format
        """
        CompressedTensorsMoEMethod.__init__(self, moe)
        self.weight_quant = weight_quant
        self.input_quant = input_quant

        per_tensor = (self.weight_quant.strategy == QuantizationStrategy.TENSOR
                      and self.input_quant.strategy == QuantizationStrategy.TENSOR)
        per_channel_token = (self.weight_quant.strategy == QuantizationStrategy.CHANNEL
                             and self.input_quant.strategy == QuantizationStrategy.TOKEN)

        # extend format
        per_channel_tensor = (self.weight_quant.strategy == QuantizationStrategy.CHANNEL
                              and self.input_quant.strategy == QuantizationStrategy.TENSOR)

        if not (per_tensor or per_channel_token or per_channel_tensor):
            assert self.weight_quant.strategy == QuantizationStrategy.BLOCK
            self.weight_block_size = self.weight_quant.block_structure
            assert self.weight_quant.dynamic is not None
        else:
            self.weight_block_size = None
        self.block_quant = self.weight_block_size is not None

        self.static_input_scales = not self.input_quant.dynamic
        if self.static_input_scales and per_channel_token:
            raise ValueError("For FP8 Fused MoE layer, we require either per tensor or "
                             "channelwise, dynamic per token quantization.")

        self.use_marlin = False
        self.fp8_backend = False
        self.disable_expert_map = False

        torch.hpu.synchronize()

    @property
    def is_monolithic(self) -> bool:
        return True

    def create_weights(self, *args, **kwargs) -> None:
        if hpu_ops.is_hpu_gaudi2:
            kwargs['weight_loader'] = hpu_ops.gaudi_weight_wrapper(kwargs.get('weight_loader'))
        super().create_weights(*args, **kwargs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        #NOTE: This method is called after the weights are loaded.
        # super().process_weights_after_loading(layer)
        # custom handling for HPU
        num_experts = layer.local_num_experts
        ep_shift = layer.moe_config.ep_rank * num_experts

        experts_min, experts_max = ep_shift, num_experts + ep_shift - 1

        if self.block_quant and not envs.VLLM_HPU_FORCE_CHANNEL_FP8:
            layer.moe_op = VllmMixtureOfExpertsOpFP8(
                layer.global_num_experts,
                num_experts,
                experts_min,
                experts_max,
                dispatch_fn=None,
            )
        else:
            layer.moe_op = VllmMixtureOfExpertsOpFP8PerChannel(
                layer.global_num_experts,
                num_experts,
                experts_min,
                experts_max,
                dispatch_fn=None,
            )
            # Non-gated experts (is_act_and_mul=False, e.g. Nemotron-H's
            # squared-ReLU) make the fused kernel skip the gate split+multiply.
            # Gated layers leave is_gated=True and their kernel call is unchanged.
            layer.moe_op.is_gated = layer.moe_config.is_act_and_mul

        if self.static_input_scales:
            assert self.input_quant.strategy == QuantizationStrategy.TENSOR
            if (layer.w13_input_scale is None or layer.w2_input_scale is None):
                raise ValueError("QuantConfig has static quantization, but found "
                                 "activation scales are None.")

            if (not all_close_1d(layer.w13_input_scale)):
                logger.warning_once("Found input_scales that are not equal for "
                                    "fp8 MoE layer. Using the maximum across experts "
                                    "for each layer.")
            layer.w13_input_scale = torch.nn.Parameter(layer.w13_input_scale.max(), requires_grad=False)

        if self.weight_quant.strategy == QuantizationStrategy.TENSOR:
            assert layer.w13_weight_scale is not None
            # Convert per-tensor weight scales to per-channel format
            # by repeating scale values across the intermediate dimension.
            w13_s0 = layer.w13_weight_scale[:, :1]
            w13_s1 = layer.w13_weight_scale[:, 1:]
            w13_s0_exp = torch.repeat_interleave(w13_s0, repeats=layer.intermediate_size_per_partition, dim=1)
            w13_s1_exp = torch.repeat_interleave(w13_s1, repeats=layer.intermediate_size_per_partition, dim=1)
            w13_weight_scale_channel = torch.cat([w13_s0_exp, w13_s1_exp],
                                                 dim=1).unsqueeze(-1).to(device=layer.w13_weight_scale.device,
                                                                         dtype=torch.float32)
            layer.w13_weight_scale = torch.nn.Parameter(w13_weight_scale_channel, requires_grad=False)

            w2_weight_scale_channel = torch.empty((layer.local_num_experts, layer.hidden_size, 1),
                                                  dtype=torch.float32,
                                                  device=layer.w2_weight_scale.device)

            w2_weight_scale_channel[:, :, 0] = layer.w2_weight_scale.reshape(-1, 1)
            layer.w2_weight_scale = torch.nn.Parameter(w2_weight_scale_channel, requires_grad=False)

        if self.block_quant:
            assert layer.weight_block_size is not None
            # Rename blockwise quantization scales to match fp8_block_moe_prepare_weights
            # Needed for models like Mistral-Large-3-675B
            _hpu_weight_scale_alias(layer, "w13_weight_scale", "w13_weight_scale_inv")
            _hpu_weight_scale_alias(layer, "w2_weight_scale", "w2_weight_scale_inv")
            layer.quant_config.weight_block_size = self.weight_block_size
            layer = hpu_ops.fp8_block_moe_prepare_weights(layer, envs.VLLM_HPU_FORCE_CHANNEL_FP8)
        else:
            layer = hpu_ops.fp8_channel_moe_prepare_weights(layer)
        return

    def get_fused_moe_quant_config(self, layer: torch.nn.Module) -> FusedMoEQuantConfig | None:
        # On HPU, block quantization renames w13_weight_scale/w2_weight_scale
        # to w13_weight_scale_inv/w2_weight_scale_inv via _hpu_weight_scale_alias.
        # Use the renamed attributes for block quant.
        if self.block_quant:
            w13_scale = layer.w13_weight_scale_inv
            w2_scale = layer.w2_weight_scale_inv
        else:
            w13_scale = layer.w13_weight_scale
            w2_scale = layer.w2_weight_scale

        is_per_token = self.input_quant.strategy == QuantizationStrategy.TOKEN
        return FusedMoEQuantConfig.make(
            quant_dtype=self.fp8_backend,
            w1_scale=w13_scale,
            w2_scale=w2_scale,
            a1_scale=layer.w13_input_scale,
            a2_scale=layer.w2_input_scale,
            per_act_token_quant=is_per_token,
            per_out_ch_quant=is_per_token,
            block_shape=self.weight_block_size,
        )

    def apply_monolithic(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        router_logits: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        input_shape = x.shape
        x = x.view(-1, x.shape[-1])
        if not is_plain_softmax_topk(layer):
            topk_weights, topk_ids = select_experts_from_routed(layer, x, router_logits)
        else:
            import torch.nn.functional as F
            topk_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
            topk_weights, topk_ids = torch.topk(topk_weights, layer.top_k, dim=-1)
            topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
            topk_weights = topk_weights.to(x.dtype)

        if layer.moe_config.is_sequence_parallel:
            # Sequence-parallel MoE without data parallelism (TP>1 + EP with the
            # allgather_reducescatter backend => use_sequence_parallel_moe). The
            # model block chunks tokens by tp_size before the experts and
            # all-gathers afterwards, expecting `self.experts` to be
            # token-neutral. Upstream MoERunner._maybe_combine (mirrored in
            # patched_fused_moe_forward) reduce-scatters the expert output over
            # the EP group whenever is_sequence_parallel is set, regardless of
            # dp_size. The paired dispatch all-gather is set up via dispatch_fn
            # only for dp_size > 1, so at dp_size == 1 the combine is unpaired
            # and halves the token count -> the block's final reshape fails.
            # All-gather x / topk over the EP group here to restore the
            # dispatch/combine symmetry (dp_metadata is None at dp_size == 1, so
            # dispatch_tensor allocates its own EP-sized output).
            x = dispatch_tensor(x, None, is_sequence_parallel=True)
            topk_ids = dispatch_tensor(topk_ids, None, is_sequence_parallel=True)
            topk_weights = dispatch_tensor(topk_weights, None, is_sequence_parallel=True)

        topk_ids = topk_ids.view(*x.shape[:-1], -1)
        topk_weights = topk_weights.view(*x.shape[:-1], -1)

        activation = _normalize_moe_activation(layer.activation)
        output = layer.moe_op(
            x,
            topk_ids.to(torch.int64),
            topk_weights.to(x.dtype),
            permuted_weights=True,
            activation=activation,
        )
        if layer.moe_config.is_sequence_parallel:
            return output.view(*(output.size(0), *input_shape[1:]))
        return output.view(*input_shape)


class HPUCompressedTensorsWNA16(CompressedTensorsWNA16):
    _kernel_backends_being_used: set[str] = set()

    @classmethod
    def get_min_capability(cls) -> int:
        return -1

    def create_weights(self, layer: torch.nn.Module, output_size: int, input_size: int,
                       output_partition_sizes: list[int], input_size_per_partition: int, params_dtype: torch.dtype,
                       weight_loader: Callable, **kwargs):
        output_size_per_partition = sum(output_partition_sizes)

        # vllm#54809 dropped `has_g_idx` from MPLinearLayerConfig (and the
        # `weight_g_idx` param from CompressedTensorsWNA16) along with GPTQ
        # group/dynamic activation ordering support; that checkpoint shape is
        # rejected upstream during config parsing before it ever reaches here.
        mp_linear_kernel_config = MPLinearLayerConfig(
            full_weight_shape=(input_size, output_size),
            partition_weight_shape=\
                (input_size_per_partition, output_size_per_partition),
            weight_type=self.quant_type,
            act_type=params_dtype,
            group_size=self.group_size,
            zero_points=not self.symmetric,
        )

        kernel_type = HPUMPLinearKernel

        if kernel_type.__name__ not in self._kernel_backends_being_used:
            logger.info("Using %s for CompressedTensorsWNA16", kernel_type.__name__)
            self._kernel_backends_being_used.add(kernel_type.__name__)

        # If group_size is -1, we are in channelwise case.
        group_size = self.group_size if self.group_size != -1 else input_size
        row_parallel = (input_size != input_size_per_partition)
        partition_scales = not marlin_repeat_scales_on_all_ranks(self.group_size, row_parallel)

        scales_and_zp_size = input_size // group_size

        if partition_scales:
            assert input_size_per_partition % group_size == 0
            scales_and_zp_size = input_size_per_partition // group_size

        weight = PackedvLLMParameter(input_dim=1,
                                     output_dim=0,
                                     weight_loader=weight_loader,
                                     packed_factor=self.pack_factor,
                                     packed_dim=1,
                                     data=torch.empty(
                                         output_size_per_partition,
                                         input_size_per_partition // self.pack_factor,
                                         dtype=torch.int32,
                                     ))

        weight_scale_args = {
            "weight_loader": weight_loader,
            "data": torch.empty(
                output_size_per_partition,
                scales_and_zp_size,
                dtype=params_dtype,
            )
        }

        zeros_args = {
            "weight_loader": weight_loader,
            "data": torch.zeros(
                output_size_per_partition // self.pack_factor,
                scales_and_zp_size,
                dtype=torch.int32,
            )
        }

        if not partition_scales:
            weight_scale = ChannelQuantScaleParameter(output_dim=0, **weight_scale_args)

            if not self.symmetric:
                qzeros = PackedColumnParameter(output_dim=0, packed_dim=0, packed_factor=self.pack_factor, **zeros_args)
        else:
            weight_scale = GroupQuantScaleParameter(output_dim=0, input_dim=1, **weight_scale_args)
            if not self.symmetric:
                qzeros = PackedvLLMParameter(input_dim=1,
                                             output_dim=0,
                                             packed_dim=0,
                                             packed_factor=self.pack_factor,
                                             **zeros_args)

        # A 2D array defining the original shape of the weights
        # before packing
        weight_shape = BasevLLMParameter(data=torch.empty(2, dtype=torch.int64), weight_loader=weight_loader)

        layer.register_parameter("weight_packed", weight)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_shape", weight_shape)

        if not self.symmetric:
            layer.register_parameter("weight_zero_point", qzeros)

        self.kernel = kernel_type(mp_linear_kernel_config,
                                  w_q_param_name="weight_packed",
                                  w_s_param_name="weight_scale",
                                  w_zp_param_name="weight_zero_point")


class HPUMPLinearKernel(MPLinearKernel):

    @classmethod
    def get_min_capability(cls) -> int:
        return -1

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, Optional[str]]:
        bits = c.weight_type.size_bits
        assert bits == 4, f"w{bits}a16 not yet supported on HPU"
        return True, None

    # note assumes that
    #  `weight_packed` is: {input_dim = 0, output_dim = 1, packed_dim = 0}
    #  `weight_scale` is: {input_dim = 0, output_dim = 1}
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        c = self.config

        def transform_w_q(x):
            assert isinstance(x, BasevLLMParameter)
            qweight = unpack_quantized_values_into_int32(x.data.transpose(0, 1), c.weight_type, packed_dim=0)
            x.data = pack_quantized_values_into_int32(qweight, c.weight_type, packed_dim=1)

            return x

        def transform_w_s(x):
            assert isinstance(x, BasevLLMParameter)
            x.data = x.data.transpose(0, 1).contiguous()
            return x

        def transform_w_zp(x):
            x.data = x.data.transpose(0, 1).contiguous()
            return x

        if c.zero_points:
            self._transform_param(layer, self.w_zp_name, transform_w_zp)
        else:
            self.w_zp_name: str = "qzeros"
            device = getattr(layer, self.w_q_name).device
            # use groups=1 for channelwise quantization
            groups = (c.partition_weight_shape[0] // c.group_size) if c.group_size > 0 else 1
            out_features = c.partition_weight_shape[1]

            if c.weight_type.has_bias():
                # if the type has a bias we have to create a zeros tensor that
                # contains the bias values repeated for each group
                # Documentation of the bug can be found here:
                #  https://garden.danieldk.eu/GPTQ-Checkpoint-Format
                zeros = torch.full((groups, out_features), c.weight_type.bias, dtype=torch.int32, device=device)
            else:
                raise NotImplementedError("A 0 zero-point is not supported on HPU compressed wNa16 format")
            zeros = pack_quantized_values_into_int32(zeros, c.weight_type, packed_dim=1)
            setattr(layer, self.w_zp_name, torch.nn.Parameter(zeros, requires_grad=False))

        self._transform_param(layer, self.w_q_name, transform_w_q)
        self._transform_param(layer, self.w_s_name, transform_w_s)

    def apply_weights(self,
                      layer: torch.nn.Module,
                      x: torch.Tensor,
                      bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        c = self.config
        # vllm#54809 dropped w_gidx from _get_weight_params; group/dynamic
        # activation-ordering checkpoints are rejected upstream before
        # reaching this kernel, so there is no g_idx tensor to pass here.
        w_q, w_s, w_zp = self._get_weight_params(layer)

        reshaped_x = x.reshape(-1, x.shape[-1])
        out_shape = x.shape[:-1] + (c.partition_weight_shape[1], )

        weight = torch.ops.hpu.convert_from_uint4(w_q, w_s, w_zp, x.dtype, None)
        output = torch.matmul(reshaped_x, weight)

        if bias is not None:
            output.add_(bias)  # In-place add

        return output.reshape(out_shape)


# Expressing a non-gated expert MLP on the gated-only fused-MoE kernel,
# which always computes act(w1 @ x) * (w3 @ x).
#
# Squared-ReLU is expressible exactly, because for every real a
#     relu(a) * a == relu(a) ** 2 == relu2(a)
# so mirroring w1 into the unused w3 half and asking for plain "relu" reproduces
# relu2 bit-for-bit.
_NONGATED_AS_GATED_ACTIVATION = {"relu2": "relu"}

# Non-gated activations the native int4 kernel runs with is_gated=False; only
# squared-ReLU is validated there. Any other would reach the bridge unchecked
# (e.g. "silu_no_mul" is no kernel activation name, so it would fail only at
# warmup), so it takes the mirror path instead, which refuses it at load.
_NATIVE_NON_GATED_INT4_ACTIVATIONS = frozenset({"relu2"})


@CustomOp.register_oot(name='CompressedTensorsWNA16MarlinMoEMethod')
class HPUCompressedTensorsWNA16MoEMethod(CompressedTensorsWNA16MarlinMoEMethod):
    _nongated_logged: bool = False
    _int4_path_logged: bool = False
    _int4_fp8_wscale_logged: bool = False
    _int4_fp8_wscale_fallback_logged: bool = False

    def __init__(
        self,
        weight_quant: QuantizationArgs,
        input_quant: QuantizationArgs | None,
        moe: FusedMoEConfig,
        layer_name: str | None = None,
    ):
        # NOTE: Intentionally bypass CompressedTensorsWNA16MarlinMoEMethod.__init__.
        # Upstream made that constructor select a WNA16 MoE backend via an oracle
        # (select_wna16_moe_backend), which raises
        # NotImplementedError("No WNA16 MoE backend supports the deployment
        # configuration") on Gaudi because no CUDA Marlin/Flashinfer backend is
        # available. The HPU path supplies its own MoE op
        # (VllmMixtureOfExpertsOpWNA16) and does not need a CUDA backend, so we
        # initialize the grandparent (CompressedTensorsMoEMethod ->
        # FusedMoEMethodBase) directly and replicate the weight-derived
        # attributes that the HPU create_weights/process_weights path consumes.
        CompressedTensorsMoEMethod.__init__(self, moe)

        self.weight_quant = weight_quant
        self.input_quant = input_quant
        assert weight_quant.symmetric, ("Only symmetric quantization is supported for MoE")
        self.num_bits = weight_quant.num_bits
        self.packed_factor = 32 // weight_quant.num_bits
        self.strategy = weight_quant.strategy
        self.group_size = weight_quant.group_size
        self.actorder = weight_quant.actorder
        self.quant_type = WNA16_SUPPORTED_TYPES_MAP[self.num_bits]
        self.layer_name = layer_name
        # The bypassed base __init__ normally sets self.wna16_backend from the
        # WNA16 backend oracle. The HPU path supplies its own MoE op and never
        # uses a CUDA backend, but inherited methods (get_fused_moe_quant_config,
        # supports_eplb) still read this attribute. Pin it to the non-accelerated
        # EMULATION sentinel so those inherited paths take the generic branch.
        self.wna16_backend = WNA16MoEBackend.EMULATION

    def _native_int4_refusal(self) -> Optional[str]:
        """Why this checkpoint cannot take the native int4 path, or None if it can.

        Covers what is known from the quant config alone; the op's
        supports_native_int4 adds the runtime and g_idx checks once weights exist.
        """
        if not get_config().wna16_native_int4_moe:
            return "VLLM_WNA16_NATIVE_INT4_MOE is not set"
        if self.num_bits != 4:
            # int4_fused_weights reads 4-bit nibbles and the load-time rebias is
            # nibble-wise, so e.g. w8a16 must stay on the dequant path.
            return f"{self.num_bits}-bit weights; int4_fused_weights is 4-bit only"
        return None

    def _int4_fp8_refusal(self, layer: torch.nn.Module) -> Optional[str]:
        """Why this layer cannot take a constant FP8 weight scale, or None.

        The graph compiler applies the constant scale only to layers it runs in FP8:
        Gaudi3, static shapes, symmetric weights with groups of 32, 64 or 128 along the
        input dim and bf16 scales. Any other layer stays on the bf16 path and would read
        divided scales as they are. Static shapes are the caller's responsibility.
        """
        hw = get_config().hw
        if hw != "gaudi3":
            return f"the FP8 path is Gaudi3 only, this is {hw}"
        if self.strategy != "group" or self.group_size not in (32, 64, 128):
            return f"the FP8 path needs groups of 32, 64 or 128, got {self.strategy} with group {self.group_size}"
        if {layer.w13_weight_scale.dtype, layer.w2_weight_scale.dtype} != {torch.bfloat16}:
            return (f"the FP8 path needs bf16 scales, got {layer.w13_weight_scale.dtype} and "
                    f"{layer.w2_weight_scale.dtype}")
        return None

    def _setup_int4_fp8_weight_scale(self, layer: torch.nn.Module) -> None:
        """Choose the constant FP8 weight scale w of the W4A8 int4 MoE path and divide the group scales by it.

        w is the smallest power of two that keeps 8 * max|scale| / w within FP8 (448),
        so the division is exact and nothing saturates. Layer mode (default) uses the
        max of this layer and passes w to the kernel per call; model mode, and layer
        mode on a bridge without fp8_weight_scale, leave the scales for
        finalize_int4_moe_fp8_weight_scale, which uses one w for the whole model.
        PT_HPU_MOE_INT4_FP8_WSCALE=<w> sets w by hand.
        """
        mode = int4_moe_fp8_weight_scale_mode()
        if mode is None:
            return
        manual = isinstance(mode, float)
        why = self._int4_fp8_refusal(layer)
        if why:
            if manual:
                # The graph compiler reads the flag process-wide; refuse what can be checked here
                # instead of loading a layer it might treat differently.
                raise RuntimeError(f"WNA16 MoE: PT_HPU_MOE_INT4_FP8_WSCALE is set, but this layer cannot run the "
                                   f"W4A8 int4 path ({why}); unset it or PT_HPU_MOE_INT4_FP8_GEMM.")
            # Not divided and no w: the graph compiler runs the layer with its own scales.
            if not HPUCompressedTensorsWNA16MoEMethod._int4_fp8_wscale_logged:
                HPUCompressedTensorsWNA16MoEMethod._int4_fp8_wscale_logged = True
                logger.warning("WNA16 MoE: no constant FP8 weight scale for this layer (%s).", why)
            return
        with torch.no_grad():
            amax = max(layer.w13_weight_scale.abs().max().item(), layer.w2_weight_scale.abs().max().item())
        per_call = int4_moe_supports_fp8_weight_scale()
        if mode == "model" or (mode == "layer" and not per_call):
            if mode == "layer" and not HPUCompressedTensorsWNA16MoEMethod._int4_fp8_wscale_fallback_logged:
                HPUCompressedTensorsWNA16MoEMethod._int4_fp8_wscale_fallback_logged = True
                logger.warning("WNA16 MoE: this bridge's int4_fused_weights takes no fp8_weight_scale, so the "
                               "W4A8 FP8 weight scale is one value for the whole model instead of one per layer.")
            layer.moe_op._int4_fp8_pending = (amax, layer.w13_weight_scale, layer.w2_weight_scale)
            return
        w = mode if manual else int4_moe_fp8_weight_scale_for(amax)
        int4_moe_check_fp8_weight_scale(amax, w, f"WNA16 MoE ({'PT_HPU_MOE_INT4_FP8_WSCALE' if manual else 'layer'})")
        inv = 1.0 / w  # exact, w is a power of two
        with torch.no_grad():
            layer.w13_weight_scale.mul_(inv)
            layer.w2_weight_scale.mul_(inv)
        layer.moe_op.fp8_weight_scale = w
        if not HPUCompressedTensorsWNA16MoEMethod._int4_fp8_wscale_logged:
            HPUCompressedTensorsWNA16MoEMethod._int4_fp8_wscale_logged = True
            logger.warning(
                "WNA16 MoE: W4A8 int4 path with a constant FP8 weight scale %s; group scales divided by "
                "it at load (first layer: %g, max group scale %g).", "set by hand" if manual else "per layer", w, amax)
        logger.debug("WNA16 MoE: FP8 weight scale %g (max group scale %g)", w, amax)

    def _use_native_non_gated(self, layer: torch.nn.Module) -> bool:
        """Whether non-gated experts can run on the native int4 kernel with is_gated=False.

        Decided before loading because it sets the w13 width: I rows (the single
        up-projection) on this path, 2I rows with w1 mirrored into w3 on every
        other path, which only has gated kernels. Must agree with the eligibility
        decided in process_weights_after_loading: g_idx only exists for
        actorder "group", and an is_gated-capable overload is also present.
        Activations outside _NATIVE_NON_GATED_INT4_ACTIVATIONS take the mirror
        path, which refuses what it cannot express.
        """
        return (not layer.moe_config.is_act_and_mul
                and _normalize_moe_activation(layer.activation) in _NATIVE_NON_GATED_INT4_ACTIVATIONS
                and self._native_int4_refusal() is None and self.actorder != "group" and int4_moe_supports_non_gated())

    def create_weights(self, layer: torch.nn.Module, num_experts: int, hidden_size: int,
                       intermediate_size_per_partition: int, params_dtype: torch.dtype, **extra_weight_attrs):
        extra_weight_attrs["intermediate_size_full"] = intermediate_size_per_partition * layer.moe_config.tp_size

        # Kept on the layer, not on self: one quant-method instance may serve
        # several layers.
        layer.hpu_wna16_native_non_gated = self._use_native_non_gated(layer)
        w13_rows = (1 if layer.hpu_wna16_native_non_gated else 2) * intermediate_size_per_partition

        # Will transpose the loaded weight along the
        # intermediate and hidden dim sizes. Will
        # shard for TP along the transposed dims
        extra_weight_attrs.update({"is_transposed": False, "quant_method": self.strategy})
        w13_weight = torch.nn.Parameter(torch.empty(num_experts,
                                                    w13_rows,
                                                    hidden_size // self.packed_factor,
                                                    dtype=torch.int32),
                                        requires_grad=False)
        layer.register_parameter("w13_weight_packed", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(torch.empty(num_experts,
                                                   hidden_size,
                                                   intermediate_size_per_partition // self.packed_factor,
                                                   dtype=torch.int32),
                                       requires_grad=False)
        layer.register_parameter("w2_weight_packed", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w2_scales_size = intermediate_size_per_partition

        if self.strategy == "channel":
            num_groups_w2 = num_groups_w13 = 1
            self.group_size = -1
        else:
            num_groups_w2 = w2_scales_size // self.group_size
            num_groups_w13 = hidden_size // self.group_size

        w13_scale = torch.nn.Parameter(torch.ones(num_experts, w13_rows, num_groups_w13, dtype=params_dtype),
                                       requires_grad=False)
        layer.register_parameter("w13_weight_scale", w13_scale)
        set_weight_attrs(w13_scale, extra_weight_attrs)

        w2_scale = torch.nn.Parameter(torch.ones(num_experts, hidden_size, num_groups_w2, dtype=params_dtype),
                                      requires_grad=False)
        layer.register_parameter("w2_weight_scale", w2_scale)
        set_weight_attrs(w2_scale, extra_weight_attrs)
        set_weight_attrs(w2_scale, {"load_full_w2": False})

        w2_weight_shape = torch.nn.Parameter(torch.empty(num_experts, 2), requires_grad=False)
        layer.register_parameter("w2_weight_shape", w2_weight_shape)
        set_weight_attrs(w2_weight_shape, extra_weight_attrs)

        w13_weight_shape = torch.nn.Parameter(torch.empty(num_experts, 2), requires_grad=False)
        layer.register_parameter("w13_weight_shape", w13_weight_shape)
        set_weight_attrs(w13_weight_shape, extra_weight_attrs)

        w13_g_idx = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_g_idx", w13_g_idx)
        set_weight_attrs(w13_g_idx, extra_weight_attrs)

        w2_g_idx = torch.nn.Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_g_idx", w2_g_idx)
        set_weight_attrs(w2_g_idx, extra_weight_attrs)

        w13_g_idx_sort_indices = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_g_idx_sort_indices", w13_g_idx_sort_indices)
        set_weight_attrs(w13_g_idx_sort_indices, extra_weight_attrs)

        w2_g_idx_sort_indices = torch.nn.Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_g_idx_sort_indices", w2_g_idx_sort_indices)
        set_weight_attrs(w2_g_idx_sort_indices, extra_weight_attrs)

        layer.a13_scale = None
        layer.a2_scale = None

        # Shared zero points for converting symmetric weights on HPU
        if self.strategy == "channel":
            num_groups_w2 = num_groups_w13 = 1
            self.group_size = -1
        else:
            w2_scales_size = intermediate_size_per_partition
            num_groups_w2 = w2_scales_size // self.group_size
            num_groups_w13 = hidden_size // self.group_size

        w13_zeros = torch.full((num_groups_w13, w13_rows), self.quant_type.bias, dtype=torch.int32)
        w13_zeros = pack_quantized_values_into_int32(w13_zeros, self.quant_type, packed_dim=1)
        layer.register_parameter("w13_zero_point", torch.nn.Parameter(w13_zeros, requires_grad=False))
        w2_zeros = torch.full((num_groups_w2, hidden_size), self.quant_type.bias, dtype=torch.int32)
        w2_zeros = pack_quantized_values_into_int32(w2_zeros, self.quant_type, packed_dim=1)
        layer.register_parameter("w2_zero_point", torch.nn.Parameter(w2_zeros, requires_grad=False))

        layer.a13_scale = None
        layer.a2_scale = None

    @property
    def is_monolithic(self) -> bool:
        return True

    def gptq_hpu_moe_repack(self, b_q_weight: torch.Tensor) -> torch.Tensor:
        num_experts = b_q_weight.shape[0]
        outputs = []
        for e in range(num_experts):
            weight = unpack_quantized_values_into_int32(b_q_weight[e].data.contiguous().transpose(0, 1),
                                                        self.quant_type,
                                                        packed_dim=0)
            q_weight = pack_quantized_values_into_int32(weight, self.quant_type, packed_dim=1)
            outputs.append(q_weight)

        return torch.stack(outputs, dim=0)

    def _mirror_w1_into_w3(self, layer: "RoutedExperts") -> str:
        """Fill the unused w3 half of w13 with a copy of w1, for non-gated experts.

        For a non-gated checkpoint vLLM maps the expert's up_proj onto the *w1*
        slot of the fused w13 and leaves the w3 half unloaded, which is harmless
        for CUDA's non-gated kernel. On HPU it is not: create_weights allocates
        w13 with ``torch.empty`` and the gated kernel multiplies by that
        uninitialized memory, turning the output into noise. Copying w1 over the
        w3 half makes the gated kernel evaluate relu2 exactly (see
        _NONGATED_AS_GATED_ACTIVATION).

        Returns the activation string the fused kernel must be called with.
        """
        act = _normalize_moe_activation(layer.activation)
        gated_act = _NONGATED_AS_GATED_ACTIVATION.get(act)
        if gated_act is None:
            raise NotImplementedError(f"Non-gated MoE activation {act!r} is not supported for WNA16 MoE on HPU: a "
                                      f"gated-only fused-MoE kernel can emulate only "
                                      f"{sorted(_NONGATED_AS_GATED_ACTIVATION)}, and the native int4 kernel runs only "
                                      f"{sorted(_NATIVE_NON_GATED_INT4_ACTIVATIONS)} with is_gated=False.")

        packed = layer.w13_weight_packed
        scale = layer.w13_weight_scale
        # Both are [num_experts, 2 * intermediate_per_partition, ...] with w1 in
        # the lower half. Mirror weights *and* scales: create_weights fills the
        # scale with ones, so the copy would otherwise dequantize wrongly.
        half = packed.shape[1] // 2
        if scale.shape[1] != 2 * half:
            raise ValueError(f"w13 scale/weight row mismatch: {scale.shape} vs {packed.shape}")
        with torch.no_grad():
            packed[:, half:, :] = packed[:, :half, :]
            scale[:, half:, :] = scale[:, :half, :]
        if not HPUCompressedTensorsWNA16MoEMethod._nongated_logged:
            HPUCompressedTensorsWNA16MoEMethod._nongated_logged = True
            # warning, not info: in worker processes this logger propagates to a
            # root left at WARNING, so info would be discarded.
            logger.warning(
                "Non-gated MoE experts on WNA16: mirrored w1 into w3 and lowered "
                "activation %r -> %r to emulate non-gated on the gated HPU kernel.", act, gated_act)
        return gated_act

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Non-gated experts must be fixed up *before* the repack below, while
        # w13 is still in its [experts, 2 * intermediate, hidden / pack] layout.
        # Not needed when the native int4 kernel runs them non-gated: w13 was
        # then allocated I-wide and holds exactly the up-projection.
        # Kept on the layer, not on self: one quant-method instance may serve
        # several layers.
        native_non_gated = getattr(layer, "hpu_wna16_native_non_gated", False)
        layer.hpu_nongated_activation = None
        if not layer.moe_config.is_act_and_mul and not native_non_gated:
            layer.hpu_nongated_activation = self._mirror_w1_into_w3(layer)

        # Reconfigure packed weights and scales to match moe_wna16 format
        w13_weight_packed = self.gptq_hpu_moe_repack(layer.w13_weight_packed)
        w2_weight_packed = self.gptq_hpu_moe_repack(layer.w2_weight_packed)

        # for torch.compile
        layer.w13_weight_packed = torch.nn.Parameter(w13_weight_packed, requires_grad=False)
        layer.w2_weight_packed = torch.nn.Parameter(w2_weight_packed, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(layer.w13_weight_scale.data.transpose(1, 2).contiguous(),
                                                    requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(layer.w2_weight_scale.data.transpose(1, 2).contiguous(),
                                                   requires_grad=False)

        # Initialize HPU MoE op
        num_experts = layer.local_num_experts
        ep_shift = layer.moe_config.ep_rank * num_experts

        experts_min, experts_max = ep_shift, num_experts + ep_shift - 1
        refusal = self._native_int4_refusal()
        want_native_int4 = get_config().wna16_native_int4_moe
        layer.moe_op = VllmMixtureOfExpertsOpWNA16(
            num_experts,
            experts_min,
            experts_max,
            native_int4=want_native_int4,
        )
        # Per-expert views into the stacked Parameters. The model runner calls the
        # same method again after moving the model, so the two cannot drift apart.
        layer.moe_op.bind_expert_weights(layer, with_g_idx=self.actorder == "group")

        # Decide the execution path only after the weights (and any g_idx) are
        # attached, since eligibility depends on them. Fall back rather than
        # fail: the bf16 dequant path is always correct, just slower. Every check
        # runs before the rebias below, which is the point of no return.
        ok, why = (False, refusal) if refusal else layer.moe_op.supports_native_int4()
        if native_non_gated:
            if not ok:
                # _use_native_non_gated applies the same rule, so this means the two
                # drifted apart. The I-wide w13 cannot be mirrored after the fact.
                raise RuntimeError(f"WNA16 MoE: w13 was allocated I-wide for the native non-gated int4 path, "
                                   f"but that path was refused ({why}); the gated fallback cannot run it.")
            layer.moe_op.is_gated = False
        if ok:
            # int4_fused_weights reads the codes as signed int4 two's complement,
            # while compressed-tensors stores uint4b8 (value + 8). Rebias once here.
            # The bf16 dequant path can no longer decode them afterwards; the op
            # refuses it from now on (codes_signed).
            rebias_uint4b8_to_int4_(layer.w13_weight_packed)
            rebias_uint4b8_to_int4_(layer.w2_weight_packed)
            self._setup_int4_fp8_weight_scale(layer)
            layer.moe_op.codes_signed = True
            if int4_moe_packed_scales_enabled() and (layer.moe_op.fp8_weight_scale > 0
                                                     or layer.moe_op._int4_fp8_pending is not None):
                # Packed once w is final: here in layer mode, in finalize_int4_moe_fp8_weight_scale
                # in model mode. A weak reference: the op is a submodule of the layer.
                layer.moe_op._pack_layer = weakref.ref(layer)
                layer.moe_op.pack_scales_into_codes()
            layer.moe_op._cache_weight_lists()
        else:
            layer.moe_op.native_int4 = False
        if not HPUCompressedTensorsWNA16MoEMethod._int4_path_logged:
            HPUCompressedTensorsWNA16MoEMethod._int4_path_logged = True
            if ok:
                logger.warning("WNA16 MoE: using native int4_fused_weights (no per-forward dequantization)%s.",
                               ", non-gated experts with is_gated=False" if native_non_gated else "")
            elif want_native_int4:
                # Only warn when the native path was asked for and refused.
                logger.warning(
                    "WNA16 MoE: native int4 path unavailable (%s); falling back to per-forward "
                    "bf16 dequantization.", why)

        htorch.core.mark_step()

    def apply_monolithic(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        router_logits: torch.Tensor,
        **kwargs,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        input_shape = x.shape
        x = x.view(-1, x.shape[-1])

        if not is_plain_softmax_topk(layer):
            topk_weights, topk_ids = select_experts_from_routed(layer, x, router_logits)
        else:
            import torch.nn.functional as F
            topk_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
            topk_weights, topk_ids = torch.topk(topk_weights, layer.top_k, dim=-1)
            topk_weights /= topk_weights.sum(dim=-1, keepdim=True)
            topk_weights = topk_weights.to(x.dtype)
        topk_ids = topk_ids.view(*x.shape[:-1], -1)
        topk_weights = topk_weights.view(*x.shape[:-1], -1)

        # For non-gated experts on a gated kernel w3 holds a mirror of w1 and the
        # activation is lowered ("relu2" -> "relu"), see _mirror_w1_into_w3. On the
        # native non-gated int4 path it stays "relu2" and the op passes is_gated=False.
        activation = getattr(layer, "hpu_nongated_activation", None) or _normalize_moe_activation(layer.activation)

        output = layer.moe_op(
            x,
            topk_ids.to(torch.int64),
            topk_weights.to(x.dtype),
            permuted_weights=False,
            activation=activation,
        )
        return output.view(*input_shape)


class HPUCompressedTensorsKVCacheMethod(CompressedTensorsKVCacheMethod):
    SUBMODULES_TO_CHECK = ["k_cache", "v_cache", "matmul_qk", "matmul_av"]
    OLD_SCALE_ATTRS = ["_k_scale", "_v_scale", "_q_scale", "_k_scale_float", "_v_scale_float", "_q_scale_float"]
    SCALE_ATTRS = ["input_scale", "output_scale", "scale_input", "scale_other"]

    def _convert_all_scale_to_nn_param(self, module: torch.nn.Module, scale_attrs: list[str]) -> None:
        for scale_attr in scale_attrs:
            scale_value = getattr(module, scale_attr, None)
            if scale_value is not None and not isinstance(scale_value, torch.nn.Parameter):
                scale_param = torch.nn.Parameter(torch.tensor(scale_value, dtype=torch.float32), requires_grad=False)
                setattr(module, scale_attr, scale_param)

    def _remove_attrs(self, layer: torch.nn.Module, attrs_lst: list[str]) -> None:
        for attr_name in attrs_lst:
            if hasattr(layer, attr_name):
                delattr(layer, attr_name)
                logger.debug_once(f"Removed attribute {attr_name}.")

    def _update_kv_cache_scales(self, layer: torch.nn.Module, k_scale: torch.Tensor, v_scale: torch.Tensor) -> None:
        layer.impl.k_cache.input_scale = k_scale
        layer.impl.k_cache.output_scale = 1.0 / k_scale
        layer.impl.v_cache.input_scale = v_scale
        layer.impl.v_cache.output_scale = 1.0 / v_scale

    def process_weights_after_loading(self,
                                      layer: torch.nn.Module,
                                      submodules_to_check: Optional[list[str]] = None) -> None:
        """Process KV cache scales for cross-platform FP8 quantization compatibility."""
        super().process_weights_after_loading(layer)
        # The `k_scale` and `v_scale` are loaded from checkpoint without any adjustment.
        # Compute KV scales based on quantization and deployment platforms
        fp8_max_original = 448.0 if get_config().scale_adjustment else 240.0

        max_q = layer._q_scale * fp8_max_original
        max_k = layer._k_scale * fp8_max_original
        max_v = layer._v_scale * fp8_max_original
        fp8_max_cur_platform = hpu_ops.FP8_MAX
        k_scale = fp8_max_cur_platform / max_k
        v_scale = fp8_max_cur_platform / max_v
        q_scale = fp8_max_cur_platform / max_q
        self._update_kv_cache_scales(layer, k_scale=k_scale, v_scale=v_scale)
        layer.impl.matmul_qk.scale_input = q_scale
        layer.impl.matmul_qk.scale_other = k_scale
        # For `a` in a@v, as `a` is the output of softmax, its max value is 1.0
        layer.impl.matmul_av.scale_input = 1.0
        layer.impl.matmul_av.scale_other = v_scale

        # Configure fp8 fused sdpa scales
        layer.impl.fused_scaled_dot_product_attention.scale_q = q_scale.detach()
        layer.impl.fused_scaled_dot_product_attention.scale_k = k_scale.detach()
        layer.impl.fused_scaled_dot_product_attention.scale_v = v_scale.detach()
        layer.impl.fused_scaled_dot_product_attention.d_scale_q = 1 / q_scale.detach()
        layer.impl.fused_scaled_dot_product_attention.d_scale_k = 1 / k_scale.detach()
        layer.impl.fused_scaled_dot_product_attention.d_scale_v = 1 / v_scale.detach()

        # Note: The following steps are important to avoid compiling each decoding layer into a different gc recipe
        # Step 1: Remove deprecated scale attributes
        self._remove_attrs(layer, attrs_lst=self.OLD_SCALE_ATTRS)

        # Step 2: Convert scales in submodules to nn.Parameter to avoid compiling each layer into different gc recipe
        submodules_to_check = submodules_to_check or self.SUBMODULES_TO_CHECK
        for submodule_name in submodules_to_check:
            submodule = getattr(layer.impl, submodule_name, None)
            if submodule is not None:
                self._convert_all_scale_to_nn_param(submodule, scale_attrs=self.SCALE_ATTRS)


class HPUCompressedTensorsKVCacheMethodForMLA(HPUCompressedTensorsKVCacheMethod):
    SUBMODULES_TO_CHECK = ["latent_cache_k", "matmul_qk", "matmul_av"]

    def _update_kv_cache_scales(self, layer: torch.nn.Module, k_scale: torch.Tensor, v_scale: torch.Tensor) -> None:
        # Configure latent cache scales
        layer.impl.latent_cache_k.input_scale = k_scale
        layer.impl.latent_cache_k.output_scale = 1.0 / k_scale

    def process_weights_after_loading(self,
                                      layer: torch.nn.Module,
                                      submodules_to_check: Optional[list[str]] = None) -> None:
        # Align KV scales for MLA attention.
        kv_scale_max = max(layer._k_scale, layer._v_scale)
        layer._k_scale.data.copy_(kv_scale_max)
        layer._v_scale.data.copy_(kv_scale_max)
        super().process_weights_after_loading(layer, submodules_to_check=self.SUBMODULES_TO_CHECK)


class HPUCompressedTensorsConfig(CompressedTensorsConfig):

    def __init__(
        self,
        target_scheme_map: dict[str, Any],
        ignore: list[str],
        quant_format: str,
        kv_cache_scheme: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        transform_config: dict[str, Any] | None = None,
        total_num_heads: int | None = None,
        total_num_kv_heads: int | None = None,
        moe_sparsity_config: dict[str, Any] | None = None,
    ):
        super().__init__(
            target_scheme_map,
            ignore,
            quant_format,
            kv_cache_scheme,
            config,
            transform_config,
            total_num_heads,
            total_num_kv_heads,
            moe_sparsity_config=moe_sparsity_config,
        )
        # Fix https://github.com/vllm-project/vllm/pull/30141
        # LLMC overrides the `kv_cache_dtype` to 'fp8', while HPU uses 'fp8_inc'.
        if getattr(self, "kv_cache_scheme", None) is not None:
            self.kv_cache_dtype = "fp8_inc"
            self.kv_cache_scheme = None

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> Optional["QuantizeMethodBase"]:
        from vllm.model_executor.layers.attention import MLAAttention, Attention
        if isinstance(layer, MLAAttention):
            return HPUCompressedTensorsKVCacheMethodForMLA(self)
        elif isinstance(layer, Attention):
            return HPUCompressedTensorsKVCacheMethod(self)
        else:
            return super().get_quant_method(layer, prefix)

    @classmethod
    def _update_scale_adjustment_if_needed(cls, config: dict[str, Any]) -> None:
        """Update scale adjustment setting based on quantization configuration.
        
        On G2, this method automatically disables scale adjustment when 
        the model is already calibrated/quantized with FP8 E4M3 FNUZ format.
        
        Background:
        -----------
        Scale adjustment is a mechanism to handle cross-platform FP8 quantization compatibility:
        - Gaudi2 (G2) uses FP8 E4M3 FNUZ with max value ~240
        - Gaudi3/Other GPUs use FP8 E4M3 FN with max value ~448
        
        When a model is quantized on G3 (max=448) but deployed on G2 (max=240), scale
        adjustment is needed to rescale the quantization parameters. However, if the model
        is already calibrated with FNUZ format, no adjustment is needed as it's already 
        in the target format.
        
        Scale Adjustment Scenarios:
        | No | Quant Plat   | Deply Plat | Scale Adj | FP8 Max Quant | FP8 Max Deploy |
        |----|--------------|------------|-----------|---------------|----------------|
        | 1  | G2           | G2         | OFF       | 240           | 240            | <- No adjustment needed
        | 2  | G3/Other GPU | G2         | ON        | 448           | 240            |
        | 3  | G3/Other GPU | G3         | OFF       | 448           | 448            |
        """
        # Early exit if scale adjustment is already disabled or not on Gaudi2
        if get_config().scale_adjustment is False or not hpu_ops.is_hpu_gaudi2:
            return

        # Check if model was calibrated with FNUZ format (Gaudi2 native format)
        fp8_dtype_flavor = config.get("fp8_dtype_flavor")

        GAUDI2_NATIVE_FP8_FORMAT = "float8_e4m3fnuz"

        if fp8_dtype_flavor == GAUDI2_NATIVE_FP8_FORMAT:
            # Disable scale adjustment since model was calibrated/quantized for Gaudi2 hardware
            get_config().scale_adjustment = False
            logger.warning_once(f"Detected model calibrated/quantized with {GAUDI2_NATIVE_FP8_FORMAT} format. "
                                "Disabling scale adjustment as the model is already compatible with Gaudi2 hardware.")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "CompressedTensorsConfig":
        cls._update_scale_adjustment_if_needed(config)
        return super().from_config(config)

compressed_tensors.CompressedTensorsLinearMethod = \
    HPUCompressedTensorsLinearMethod
compressed_tensors_moe.CompressedTensorsW8A8Fp8MoEMethod = \
    HPUCompressedTensorsW8A8Fp8MoEMethod
compressed_tensors_moe_w8a8_fp8.CompressedTensorsW8A8Fp8MoEMethod = \
    HPUCompressedTensorsW8A8Fp8MoEMethod
compressed_tensors_moe.CompressedTensorsWNA16MoEMethod = \
    HPUCompressedTensorsWNA16MoEMethod
compressed_tensors_moe.CompressedTensorsWNA16MarlinMoEMethod = \
    HPUCompressedTensorsWNA16MoEMethod # Override default WNA16 MoE method
compressed_tensors_moe_wna16.CompressedTensorsWNA16MoEMethod = \
    HPUCompressedTensorsWNA16MoEMethod
compressed_tensors.CompressedTensorsConfig = HPUCompressedTensorsConfig

# support weight_loader_v2
WEIGHT_LOADER_V2_SUPPORTED.append(HPUCompressedTensorsLinearMethod.__name__)


def oot_maybe_remap_kv_scale_name(name: str, params_dict: dict) -> str | None:
    """Remap the name of FP8 k/v_scale parameters.

    This function handles the remapping of FP8 k/v_scale parameter names.
    It detects if the given name ends with a suffix and attempts to remap
    it to the expected name format in the model. If the remapped name is not
    found in the params_dict, a warning is printed and None is returned.

    Args:
        name (str): The original loaded checkpoint parameter name.
        params_dict (dict): Dictionary containing the model's named parameters.

    Returns:
        str: The remapped parameter name if successful, or the original name
             if no remapping is needed.
        None: If the remapped name is not found in params_dict.
    """

    # Already in vLLM's expected form. Upstream `base_config.get_cache_scale_mapper`
    # (activated in vllm #44589) now pre-maps raw checkpoint scales to their
    # `.attn.` form in `AutoWeightsLoader` before this OOT remap runs, so for
    # regular attention the pre-mapped name already matches a param. Skip the
    # regex remap, which would otherwise double-apply the `.attn` prefix.
    if name in params_dict:
        return name

    if name.endswith(".kv_scale"):
        logger.warning_once("DEPRECATED. Found kv_scale in the checkpoint. "
                            "This format is deprecated in favor of separate k_scale and "
                            "v_scale tensors and will be removed in a future release. "
                            "Functionally, we will remap kv_scale to k_scale and duplicate "
                            "k_scale to v_scale")
        # NOTE: we remap the deprecated kv_scale to k_scale
        remapped_name = name.replace(".kv_scale", ".attn.k_scale")
        if remapped_name not in params_dict:
            logger.warning_once(
                "Found kv_scale in the checkpoint (e.g. %s), but not found the expected name in the model (e.g. %s). kv_scale is not loaded.",  #  noqa: E501
                name,
                remapped_name,
            )
            return None
        return remapped_name

    if any("mla_attn" in key for key in params_dict):
        attn_str = "mla_attn.mla_attn"
        logger.debug_once(f"Found mla_attn with k_scale and v_scale in "
                          f"the checkpoint, using {attn_str} as attn_str")
    else:
        attn_str = "attn"
    # Define scale name mapping patterns in order of precedence
    scale_mapping_patterns = [
        # Pre-mapped format (vllm #44589): upstream
        # `base_config.get_cache_scale_mapper` already rewrites raw checkpoint
        # `.self_attn.{q,k,v}_scale` -> `.self_attn.attn.{q,k,v}_scale` in
        # `AutoWeightsLoader` before this OOT remap runs. On HPU the real MLA
        # param lives under `mla_attn.mla_attn`, so redirect the pre-mapped
        # `.attn.` form to `.{attn_str}.`. For regular attention the pre-mapped
        # name is already a param and is short-circuited by the
        # `if name in params_dict` guard above, so this never fires there.
        (
            r"\.self_attn\.attn\.([qkv])_scale$",
            rf".self_attn.{attn_str}.\1_scale",
        ),
        # LLMC format:  .self_attn.{q,k,v}_scale ->
        #   .attn.{attn_str}.{q,k,v}_scale
        (
            r"\.self_attn\.([qkv])_scale$",
            rf".self_attn.{attn_str}.\1_scale",
        ),
        (
            r"\.self_attn\.([kv])_proj\.([kv])_scale$",
            rf".self_attn.{attn_str}.\2_scale",
        ),
        # ModelOpt format: .self_attn.{k,v}_proj.{k,v}_scale ->
        # .self_attn.attn.{k,v}_scale
        (
            r"\.self_attn\.([kv])_proj\.([kv])_scale$",
            rf".self_attn.{attn_str}.\2_scale",
        ),
        # QKV proj format: .self_attn.qkv_proj.{k,v}_scale ->
        # .self_attn.attn.{k,v}_scale
        (r"\.self_attn\.qkv_proj\.([kv])_scale$", r".self_attn.attn.\1_scale"),
        # Qwen3 MoE format: .self_attn.qkqkv_proj.{k,v}_scale ->
        # .self_attn.attn.{k,v}_scale
        (r"\.self_attn\.qkqkv_proj\.([kv])_scale$", r".self_attn.attn.\1_scale"),
        # Default format: .{q,k,v}_scale -> .attn.{q,k,v}_scale
        (r"\.([qkv])_scale$", r".attn.\1_scale"),
    ]

    # Check if name ends with k_scale or v_scale
    if name.endswith((".k_scale", ".v_scale", ".q_scale")):
        import regex as re

        for pattern, replacement in scale_mapping_patterns:
            if re.search(pattern, name):
                remapped_name = re.sub(pattern, replacement, name)
                if remapped_name not in params_dict:
                    scale_type = name.split(".")[-1]
                    logger.warning_once(
                        "Found %s in the checkpoint (e.g. %s), but not found the expected name in the model (e.g. %s). %s is not loaded.",  # noqa: E501
                        scale_type,
                        name,
                        remapped_name,
                        scale_type,
                    )
                    return None
                return remapped_name

    # If there were no matches, return the untouched param name
    return name


# Patch the `maybe_remap_kv_scale_name` function to load k/v scale correctly
vllm_weight_utils.maybe_remap_kv_scale_name = oot_maybe_remap_kv_scale_name
