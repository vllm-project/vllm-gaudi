# SPDX-License-Identifier: Apache-2.0
"""Serve Qwen2-MoE with the HPU Qwen3-MoE model.

vllm-project/vllm#66827 deleted the native Qwen2-MoE model and moved the architecture to the Transformers backend,
which does not run on HPU (its attention reshape assumes flattened tokens). Qwen3-MoE has the same layers, shared
expert with sigmoid gate, sparse step and weight names; Qwen2-MoE only adds a QKV bias and has no q/k norm.
"""

from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.models.utils import PPMissingLayer

from vllm_gaudi.models.qwen3_moe import HpuQwen3MoeForCausalLM


class HpuQwen2MoeForCausalLM(HpuQwen3MoeForCausalLM):
    # Every Qwen2-MoE layer has a shared expert, i.e. a dense gate_up_proj.
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        # Qwen3MoeDecoderLayer reads attention_bias; HF Qwen2MoeConfig calls it qkv_bias (default True).
        config.attention_bias = getattr(config, "qkv_bias", True)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for layer in self.model.layers:
            if not isinstance(layer, PPMissingLayer):
                layer.self_attn.q_norm = nn.Identity()
                layer.self_attn.k_norm = nn.Identity()
