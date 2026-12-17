# SPDX-License-Identifier: Apache-2.0
"""Serve Seed-OSS with upstream's native Qwen3 model.

vllm-project/vllm#59701 deleted the native Seed-OSS model and moved SeedOssForCausalLM to the Transformers backend,
which does not run on HPU (its attention reshape assumes flattened tokens). Seed-OSS is Qwen3 without q/k-norm:
QKV bias from attention_bias, no o_proj or MLP bias, explicit head_dim, SwiGLU, RMSNorm, NeoX RoPE.
"""

from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM


class HpuSeedOssForCausalLM(Qwen3ForCausalLM):

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_config.get_text_config()
        # Qwen3 has no o_proj or MLP bias; neither had the deleted native model.
        if getattr(config, "attention_out_bias", False) or getattr(config, "mlp_bias", False):
            raise ValueError("Seed-OSS with attention_out_bias or mlp_bias is not supported")
        # Qwen3 reads attention_bias from the config as HF Seed-OSS does; only q/k-norm must be turned off.
        config.qk_norm = False
        super().__init__(vllm_config=vllm_config, prefix=prefix)
