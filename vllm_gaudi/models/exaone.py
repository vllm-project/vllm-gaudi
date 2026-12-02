# SPDX-License-Identifier: Apache-2.0
"""Serve EXAONE 3 / 3.5 with upstream's native Llama model.

vllm-project/vllm#66416 deleted the native EXAONE 3 model and moved ExaoneForCausalLM to the Transformers backend,
which does not run on HPU (its attention reshape assumes flattened tokens). EXAONE 3 is Llama with other module and
config names: RMSNorm, SwiGLU, NeoX RoPE, GQA, no biases, logit_scale. Its config is remote code, so loading it needs
--trust-remote-code, as with the deleted model.
"""

import re
from collections.abc import Iterable

import torch

from vllm.config import VllmConfig
from vllm.model_executor.models.llama import LlamaForCausalLM
from vllm.model_executor.models.utils import WeightsMapper

# Each name part must end at a dot or at the end, so both tensor names (...c_proj.weight) and module names
# (...c_proj, as in quantization ignore lists) map.
_EXAONE_TO_LLAMA = WeightsMapper(
    orig_to_new_regex={
        re.compile(rf"{old}(?=\.|$)"): new
        for old, new in (
            (r"^transformer\.wte", "model.embed_tokens"),
            (r"^transformer\.h", "model.layers"),
            (r"^transformer\.ln_f", "model.norm"),
            (r"\.attn\.attention\.out_proj", ".self_attn.o_proj"),
            (r"\.attn\.attention", ".self_attn"),
            (r"\.mlp\.c_fc_0", ".mlp.gate_proj"),
            (r"\.mlp\.c_fc_1", ".mlp.up_proj"),
            (r"\.mlp\.c_proj", ".mlp.down_proj"),
            (r"\.ln_1", ".input_layernorm"),
            (r"\.ln_2", ".post_attention_layernorm"),
        )
    })

# Llama config attribute -> EXAONE 3 config attribute.
_CONFIG_RENAMES = (("rms_norm_eps", "layer_norm_epsilon"), ("hidden_act", "activation_function"))


class ExaoneForCausalLM(LlamaForCausalLM):
    # Also used for quantization ignore lists and LoRA module names.
    hf_to_vllm_mapper = _EXAONE_TO_LLAMA | LlamaForCausalLM.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_config
        for llama_name, exaone_name in _CONFIG_RENAMES:
            if hasattr(config, exaone_name):
                setattr(config, llama_name, getattr(config, exaone_name))
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(_EXAONE_TO_LLAMA.apply(weights))
