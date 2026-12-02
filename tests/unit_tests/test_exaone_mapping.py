# SPDX-License-Identifier: Apache-2.0
"""EXAONE 3 checkpoint names map to the Llama model, as tensor names and as module names.

Module names (no parameter suffix) reach the mapper through quantization ignore lists.
"""
import pytest

from vllm_gaudi.models.exaone import ExaoneForCausalLM

_NAMES = [
    ("transformer.wte", "model.embed_tokens"),
    ("transformer.ln_f", "model.norm"),
    ("lm_head", "lm_head"),
    ("transformer.h.3.ln_1", "model.layers.3.input_layernorm"),
    ("transformer.h.3.ln_2", "model.layers.3.post_attention_layernorm"),
    ("transformer.h.3.attn.attention.q_proj", "model.layers.3.self_attn.q_proj"),
    ("transformer.h.3.attn.attention.k_proj", "model.layers.3.self_attn.k_proj"),
    ("transformer.h.3.attn.attention.v_proj", "model.layers.3.self_attn.v_proj"),
    ("transformer.h.3.attn.attention.out_proj", "model.layers.3.self_attn.o_proj"),
    ("transformer.h.3.mlp.c_fc_0", "model.layers.3.mlp.gate_proj"),
    ("transformer.h.3.mlp.c_fc_1", "model.layers.3.mlp.up_proj"),
    ("transformer.h.3.mlp.c_proj", "model.layers.3.mlp.down_proj"),
    ("transformer.h.13.attn.attention.k_scale", "model.layers.13.self_attn.k_scale"),
]


@pytest.mark.parametrize("suffix", ["", ".weight"], ids=["module", "tensor"])
@pytest.mark.parametrize("exaone, llama", _NAMES, ids=[n for n, _ in _NAMES])
def test_exaone_names_map_to_llama(exaone, llama, suffix):
    mapper = ExaoneForCausalLM.hf_to_vllm_mapper.get_rename_mapper()
    assert mapper.map_name(exaone + suffix) == llama + suffix
    # Mapping is idempotent, so an already mapped name passes through unchanged.
    assert mapper.map_name(llama + suffix) == llama + suffix
