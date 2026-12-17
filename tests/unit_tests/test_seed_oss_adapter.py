# SPDX-License-Identifier: Apache-2.0
"""HpuSeedOssForCausalLM builds upstream Qwen3 without q/k-norm and loads every Seed-OSS checkpoint tensor.

No CI job serves a Seed-OSS checkpoint, so this is the only check that upstream Qwen3 still reads the config switches
the adapter relies on. The loader ignores unexpected bias tensors, so a lost QKV bias would otherwise go unnoticed.
"""
import pytest
from transformers import SeedOssConfig, SeedOssForCausalLM
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config

from vllm_gaudi.models import register_model
from vllm_gaudi.models.seed_oss import HpuSeedOssForCausalLM


@pytest.fixture(autouse=True)
def _register_hpu_models():
    # The platform refuses SeedOssForCausalLM until the plugin registers the native class.
    register_model()


def _config(**kwargs) -> SeedOssConfig:
    return SeedOssConfig(vocab_size=256,
                         hidden_size=64,
                         intermediate_size=128,
                         num_hidden_layers=2,
                         num_attention_heads=4,
                         num_key_value_heads=2,
                         head_dim=16,
                         **kwargs)


def _vllm_config(tmp_path, config: SeedOssConfig) -> VllmConfig:
    config.architectures = ["SeedOssForCausalLM"]
    config.save_pretrained(tmp_path)
    return VllmConfig(model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True))


@pytest.mark.parametrize("flag", ["attention_out_bias", "mlp_bias"])
def test_unsupported_bias_is_refused(tmp_path, flag):
    vllm_config = _vllm_config(tmp_path, _config(**{flag: True}))
    with pytest.raises(ValueError, match="not supported"):
        HpuSeedOssForCausalLM(vllm_config=vllm_config)


def test_every_checkpoint_tensor_loads(default_vllm_config, dist_init, tmp_path):
    vllm_config = _vllm_config(tmp_path, _config())
    with set_current_vllm_config(vllm_config):
        model = HpuSeedOssForCausalLM(vllm_config=vllm_config)
    loaded = model.load_weights(SeedOssForCausalLM(_config()).state_dict().items())
    params = {name for name, _ in model.named_parameters()}
    assert loaded == params
    # Both sets would still match without QKV bias, since the loader skips unexpected bias tensors.
    assert "model.layers.0.self_attn.qkv_proj.bias" in loaded
    assert not any("q_norm" in name or "k_norm" in name for name in params)
