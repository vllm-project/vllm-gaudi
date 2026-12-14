# SPDX-License-Identifier: Apache-2.0
"""The plugin refuses to build any Transformers modeling backend model, including inner ones.

The platform refuses top-level backend models at startup. Native composite models can still build their language
model on the backend (PaliGemma with a Gemma 1 text config resolves it to TransformersForCausalLM); the guard on the
backend base class stops that before any weight loads.
"""
from types import SimpleNamespace

import pytest
import vllm.plugins
from vllm.model_executor.models.transformers import TransformersForCausalLM, TransformersMoEForCausalLM, base

from vllm_gaudi import patches

_REFUSAL = "HPU does not support: the Transformers modeling backend"


@pytest.fixture
def guard(monkeypatch):
    # Restore the backend constructor after the test, whatever the process had before.
    monkeypatch.setattr(base.Base, "__init__", base.Base.__init__)
    patches.apply()
    vllm.plugins.load_general_plugins()


@pytest.mark.parametrize("backend_cls", [TransformersForCausalLM, TransformersMoEForCausalLM])
def test_backend_class_is_refused_before_anything_is_built(guard, backend_cls):
    model_config = SimpleNamespace(model="some/model",
                                   architecture="GPTJForCausalLM",
                                   is_submodel_config=False,
                                   hf_config=SimpleNamespace(architectures=["GPTJForCausalLM"], model_type="gptj"))
    with pytest.raises(ValueError, match=f"{_REFUSAL} \\({backend_cls.__name__}\\), which vLLM builds for some/model"):
        backend_cls(vllm_config=SimpleNamespace(model_config=model_config))


def test_paligemma_gemma1_language_model_is_refused(guard, tmp_path):
    """The call PaliGemmaForConditionalGeneration makes for its language model, with a Gemma 1 text config."""
    from transformers import PaliGemmaConfig
    from vllm.config import ModelConfig, VllmConfig
    from vllm.model_executor.models.utils import init_vllm_registered_model

    config = PaliGemmaConfig(
        text_config=dict(model_type="gemma",
                         vocab_size=256,
                         hidden_size=64,
                         intermediate_size=128,
                         num_hidden_layers=2,
                         num_attention_heads=4,
                         num_key_value_heads=1,
                         head_dim=16),
        vision_config=dict(hidden_size=32,
                           intermediate_size=64,
                           num_hidden_layers=1,
                           num_attention_heads=2,
                           image_size=28,
                           patch_size=14,
                           projection_dim=64),
    )
    config.architectures = ["PaliGemmaForConditionalGeneration"]
    config.save_pretrained(tmp_path)
    vllm_config = VllmConfig(model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True))
    text_config = vllm_config.model_config.hf_config.text_config
    text_config.architectures = ["GemmaForCausalLM"]
    with pytest.raises(ValueError,
                       match=f"{_REFUSAL} \\(TransformersForCausalLM\\), which vLLM builds for the inner "
                       "GemmaForCausalLM model of .* \\(PaliGemmaForConditionalGeneration\\)"):
        init_vllm_registered_model(vllm_config=vllm_config, hf_config=text_config, prefix="language_model")
