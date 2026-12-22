# SPDX-License-Identifier: Apache-2.0
"""Every architecture HPU serves must resolve to a native model class.

Upstream vLLM keeps moving architectures to the Transformers modeling backend, whose attention adapter flattens
tokens and fails on the HPU [batch, seq] layout. The plugin registers native classes for the ones HPU serves; this
test fails as soon as an upstream move reaches one of them without an HPU override.
"""
import pytest
from vllm.model_executor.models.registry import ModelRegistry

from vllm_gaudi.models import register_model

_TRANSFORMERS_BACKEND_MODULE = "vllm.model_executor.models.transformers"

# Architectures of docs/getting_started/validated_models.md and of the CI model cards.
_VALIDATED_ARCHS = (
    "DeepseekOCRForCausalLM",
    "DeepseekV2ForCausalLM",
    "Ernie4_5_VLMoeForConditionalGeneration",
    "GPTBigCodeForCausalLM",
    "Gemma3ForConditionalGeneration",
    "Gemma4ForConditionalGeneration",
    "GlmMoeDsaForCausalLM",
    "GptOssForCausalLM",
    "GraniteForCausalLM",
    "GraniteMoeHybridForCausalLM",
    "Llama4ForConditionalGeneration",
    "LlamaForCausalLM",
    "MiniMaxM2ForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration",
    "Mistral3ForConditionalGeneration",
    "MistralForCausalLM",
    "MistralModel",
    "MixtralForCausalLM",
    "NemotronHForCausalLM",
    "Ovis",
    "Phi3ForCausalLM",
    "Qwen2ForCausalLM",
    "Qwen2_5_VLForConditionalGeneration",
    "Qwen3ForCausalLM",
    "Qwen3MoeForCausalLM",
    "Qwen3VLForConditionalGeneration",
    "Qwen3VLMoeForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
)

# Architectures the plugin serves natively after upstream moved them to the Transformers backend.
_ADAPTED_ARCHS = (
    "Ernie4_5ForCausalLM",
    "ExaoneForCausalLM",
    "HunYuanDenseV1ForCausalLM",
    "HunYuanMoEV1ForCausalLM",
    "IQuestCoderForCausalLM",
    "InternLM3ForCausalLM",
    "LLaMAForCausalLM",
    "LlamaModel",
    "Qwen2Model",
    "Qwen2MoeForCausalLM",
    "SeedOssForCausalLM",
    "Starcoder2ForCausalLM",
)


@pytest.fixture(scope="module", autouse=True)
def _registered():
    register_model()


def _module_of(arch: str) -> str:
    model = ModelRegistry.models[arch]
    module_name = getattr(model, "module_name", None)
    return module_name if module_name is not None else model.model_cls.__module__


@pytest.mark.parametrize("arch", sorted(set(_VALIDATED_ARCHS + _ADAPTED_ARCHS)))
def test_hpu_architecture_resolves_to_native_model(arch):
    assert arch in ModelRegistry.models, f"{arch} is not registered"
    module = _module_of(arch)
    assert module != _TRANSFORMERS_BACKEND_MODULE, (
        f"{arch} resolves to the Transformers modeling backend, which does not run on HPU; register a native class")
