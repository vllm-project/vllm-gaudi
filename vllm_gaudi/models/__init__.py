from vllm.model_executor.models.registry import ModelRegistry


def register_model():
    from vllm_gaudi.models.gemma3_mm import HpuGemma3ForConditionalGeneration  # noqa: F401
    ModelRegistry.register_model(
        "Gemma3ForConditionalGeneration",  # Original architecture identifier in vLLM
        "vllm_gaudi.models.gemma3_mm:HpuGemma3ForConditionalGeneration")

    from vllm_gaudi.models.qwen2_5_vl import HpuQwen2_5_VLForConditionalGeneration  # noqa: F401
    ModelRegistry.register_model("Qwen2_5_VLForConditionalGeneration",
                                 "vllm_gaudi.models.qwen2_5_vl:HpuQwen2_5_VLForConditionalGeneration")

    from vllm_gaudi.models.ernie45_vl import HpuErnie4_5_VLMoeForConditionalGeneration  # noqa: F401
    ModelRegistry.register_model("Ernie4_5_VLMoeForConditionalGeneration",
                                 "vllm_gaudi.models.ernie45_vl:HpuErnie4_5_VLMoeForConditionalGeneration")

    from vllm_gaudi.models.ovis import HpuOvis  # noqa: F401
    ModelRegistry.register_model("Ovis", "vllm_gaudi.models.ovis:HpuOvis")

    from vllm_gaudi.models.qwen3_vl_moe import HpuQwen3_VLMoeForConditionalGeneration  # noqa: F401
    ModelRegistry.register_model("Qwen3VLMoeForConditionalGeneration",
                                 "vllm_gaudi.models.qwen3_vl_moe:HpuQwen3_VLMoeForConditionalGeneration")

    # HunYuanDenseV1ForCausalLM / HunYuanMoEV1ForCausalLM are intentionally not
    # overridden here: upstream vLLM (#53615) deleted the native
    # vllm.model_executor.models.hunyuan_v1 module our HPU subclasses derived
    # from and now serves both architectures through the Transformers modeling
    # backend. The override only added .contiguous() on the qk-norm reshape
    # views of the deleted HunYuanAttention, so it has nothing left to
    # specialize. The platform refuses the Transformers backend at startup.

    from vllm_gaudi.models.minimax_m2 import HpuMiniMaxM2ForCausalLM  # noqa: F401
    ModelRegistry.register_model("MiniMaxM2ForCausalLM", "vllm_gaudi.models.minimax_m2:HpuMiniMaxM2ForCausalLM")

    ModelRegistry.register_model("MiniMaxM3SparseForCausalLM",
                                 "vllm_gaudi.models.minimax_m3:HpuMiniMaxM3SparseForCausalLM")
    ModelRegistry.register_model("MiniMaxM3SparseForConditionalGeneration",
                                 "vllm_gaudi.models.minimax_m3:HpuMiniMaxM3SparseForConditionalGeneration")
    # Registered lazily by "module:class" string on purpose: do NOT add an eager
    # `from vllm_gaudi.models.pixtral import ...` here. That module reaches
    # vllm.model_executor.models.pixtral, which imports PixtralRotaryEmbedding /
    # position_ids_in_meshgrid - both removed by transformers 5.17.0
    # (huggingface/transformers#48105). register_model() runs from
    # load_general_plugins(), including inside vLLM's model-inspection
    # subprocess, so an eager import turned that one unimportable upstream
    # module into a ModelConfig ValidationError for every architecture.
    ModelRegistry.register_model("PixtralForConditionalGeneration",
                                 "vllm_gaudi.models.pixtral:HPUPixtralForConditionalGeneration")

    from vllm_gaudi.models.dots_ocr import HpuDotsOCRForCausalLM  # noqa: F401
    ModelRegistry.register_model("DotsOCRForCausalLM", "vllm_gaudi.models.dots_ocr:HpuDotsOCRForCausalLM")

    # SeedOssForCausalLM is intentionally not overridden: upstream vLLM (#59701)
    # deleted vllm.model_executor.models.seed_oss and now serves it through the
    # Transformers modeling backend. Our subclass added nothing on top of it.
    # The platform refuses the Transformers backend at startup.

    from vllm_gaudi.models.qwen3_moe import HpuQwen3MoeForCausalLM  # noqa: F401
    ModelRegistry.register_model("Qwen3MoeForCausalLM", "vllm_gaudi.models.qwen3_moe:HpuQwen3MoeForCausalLM")

    from vllm_gaudi.models.llama4 import HpuLlama4ForConditionalGeneration  # noqa: F401
    ModelRegistry.register_model("Llama4ForConditionalGeneration",
                                 "vllm_gaudi.models.llama4:HpuLlama4ForConditionalGeneration")

    from vllm_gaudi.models.gemma4 import HpuGemma4ForConditionalGeneration  # noqa: F401
    ModelRegistry.register_model("Gemma4ForConditionalGeneration",
                                 "vllm_gaudi.models.gemma4:HpuGemma4ForConditionalGeneration")

    import vllm_gaudi.models.deepseek_v2  # noqa: F401

    from vllm_gaudi.models.deepseek_ocr import HpuDeepseekOCRForCausalLM  # noqa: F401
    ModelRegistry.register_model("DeepseekOCRForCausalLM", "vllm_gaudi.models.deepseek_ocr:HpuDeepseekOCRForCausalLM")

    # Upstream vLLM migrated GPTBigCode/Starcoder2 to the Transformers modeling
    # backend, which does not trace cleanly under HPU warmup/bucketing. Register
    # the vendored native implementations so these architectures keep working on
    # Gaudi (e.g. StarCoder, granite-*-code).
    ModelRegistry.register_model("GPTBigCodeForCausalLM", "vllm_gaudi.models.gpt_bigcode:GPTBigCodeForCausalLM")
    ModelRegistry.register_model("Starcoder2ForCausalLM", "vllm_gaudi.models.starcoder2:Starcoder2ForCausalLM")
    # Same for Phi3 (vllm-project/vllm#66559): the Transformers backend attention
    # reshape assumes flattened tokens, so warmup fails on HPU's [batch, seq] layout.
    ModelRegistry.register_model("Phi3ForCausalLM", "vllm_gaudi.models.phi3:Phi3ForCausalLM")
    # Same for ERNIE 4.5 dense (vllm-project/vllm#69087).
    ModelRegistry.register_model("Ernie4_5ForCausalLM", "vllm_gaudi.models.ernie45:Ernie4_5ForCausalLM")
    # Same for Qwen2 (vllm-project/vllm#66821), through upstream's native Qwen3 model.
    ModelRegistry.register_model("Qwen2ForCausalLM", "vllm_gaudi.models.qwen2:HpuQwen2ForCausalLM")
    ModelRegistry.register_model("Qwen2Model", "vllm_gaudi.models.qwen2:HpuQwen2ForCausalLM")
    # Same for Qwen2-MoE (vllm-project/vllm#66827), through the HPU Qwen3-MoE model.
    ModelRegistry.register_model("Qwen2MoeForCausalLM", "vllm_gaudi.models.qwen2_moe:HpuQwen2MoeForCausalLM")
    # Same for Llama (vllm-project/vllm#66547), whose native class upstream still ships; it also dropped the
    # LLaMAForCausalLM alias. InternLM3 and IQuestCoder used that class too until vllm-project/vllm#66416.
    for arch in ("LlamaForCausalLM", "LLaMAForCausalLM", "LlamaModel", "MistralModel", "InternLM3ForCausalLM",
                 "IQuestCoderForCausalLM"):
        ModelRegistry.register_model(arch, "vllm.model_executor.models.llama:LlamaForCausalLM")
    # Same for EXAONE 3 (vllm-project/vllm#66416), through Llama with its weight and config names mapped.
    ModelRegistry.register_model("ExaoneForCausalLM", "vllm_gaudi.models.exaone:ExaoneForCausalLM")

    import vllm_gaudi.models.gptoss_mxfp4  # noqa: F401
    import vllm_gaudi.models.qwen3_next  # noqa: F401
    import vllm_gaudi.models.qwen3_5  # noqa: F401
    import vllm_gaudi.models.kimi_k25_vit  # noqa: F401
    import vllm_gaudi.models.kimi_k25  # noqa: F401

    # Qwen4Exp (Qwen3.8-Flash-Next): self-contained HPU port. Upstream's
    # nvidia/ package imports CUDA-only custom ops at module scope, so the
    # upstream classes cannot load on Gaudi; register the HPU replacements
    # for both architecture identifiers before vLLM resolves the model.
    from vllm_gaudi.models.qwen4_exp import HpuQwen4ExpForCausalLM  # noqa: F401
    ModelRegistry.register_model("Qwen4ExpForCausalLM", "vllm_gaudi.models.qwen4_exp:HpuQwen4ExpForCausalLM")
    ModelRegistry.register_model("Qwen4ExpForConditionalGeneration",
                                 "vllm_gaudi.models.qwen4_exp:HpuQwen4ExpForConditionalGeneration")
