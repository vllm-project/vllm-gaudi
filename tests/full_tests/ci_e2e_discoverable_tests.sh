#!/bin/bash

# Exit immediately if a command exits with a non-zero status.
# This ensures that if any test fails, the script will stop.
set -e

# --- Configuration ---
# Defines the path to the vllm-gaudi directory.
# All test functions will use this variable.
VLLM_GAUDI_PREFIX=${VLLM_GAUDI_PREFIX:-"vllm-gaudi"}
echo $VLLM_GAUDI_PREFIX



# --- Loading and Generation tests ---
# Tests below create vllm.LLM instance within python scripts, and complete few prompts
# Prompts are not verified against anything, the aim of those tests is to fail if error is thrown during model load
# or generation
# for implementation details see:
#   tests/full_tests/generate.py
#   tests/models/language/generation/generation_mm.py
#   tests/models/language/generation/generation_mm_multi.py

# Gemma3 with image input
_run_gemma3_load_generate_test() {
    echo "➡️ Testing gemma-3-4b-it..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/generation_mm.py" --model-card-path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/gemma-3-4b-it.yaml"
    echo "✅ Test with multimodal-support with gemma-3-4b-it passed."
    echo "➡️ Testing gemma-3-4b-it with multiple images(applying sliding_window)..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/generation_mm_multi.py" --model-card-path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/gemma-3-27b-it.yaml"
    echo "✅ Test with multimodal-support with multiple images gemma-3-27b-it passed."
}

# HunYuan V1 dense: upstream serves it on the Transformers backend; the plugin vendors the native model.
# Called from _run_basic_load_generate_test: a 9th load_generate_c member would run that group sequentially.
_run_hunyuan_dense_load_generate_test() {
    echo "➡️ Testing Hunyuan-0.5B-Instruct..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model tencent/Hunyuan-0.5B-Instruct --max-model-len 4096
    echo "✅ Test with Hunyuan-0.5B-Instruct passed."
}

# Basic model test
_run_basic_load_generate_test() {
    echo "➡️ Testing basic model with vllm-hpu plugin v1..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model facebook/opt-125m
    echo "✅ Test with basic model passed."
    _run_hunyuan_dense_load_generate_test
}

# Qwen2-MoE: upstream serves it on the Transformers backend; the plugin builds it with the HPU Qwen3-MoE model
_run_qwen2_moe_load_generate_test() {
    echo "➡️ Testing Qwen1.5-MoE-A2.7B..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model Qwen/Qwen1.5-MoE-A2.7B
    echo "✅ Test with Qwen1.5-MoE-A2.7B passed."
}

# Tensor parallel size 2
_run_tp2_load_generate_test() {
    echo "➡️ Testing tensor parallel size 2 with vllm-hpu plugin v1..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model facebook/opt-125m --tensor-parallel-size 2
    echo "✅ Test with tensor parallel size 2 passed."
}

# Pipeline parallel size 2: generations scored against a single-stage engine (2 cards)
_run_pp2_generate_test() {
    echo "➡️ Testing pipeline parallel size 2..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/pipeline_parallel.py" --chunked-prefill
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/pipeline_parallel.py" --async-scheduling
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/pipeline_parallel.py" --ngram-tokens 3
    echo "✅ Test with pipeline parallel size 2 passed."
}

# MLA and MoE test
_run_mla_moe_load_generate_test() {
    echo "➡️ Testing MLA and MoE with vllm-hpu plugin v1..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model deepseek-ai/DeepSeek-V2-Lite-Chat --trust-remote-code
    echo "✅ Test with deepseek v2 lite passed."
}

# EXAONE 3.5: upstream serves it on the Transformers backend; the plugin maps it onto Llama
_run_exaone3_load_generate_test() {
    echo "➡️ Testing EXAONE-3.5-2.4B-Instruct..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct --trust-remote-code
    echo "✅ Test with EXAONE-3.5-2.4B-Instruct passed."
}

# Granite + INC test
_run_granite_inc_load_generate_test() {
    echo "➡️ Testing granite-8b + inc with vllm-hpu plugin v1..."
    QUANT_CONFIG="${VLLM_GAUDI_PREFIX}/tests/models/language/generation/inc_unit_scale_quant.json" \
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model ibm-granite/granite-3.3-2b-instruct --trust-remote-code --quantization inc --kv_cache_dtype fp8_inc
    echo "✅ Test with granite + inc passed."
}

# Deepseek v2 + INC test
_run_deepseek_v2_inc_load_generate_test() {
    echo "➡️ Testing deepseek_v2 + inc with vllm-hpu plugin v1..."
    QUANT_CONFIG="${VLLM_GAUDI_PREFIX}/tests/models/language/generation/inc_unit_scale_quant.json" \
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model deepseek-ai/DeepSeek-V2-Lite-Chat --trust-remote-code --quantization inc --kv_cache_dtype fp8_inc
    echo "✅ Test with deepseek_v2 + inc passed."
}

# Deepseek v2 + INC + dynamic quantization + TP2
_run_deepseek_v2_inc_dynamic_tp2_load_generate_test() {
    echo "➡️ Testing deepseek_v2 + inc dynamic quantization + tp2..."
    QUANT_CONFIG="${VLLM_GAUDI_PREFIX}/tests/models/language/generation/inc_dynamic_quant.json" \
    VLLM_SKIP_WARMUP=true RUNTIME_SCALE_PATCHING=0 python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model deepseek-ai/DeepSeek-V2-Lite-Chat --trust-remote-code --quantization inc --tensor-parallel-size 2
    echo "✅ Test with deepseek_v2 + inc dynamic quantization + tp2 successful."
}

# Qwen3-8B-FP8 + INC requant
_run_qwen3_inc_dynamic_load_generate_test() {
    echo "➡️ Testing Qwen3-8B-FP8 + inc requant FP8 model + dynamic quant..."
    QUANT_CONFIG="${VLLM_GAUDI_PREFIX}/tests/models/language/generation/inc_dynamic_quant.json" VLLM_HPU_FORCE_CHANNEL_FP8=false \
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=true RUNTIME_SCALE_PATCHING=0 \
    python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model Qwen/Qwen3-8B-FP8 --trust-remote-code
    echo "✅ Test with Qwen3-8B-FP8 + inc requant FP8 model + dynamic quant passed."
}

# DS + blockfp8 + static scaling + FP8 KV
# The lazy mode works on 1.24.0-272
_run_dsv2_blockfp8_static_scaling_fp8kv_load_generate_test() {
    echo "➡️ Testing Deepseek-V2-Lite-Chat-FP8 + blockfp8 + static scaling + FP8 KV..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model INC4AI/DeepSeek-V2-Lite-Chat-BF16-FP8-STATIC-FP8-KV-TEST-ONLY --trust-remote-code
    echo "✅ Test with Deepseek-V2-Lite-Chat-FP8 + blockfp8 + static scaling + FP8 KV successful."
}

# QWEN3 + FP8 Attn(FP8 QGA test)
# The lazy mode works on 1.24.0-272
_run_qwen3_8b_fp8_attn_static_scaling_fp8kv_test() {
    echo "➡️ Testing Qwen3-8B + static scaling + FP8 Attn..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model INC4AI/Qwen3-8B-FP8_STATIC-FP8-Attn-LLMC-Test-Only --trust-remote-code --kv_cache_dtype fp8_inc
    echo "✅ Test with Qwen3-8B + static scaling + FP8 Attn successful."
}

# DS + blockfp8 + static scaling + FP8 QKV
# The lazy mode works on 1.24.0-272
_run_dsv2_blockfp8_static_scaling_fp8qkv_load_generate_test() {
    echo "➡️ Testing Deepseek-V2-Lite-Chat-FP8 + blockfp8 + static scaling + FP8 QKV..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model Intel/DeepSeek-V2-Lite-Chat-BF16-FP8-STATIC-FP8-QKV-TEST-ONLY --trust-remote-code --kv_cache_dtype fp8_inc
    echo "✅ Test with Deepseek-V2-Lite-Chat-FP8 + blockfp8 + static scaling + FP8 QKV successful."
}

# QWEN3 + blockfp8 + dynamic scaling
_run_qwen3_blockfp8_dynamic_scaling_load_generate_test() {
    echo "➡️ Testing Qwen3-8B-FP8 + blockfp8 + dynamic scaling..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model Qwen/Qwen3-8B-FP8 --trust-remote-code
    echo "✅ Test with Qwen3-8B-FP8 + blockfp8 + dynamic scaling successful."
}

# QWEN3 compressed tensor + dynamic scaling
_run_qwen3_compressed_tensor_dynamic_scaling_load_generate_test() {
    echo "➡️ Testing Qwen3-8B-FP8-dynamic + compressed-tensor + dynamic scaling..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model RedHatAI/Qwen3-8B-FP8-dynamic --trust-remote-code
    echo "✅ Test with Qwen3-8B-FP8-dynamic + compressed-tensor + dynamic scaling successful."
}

# RedHatAI/Meta-Llama-3-8B-Instruct-FP8 Per-tensor F8 static scales
_run_llama3_per_tensor_scaling_load_generate_test() {
    echo "➡️ Testing RedHatAI/Meta-Llama-3-8B-Instruct-FP8 + per tensor scaling..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model RedHatAI/Meta-Llama-3-8B-Instruct-FP8 --trust-remote-code
    echo "✅ Test with RedHatAI/Meta-Llama-3-8B-Instruct-FP8 + per tensor scaling successful."
}

# nvidia/Llama-3.1-8B-Instruct-FP8 Per-tensor F8 static scales
_run_llama3_modelopt_per_tensor_scaling_load_generate_test() {
    echo "➡️ Testing nvidia/Llama-3.1-8B-Instruct-FP8 + per tensor scaling..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model nvidia/Llama-3.1-8B-Instruct-FP8 --trust-remote-code --kv_cache_dtype fp8_inc
    echo "✅ Test with nvidia/Llama-3.1-8B-Instruct-FP8 + per tensor scaling successful."
}


# inc calibration and quantization of granite.
# quantization test must run after calibration test as it is using files generated by calibration test.
run_granite_inc_calibration_and_quantization_load_generate_test() {
    echo "Testing inc calibration on granite"
    QUANT_CONFIG=${VLLM_GAUDI_PREFIX}/tests/models/language/generation/inc_measure.json VLLM_CONTIGUOUS_PA=False HABANA_VISIBLE_DEVICES=all VLLM_SKIP_WARMUP=True \
    python -u ${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py --model ibm-granite/granite-3.3-2b-instruct --trust-remote-code --quantization inc
    if [ $? -ne 0 ]; then
        echo "Error: Test failed for inc calibration on granite" >&2
        exit -1
    fi
    echo "Test with inc calibration on granite passed"

    echo "Testing inc quantization with hw aligned scales on granite"
    QUANT_CONFIG=${VLLM_GAUDI_PREFIX}/tests/models/language/generation/inc_maxabs_hw_quant.json VLLM_CONTIGUOUS_PA=False HABANA_VISIBLE_DEVICES=all VLLM_SKIP_WARMUP=True \
    python -u ${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py --model ibm-granite/granite-3.3-2b-instruct --trust-remote-code --quantization inc --kv_cache_dtype fp8_inc
    if [ $? -ne 0 ]; then
        echo "Error: Test failed for inc quantization with hw aligned scales on granite" >&2
        exit -1
    fi
    echo "Test with inc calibration and quantization with hw aligned scales on granite passed"
}

_run_granite_4_h_load_generate_test() {
    echo "➡️ Testing granite-4.0-h-small..."
    RUNTIME_SCALE_PATCHING=1 \
    VLLM_SKIP_WARMUP=true \
    \
    python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" \
        --model ibm-granite/granite-4.0-h-small \
        --block-size 128 \
        --dtype bfloat16 \
        --tensor-parallel-size 1 \
        --max-model-len 43008 \
        --gpu-memory-utilization 0.5 \
        --max-num-seqs 32 \
        --max-num-batched-tokens 8192 \
        --override-generation-config '{"temperature":0}' \
        --enable-chunked-prefill \
        --no-enable-prefix-caching
    echo "✅ Test with granite-4.0-h-small passed."
}

# AWQ test
_run_awq_load_generate_test() {
    echo "➡️ Testing awq inference with vllm-hpu plugin v1..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model TheBloke/Llama-2-7B-Chat-AWQ --dtype bfloat16 --quantization awq_hpu
    echo "✅ Test with awq passed."
}

# GPTQ test
_run_gptq_load_generate_test() {
    echo "➡️ Testing gptq inference with vllm-hpu plugin v1..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model TheBloke/Llama-2-7B-Chat-GPTQ --dtype bfloat16 --quantization gptq_hpu
    echo "✅ Test with gptq passed."
}

# Compressed w4a16 channelwise
_run_compressed_w4a16_channelwise_load_generate_test() {
    echo "➡️ Testing compressed w4a16 (channelwise) inference..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model nm-testing/tinyllama-oneshot-w4a16-channel-v2 --dtype bfloat16
    echo "✅ Test with compressed w4a16 (channelwise) passed."
}

# Compressed w4a16 MoE with g_idx (nm-testing/test-w4a16-mixtral-actorder-group)
# retired: vllm#54809 permanently removed GPTQ group/dynamic activation
# ordering support on every backend, not just HPU. Any checkpoint declaring
# actorder=group/dynamic (this model's checkpoint) is now rejected upstream
# during compressed-tensors config parsing before hardware dispatch, so this
# test can no longer pass on CUDA either. No HPU-side fix is possible.

# Llama-3.3-70B-Instruct-FP8-dynamic + INC dynamic quant
_run_llama3_70b_inc_dynamic_quant_load_generate_test() {
    echo "➡️ Testing Llama-3.3-70B-Instruct-FP8-dynamic + inc dynamic quant in torch.compile mode ..."
    QUANT_CONFIG="${VLLM_GAUDI_PREFIX}/calibration/quantization_config/maxabs_quant_dynamic_quantization_weight_pcs_pow2.json" \
    RUNTIME_SCALE_PATCHING=0 VLLM_SKIP_WARMUP=true VLLM_DYNAMIC_KV_QUANT=1 \
    python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/generate.py" --model RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic --max-model-len 2048
    echo "✅ Test with Llama-3.3-70B-Instruct-FP8-dynamic + inc dynamic quant in torch.compile mode passed."
}


# Multimodal-support with qwen2.5-vl
_run_qwen2_5_vl_load_generate_test() {
    echo "➡️ Testing Qwen2.5-VL-7B..."
    VLLM_SKIP_WARMUP=true VLLM_CONTIGUOUS_PA=False \
    python -u "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/generation_mm.py" --model-card-path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/qwen2.5-vl-7b.yaml"
    echo "✅ Test with multimodal-support with qwen2.5-vl-7b passed."
}


# Multimodal-support with qwen2.5-vl with warmup (small max model len and max num seqs) and torch.compile
_run_qwen2_5_vl_compile_warmup_test() {
    echo "➡️ Testing Qwen2.5-VL-7B with full warmup under tight limits and torch.compile..."
    VLLM_SKIP_WARMUP=false VLLM_CONTIGUOUS_PA=False \
    python -u "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/generation_mm.py" --model-card-path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/qwen2.5-vl-7b-small-ctx.yaml"
    echo "✅ Test Qwen2.5-VL-7B with full restricted warmup and torch.compile passed."
}

# Multimodal-support with qwen2.5-vl: video warmup at an explicit shape, then a real video of that shape
_run_qwen2_5_vl_video_warmup_test() {
    echo "➡️ Testing Qwen2.5-VL-7B with video warmup..."
    VLLM_SKIP_WARMUP=false VLLM_CONTIGUOUS_PA=False \
    python -u "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/generation_mm.py" --model-card-path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/qwen2.5-vl-7b-video-warmup.yaml"
    echo "✅ Test Qwen2.5-VL-7B with video warmup passed."
}

# Multimodal-support with qwen3-vl
_run_qwen3_vl_load_generate_test() {
    echo "➡️ Testing Qwen3-VL-32B..."
    VLLM_SKIP_WARMUP=true VLLM_CONTIGUOUS_PA=False \
    python -u "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/generation_mm.py" --model-card-path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/qwen3-vl-32b.yaml"
    echo "✅ Test with multimodal-support with qwen3-vl-32b passed."
}

# Multimodal-support with ernie4.5-vl
_run_ernie4.5_vl_test() {
    echo "➡️ Testing Ernie4.5-VL-28B-A3B..."
    VLLM_SKIP_WARMUP=true \
    python -u "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/generation_mm.py" --model-card-path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/ernie4.5-vl-28b.yaml"
    echo "✅ Test with multimodal-support with ernie4.5-vl-28b passed."
}

# Multimodal-support with mistral-small-3
_run_mistral3_load_generate_test() {
    echo "➡️ Testing Mistral-Small-3.1-24B..."
    VLLM_SKIP_WARMUP=true VLLM_CONTIGUOUS_PA=False \
    python -u "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/generation_mm.py" --model-card-path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/mistral3-small.yaml"
    echo "✅ Test with multimodal-support with Mistral-Small-3.1-24B passed."
}

# Multimodal-support with deepseek-ocr
# (afierka): Disabling tests due to issues with torch compile mode. Tracking in GAUDISW-246895
# run_deepseek_ocr_vl_test() {
#     echo "➡️ Testing Deepseek OCR..."
#     PT_HPU_DISABLE_pass_remove_unnecessary_bmm_view=True VLLM_SKIP_WARMUP=true VLLM_CONTIGUOUS_PA=False \
#     python -u "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/generation_mm.py" --model-card-path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/deepseek-ocr.yaml"
#     echo "✅ Test with multimodal-support with deepseek-ocr passed."
# }

# --- LM-eval tests ---
# Tests below score models on lmeval tasks, usually gsm8k
# Final scores are verified against thresholds specified in .yaml config files in tests/full_tests/model_cards/*
# If the score is below the threshold, the test will fail. For implementation details see:
#   tests/models/language/generation/test_common.py

# GSM8K on granite-8b
_run_gsm8k_granite_test() {
    echo "➡️ Testing GSM8K on granite-8b..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/granite-8b.yaml"
    echo "✅ Test with granite-8b passed."
}

# GSM8K on granite-8b with async scheduling
_run_gsm8k_granite_async_test() {
    echo "➡️ Testing GSM8K on granite-8b with async scheduling..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True ASYNC_SCHEDULING=1 \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/granite-8b.yaml"
    echo "✅ Test with granite-8b + async_scheduling passed."
}

# GSM8K on deepseek v2 lite
_run_gsm8k_deepseek_test() {
    echo "➡️ Testing GSM8K on deepseek v2 lite..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/DeepSeek-V2-Lite-chat.yaml"
    echo "✅ GSM8K Test with deepseek v2 lite passed."
}


# GSM8K on QWEN3-30B-A3B
_run_gsm8k_qwen3_30b_test() {
    echo "➡️ Testing GSM8K on QWEN3-30B-A3B..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True TP_SIZE=2 \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/Qwen3-30B-A3B.yaml"
    echo "✅ Test with QWEN3-30B-A3B passed."
}

# GPQA-diamond online eval on Kimi-K2.6 (TP=8, expert parallel).
# Launches a vLLM OpenAI server, runs lm-eval as a local-chat-completions
# client, and gates on the accuracy thresholds in the config yaml.
# Requires HF_TOKEN with access to the gated Idavidrein/gpqa dataset.
# Disabled: without the run_ prefix CI does not discover it. Rename it back to
# run_gpqa_kimi_k26_test and restore the commands below to enable it.
_run_gpqa_kimi_k26_test() {
    echo "⏭️  Skipping GPQA-diamond on Kimi-K2.6 (disabled)."
    # echo "➡️ Testing GPQA-diamond on Kimi-K2.6..."
    # cd "${VLLM_GAUDI_PREFIX}/tests/full_tests/gpqa_eval" && \
    # bash run-tests.sh -c configs/Kimi-K2.6.yaml
    # echo "✅ Test with GPQA-diamond on Kimi-K2.6 passed."
}


# LongBench on Intel/Qwen3-30B-A3B-FP8-Static-Test-Only (baseline, no fsdpa_slicing)
# Requires: pip install 'lm_eval[longbench]'
_run_longbench_qwen3_30b_fp8_static_test() {
    echo "➡️ Testing LongBench (longbench_triviaqa) on Intel/Qwen3-30B-A3B-FP8-Static-Test-Only..."
    pip install 'lm_eval[longbench]' --quiet
    VLLM_CONTIGUOUS_PA=False ENABLE_APC=False VLLM_SKIP_WARMUP=True PT_HPU_LAZY_MODE=0 TP_SIZE=2 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=600 \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/Qwen3-30B-A3B-FP8-Static-longbench.yaml"
    echo "✅ LongBench test with Intel/Qwen3-30B-A3B-FP8-Static-Test-Only passed."
}

# LongBench on Intel/Qwen3-30B-A3B-FP8-Static-Test-Only with BF16 KV cache and fsdpa slicing in torch.compile mode
# Requires: pip install 'lm_eval[longbench]'
_run_longbench_qwen3_30b_fp8_static_bf16_fsdpa_slicing_compile_test() {
    echo "➡️ Testing LongBench (longbench_triviaqa) on Intel/Qwen3-30B-A3B-FP8-Static-Test-Only with BF16 KV cache + enable_fsdpa_slicing + PT_HPU_LAZY_MODE=0..."
    pip install 'lm_eval[longbench]' --quiet
    VLLM_CONTIGUOUS_PA=False ENABLE_APC=False VLLM_SKIP_WARMUP=True PT_HPU_LAZY_MODE=0 TP_SIZE=2 \
    VLLM_BUCKETING_STRATEGY=pad VLLM_HPU_FSDPA_SLICE_ENABLED=true \
    VLLM_HPU_FSDPA_SLICE_SEQ_LEN_THLD=8192 VLLM_HPU_FSDPA_SLICE_CHUNK_SIZE=4096 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=600 \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/Qwen3-30B-A3B-FP8-Static-longbench.yaml"
    echo "✅ LongBench test with Intel/Qwen3-30B-A3B-FP8-Static-Test-Only + BF16 KV cache + enable_fsdpa_slicing + PT_HPU_LAZY_MODE=0 passed."
}

# LongBench on Intel/Qwen3-30B-A3B-FP8-Static-Test-Only with FP8 KV cache and fsdpa slicing in torch.compile mode
# Requires: pip install 'lm_eval[longbench]'
_run_longbench_qwen3_30b_fp8_static_fp8_fsdpa_slicing_compile_test() {
    echo "➡️ Testing LongBench (longbench_triviaqa) on Intel/Qwen3-30B-A3B-FP8-Static-Test-Only with KV_CACHE_DTYPE=fp8_inc + enable_fsdpa_slicing + PT_HPU_LAZY_MODE=0..."
    pip install 'lm_eval[longbench]' --quiet
    VLLM_CONTIGUOUS_PA=False ENABLE_APC=False VLLM_SKIP_WARMUP=True PT_HPU_LAZY_MODE=0 TP_SIZE=2 KV_CACHE_DTYPE=fp8_inc \
    VLLM_BUCKETING_STRATEGY=pad VLLM_HPU_FSDPA_SLICE_ENABLED=true \
    VLLM_HPU_FSDPA_SLICE_SEQ_LEN_THLD=8192 VLLM_HPU_FSDPA_SLICE_CHUNK_SIZE=4096 \
    VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=600 \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/Qwen3-30B-A3B-FP8-Static-longbench.yaml"
    echo "✅ LongBench test with Intel/Qwen3-30B-A3B-FP8-Static-Test-Only + KV_CACHE_DTYPE=fp8_inc + enable_fsdpa_slicing + PT_HPU_LAZY_MODE=0 passed."
}


# GSM8K on Qwen3.5-35B-A3B
# This test requires new transformers and huggingface_hub versions for Qwen3.5 model support, once VLLM supports latest transfomer,
# we can remove the pip version pinning and restoration in this test and just rely on the environment having the right versions.
_run_gsm8k_qwen35_35b_a3b_test() {
    echo "➡️ Testing GSM8K on Qwen3.5-35B-A3B..."
    VLLM_SKIP_WARMUP=True ENABLE_APC=False VLLM_FUSED_BLOCK_SOFTMAX_ADJUSTMENT=False VLLM_GRAPH_RESERVED_MEM=0.8 \
    VLLM_PROMPT_BS_BUCKET_MAX=32 \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/qwen3.5-35b-a3b.yaml"
    echo "✅ Test with Qwen3.5-35B-A3B passed."
}


# GSM8K on Qwen3.6-35B-A3B
# This test requires new transformers and huggingface_hub versions for Qwen3.6 model support, once VLLM supports latest transfomer,
# we can remove the pip version pinning and restoration in this test and just rely on the environment having the right versions.
_run_gsm8k_qwen36_35b_a3b_test() {
    echo "➡️ Testing GSM8K on Qwen3.6-35B-A3B..."
    VLLM_SKIP_WARMUP=True ENABLE_APC=False VLLM_FUSED_BLOCK_SOFTMAX_ADJUSTMENT=False VLLM_GRAPH_RESERVED_MEM=0.1 \
    VLLM_PROMPT_BS_BUCKET_MAX=32 \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/qwen3.6-35b-a3b.yaml"
    echo "✅ Test with Qwen3.6-35B-A3B passed."
}

# GSM8K on gemma-4-E4B (YOCO / KV-sharing model)
_run_gsm8k_gemma4_e4b_test() {
    echo "➡️ Testing GSM8K on gemma-4-E4B-it..."
    VLLM_SKIP_WARMUP=True \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" \
        --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/gemma-4-E4B-it.yaml"
    echo "✅ Test with gemma-4-E4B-it passed."
}

# GSM8K on gemma-4-31B
_run_gsm8k_gemma4_31b_test() {
    echo "➡️ Testing GSM8K on gemma-4-31B-it..."
    TP_SIZE=4 VLLM_SKIP_WARMUP=True \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" \
        --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/gemma-4-31B-it.yaml"
    echo "✅ Test with gemma-4-31B-it passed."
}

# GSM8K on gemma-4-26B-A4B (MoE)
_run_gsm8k_gemma4_26b_test() {
    echo "➡️ Testing GSM8K on gemma-4-26B-A4B-it..."
    TP_SIZE=4 VLLM_SKIP_WARMUP=True \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" \
        --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/gemma-4-26B-A4B-it.yaml"
    echo "✅ Test with gemma-4-26B-A4B-it passed."
}

# GSM8K on phi-4
_run_gsm8k_phi4_test() {
    echo "➡️ Testing GSM8K on phi-4..."
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" \
        --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/phi-4.yaml"
    echo "✅ Test with phi-4 passed."
}

# GSM8K on phi-4 with TP=2
_run_gsm8k_phi4_tp2_test() {
    echo "➡️ Testing GSM8K on phi-4 with TP=2..."
    TP_SIZE=2 \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" \
        --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/phi-4.yaml"
    echo "✅ Test with phi-4 TP=2 passed."
}

# GSM8K on Phi-4-mini-instruct
_run_gsm8k_phi4_mini_test() {
    echo "➡️ Testing GSM8K on Phi-4-mini-instruct..."
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" \
        --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/Phi-4-mini-instruct.yaml"
    echo "✅ Test with Phi-4-mini-instruct passed."
}

# GSM8K on Phi-4-mini-instruct with max_model_len 16384 (LongRoPE long factors)
_run_gsm8k_phi4_mini_16k_test() {
    echo "➡️ Testing GSM8K on Phi-4-mini-instruct with max_model_len 16384 (LongRoPE long factors)..."
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/models/language/generation/test_common.py" \
        --model_card_path "${VLLM_GAUDI_PREFIX}/tests/full_tests/model_cards/Phi-4-mini-instruct-16k.yaml"
    echo "✅ Test with Phi-4-mini-instruct 16k passed."
}

# --- Spec decode tests ---
# Tests below check if speculative decoding is matching accept rate specified as an argument.
# If the accept rate is below the threshold, the test will fail. The same applies for accuracy rate.
# For implementation details see:
#   tests/full_tests/spec_decode.py

# Preemption test
run_preemption_test() {
    echo "➡️ Testing preemption handling..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/preemption.py"
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/preemption.py" --async-scheduling
    echo "✅ Test with preemption handling passed."
}

# Output row order and logprobs with prefills and decodes sharing steps
run_row_order_test() {
    echo "➡️ Testing output row order and logprobs..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/row_order.py"
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/row_order.py" --async-scheduling
    VLLM_MERGED_PREFILL=true VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/row_order.py"
    VLLM_MERGED_PREFILL=true VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/row_order.py" --async-scheduling
    echo "✅ Test with output row order and logprobs passed."
}

# Spec decode with ngram
_run_spec_decode_ngram_test() {
    echo "➡️ Testing Spec-decode with ngram..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True python "${VLLM_GAUDI_PREFIX}/tests/full_tests/spec_decode.py" --task ngram --assert_accept_rate 0.25 --osl 1024 --assert_misses_not_drafted
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True python "${VLLM_GAUDI_PREFIX}/tests/full_tests/spec_decode.py" --task ngram --accuracy_rate 0.75
    echo "✅ Test with spec decode with ngram passed."
}

# Spec decode with eagle3
# eagle3 acceptance floors: about 0.05 below the lowest rate measured on Gaudi 2 and 3. Greedy acceptance on these
# prompts moves by up to 0.1 with small numeric changes, so the floors only catch a broken draft path.
_run_spec_decode_eagle3_test() {
    echo "➡️ Testing Spec-decode with eagle3..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True python "${VLLM_GAUDI_PREFIX}/tests/full_tests/spec_decode.py" --task eagle3 --assert_accept_rate 0.62 --osl 2048
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True python "${VLLM_GAUDI_PREFIX}/tests/full_tests/spec_decode.py" --task eagle3 --accuracy_rate 0.63
    echo "✅ Test with spec decode with eagle3 passed."
}

# Spec decode with eagle3 and num_speculative_tokens = 2
_run_spec_decode_eagle3_num_spec_2_test() {
    echo "➡️ Testing Spec-decode with eagle3 and num_speculative_tokens = 2..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True python "${VLLM_GAUDI_PREFIX}/tests/full_tests/spec_decode.py" --task eagle3 --assert_accept_rate 0.48 --osl 2048 --num_spec_tokens 2
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True python "${VLLM_GAUDI_PREFIX}/tests/full_tests/spec_decode.py" --task eagle3 --accuracy_rate 0.59 --num_spec_tokens 2
    echo "✅ Test with spec decode with eagle3 and num_speculative_tokens = 2 passed."
}

# Spec decode with eagle (Llama 3 8B + EAGLE-LLaMA3.1)
_run_spec_decode_eagle_test() {
    echo "➡️ Testing Spec-decode with eagle..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True python "${VLLM_GAUDI_PREFIX}/tests/full_tests/spec_decode.py" --task eagle --assert_accept_rate 0.39 --osl 2048
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True python "${VLLM_GAUDI_PREFIX}/tests/full_tests/spec_decode.py" --task eagle --accuracy_rate 0.65
    echo "✅ Test with spec decode with eagle passed."
}

# Spec decode with the DeepSeek-V3 eagle MTP drafter. Both checkpoints have random weights, so this only checks
# that the drafter loads and proposes drafts; there is no acceptance or accuracy threshold.
_run_spec_decode_eaglemtp_test() {
    echo "➡️ Testing Spec-decode with DeepSeek eagle MTP..."
    VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True python "${VLLM_GAUDI_PREFIX}/tests/full_tests/spec_decode.py" --task deepseek_eaglemtp --osl 2048 --assert_drafts
    echo "✅ Test with spec decode with DeepSeek eagle MTP passed."
}

# --- Parallel group runners ---
# Each run_*_parallel function below is CI-discoverable (its own matrix job) and runs
# its member _run_* tests concurrently, pinning each to a slice of HPU cards sized by
# that test's tensor-parallel degree. Members inherit the exported HABANA_VISIBLE_DEVICES
# (none set it themselves). If too few cards are visible, members run sequentially.
# set -e does not catch failures in backgrounded jobs, so each child's exit code is
# waited on explicitly; output is captured per-test and printed after the wait loop.
_run_parallel_on_card_slices() {
    local label="$1"; shift
    local fns=() tps=()
    while [[ "$#" -gt 0 ]]; do
        fns+=("$1"); tps+=("$2"); shift 2
    done

    local visible="${HABANA_VISIBLE_DEVICES:-all}"
    if [[ "$visible" == "all" ]]; then
        if command -v hl-smi >/dev/null 2>&1; then
            visible=$(hl-smi -Q index -f csv,noheader | tr -d ' ' | paste -sd, -)
        fi
        visible="${visible:-0,1,2,3,4,5,6,7}"
    fi
    local cards=()
    IFS=',' read -r -a cards <<< "$visible"

    local need=0 t
    for t in "${tps[@]}"; do need=$((need + t)); done

    local rc=0 i
    if [[ "${#cards[@]}" -lt "$need" ]]; then
        echo "⚠️  Only ${#cards[@]} HPU card(s) visible (${visible}); need ${need}. Running ${label} tests sequentially."
        # Call directly (no '|| rc=1'): keep set -e fail-fast inside each test so a
        # failing inner command (e.g. pytest) aborts instead of being masked.
        for i in "${!fns[@]}"; do
            "${fns[$i]}"
        done
        return 0
    fi

    echo "🚀 Running ${#fns[@]} ${label} tests in parallel across cards ${visible}..."
    local pids=() offset=0 len slice
    for i in "${!fns[@]}"; do
        len="${tps[$i]}"
        slice="$(IFS=,; echo "${cards[*]:offset:len}")"
        echo "   ${label} [${fns[$i]}] -> HABANA_VISIBLE_DEVICES=${slice}"
        HABANA_VISIBLE_DEVICES="$slice" "${fns[$i]}" > "${label}_${i}.log" 2>&1 &
        pids+=("$!")
        offset=$((offset + len))
    done

    for i in "${!pids[@]}"; do
        if wait "${pids[$i]}"; then
            echo "✅ ${label} [${fns[$i]}] passed"
        else
            echo "❌ ${label} [${fns[$i]}] FAILED"; rc=1
        fi
        echo "----- ${label} [${fns[$i]}] log -----"
        cat "${label}_${i}.log"
    done
    return "$rc"
}

# GSM8K on gemma-4 26B / 31B (TP=4 each) across the two 4-card halves of an
# 8-card host. E4B runs in run_long_mixed_parallel.
run_gsm8k_gemma4_parallel() {
    _run_parallel_on_card_slices gemma4 \
        _run_gsm8k_gemma4_26b_test 4 \
        _run_gsm8k_gemma4_31b_test 4
}

# GSM8K on phi-4 (1 card), phi-4 TP=2 (2 cards), Phi-4-mini 4k and 16k (1 card each),
# and spec decode eagle3 num_spec_2 / eagle3 / ngram (1 card each): 8 cards
run_gsm8k_phi4_spec_decode_parallel() {
    _run_parallel_on_card_slices phi4_spec_decode \
        _run_gsm8k_phi4_test 1 \
        _run_gsm8k_phi4_tp2_test 2 \
        _run_gsm8k_phi4_mini_test 1 \
        _run_gsm8k_phi4_mini_16k_test 1 \
        _run_spec_decode_eagle3_num_spec_2_test 1 \
        _run_spec_decode_eagle3_test 1 \
        _run_spec_decode_ngram_test 1
}

# The three LongBench variants share one checkpoint, and loading it several times
# at once is much slower, so they run one after another on one TP=2 slice. Each
# runs as its own process: set -e stays in force inside it (a function called as
# 'f || ...' runs with set -e off), and one failure does not skip the others.
_run_longbench_qwen3_30b_fp8_chain() {
    local rc=0 fn
    for fn in _run_longbench_qwen3_30b_fp8_static_test \
              _run_longbench_qwen3_30b_fp8_static_bf16_fsdpa_slicing_compile_test \
              _run_longbench_qwen3_30b_fp8_static_fp8_fsdpa_slicing_compile_test; do
        "$fn" &
        if ! wait "$!"; then
            echo "❌ longbench chain [${fn}] FAILED"
            rc=1
        fi
    done
    return "$rc"
}

# The longest tests that use few cards, on one host: GSM8K on Qwen3.6 / Qwen3.5
# 35B-A3B (1 card each), the LongBench chain (TP=2), spec decode with DeepSeek
# eagle MTP and eagle (1 card each), and GSM8K on gemma-4-E4B (1 card).
# lm_eval[longbench] is installed before any member starts, so no member imports
# lm_eval while pip changes it.
run_long_mixed_parallel() {
    pip install 'lm_eval[longbench]' --quiet
    _run_parallel_on_card_slices long_mixed \
        _run_gsm8k_qwen36_35b_a3b_test 1 \
        _run_gsm8k_qwen35_35b_a3b_test 1 \
        _run_longbench_qwen3_30b_fp8_chain 2 \
        _run_spec_decode_eaglemtp_test 1 \
        _run_spec_decode_eagle_test 1 \
        _run_gsm8k_gemma4_e4b_test 1
}

# Multimodal members load vLLM's default test image when they start. vLLM writes it
# into its cache in place, so a member could read it while another one is still
# downloading it. Fetch it once before the members start (they then find it ready).
_fetch_default_image_asset() {
    python -P -c "from vllm.assets.image import ImageAsset; ImageAsset('cherry_blossom').pil_image.load()" \
        || echo "⚠️  Could not pre-fetch the default test image; members will fetch it themselves."
}

# Load and generate, the longest single-card tests (1 card each)
run_load_generate_a_parallel() {
    _fetch_default_image_asset
    _run_parallel_on_card_slices load_generate_a \
        _run_gemma3_load_generate_test 1 \
        _run_dsv2_blockfp8_static_scaling_fp8qkv_load_generate_test 1 \
        _run_dsv2_blockfp8_static_scaling_fp8kv_load_generate_test 1 \
        _run_llama3_70b_inc_dynamic_quant_load_generate_test 1 \
        _run_gptq_load_generate_test 1 \
        _run_deepseek_v2_inc_load_generate_test 1 \
        _run_qwen2_5_vl_load_generate_test 1 \
        _run_qwen2_moe_load_generate_test 1
}

# Load and generate, single-card tests (1 card each)
run_load_generate_b_parallel() {
    _fetch_default_image_asset
    _run_parallel_on_card_slices load_generate_b \
        _run_ernie4.5_vl_test 1 \
        _run_awq_load_generate_test 1 \
        _run_qwen2_5_vl_compile_warmup_test 1 \
        _run_qwen3_vl_load_generate_test 1 \
        _run_mistral3_load_generate_test 1 \
        _run_granite_4_h_load_generate_test 1 \
        _run_qwen3_inc_dynamic_load_generate_test 1 \
        _run_exaone3_load_generate_test 1
}

# Load and generate, the shortest single-card tests (1 card each)
run_load_generate_c_parallel() {
    _run_parallel_on_card_slices load_generate_c \
        _run_llama3_per_tensor_scaling_load_generate_test 1 \
        _run_llama3_modelopt_per_tensor_scaling_load_generate_test 1 \
        _run_mla_moe_load_generate_test 1 \
        _run_qwen3_blockfp8_dynamic_scaling_load_generate_test 1 \
        _run_qwen3_compressed_tensor_dynamic_scaling_load_generate_test 1 \
        _run_qwen3_8b_fp8_attn_static_scaling_fp8kv_test 1 \
        _run_granite_inc_load_generate_test 1 \
        _run_basic_load_generate_test 1
}

# Load and generate: w4a16 (1 card), TP=2 (2 cards), DeepSeek-V2 INC dynamic TP=2 (2 cards), PP=2 (2 cards),
# Qwen2.5-VL video warmup (1 card): 8 cards
run_load_generate_tp_parallel() {
    _run_parallel_on_card_slices load_generate_tp \
        _run_compressed_w4a16_channelwise_load_generate_test 1 \
        _run_tp2_load_generate_test 2 \
        _run_deepseek_v2_inc_dynamic_tp2_load_generate_test 2 \
        _run_pp2_generate_test 2 \
        _run_qwen2_5_vl_video_warmup_test 1
}

# GSM8K on DeepSeek-V2-Lite (1 card), Qwen3-30B-A3B (TP=2), granite and granite async (1 card each)
run_gsm8k_small_models_parallel() {
    _run_parallel_on_card_slices gsm8k_small_models \
        _run_gsm8k_deepseek_test 1 \
        _run_gsm8k_qwen3_30b_test 2 \
        _run_gsm8k_granite_test 1 \
        _run_gsm8k_granite_async_test 1
}

# --- Other tests ---


# Embedding-model-support for v1
run_embedding_model_test() {
   echo "➡️ Testing Embedding-model-support for v1..."
   HABANA_VISIBLE_DEVICES=all VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=false python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/pooling.py" --model intfloat/e5-mistral-7b-instruct --trust-remote-code
   echo "✅ Embedding-model-support for v1 successful."
}

# pd_disaggregate_nixl_libfabric
run_pd_disaggregate_nixl_libfabric_test() {
    echo "➡️ Testing PD disaggregate through NIXL libfabric."
    git clone https://github.com/intel-staging/nixl.git -b v1.5.0_OFI
    # The wheel cache is keyed by NIXL version only; keep 1.5 OFI wheels apart from the 0.6 ones.
    cd nixl; WHEELS_CACHE_HOME=/workspace/hf_cache/wheels_cache_ofi_1.5 python install_nixl.py; cd ..
    rm -rf nixl
    (
        cd "${VLLM_GAUDI_PREFIX}/tests/unit_tests"
        DECODER_TP_SIZE=1 NIXL_BUFFER_DEVICE=hpu VLLM_NIXL_BACKEND=OFI bash run_accuracy_test.sh
    )
    echo "✅ PD disaggregate through NIXL libfabric."
}

run_pd_disaggregate_nixl_ucx_test() {
    echo "➡️ Testing PD disaggregate through NIXL UCX."
    WHEELS_CACHE_HOME=/workspace/hf_cache/wheels_cache_ucx python "${VLLM_GAUDI_PREFIX}/install_nixl.py"
    cd ${VLLM_GAUDI_PREFIX}/tests/unit_tests; DECODER_TP_SIZE=1 NIXL_BUFFER_DEVICE=hpu VLLM_NIXL_BACKEND=UCX bash run_accuracy_test.sh
    echo "✅ PD disaggregate through NIXL UCX."
}

# CPU Offloading connector
run_cpu_offloading_test() {
    echo "➡️ Testing CPU offlading."
    VLLM_SKIP_WARMUP=True \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/unit_tests/kv_offload/test_cpu_offloading.py"
    echo "✅ Test CPU offlading passed."
}

run_offloading_connector_test() {
    echo "➡️ Testing OffloadingConnector."
    VLLM_SKIP_WARMUP=True \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/unit_tests/kv_offload/offloading_connector"
    echo "✅ Test OffloadingConnector passed."
}

# Async-scheduling penalty correctness (regression for stale output_token_ids)
run_async_penalty_consistency_test() {
    echo "➡️ Testing async-scheduling penalty consistency..."
    VLLM_SKIP_WARMUP=true \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/full_tests/test_async_penalty_consistency.py"
    echo "✅ Test async-scheduling penalty consistency passed."
}

# A seeded request samples the same tokens under async scheduling with a chunked prompt as under sync scheduling, and
# in a padded decode batch as in a full one.
run_seeded_sampling_consistency_test() {
    echo "➡️ Testing seeded sampling consistency..."
    VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_SKIP_WARMUP=true \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/full_tests/test_seeded_sampling_consistency.py"
    echo "✅ Test seeded sampling consistency passed."
}

# Exact-ID sample logprobs (logprob_token_ids, beam search allowlists) in mixed batches, sync and async scheduling,
# eager and with the compiled sampler. The speculative decoding refusal runs on its own: it needs a second engine.
run_logprob_token_ids_test() {
    echo "➡️ Testing logprob_token_ids..."
    VLLM_SKIP_WARMUP=true \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/full_tests/test_logprob_token_ids.py" -k "not spec_decode"
    LOGPROB_TOKEN_IDS_ENFORCE_EAGER=0 VLLM_SKIP_WARMUP=true \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/full_tests/test_logprob_token_ids.py" -k "not spec_decode"
    VLLM_SKIP_WARMUP=true \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/full_tests/test_logprob_token_ids.py" -k spec_decode
    echo "✅ Test logprob_token_ids passed."
}

# thinking_token_budget ends the reasoning (sync, async, ngram spec decode)
run_thinking_token_budget_test() {
    echo "➡️ Testing thinking_token_budget..."
    local mode
    # One process per mode: the test runs its engine in-process.
    for mode in sync async ngram ngram_async; do
        THINKING_BUDGET_TEST_MODE="$mode" VLLM_SKIP_WARMUP=true \
        pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/full_tests/test_thinking_token_budget.py"
    done
    echo "✅ Test thinking_token_budget passed."
}

# min_tokens, logit_bias and min_p reach the logits processors (sync and async scheduling)
run_logits_processor_params_test() {
    echo "➡️ Testing min_tokens, logit_bias and min_p..."
    VLLM_SKIP_WARMUP=true \
    pytest -v -s "${VLLM_GAUDI_PREFIX}/tests/full_tests/test_logits_processor_params.py"
    echo "✅ Test min_tokens, logit_bias and min_p passed."
}

# A failed synchronous KV load: recomputed (sync and async scheduling) or failed, per kv_load_failure_policy
run_kv_load_failure_recovery_test() {
    echo "➡️ Testing recovery from a failed KV load..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/kv_load_failure_recovery.py"
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/kv_load_failure_recovery.py" --async-scheduling
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/kv_load_failure_recovery.py" --async-scheduling --policy fail
    echo "✅ Test recovery from a failed KV load passed."
}

# Upstream's own async-scheduler suite, run against HPUAsyncScheduler so the
# override is held to the contract it overrides. Needs no accelerator and takes
# seconds. --confcutdir keeps the vLLM root conftest out of the run, so the gate
# does not depend on upstream's test-only extras.
run_upstream_async_scheduler_gate() {
    echo "➡️ Testing HPUAsyncScheduler against the upstream async-scheduler suite..."
    local gate_dir vllm_root suite
    gate_dir=$(cd "${VLLM_GAUDI_PREFIX}/tests/full_tests" && pwd)
    vllm_root=$(cd "${VLLM_SRC_PREFIX:-${VLLM_GAUDI_PREFIX}/../vllm}" && pwd)
    suite="${vllm_root}/tests/v1/core/test_async_scheduler.py"
    if [ ! -f "${suite}" ]; then
        echo "❌ upstream suite not found at ${suite}; set VLLM_SRC_PREFIX to the vLLM source tree."
        return 1
    fi
    PYTHONPATH="${gate_dir}${PYTHONPATH:+:${PYTHONPATH}}" \
    pytest -v -p upstream_async_sched_plugin --confcutdir "${vllm_root}/tests/v1/core" "${suite}"
    echo "✅ Test HPUAsyncScheduler against the upstream async-scheduler suite passed."
}

# sleep mode
run_sleep_mode_test() {
    echo "Testing basic model with sleep mode / wake up functionality"
    HABANA_VISIBLE_DEVICES=all VLLM_SKIP_WARMUP=true VLLM_ENABLE_V1_MULTIPROCESSING=0 python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/sleep_mode.py" --model facebook/opt-125m
    echo "✅ Test with sleep mode passed."
}

# online model swap
run_online_model_swap_test() {
    echo "Testing basic model swap functionality"
    HABANA_VISIBLE_DEVICES=all VLLM_SKIP_WARMUP=true PT_HPU_LAZY_MODE=0 python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/online_model_swap.py"
    echo "✅ Test with online model swap passed."
}

# Structured output
run_structured_output_test() {
    echo "➡️ Testing structured output..."
    HABANA_VISIBLE_DEVICES=all VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/structured_outputs.py"
    HABANA_VISIBLE_DEVICES=all VLLM_MERGED_PREFILL=True VLLM_CONTIGUOUS_PA=False VLLM_SKIP_WARMUP=True python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/structured_outputs.py"
    echo "✅ Test with structured outputs passed."
}

# Structured output next to chunked prefills, sync scheduling
run_structured_output_chunked_prefill_test() {
    echo "➡️ Testing structured output next to chunked prefills..."
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/structured_output_chunked_prefill.py"
    VLLM_MERGED_PREFILL=true VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/structured_output_chunked_prefill.py"
    VLLM_SKIP_WARMUP=true python -u "${VLLM_GAUDI_PREFIX}/tests/full_tests/structured_output_chunked_prefill.py" --spec-decode ngram
    echo "✅ Test with structured output next to chunked prefills passed."
}

# --- Utility Functions ---

# Function to run all tests sequentially
launch_all_tests() {
    echo "🚀 Starting all test suites..."
    # _run_gemma3_load_generate_test
    _run_basic_load_generate_test
    _run_tp2_load_generate_test
    _run_pp2_generate_test
    _run_mla_moe_load_generate_test
    _run_granite_inc_load_generate_test
    _run_deepseek_v2_inc_load_generate_test
    _run_deepseek_v2_inc_dynamic_tp2_load_generate_test
    _run_qwen3_inc_dynamic_load_generate_test
    _run_dsv2_blockfp8_static_scaling_fp8kv_load_generate_test
    _run_qwen3_8b_fp8_attn_static_scaling_fp8kv_test
    _run_dsv2_blockfp8_static_scaling_fp8qkv_load_generate_test
    _run_qwen3_blockfp8_dynamic_scaling_load_generate_test
    _run_qwen3_compressed_tensor_dynamic_scaling_load_generate_test
    _run_llama3_per_tensor_scaling_load_generate_test
    _run_llama3_modelopt_per_tensor_scaling_load_generate_test
    run_granite_inc_calibration_and_quantization_load_generate_test
    _run_granite_4_h_load_generate_test
    _run_awq_load_generate_test
    _run_gptq_load_generate_test
    _run_compressed_w4a16_channelwise_load_generate_test
    # run_compressed_w4a16_moe_gidx_load_generate_test retired: see comment above
    # its (removed) definition -- vllm#54809 killed actorder=group upstream.
    _run_llama3_70b_inc_dynamic_quant_load_generate_test
    _run_qwen2_5_vl_load_generate_test
    _run_qwen2_5_vl_compile_warmup_test
    _run_qwen2_5_vl_video_warmup_test
    _run_qwen3_vl_load_generate_test
    _run_mistral3_load_generate_test
    _run_gsm8k_granite_test
    _run_gsm8k_granite_async_test
    _run_gsm8k_deepseek_test
    _run_gsm8k_qwen3_30b_test
    _run_gpqa_kimi_k26_test
    _run_longbench_qwen3_30b_fp8_static_test
    _run_longbench_qwen3_30b_fp8_static_bf16_fsdpa_slicing_compile_test
    _run_longbench_qwen3_30b_fp8_static_fp8_fsdpa_slicing_compile_test
    run_preemption_test
    run_row_order_test
    _run_spec_decode_eagle3_num_spec_2_test
    _run_spec_decode_eagle3_test
    _run_spec_decode_ngram_test
    _run_spec_decode_eagle_test
    _run_spec_decode_eaglemtp_test
    run_embedding_model_test
    run_pd_disaggregate_nixl_libfabric_test
    run_pd_disaggregate_nixl_ucx_test
    run_cpu_offloading_test
    run_offloading_connector_test
    run_async_penalty_consistency_test
    run_seeded_sampling_consistency_test
    run_logprob_token_ids_test
    run_thinking_token_budget_test
    run_logits_processor_params_test
    run_kv_load_failure_recovery_test
    run_upstream_async_scheduler_gate
    run_sleep_mode_test
    run_online_model_swap_test
    run_structured_output_test
    run_structured_output_chunked_prefill_test
    echo "🎉 All test suites passed successfully!"
}


# A simple usage function to guide the user
usage() {
  echo "Usage: $0 [function_name]"
  echo "If no function_name is provided, all tests will be run."
  echo ""
  echo "Available functions:"
  # This command lists all functions in this script that start with 'run_'
  declare -F | awk '{print "  - " $3}' | grep --color=never "run_"
}


# --- Script Entry Point ---

# Default to 'run_all_tests' if no function name is provided as an argument.
# The ${1:-run_all_tests} syntax means "use $1 if it exists, otherwise use 'run_all_tests'".
FUNCTION_TO_RUN=${1:-launch_all_tests}

# Check if the provided argument corresponds to a declared function in this script.
if declare -f "$FUNCTION_TO_RUN" > /dev/null
then
  # If the function exists, call it.
  "$FUNCTION_TO_RUN"
else
  # If the function doesn't exist, show an error and the usage guide.
  echo "❌ Error: Function '${FUNCTION_TO_RUN}' is not defined."
  echo ""
  usage
  exit 1
fi
