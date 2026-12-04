#!/usr/bin/env bash
set -e

# Source: build #328 Excel report, Comparison row 26, server AN26, client AO26
# Docker image: artifactory-kfs.iil.labsad.intel.com/docker-local/1.24.3/rhel9.8/habanalabs/external/vllm-0.33.0-ptupstream-2.14.1:1.24.3-268
# Model: RedHatAI/NVIDIA-Nemotron-3-Ultra-550B-A55B-quantized.w4a16
# Scenario: Batch
# Measured output throughput: 328.49 tok/s
# Run inside the matching container: bash <this-file> serve
# After the server is ready: bash <this-file> bench
# Run the tool call curl request: bash <this-file> tool-test

run_server() {
  local recipe_dir
  recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  install -m 0644 "${recipe_dir}/../../buckets/nemotron3ultra_550B_A55B_w4a16_bucketing_file.txt" "/tmp/nemotron3ultra_550B_A55B_w4a16_bucketing_file.txt"
  printf '%s  %s\n' 'b6952cc9b33a307add04abb935b5b98c8cd3d25f92331b10076644a44d8266a5' '/tmp/nemotron3ultra_550B_A55B_w4a16_bucketing_file.txt' | sha256sum -c -
# BEGIN EXCEL SERVER COMMAND
# container=pt_vllm_RedHatAI_NVIDIA-Nemotron-3-Ultra-550B-A55B-quantized.w4a16_0_1_2_3_4_5_6_7
# model=RedHatAI/NVIDIA-Nemotron-3-Ultra-550B-A55B-quantized.w4a16
# tensor_parallel_size=8
# batch_size=256
# max_model_len=1048576
# dtype=auto
# quant_config=none
# input_len=6300
# output_len=380
# num_prompts=1280
# max_num_batched_tokens=na
# port=8260

VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
VLLM_ENGINE_ITERATION_TIMEOUT_S=3600 \
VLLM_RPC_TIMEOUT=100000 \
PT_HPU_ENABLE_LAZY_COLLECTIVES=true \
FUSER_ENABLE_LOW_UTILIZATION=true \
ENABLE_FUSION_BEFORE_NORM=true \
PT_HPU_LAZY_MODE=0 \
VLLM_USE_V1=1 \
VLLM_FUSED_BLOCK_SOFTMAX=true \
VLLM_GRAPH_RESERVED_MEM=0.40 \
VLLM_BUCKETING_FROM_FILE=/tmp/nemotron3ultra_550B_A55B_w4a16_bucketing_file.txt \
VLLM_WNA16_NATIVE_INT4_MOE=1 \
vllm serve \
    --model=RedHatAI/NVIDIA-Nemotron-3-Ultra-550B-A55B-quantized.w4a16 \
    --port 8260 \
    --max-num-seqs=256 \
    --gpu-memory-util 0.90 \
    --tensor-parallel-size=8 \
    --max-model-len=1048576 \
    --block-size=128 \
    --async-scheduling \
    --disable-log-stats \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser \
    qwen3_coder \
    --reasoning-parser \
    nemotron_v3 \
    --enable-expert-parallel \
    --max-num-batched-tokens 5120 \
    --enable-chunked-prefill \
    --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 12}' \
    --trust-remote-code
# END EXCEL SERVER COMMAND
}

run_bench() {
# BEGIN EXCEL CLIENT COMMAND
PYTHONUNBUFFERED=1 vllm bench serve \
    --model RedHatAI/NVIDIA-Nemotron-3-Ultra-550B-A55B-quantized.w4a16 \
    --dataset-name random \
    --num-prompts 1280 \
    --max-concurrency 256 \
    --request-rate inf \
    --random-input-len 6300 \
    --random-output-len 380 \
    --port 8260 \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,90,95,99 \
    --ignore-eos \
    --trust-remote-code
# END EXCEL CLIENT COMMAND
}

run_tool_test() {
cat > /tmp/tool_probe_8260.json <<'JSON'
{
  "model": "RedHatAI/NVIDIA-Nemotron-3-Ultra-550B-A55B-quantized.w4a16",
  "messages": [
    {
      "role": "user",
      "content": "What is 2+2? Use the tool and return the final answer."
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "add",
        "description": "Add two numbers",
        "parameters": {
          "type": "object",
          "properties": {
            "a": {"type": "number"},
            "b": {"type": "number"}
          },
          "required": ["a", "b"]
        }
      }
    }
  ],
  "tool_choice": "auto",
  "temperature": 0.7,
  "max_tokens": 256,
  "logprobs": true,
  "n": 2,
  "repetition_penalty": 1.1,
  "presence_penalty": 0.5,
  "frequency_penalty": 0.5
}
JSON

curl -sS http://localhost:8260/v1/chat/completions \
  -H "Content-Type: application/json" \
  --data @/tmp/tool_probe_8260.json
}


case "${1:-}" in
  serve) run_server ;;
  bench) run_bench ;;
  tool-test) run_tool_test ;;
  *) printf "Usage: %s {serve|bench|tool-test}\n" "$0" >&2; exit 2 ;;
esac
