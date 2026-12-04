#!/usr/bin/env bash
set -e

# Source: build #328 Excel report, Comparison row 12, server AN12, client AO12
# Docker image: artifactory-kfs.iil.labsad.intel.com/docker-local/1.24.3/rhel9.8/habanalabs/external/vllm-0.33.0-ptupstream-2.14.1:1.24.3-268
# Model: ibm-granite/granite-4.0-h-small
# Scenario: interactive
# Measured output throughput: 184.44 tok/s
# Run inside the matching container: bash <this-file> serve
# After the server is ready: bash <this-file> bench
# Run the tool call curl request: bash <this-file> tool-test

run_server() {
# BEGIN EXCEL SERVER COMMAND
# container=pt_vllm_ibm-granite_granite-4.0-h-small_0
# model=ibm-granite/granite-4.0-h-small
# tensor_parallel_size=1
# batch_size=4
# max_model_len=131072
# dtype=bfloat16
# quant_config=none
# input_len=4096
# output_len=1024
# num_prompts=40
# max_num_batched_tokens=na
# port=8090

VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
VLLM_ENGINE_ITERATION_TIMEOUT_S=3600 \
VLLM_RPC_TIMEOUT=100000 \
VLLM_EXPONENTIAL_BUCKETING=true \
VLLM_BUCKETING_STRATEGY=exp \
PT_HPU_ENABLE_LAZY_COLLECTIVES=true \
FUSER_ENABLE_LOW_UTILIZATION=true \
ENABLE_FUSION_BEFORE_NORM=true \
PT_HPU_LAZY_MODE=0 \
VLLM_USE_V1=1 \
VLLM_CONTIGUOUS_PA=false \
VLLM_DEFRAG=false \
VLLM_FUSED_BLOCK_SOFTMAX=true \
VLLM_WEIGHT_LOAD_FORCE_SYNC=1 \
PT_HPU_WEIGHT_SHARING=0 \
VLLM_BUCKET_FILENAME=/software/ae/fmwork/vllm_buckets_131072.txt \
VLLM_GRAPH_RESERVED_MEM=0.3 \
vllm serve \
    --model=ibm-granite/granite-4.0-h-small \
    --port 8090 \
    --max-num-seqs=4 \
    --dtype=bfloat16 \
    --gpu-memory-util 0.88 \
    --tensor-parallel-size=1 \
    --max-model-len=131072 \
    --block-size=128 \
    --async-scheduling \
    --disable-log-stats \
    --no-enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser \
    granite4 \
    --max-num-batched-tokens 8192 \
    --enable-chunked-prefill \
    --override-generation-config '{"temperature": 0}' \
    --trust-remote-code
# END EXCEL SERVER COMMAND
}

run_bench() {
# BEGIN EXCEL CLIENT COMMAND
PYTHONUNBUFFERED=1 vllm bench serve \
    --model ibm-granite/granite-4.0-h-small \
    --dataset-name random \
    --num-prompts 40 \
    --max-concurrency 4 \
    --request-rate inf \
    --random-input-len 4096 \
    --random-output-len 1024 \
    --port 8090 \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,90,95,99 \
    --ignore-eos \
    --trust-remote-code
# END EXCEL CLIENT COMMAND
}

run_tool_test() {
cat > /tmp/tool_probe_8090.json <<'JSON'
{
  "model": "ibm-granite/granite-4.0-h-small",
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

curl -sS http://localhost:8090/v1/chat/completions \
  -H "Content-Type: application/json" \
  --data @/tmp/tool_probe_8090.json
}


case "${1:-}" in
  serve) run_server ;;
  bench) run_bench ;;
  tool-test) run_tool_test ;;
  *) printf "Usage: %s {serve|bench|tool-test}\n" "$0" >&2; exit 2 ;;
esac
