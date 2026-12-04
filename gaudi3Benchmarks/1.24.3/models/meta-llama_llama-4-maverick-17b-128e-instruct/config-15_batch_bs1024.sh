#!/usr/bin/env bash
set -e

# Source: build #328 Excel report, Comparison row 20, server AN20, client AO20
# Docker image: artifactory-kfs.iil.labsad.intel.com/docker-local/1.24.3/rhel9.8/habanalabs/external/vllm-0.33.0-ptupstream-2.14.1:1.24.3-268
# Model: meta-llama/Llama-4-Maverick-17B-128E-Instruct
# Scenario: batch
# Measured output throughput: 1579.96 tok/s
# Run inside the matching container: bash <this-file> serve
# After the server is ready: bash <this-file> bench
# Run the tool call curl request: bash <this-file> tool-test

run_server() {
# BEGIN EXCEL SERVER COMMAND
# container=pt_vllm_meta-llama_Llama-4-Maverick-17B-128E-Instruct_0_1_2_3_4_5_6_7
# model=meta-llama/Llama-4-Maverick-17B-128E-Instruct
# tensor_parallel_size=8
# batch_size=1024
# max_model_len=131072
# dtype=bfloat16
# quant_config=/software/ae/fmwork/inc/1.24.0/llama-4-maverick-17b-128e-instruct/maxabs_quant_g3.json
# input_len=4096
# output_len=1024
# num_prompts=2048
# max_num_batched_tokens=na
# port=8240

export QUANT_CONFIG=/software/ae/fmwork/inc/1.24.0/llama-4-maverick-17b-128e-instruct/maxabs_quant_g3.json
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
VLLM_CONTIGUOUS_PA=true \
VLLM_DEFRAG=true \
VLLM_FUSED_BLOCK_SOFTMAX=true \
VLLM_WEIGHT_LOAD_FORCE_SYNC=1 \
PT_HPU_WEIGHT_SHARING=0 \
RUNTIME_SCALE_PATCHING=1 \
PT_HPUGRAPH_DISABLE_TENSOR_CACHE=1 \
VLLM_PROMPT_USE_FUSEDSDPA=1 \
VLLM_GRAPH_RESERVED_MEM=0.3 \
vllm serve \
    --model=meta-llama/Llama-4-Maverick-17B-128E-Instruct \
    --port 8240 \
    --max-num-seqs=1024 \
    --dtype=bfloat16 \
    --gpu-memory-util 0.90 \
    --tensor-parallel-size=8 \
    --max-model-len=131072 \
    --block-size=128 \
    --async-scheduling \
    --disable-log-stats \
    --quantization inc \
    --kv-cache-dtype fp8_inc \
    --no-enable-prefix-caching \
    --enable-expert-parallel \
    --enable-auto-tool-choice \
    --tool-call-parser \
    llama4_pythonic \
    --max-num-batched-tokens 8192 \
    --trust-remote-code
# END EXCEL SERVER COMMAND
}

run_bench() {
# BEGIN EXCEL CLIENT COMMAND
PYTHONUNBUFFERED=1 vllm bench serve \
    --model meta-llama/Llama-4-Maverick-17B-128E-Instruct \
    --dataset-name random \
    --num-prompts 2048 \
    --max-concurrency 1024 \
    --request-rate inf \
    --random-input-len 4096 \
    --random-output-len 1024 \
    --port 8240 \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,90,95,99 \
    --ignore-eos \
    --trust-remote-code
# END EXCEL CLIENT COMMAND
}

run_tool_test() {
cat > /tmp/tool_probe_8240.json <<'JSON'
{
  "model": "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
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

curl -sS http://localhost:8240/v1/chat/completions \
  -H "Content-Type: application/json" \
  --data @/tmp/tool_probe_8240.json
}


case "${1:-}" in
  serve) run_server ;;
  bench) run_bench ;;
  tool-test) run_tool_test ;;
  *) printf "Usage: %s {serve|bench|tool-test}\n" "$0" >&2; exit 2 ;;
esac
