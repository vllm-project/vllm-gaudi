#!/usr/bin/env bash
set -e

# Source: build #328 Excel report, Comparison row 16, server AN16, client AO16
# Docker image: artifactory-kfs.iil.labsad.intel.com/docker-local/1.24.3/rhel9.8/habanalabs/external/vllm-0.33.0-ptupstream-2.14.1:1.24.3-268
# Model: ibm-granite/granite-guardian-3.2-5b
# Scenario: batch
# Measured output throughput: 2684.71 tok/s
# Run inside the matching container: bash <this-file> serve
# After the server is ready: bash <this-file> bench

run_server() {
# BEGIN EXCEL SERVER COMMAND
# container=pt_vllm_ibm-granite_granite-guardian-3.2-5b_6
# model=ibm-granite/granite-guardian-3.2-5b
# tensor_parallel_size=1
# batch_size=128
# max_model_len=131072
# dtype=bfloat16
# quant_config=none
# input_len=4096
# output_len=1024
# num_prompts=1280
# max_num_batched_tokens=na
# port=8180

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
PT_HPUGRAPH_DISABLE_TENSOR_CACHE=1 \
VLLM_PROMPT_USE_FUSEDSDPA=1 \
VLLM_CONFIG_HIDDEN_LAYERS=40 \
vllm serve \
    --model=ibm-granite/granite-guardian-3.2-5b \
    --port 8180 \
    --max-num-seqs=128 \
    --dtype=bfloat16 \
    --gpu-memory-util 0.95 \
    --tensor-parallel-size=1 \
    --max-model-len=131072 \
    --block-size=128 \
    --async-scheduling \
    --disable-log-stats \
    --no-enable-prefix-caching \
    --max-num-batched-tokens 9216 \
    --trust-remote-code
# END EXCEL SERVER COMMAND
}

run_bench() {
# BEGIN EXCEL CLIENT COMMAND
PYTHONUNBUFFERED=1 vllm bench serve \
    --model ibm-granite/granite-guardian-3.2-5b \
    --dataset-name random \
    --num-prompts 1280 \
    --max-concurrency 128 \
    --request-rate inf \
    --random-input-len 4096 \
    --random-output-len 1024 \
    --port 8180 \
    --percentile-metrics ttft,tpot,itl,e2el \
    --metric-percentiles 50,90,95,99 \
    --ignore-eos \
    --trust-remote-code
# END EXCEL CLIENT COMMAND
}

case "${1:-}" in
  serve) run_server ;;
  bench) run_bench ;;
  *) printf "Usage: %s {serve|bench}\n" "$0" >&2; exit 2 ;;
esac
