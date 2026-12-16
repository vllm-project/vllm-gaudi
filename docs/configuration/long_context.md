
# Long Context Configuration

Long context feature enables support for a token context window exceeding 128K tokens. It is supported by the following models:

- [meta-llama/Llama-2-7b](https://huggingface.co/meta-llama/Llama-2-7b)
- [meta-llama/Llama-2-70b](https://huggingface.co/meta-llama/Llama-2-70b)
- [meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
- [meta-llama/Meta-Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct)
- [meta-llama/Meta-Llama-3-70B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-70B-Instruct)
- [meta-llama/Meta-Llama-3.1-70B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3.1-70B-Instruct)

## Environment Variables Settings

Set the following environment variables to avoid OOM/functional issues.  Additional environment variable settings depend on context length:

- `VLLM_ENGINE_ITERATION_TIMEOUT_S=3600`
- `VLLM_RPC_TIMEOUT=100000`
- `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`

## Warm-up Buckets Preparation

With `VLLM_BUCKETING_STRATEGY=exp`, long-context buckets are prepared automatically. The `lin` strategy usually requires manual bucket tuning for long-context workloads. The `pad` strategy also derives its ranges automatically; see [Bucketing Strategy for Very Long Contexts](#bucketing-strategy-for-very-long-contexts). The following table presents 32K context-length examples for manual warm-up tuning:

| Flag | Suggested value | Notes |
|------|-----------------|-------|
| `VLLM_GRAPH_RESERVED_MEM` | `0.02` or `0.1` | It depends on the model and context length settings. Set to `0.02` for Llama3.1-8B or `0.1` for Llama3.1-70B. |
| `VLLM_PROMPT_QUERY_BUCKET_MIN` | `24576` | The value depends on the warm-up results. |
| `VLLM_PROMPT_QUERY_BUCKET_STEP` | `2048` | The value depends on the warm-up results. We recommend increasing it to a higher value for faster warm-up. For Intel Gaudi 3, we suggest setting it to `16384`. |
| `VLLM_PROMPT_QUERY_BUCKET_MAX` | `32768` | The value for context length is 32K; use 16384 for 16K. |
| `VLLM_DECODE_BLOCK_BUCKET_MIN` | `1024` | The value depends on the warm-up results. |
| `VLLM_DECODE_BLOCK_BUCKET_STEP` | `1024` | The value depends on the warm-up results. |
| `VLLM_DECODE_BLOCK_BUCKET_MAX` | `33792` | Calculate the value of `max_num_seqs * max_decode_seq // self.block_size`, where `max_decode_seq` represents the sum of input and output sequences. For example: `128 *((32 + 1)* 1024) / 128` and `32 *((32 + 1)* 1024) / 128`. |

Legacy `VLLM_PROMPT_SEQ_BUCKET_*` aliases are still accepted for prompt query tuning, but `VLLM_PROMPT_QUERY_BUCKET_*` is the preferred naming.

## Bucketing Strategy for Very Long Contexts

For very long prompts processed with chunked prefill, consider `VLLM_BUCKETING_STRATEGY=pad` instead of the default `exp`. Each prefill chunk attends to the context processed so far, and that context length is rounded up to a bucket. `exp` spaces context buckets exponentially, so near the maximum context they are far apart: at `--max-model-len 131072` the two largest context buckets are 484 and 960 blocks, so every chunk with more than 484 blocks of context runs at 960 blocks. `pad` spaces context buckets at most `max_num_batched_tokens / block_size` blocks apart (64 blocks with the settings below), so the padded work stays close to the real context.

Measured on Intel® Gaudi® 3 with `--block-size 128`, `--max-num-seqs 1`, prefix caching off, and full warm-up at startup. A prompt of about 124K tokens was sent several times to each server, and the table reports the median request latency (the prompt plus up to 32 output tokens) after the first request:

| Model | TP | `--max-model-len` / `--max-num-batched-tokens` | `exp` latency | `pad` latency | `exp` warm-up (buckets) | `pad` warm-up (buckets) |
|-------|----|-----------------------------------------------|---------------|---------------|-------------------------|-------------------------|
| `meta-llama/Meta-Llama-3.1-8B-Instruct` | 1 | 131072 / 8192 | 58.8 s | 44.0 s (-25%) | 173 s (144) | 544 s (495) |
| `meta-llama/Meta-Llama-3.1-70B-Instruct` | 4 | 130944 / 8064 | 76.9 s | 59.0 s (-23%) | 189 s (144) | 544 s (465) |

Every response was correct for both strategies. The 70B run used `--gpu-memory-utilization 0.5`. Its `--max-model-len` and `--max-num-batched-tokens` are one block below the usual values so that no prefill bucket has a total KV length of exactly 65536 or 131072 tokens: for GQA models with two or more KV heads per card, FusedSDPA can return incorrect results at those lengths.

Settings used:

```bash
export VLLM_BUCKETING_STRATEGY=pad
export VLLM_HPU_FSDPA_SLICE_ENABLED=0
```

No `VLLM_PROMPT_*` or `VLLM_DECODE_*` bucket settings were needed. With `pad`, the bucket ranges are derived from `max_model_len`, `max_num_batched_tokens`, `block_size`, and `max_num_seqs`.

`pad` turns on FusedSDPA slicing by default, which reduces the device memory used by prompt attention. These measurements were taken with slicing turned off, which removes that saving. With slicing on, warm-up takes considerably longer.

Trade-offs:

- Warm-up takes about 3x longer with `pad`. The number of `pad` context buckets grows linearly with `max_model_len`, while `exp` grows logarithmically, so the gap widens at larger maximum contexts.
- With `VLLM_SKIP_WARMUP=true`, each bucket that was not warmed up is compiled the first time a request uses it, which slows that request.

## Batch Size Settings

The default `batch_size=256` setting is not optimal for long contexts (8K+). Recompilations may occur if there is not enough KV cache space for some sequence groups. If recompilation or next recomputation warnings appear during inference, reduce `batch_size` to improve stability.

An example of a recompilation message:

```bash
Configuration: (prompt, 1, 36864) was not warmed-up!
```

An example of a warning message:

```bash
Sequence group cmpl-3cbf19b0c6d74b3f90b5d5db2ed2385e-0 is preempted by PreemptionMode.RECOMPUTE mode because there is not enough KV cache space. This can affect the end-to-end performance. Increase gpu_memory_utilization or tensor_parallel_size to provide more KV cache memory.
```
