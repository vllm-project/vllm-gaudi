# Environment Variables

This document lists the supported diagnostic and profiling, as well as performance tuning options.

## Diagnostic and Profiling Parameters

| Parameter name                            | Description                                                                                                                                                                                                                                                                                                                                                                                                             | Default value |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| `VLLM_PROFILER_ENABLED`                   | Enables the high-level profiler. You can view resulting JSON traces at [perfetto.habana.ai](https://perfetto.habana.ai/#!/viewer).                                                                                                                                                                                                                                                                                      | `false`       |
| `VLLM_HPU_LOG_STEP_GRAPH_COMPILATION`     | Logs graph compilations for each vLLM engine step, only when a compilation occurs. We recommend using it in conjunction with `PT_HPU_METRICS_GC_DETAILS=1`.                                                                                                                                                                                                                                                             | `false`       |
| `VLLM_HPU_LOG_STEP_GRAPH_COMPILATION_ALL` | Logs graph compilations for every vLLM engine step, even if no compilation occurs.                                                                                                                                                                                                                                                                                                                                      | `false`       |
| `VLLM_HPU_LOG_STEP_CPU_FALLBACKS`         | Logs CPU fallbacks for each vLLM engine step, only when a fallback occurs.                                                                                                                                                                                                                                                                                                                                              | `false`       |
| `VLLM_HPU_LOG_STEP_CPU_FALLBACKS_ALL`     | Logs CPU fallbacks for each vLLM engine step, even if no fallback occurs.                                                                                                                                                                                                                                                                                                                                               | `false`       |
| `VLLM_T_COMPILE_FULLGRAPH`                | Forces the PyTorch compile function to raise an error if any graph breaks happen during compilation. This allows for the easy detection of existing graph breaks, which usually reduce performance.                                                                                                                                                                                                                     | `false`       |
| `VLLM_T_COMPILE_DYNAMIC_SHAPES`           | Forces PyTorch to compile graphs with disabled dynamic options to use dynamic shapes only when needed.                                                                                                                                                                                                                                                                                                                  | `false`       |
| `VLLM_FULL_WARMUP`                        | Forces PyTorch to assume that the warm-up phase fully covers all possible tensor sizes, preventing further compilation. If compilation occurs after warm-up, PyTorch will crash (with this message: `Recompilation triggered with skip_guard_eval_unsafe stance. This usually means that you have not warmed up your model with enough inputs such that you can guarantee no more recompilations.`) and must be disabled. | `false`       |
| `VLLM_MM_WARMUP_OUTSIDE_COMPILE_ONLY`     | Runs multimodal warmup outside `PT_COMPILE_ONLY_MODE`. Enable this for multimodal paths with data-dependent output shapes that must be materialized during warmup, such as Gemma4. Enabling it increases warmup time because recipes are compiled and executed.                                                                                                                                                | `false`       |

## Performance Tuning Parameters

| Parameter name               | Description                                                   | Default value |
| ---------------------------- | ------------------------------------------------------------- | ------------- |
| `VLLM_GRAPH_RESERVED_MEM`    | Percentage of memory dedicated to HPUGraph capture.           | `0.1`         |
| `VLLM_BUCKETING_STRATEGY`    | Selects the bucketing strategy: `exp`, `lin`, or `pad`.      | `exp`         |
| `VLLM_EXPONENTIAL_BUCKETING` | Deprecated compatibility flag. If set, it overrides `VLLM_BUCKETING_STRATEGY`: `true` forces `exp`, `false` forces `lin`. It cannot select `pad` and will be removed in a future release. | `None`        |
| `VLLM_BUCKETING_FROM_FILE`   | Enables reading bucket configuration from file.              | `None`        |
| `VLLM_ROW_PARALLEL_CHUNKS`   | Number of chunks to split input into for pipelining matmul with all-reduce in RowParallelLinear layers. Setting to a value greater than 1 enables chunking. See [Row-Parallel Chunking](../features/row_parallel_chunking.md). | `1` (disabled) |
| `VLLM_ROW_PARALLEL_CHUNK_THRESHOLD` | Minimum number of tokens required to activate row-parallel chunking. Inputs below this threshold use the standard non-chunked path. | `8192` |
| `VLLM_PROMPT_BS_BUCKET_MAX`  | Sets prefill batch size | `1` |
| `VLLM_HPU_ASYNC_SPEC_DECODE` | Keeps async scheduling on with speculative decoding, for one draft token of an EAGLE-style drafter (EAGLE, EAGLE3, MTP). Requires `VLLM_CONTIGUOUS_PA=false`. When off, speculative decoding runs with synchronous scheduling. | `true` for Nemotron-H, `false` otherwise |
| `VLLM_MULTIMODAL_BUCKETS`    | Overrides the per-model patch-count buckets used to warm up native-resolution vision towers (models where `is_batch_based=False`, e.g. Gemma4, Kimi-K2.5/K2.6, Qwen2.5/3/3.5-VL). Comma-separated list of integers. Set to `None` to disable bucketing for these models. | model-specific |
| `VLLM_MOE_CHUNK` | Comma-separated chunk sizes passed to `torch.ops.hpu.mixture_of_experts`, one per entry of `VLLM_MOE_TOKEN_BOUNDARY`. Tunes the cost of the fused MoE op per token count. Unset: the op default. | unset |
| `VLLM_MOE_TOKEN_BOUNDARY` | Comma-separated token-count thresholds that select the entry of `VLLM_MOE_CHUNK` (the first threshold that is greater than or equal to the number of tokens; the last chunk size above all of them). Must have the same length as `VLLM_MOE_CHUNK`. | unset |
| `VLLM_HPU_TWO_STAGE_TOPK` | Kimi-K3 only. Computes the grouped top-k router's top-k over expert rows in two stages: a top-k per group of 128 experts, then a top-k over the group winners. The result is exact (the same selected experts as a single `torch.topk`, up to ties). Applies only when the number of experts is a multiple of 128 and at least 512, and `k <= 128`. Only `1` or `true` enables it; any other value uses a single `torch.topk`. Read at import time. | `true` |
| `HPU_KIMI_VIT_DP` | Kimi-K3 video: shards the video chunks of the vision tower across the TP ranks. Read when the patch is installed; Kimi-K3 video input is currently off, so it has no effect. | `0` |
| `HPU_KIMI_KDA_PREFILL_CHUNK` | Kimi-K3 KDA prefill chunking, `<chunk_size>,<vec_chunks>`. `vec_chunks` is the number of chunks whose intra-chunk terms are computed together; `0` computes all chunks at once (largest memory use). `chunk_size` must be positive and a multiple of 16 when above 16. | `64,16` |
| `HPU_KIMI_KDA_INTRA_SUB_CHUNK` | Kimi-K3 KDA: block size of the intra-chunk terms; must divide the chunk into at least 2 blocks, otherwise it is ignored with a warning. `0`: full pairwise decay. | `0` |
| `HPU_KIMI_PREFILL_MERGE` | Kimi-K3 without prefix caching: allows merging prefills into one batched step (needs `VLLM_PROMPT_BS_BUCKET_MAX>=2`). | `0` |
| `VLLM_HPU_MIN_PREFILL_CHUNK` | Async scheduler: smallest first chunk, in tokens, of a new prefill that may join a step already carrying another prefill; smaller head chunks wait for the next step. Empty or `0` disables it. | unset |
| `VLLM_HPU_BIND_NUMA` | Binds each HPU worker process (and its threads) to CPUs of the NUMA node of its card. `1`: all CPUs of that node; `core`: a disjoint slice of the node's physical cores per card, which also sizes the torch thread pool; `0`: no binding (the affinity is only logged). | `0` |
| `VLLM_HPU_DROP_WEIGHT_PAGE_CACHE` | Drops the page cache of safetensors shards (`posix_fadvise(DONTNEED)`) as the loader finishes with them, so that host memory used by cached checkpoint pages does not trigger memory-pressure handling in the Habana PyTorch bridge. `auto` (or unset): only for Kimi-K3 and only if the shards exceed 25% of host memory; `1`: force on for any model; `0`: keep the upstream loader. | `auto` |
| `VLLM_WEIGHT_LOAD_FORCE_SYNC` | Synchronizes the HPU after every weight-loader call. Set to `false` or `0` to disable. | `true` |
| `HPU_KIMI_SITU_IMPL` | Kimi-K3 routed-expert activation (SiTU). `exact`: unfused implementation of SiTU, matches the model. `silu`: maps SiTU to `silu` in the fused Habana MoE op, which is faster but **approximate** (it does not compute `beta*tanh(gate/beta)*sigmoid(gate)*up`), so model outputs and accuracy differ; use it for experiments only. An invalid value is logged as an error and treated as `exact`. | `exact` |
| `HPU_KIMI_K3_SEEN` | Internal marker, not meant to be set by users. The plugin sets it to `1` in the process that builds a Kimi-K3 config so that spawned engine and Ray worker processes, which inherit the environment, also apply the Kimi-K3-only behavior. | unset |
| `VLLM_MULTIMODAL_RESOLUTIONS` | Pins explicit raw pixel resolutions (comma-separated, e.g. `1024x768,768x1024`) to warm up for native-resolution vision towers. Each entry is `WxH`, `WxHxN` (pin the count-`N` graph), or `WxHxN-M` (warm the item-count range `[N, M]`); `WxH` alone warms one graph at the `--limit-mm-per-prompt` ceiling. See [Warm-up](../features/warmup.md#multimodal-warm-up). | `None` |
| `VLLM_MINIMAX_M3_MOE_TOKEN_TILE` | Maximum number of tokens processed per tile by the MiniMax-M3 dense SwiGLU-OAI expert path. Non-positive values disable tiling. | `512` |
| `VLLM_MINIMAX_M3_MOE_DECODE_GATHER` | Enables the MiniMax-M3 routed-expert gather path for low-token decode. Set to `0` or `false` to use the dense expert path. | `true` |
| `VLLM_MINIMAX_M3_MOE_GATHER_MAX_TOKENS` | Maximum token count for the MiniMax-M3 routed-expert gather path. Larger batches use the dense expert path. | `16` |
| `VLLM_WNA16_NATIVE_INT4_MOE` | Runs compressed-tensors WNA16 (int4 weight, BF16 activation) MoE experts on the native `mixture_of_experts.int4_fused_weights` kernel instead of dequantizing every local expert to BF16 on each forward. Applies to 4-bit checkpoints without activation reordering by group (`actorder: group`, which needs `g_idx`) on an Intel Gaudi PyTorch bridge that provides the overload. Anything else falls back to the per-forward dequantization with a warning at load time. With a bridge whose overload accepts `is_gated`, non-gated squared-ReLU experts (Nemotron-H) also run natively, with half-width `w13` weights. | `false` |
| `PT_HPU_MOE_INT4_FP8_WSCALE` | Graph compiler flag of the W4A8 path for the native int4 MoE kernel (`VLLM_WNA16_NATIVE_INT4_MOE`). With `PT_HPU_MOE_INT4_FP8_GEMM=1`, the graph compiler dequantizes the int4 experts to FP8 and runs FP8 GEMMs. Setting this flag fixes the constant FP8 weight scale by hand, for debugging; normally vllm-gaudi computes it at load time (see `VLLM_HPU_INT4_FP8_WSCALE_MODE`). vllm-gaudi divides the int4 group scales by it at load. The value must be a power of two, for example `0.00390625` (2^-8), and must not saturate FP8 (`8 * max(scale) / value <= 448`); vllm-gaudi refuses other values. The path needs Gaudi3, static shapes, and groups of 32, 64 or 128; with the flag set, vllm-gaudi refuses to load other layers. `<= 0`: per-expert weight scales, no change at load time. | unset |
| `VLLM_HPU_INT4_FP8_WSCALE_MODE` | How vllm-gaudi chooses the constant FP8 weight scale of the W4A8 int4 MoE path (`PT_HPU_MOE_INT4_FP8_GEMM=1`) when `PT_HPU_MOE_INT4_FP8_WSCALE` is not set. The scale is the smallest power of two that keeps the dequantized weights within FP8, computed from the int4 group scales after loading. `layer`: one scale per MoE layer, passed to the kernel with each call (needs a bridge whose `int4_fused_weights` takes `fp8_weight_scale`; otherwise it falls back to `model` with a warning). `model`: one scale for the whole model, passed with each call or, on an older bridge, exported to `PT_HPU_MOE_INT4_FP8_WSCALE` before the graphs compile. `off`: per-expert weight scales computed in the graph. Layers that cannot run the FP8 path keep their scales unchanged. | `layer` |
| `PT_HPU_MOE_INT4_FP8_PACKED_SCALES` | W4A8 int4 MoE path (`PT_HPU_MOE_INT4_FP8_GEMM=1`) with a constant FP8 weight scale: vllm-gaudi stores the bf16 group scales of every expert after its int4 code rows in one tensor, once the scale is final, and the graph compiler reads them from there, so it inserts no scale memcpy before each expert dequant. Needs a graph compiler and tpc_kernels with the packed-scales dequant. Results are identical; only the schedule changes. Layers whose output width does not fit `PT_HPU_MOE_INT4_FP8_PACKED_SCALES_N_ALIGN` stay unpacked. | unset |
| `PT_HPU_MOE_INT4_FP8_PACKED_SCALES_N_ALIGN` | Output width (N) multiple that the packed-scales dequant kernel accepts, read by vllm-gaudi and by the graph compiler: `512` for the basic kernel, `128` with its quarter-load variant. vllm-gaudi leaves layers with other widths unpacked. | `512` |

## Experimental: Custom FP8 MoE Gather Combine

These variables control an **experimental** pure-PyTorch gathered-expert MoE
combine for silu + FP8-per-channel weights, an alternative to the Habana
`mixture_of_experts` op. It is off by default and intended for low-token
(small batch / decode) workloads. Verification runs both the custom and stock
paths and reduces their maximum FP8-ULP over the expert-parallel group in-memory
without writing model-derived tensors to disk.  Note that verify mode adds a
**per-layer host sync** (two ``.item()`` calls on CPU - ``max_in_range_ulp`` and
``max_out_of_range_rel`` - during every forward pass), so it must not be enabled
on performance runs.

The default `VLLM_HPU_MOE_GATHER_RATIO` of `0.4` is based on a crossover sweep
across the Qwen 3.5 MoE family (35B / 122B / 397B) at several expert-parallel
levels; this optimization has only been observed to help that family. The win/loss
cutoff most closely tracks the gathered-to-local-experts ratio and lands around
this value, so raise it only if you have measured the gather path to still win at
higher ratios on your model/config, and lower it for configs where it loses sooner
(e.g. high-EP deployments with wide experts).

| Parameter name               | Description                                                                                                                                                        | Default value |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| `VLLM_HPU_MOE_GATHER`        | Enables the custom gathered-expert FP8 MoE combine (silu only). Falls back to the stock fused op when disabled or when the gather ratio is exceeded.             | `false`       |
| `VLLM_HPU_MOE_GATHER_RATIO`  | Fraction of this rank's `local_experts` up to which the custom gather path is used. The gathered count is `min(local_experts, tokens * top_k)`; above `ratio * local_experts` the stock fused op is used. | `0.4`         |
| `VLLM_HPU_MOE_GATHER_VERIFY` | Runs both the custom and stock paths and reduces their maximum FP8-ULP across the EP group in-memory. Logs an info line at startup when enabled and warns if any in-range element exceeds 2 FP8-ULP or any out-of-range element (magnitude above 448, outside the E4M3 finite range) diverges by more than 5% relative error. Requires `VLLM_HPU_MOE_GATHER`. | `false` |

Use `VLLM_BUCKETING_STRATEGY=exp` for the default exponential warm-up, `VLLM_BUCKETING_STRATEGY=lin` for explicitly configured linear ranges, or `VLLM_BUCKETING_STRATEGY=pad` for padding-aware ranges with absolute and relative padding limits.

Leave `VLLM_EXPONENTIAL_BUCKETING` unset when using `VLLM_BUCKETING_STRATEGY`. The legacy flag is checked for backward compatibility and still overrides the selected strategy when present.

## Developer Mode Parameters

To enter developer mode use `VLLM_DEVELOPER_MODE`:

| Parameter name     | Description              | Default value |
| ------------------ | ------------------------ | ------------- |
| `VLLM_SKIP_WARMUP` | Skips the warm-up phase. | `false`       |

## Additional Parameters

| Parameter name                | Description                                                                                                                                                                                   | Default value |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| `VLLM_HANDLE_TOPK_DUPLICATES` | Handles duplicates outside top-k.                                                                                                                                                             | `false`       |
| `VLLM_CONFIG_HIDDEN_LAYERS`   | Sets the number of hidden layers to run per HPUGraph for model splitting among hidden layers when TP is 1. It improves throughput by reducing inter-token latency limitations in some models. | `1`           |
| `VLLM_COMPACT_GDN`            | Uses the compact recurrent-state (conv/ssm) layout for gated delta net models. Auto-detected per model during engine init, so setting it explicitly overrides that detection. Compatible with prefix caching: the state rows mirror the shared block table instead of per-request slots, keeping the GDN region block-scaled for all GDN groups. Auto-disabled only for PD disaggregated serving. When enabled in `torch.compile` mode, `PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE` is defaulted to `0` (see below). | auto-detected (`0` when not applicable) |
| `PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE` | Synapse bridge flag controlling per-graph persistent-input reuse. With `VLLM_COMPACT_GDN` enabled in `torch.compile` mode, the recurrent-state read and write can land in separate recipes, where this optimization may reuse a still-live state buffer as intra-graph scratch and corrupt the state (NaN output). On that path vllm-gaudi therefore defaults it to `0`, which can slightly raise peak memory but has no compute or latency impact. A user-provided value is never overwritten. | `0` on the compact-GDN `torch.compile` path; otherwise left to the bridge default |
| `VLLM_MAMBA_SPLIT_PREFILL_GRAPH` | Compiles each mamba layer's prefill as two graphs, conv and SSM, split by a graph break, instead of one merged graph. Enabled by default for Granite 4.0-H (`granitemoehybrid`), whose accuracy baselines were set with split graphs; disabled for all other models, in lazy mode (`PT_HPU_LAZY_MODE=1`), and when `VLLM_T_COMPILE_FULLGRAPH` is enabled. The split adds per-step overhead to the prefill of short prompts. | `true` for Granite 4.0-H, `false` otherwise |
| `VLLM_PREFER_128_KERNEL_BLOCKS` | Keeps the attention kernel block at 128 tokens whenever 128 divides the KV-manager block, instead of the largest supported kernel block size (528 or 768) that divides it. Larger kernel blocks make exact copies from the context (numbers, UUIDs) fail more often. Matters for hybrid models whose attention page is a multiple of 528 or 768 tokens, e.g. Nemotron-H on 4 cards (4224 tokens). | `true` for Nemotron-H (`nemotron_h`), `false` otherwise |
| `VLLM_PROMPT_VALIDATION_WARMUP` | At the end of warmup, compiles every prompt bucket again in `PT_COMPILE_ONLY_MODE`, which builds the Synapse recipes without executing the forwards. Smaller prompt buckets make `torch.compile` build more general graphs, which inference then selects for the larger buckets warmed before them; without this pass, their Synapse recipes compile on the first real prompts of those sizes. Adds one compile pass over the prompt buckets to the warmup. Models with heterogeneous layers, such as Llama4, Qwen3 MoE and Gemma4, already run their largest prompt buckets again outside `PT_COMPILE_ONLY_MODE`; on them, the flag runs every prompt bucket that way, so the recipes are compiled and executed, which takes longer. Enabled by default only with prefix caching, where it removes a stall of the first prompts after a boot; without prefix caching, the first prompts gain little for the same warmup cost. Disabled by default in lazy mode (`PT_HPU_LAZY_MODE=1`), which does not use `torch.compile`. | `true` for Nemotron-H with prefix caching (`--enable-prefix-caching`) in `torch.compile` mode, `false` otherwise |
| `VLLM_WORKER_MULTIPROC_METHOD` | Sets the Python `multiprocessing` start method used by the `mp` distributed executor backend when launching worker processes. The upstream default is `fork`. On HPU, it is automatically overridden to `spawn` with a warning because forked child processes inherit HPU driver state and can hang on exit. The override is applied when `--distributed-executor-backend` is `mp` or `uni`. With `uni`, no subprocess is created, so the value has no practical effect. With `external_launcher` and `ray`, workers are not started through Python `multiprocessing`, so the value is irrelevant. Set `VLLM_WORKER_MULTIPROC_METHOD=spawn` explicitly to suppress the auto-override warning, or set it to `fork` to opt out of the override, which is not recommended. | `spawn` on HPU (auto-overridden from upstream `fork`) |

## Heterogeneous KV Transfer (NIXL)

These variables control the NIXL KV-cache transfer path when an HPU prefill instance serves a GPU decode instance (disaggregated prefill/decode across different accelerators). They apply on the HPU prefill side and require `VLLM_HPU_HETERO_KV_LAYOUT=true` plus `enable_permute_local_kv` in the KV transfer config.

| Parameter name                | Description                                                                                                                                                                                                                                                                                                                                                                     | Default value  |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| `VLLM_HPU_NIXL_JOINT_KV`      | Enables joint-KV staging so an HPU prefill instance can serve a GPU (FLASH_ATTN, blocks-first) decode instance. The GPU registers one joint `[K\|V]` region per layer and reads V at `block_len // 2`; when enabled, the HPU stages transferred blocks into a matching joint buffer and advertises the same region model. Leave `false` for HPU-to-HPU disaggregation (separate K/V regions). | `false`        |
| `VLLM_HPU_NIXL_STAGING_SLOTS` | Number of joint-KV staging slots (each holds one on-save block for all layers). `0` auto-sizes from `min(max_num_seqs * ceil(max_model_len / block_size_on_save), fraction_of_total_HPU_memory / per_slot_bytes)`. Set a positive value to override; must be identical on prefill scheduler and worker (same process, so a single value applies). | `0` (auto)     |

## Distributed Executor Backend on HPU

vLLM exposes the `--distributed-executor-backend` CLI flag, also available as `distributed_executor_backend` in the Python API. On HPU, the relevant choices are:

- `mp`: Python multiprocessing-based executor. It is used when `world_size > 1` (that is, `TP * PP * DP > 1`), and each worker runs in its own subprocess. This backend honors `VLLM_WORKER_MULTIPROC_METHOD`. On HPU, the start method is forced to `spawn` to avoid teardown hangs caused by forking after HPU driver initialization. `mp` is the recommended backend for single-node, multi-card serving on Gaudi.
- `uni`: In-process (uni-process) executor. It is selected automatically when `world_size == 1` (typically `TP=1`, `PP=1`, `DP=1`), so no subprocess is started and the worker runs inside the engine process. `VLLM_WORKER_MULTIPROC_METHOD` has no effect on `uni` worker creation. However, the HPU platform still sets the environment variable so that engine-adjacent multiprocessing, such as LMCache helpers or plugins, also runs under `spawn`.
- `external_launcher`: vLLM does not start any workers. Instead, the user is expected to launch all processes through an external tool such as torchrun, MPI, or SLURM. This option is available on HPU, but it is not commonly used.
- `ray`: Ray-based executor. Workers run as Ray actors rather than through Python `multiprocessing`. Multi-node serving with Ray on Gaudi has not yet been validated by the Gaudi software product engineering team. Use `mp` for production deployments.

If the flag is not provided, vLLM selects the backend automatically: `uni` when `world_size == 1`, and `mp` otherwise on HPU.

HPU PyTorch bridge environment variables impacting vLLM execution:

| Parameter name                     | Description                                                                                                                                           | Default value                                    |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| `PT_HPU_LAZY_MODE`                 | Sets the backend for Gaudi, with `0` for PyTorch Eager and `1` for PyTorch Lazy.                                                                      | `0`                                              |
| `PT_HPU_ENABLE_LAZY_COLLECTIVES`   | Must be set to `true` for tensor parallel inference with HPU Graphs.                                                                                  | `true`                                           |
| `PT_HPUGRAPH_DISABLE_TENSOR_CACHE` | Must be set to `false` for LLaVA, Qwen, and RoBERTa models.                                                                                           | `false`                                          |
| `VLLM_PROMPT_USE_FLEX_ATTENTION`   | Enabled only for the Llama model, allowing usage of `torch.nn.attention.flex_attention` instead of FusedSDPA. Requires `VLLM_PROMPT_USE_FUSEDSDPA=0`. | `false`                                          |
| `RUNTIME_SCALE_PATCHING`           | Enables the runtime scale patching feature, which applies only to FP8 execution and is ignored for BF16.                                              | `true` (Torch Compile mode), `false` (Lazy mode) |
| `ENABLE_EXPERIMENTAL_FLAGS` and `ENABLE_SKIP_REMOVAL_OF_GRAPH_INPUT_IDENTITY_NODES` | Must both be set to `true` for Qwen3.5 (GDN hybrid) models to improve graph compilation performance. | `false`                                          |

## Additional Performance Tuning Parameters for Bucketing Strategies

`VLLM_{phase}_{dim}_BUCKET_{param}` is a collection of environment variables configuring user-defined bucket ranges, where:

- `{phase}` is in `['PROMPT', 'DECODE']`.
- `{dim}` is in `['BS', 'QUERY', 'CTX']` for `PROMPT` phase or in `['BS', 'BLOCK']` for `DECODE` phase.
- `{param}` is in `['MIN', 'STEP', 'MAX']` for the `lin` strategy.
- `{param}` is in `['MIN', 'STEP', 'MAX', 'PAD_MAX', 'PAD_PERCENT']` for the `pad` strategy.

The following table lists the available variables with their default values. `PAD_MAX` and `PAD_PERCENT` are used only when `VLLM_BUCKETING_STRATEGY=pad`.

| Phase  | Variable name                                                            | Default value                                                                                                       |
|--------|--------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------|
| Prompt | batch size min (`VLLM_PROMPT_BS_BUCKET_MIN`)                             | `1`                                                                                                                 |
| Prompt | batch size step (`VLLM_PROMPT_BS_BUCKET_STEP`)                           | `1`                                                                                                                 |
| Prompt | batch size max (`VLLM_PROMPT_BS_BUCKET_MAX`)                             | `max_num_prefill_seqs`                                                                                              |
| Prompt | batch size max abs padding (`VLLM_PROMPT_BS_BUCKET_PAD_MAX`)             | `ceil(max_num_prefill_seqs / 4)`                                                                                    |
| Prompt | batch size max padding percent (`VLLM_PROMPT_BS_BUCKET_PAD_PERCENT`)     | `25`                                                                                                                |
| Prompt | query length min (`VLLM_PROMPT_QUERY_BUCKET_MIN`)                        | `block_size`                                                                                                        |
| Prompt | query length step (`VLLM_PROMPT_QUERY_BUCKET_STEP`)                      | `block_size`                                                                                                        |
| Prompt | query length max (`VLLM_PROMPT_QUERY_BUCKET_MAX`)                        | `max_num_batched_tokens`                                                                                            |
| Prompt | query length max abs padding (`VLLM_PROMPT_QUERY_BUCKET_PAD_MAX`)        | `ceil(max_num_batched_tokens / 4)`                                                                                  |
| Prompt | query length max padding percent (`VLLM_PROMPT_QUERY_BUCKET_PAD_PERCENT`)| `25`                                                                                                                |
| Prompt | sequence ctx min (`VLLM_PROMPT_CTX_BUCKET_MIN`)                          | `0`                                                                                                                 |
| Prompt | sequence ctx step (`VLLM_PROMPT_CTX_BUCKET_STEP`)                        | `2`                                                                                                                 |
| Prompt | sequence ctx max (`VLLM_PROMPT_CTX_BUCKET_MAX`)                          | `ceil((max_model_len - VLLM_PROMPT_QUERY_BUCKET_MIN) / block_size)`                                                 |
| Prompt | sequence ctx max abs padding (`VLLM_PROMPT_CTX_BUCKET_PAD_MAX`)          | `ceil(max_num_batched_tokens / block_size)`                                                                         |
| Prompt | sequence ctx max padding percent (`VLLM_PROMPT_CTX_BUCKET_PAD_PERCENT`)  | `25`                                                                                                                |
| Decode | batch size min (`VLLM_DECODE_BS_BUCKET_MIN`)                             | `1`                                                                                                                 |
| Decode | batch size step (`VLLM_DECODE_BS_BUCKET_STEP`)                           | `2`                                                                                                                 |
| Decode | batch size max (`VLLM_DECODE_BS_BUCKET_MAX`)                             | `max_num_seqs`                                                                                                      |
| Decode | batch size max abs padding (`VLLM_DECODE_BS_BUCKET_PAD_MAX`)             | `ceil(max_num_seqs / 4)`                                                                                            |
| Decode | batch size max padding percent (`VLLM_DECODE_BS_BUCKET_PAD_PERCENT`)     | `25`                                                                                                                |
| Decode | num blocks min (`VLLM_DECODE_BLOCK_BUCKET_MIN`)                          | `block_size`                                                                                                        |
| Decode | num blocks step (`VLLM_DECODE_BLOCK_BUCKET_STEP`)                        | `block_size`                                                                                                        |
| Decode | num blocks max (`VLLM_DECODE_BLOCK_BUCKET_MAX`)                          | `ceil(max_model_len * max_num_seqs / block_size)` <br>by default or `max_blocks` <br>if `VLLM_CONTIGUOUS_PA = True` |
| Decode | num blocks max abs padding (`VLLM_DECODE_BLOCK_BUCKET_PAD_MAX`)          | `ceil(VLLM_DECODE_BLOCK_BUCKET_MAX / 4)`                                                                            |
| Decode | num blocks max padding percent (`VLLM_DECODE_BLOCK_BUCKET_PAD_PERCENT`)  | `25`                                                                                                                |

`VLLM_PROMPT_BS_BUCKET_MAX` no longer affects only prompt warm-up coverage. It also affects the real prefill batch size used by the Gaudi runner.

The default value of `25` for `VLLM_*_BUCKET_PAD_PERCENT` is a balance of warmup duration and runtime performance. Using smaller value like `10` introduce more buckets and reduces the padding to get better runtime performance. Setting to `0` to fall back to the original linear bucketing with minimum padding. And setting to `50` is close to the exponential bucketing except for the corresponding  `VLLM_*_BUCKET_MIN` is not `0` nor `1`.

Legacy `VLLM_PROMPT_SEQ_BUCKET_*` variables are still accepted as a fallback for prompt query settings when `VLLM_PROMPT_QUERY_BUCKET_*` is not set, but this compatibility path is deprecated and will be removed in a future release.

When a deployed workload does not use the full context a model can handle, we
recommend you to limit the maximum values upfront, based on the expected input
and output token lengths that will be generated after serving the vLLM server.
For example, suppose you want to deploy the text generation model Qwen2.5-1.5B
with `max_position_embeddings` of 131072 (our `max_model_len`) and your workload
pattern will not use the full context length (you expect the maximum input token
size of 1K and predict generating the maximum of 2K tokens as output). In this
case, starting the vLLM server to be ready for the full context length is
unnecessary and you can limit the values upfront. It reduces the startup time
and warm-up. Recommended settings for this case are:

- `--max_model_len`: `3072`, which is the sum of input and output sequences (1+2)*1024.  
- `VLLM_PROMPT_QUERY_BUCKET_MAX`: `1024`, which is the maximum input token size that you expect to handle.

!!! note
    If the model config specifies a high `max_model_len`, set it to the sum of `input_tokens` and `output_tokens`, rounded up to a multiple of `block_size` according to actual requirements.

## Additional Performance Tuning Parameters for the FusedSDPA Kernel with Padding-Aware Bucketing

FusedSDPA can be split into smaller chunks to improve performance while using the padding-aware bucketing strategy which guarantees the max absolute padding in the sequence and context dimensions.

| Parameter name                           | Description                                                                                  | Default value                               |
| ---------------------------------------- | -------------------------------------------------------------------------------------------- | ------------------------------------------- |
| `VLLM_HPU_FSDPA_SLICE_ENABLED`           | Enable the slicing.                                                                          | `True` when using padding-aware bucketing strategy with bucketing enabled, merged prefill disabled, and FusedSDPA kernel available |
| `VLLM_HPU_FSDPA_SLICE_SEQ_LEN_THLD`      | KV length threshold above which slicing is applied.                                          | `min(max_num_batched_tokens, 8192)`         |
| `VLLM_HPU_FSDPA_SLICE_CHUNK_SIZE`        | Chunk size for `q_len` and `kv_len` in each chunk. Rounded up to the next multiple of 1024.  | `VLLM_HPU_FSDPA_SLICE_SEQ_LEN_THLD // 2`    |
| `VLLM_HPU_FSDPA_SLICE_WITH_GRAPH_BREAKS` | Places each chunk in a separate graph to reduce compilation time.                            | `true` for lazy mode and `false` otherwise  |

!!! note
    These parameters are effective only with the padding-aware bucketing strategy set by `VLLM_BUCKETING_STRATEGY="pad"`.

The slicing is only activated if all the following additional conditions are satisfied:
- The batch size should be 1.
- The query length and KV length should be different, i.e. the normal causal prefill will route to the default dispatch for better performance.
- It's a causal attention model.
- The padding side is 'right'.
- No sliding window nor sinks (BF16 only; FP8 does not support sinks).

## Query Tiling for Large Prompt Attention Biases

FusedSDPA addresses the attention bias with a 32-bit signed byte offset, so a dense prompt bias of
2 GiB or more (`batch_size * query_len * (context_blocks * block_size + query_len) * itemsize >=
2**31`) makes the offset wrap and the kernel silently returns `NaN` instead of raising. Long
contexts combined with a wide context bucket can reach this, for example a
`[1, 1, 8192, 131072]` bf16 bias, which is exactly `2**31` bytes.

Query tiling splits the query dimension of prompt attention into the smallest number of tiles that
keeps every per-call bias below the limit. Attention rows are independent, so each tile attends the
full K/V and the results simply concatenate; the output is unchanged apart from the tiling itself.

| Parameter name                    | Description                                                                | Default value |
| --------------------------------- | -------------------------------------------------------------------------- | ------------- |
| `VLLM_HPU_FSDPA_Q_TILE_ENABLE`    | Enable query tiling when the prompt attention bias would reach `2**31` bytes. | `false`     |

!!! note
    This is independent of `VLLM_HPU_FSDPA_SLICE_ENABLED` and works with any bucketing strategy.
    When enabled, shapes whose bias already fits below the limit take the untiled path unchanged.
