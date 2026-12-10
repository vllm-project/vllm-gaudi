# Qwen3.5 / Qwen3.8 hybrid-GDN — speculative decode support

## MTP unsupported for hybrid-GDN: startup guard

MTP / speculative decode is **unsupported for hybrid-GDN models on HPU**
(e.g. Qwen3-Next, Qwen3.5-35B, Qwen3.8-27B-FP8). The GDN recurrent state keeps one live
slot per request with no accepted-prefix commit; enabling speculative
decode either crashes or produces divergent output.

**Guard:** `vllm_gaudi/platform.py` (`HpuPlatform._unsupported_engine_features`)
fails at startup when a `speculative_config` is set on a model with GDN
layers (`num_gdn > 0`), unless `VLLM_ALLOW_GDN_SPEC=1` is set; the error
names the escape hatch. Default `VLLM_ALLOW_GDN_SPEC=0`; escape
`VLLM_ALLOW_GDN_SPEC=1` re-enters the unverified path with no correctness
guarantee. The opt-in covers hybrid-GDN models without M-RoPE, such as
Qwen3-Next. It does not cover M-RoPE models: Qwen3.5 and Qwen3.8 stay
refused with the variable set.

See also issue #2022 for the underlying wall.
