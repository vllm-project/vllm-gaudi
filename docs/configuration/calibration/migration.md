# Migrating from calibrate_model.sh

`vllm-gaudi-calibrate` replaces `calibration/calibrate_model.sh`, `calibration/vlm-calibration/calibrate_model.sh`, and the `step-*.py` scripts. These scripts are deprecated and will be removed in a future release, after the transition to `vllm-gaudi-calibrate`. Until then, their options, standard output, and exit codes remain unchanged. The two `calibrate_model.sh` scripts also print a deprecation warning to standard error. The plan is tracked in [vllm-gaudi#1840](https://github.com/vllm-project/vllm-gaudi/pull/1840).

The output layout and the config file names are unchanged, so existing `QUANT_CONFIG` paths and serve commands keep working. See [Output Layout](calibration.md#output-layout).

## Options of calibrate_model.sh

The same table applies to the text and the vision-language script. The new command detects the modality, so both use `vllm-gaudi-calibrate run`.

| Old option | New option | Notes |
|------------|------------|-------|
| `-m <model>` | `MODEL` (positional) | Hugging Face model ID or local directory. |
| `-o <dir>` | `-o <dir>` | Same layout below the directory. |
| `-d <dataset>` | `--tasks`, `--include-path` | Datasets are replaced by lm-eval tasks. See [Calibration Data](#calibration-data). |
| `-l <n>` | `--limit <n>` | Samples per task. Default `512`. Now always honored. |
| `-b <n>` | `--max-num-seqs <n> --batch-size <n>` | The text script used `-b` as the `max_num_seqs` of the measure engine and as the number of prompts per request; the vision-language script ignored it. `--max-num-seqs` sets the vLLM `max_num_seqs` of both phases (preset default `32`), and `--batch-size` the lm-eval batch size (default `auto`). |
| `-t <n>` | `--tp <n>` | Values above 8 need `--multi-node`. See [Multi-Node Calibration with Ray](advanced.md#multi-node-calibration-with-ray). |
| `-r <n>` | `--unify-to-tp <n>` | Must be smaller than `--tp` and divide it. |
| `-u` | `--expert-parallel` | Measures and quantizes with expert parallelism and unifies with the expert parallel rule. |
| `-e` | `--enforce-eager` | |
| `-h` | `vllm-gaudi-calibrate run --help` | The old `-h` is declared as taking an argument, so it prints the usage as an error and exits with code `1`. |

For example:

```bash
# Old
./calibrate_model.sh -m meta-llama/Llama-3.1-405B-Instruct -d <dataset>.pkl -o <output_dir> -b 128 -t 16 -l 4096 -r 8

# New
vllm-gaudi-calibrate run meta-llama/Llama-3.1-405B-Instruct -o <output_dir> --tp 16 --limit 4096 --unify-to-tp 8 --multi-node \
    --max-num-seqs 128 --batch-size 128
```

Options that the old script passed to the step scripts and that are gone:

| Old setting | Replacement |
|-------------|-------------|
| `--block-quant` and `VLLM_HPU_FORCE_CHANNEL_FP8=0` for DeepSeek | Not needed. The plugin forces `VLLM_HPU_FORCE_CHANNEL_FP8` to false whenever `QUANT_CONFIG` is set. |
| `--max-num-prefill-seqs` | Removed. Use `--max-num-seqs`, or `--engine-arg` for any other vLLM engine argument. |
| Chat templates in `calibration/template/*.jinja` | The model's own chat template is used through lm-eval. Models without one run on raw prompts. |

## Step Scripts

| Old script | New command | Notes |
|------------|-------------|-------|
| `step-0-detect-device.py` | `vllm-gaudi-calibrate detect MODEL` | Prints the device type and the model facts. The old script exits with the device digit as its exit code. |
| `step-1-prepare-calibration-dataset.py` | `vllm-gaudi-calibrate run` | Data comes from lm-eval tasks. |
| `step-2-measure-scales.py` | `vllm-gaudi-calibrate run --phases measure` | |
| `step-3-postprocess-measure.py -m D -o O` | `vllm-gaudi-calibrate postprocess -m D -o O` | `-d` (DeepSeek) is gone: the MLA `latent_cache_k` inputs are matched automatically. `run` applies this step by default. |
| `step-4-quantize-scales.py` | `vllm-gaudi-calibrate run --phases quantize` | |
| `step-5-unify_measurements.py -m D -r N -o O -u -s` | `vllm-gaudi-calibrate unify -m D -r N -o O --ep --skip-scales` | `-u` becomes `--ep`, `-s` becomes `--skip-scales`. |
| `step-6-expand-measurements.py -m D -w N -o O` | `vllm-gaudi-calibrate expand -m D -w N -o O` | |
| `deepseek_gaudi2_converter.py` | None. | Deprecated without a replacement. |

The old step 3, 5, and 6 scripts write to the current directory when `-o` is omitted. The new `postprocess`, `unify`, and `expand` subcommands write in place, into the measurement directory.

## Calibration Data

The old scripts read a `.pkl` dataset (`-d`) or downloaded a Hugging Face dataset. The new tool takes its data from lm-eval tasks: by default `pile_10k gsm8k` for text models and `mmmu_val` for multimodal models.

- **`.pkl` datasets are not supported.** Convert the DataFrame to JSON Lines and wrap it in an lm-eval task YAML file. See [Custom Calibration Data](advanced.md#custom-calibration-data) for a conversion command and a task that uses the old `system_prompt` and `question` fields.
- **The local MMMU cache (`-d` of the vision-language script)** is replaced by the Hugging Face cache. Set `HF_HOME` or `HF_DATASETS_CACHE` before the run; the phases inherit the environment.

## Behavior Changes

| Area | Old behavior | New behavior |
|------|--------------|--------------|
| Preset selection | Matched on the lowercased model directory name: the Mixtral and DeepSeek INC configs applied when the name started with `mixtral` or `deepseek`, respectively, and the DeepSeek step flags applied when it contained `deepseek`. | Match on the `model_type` of the model config. The model name is used only when `model_type` is empty. `DeepSeek-R1-Distill-Llama` models now get the default preset, and Mixtral is detected regardless of the directory name. See [Presets](reference.md#presets). |
| Vision-language blocklist | `lm_head` only. | `lm_head` and the vision tower and projector modules. Pass `--quantize-vision-tower` to quantize the vision modules. |
| Image size | Images kept their original size. | lm-eval resizes images to a longest side of 1280 pixels, which bounds the vision encoder memory. Pass `--image-max-side 0` to keep the original size. |
| `--limit` | Ignored on the Hugging Face dataset path, which forced 1 sample with batch size 1 and 32 output tokens. | Always honored, 512 samples per task by default. |
| `max_model_len` | 2048 on the Hugging Face dataset path. | 4096 for text models, 8192 for multimodal models, 2048 for the `granite4` preset. |
| Custom model code | The text model scripts always loaded the model and tokenizer with `trust_remote_code=True`. | Off by default. Pass `--trust-remote-code` for a model that needs its own code; the printed serve command then includes it too. |
| Fused MoE detection in unify and expand | Any node whose name contains `moe` was treated as a fused MoE op, including Mixtral's `block_sparse_moe.gate`. | Only nodes with per-expert child nodes are fused MoE ops. |
| MoE with `--tp` > 1 and no unify | No warning. | A reminder is logged that serving with another world size needs `--unify-to-tp`. |
| Multi-node `QUANT_CONFIG` | You exported `QUANT_CONFIG` to a shared buffer file on every node before `ray start`. | The tool sets `QUANT_CONFIG` for each phase and the plugin forwards it to the Ray workers. `--quant-config-buffer` keeps the old buffer approach available. See [Shared Config Buffer](advanced.md#shared-config-buffer). |
| Result check | None. | The tool checks that every rank wrote its measurement files, runs a smoke evaluation of the quantized model, and writes `calibration_manifest.json`. |
| Rerun into the same output directory | INC kept the scale files of the earlier run and computed scales only for modules missing from them. | The tool removes the earlier measurement and scale files before MEASURE, and the scale files before QUANTIZE. |
| Expert parallel serving | The scripts printed no serve command. | The printed serve command adds `--enable-expert-parallel` in two cases: always with `--expand-to-ep`, and when the run used expert parallelism (for example, with the `deepseek` preset) and the world size for serving is greater than 1. |
| Measurement dumps | INC rewrote the measurement files after every model forward (`calibration_sample_interval` of 1). | INC rewrites them every 100 forwards and when the engine shuts down. The MEASURE phase is shorter, most of all for models with thousands of observed modules, and the result is the same. See [INC Configuration](reference.md#inc-configuration). |

## Dependencies

Install the calibration dependencies from `calibration/requirements.txt`, which covers `vllm-gaudi-calibrate` for text and multimodal models as well as the deprecated scripts. `calibration/vlm-calibration/requirements.txt` is needed only by the deprecated vision-language script. Do not install `lm_eval[vllm]`, because the `vllm` extra replaces the HPU build of vLLM with the one from PyPI.

```bash
pip install -r calibration/requirements.txt
```

## Files to Be Removed

These files are deprecated and will be removed together with the scripts:

- `calibration/step-0-detect-device.py` to `calibration/step-6-expand-measurements.py`
- `calibration/template/llama-2-chat.jinja`, `calibration/template/mistral_mixtral.jinja`
- `calibration/deepseek_gaudi2_converter.py`
- `calibration/unify-and-expand.png` (a copy of `docs/assets/calibration/unify-and-expand.png`)
- `calibration/vlm-calibration/README.md`, `calibration/vlm-calibration/requirements.txt`, `calibration/vlm-calibration/vision_lm_eval.py`
- `calibration/calibrate_model.sh`, `calibration/vlm-calibration/calibrate_model.sh`
- `docs/configuration/calibration/calibration_one_node.md`, `docs/configuration/calibration/calibration_multi_node.md` (replaced by these pages)
