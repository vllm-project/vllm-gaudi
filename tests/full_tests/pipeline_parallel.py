# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline parallelism: an engine split into pipeline stages must generate what a single-stage engine does.

Two engine runs, each in its own process:

* ``pp``: the model split over ``--pipeline-parallel-size`` stages of ``--tensor-parallel-size`` cards each.
* ``reference``: one card, no pipeline parallelism.

There are more prompts than ``max_num_seqs``, so the PP run has prefills and decodes in one step and keeps several
batches in flight. Comparing the two runs token by token is not enough: the runs batch requests differently, and on
HPU bf16 results depend on the batch, so even a correct split can flip a greedy token. Instead the reference engine
scores the PP run's tokens with their true context (prompt logprobs over prompt + generated tokens): for greedy
decoding each token must be the argmax given everything before it. A stage that gets wrong hidden states from the
previous one generates tokens that do not follow their context. ``--min-agree`` is the lowest allowed fraction of
argmax tokens per request. Calibrated on Gaudi 3 (bf16): with PP=2 the lowest request scores 0.969 (0.953 with
TP=2 x PP=2), the scoring pass itself disagreeing with decode on about 2 tokens in 64; with the second stage given
zeros instead of the first stage's output the lowest request scores 0.469, and the highest 0.859.

Degenerate text follows its own context too: with Qwen2.5-VL-7B (``--image``) the zeros control scores as high as a
correct split (lowest request 0.891 against 0.844), so the score cannot tell them apart and its runs take
``--min-agree 0.8``. The first tokens depend on the prompt nearly alone, before batching differences add up:
``--min-prefix-match`` is the lowest allowed fraction of requests whose first ``--prefix-tokens`` tokens are the
reference's. With 4 tokens correct splits score 0.83 (DeepSeek-V2-Lite TP=2 x PP=2) to 1.0 (Llama, Qwen2.5-VL), the
zeros controls 0.0.

``--ngram-tokens N`` gives the split run ngram speculative decoding with N drafts. The drafts the last stage accepts
are never sent to the earlier stages, which must keep them from the step that fed them, so the run must also accept
some drafts.

``--prefix-caching`` and ``--engine-args`` apply to both runs; hybrid models such as Granite 4.0-H take ngram with
pipeline parallelism only with ``--prefix-caching off``.
"""

import argparse
import json
import os
import subprocess
import sys

MODEL = "meta-llama/Llama-3.2-1B-Instruct"
PROMPTS = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
    "The largest ocean on Earth is",
    "In a small village by the sea, there lived",
    "The three primary colors are",
    "Water boils at a temperature of",
    "The best way to learn a new language is",
    "Once upon a time, a dragon",
    "The first person to walk on the moon was",
    "A recipe for pancakes needs",
]
# A prompt longer than the chunked-prefill token budget below, so that it is prefilled in several chunks.
LONG_PROMPT = " ".join(f"Item {i} is a number that comes after item {i - 1}." for i in range(1, 60)) + " Item 60 is"
# Qwen2.5-VL chat prompts about one image, for --image.
IMAGE_PROMPT = ("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n"
                "<|im_start|>assistant\n")
IMAGE_QUESTIONS = ["What is in this image?", "Which colors does this image have?", "Describe the shapes you see."]


def _image():
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((64, 64, 384, 384), fill="red")
    draw.rectangle((176, 176, 272, 272), fill="blue")
    return image


def _engine_kwargs(args: argparse.Namespace, role: str) -> dict:
    kwargs = dict(
        model=args.model,
        max_model_len=2048,
        max_num_seqs=4,
        async_scheduling=args.async_scheduling,
        seed=0,
    )
    if args.prefix_caching:
        kwargs.update(enable_prefix_caching=args.prefix_caching == "on")
    kwargs.update(json.loads(args.engine_args))
    if args.image:
        kwargs.update(limit_mm_per_prompt={"image": 1})
    if args.pooling:
        kwargs.update(runner="pooling")
    if role == "pp":
        kwargs.update(pipeline_parallel_size=args.pipeline_parallel_size,
                      tensor_parallel_size=args.tensor_parallel_size)
        if args.chunked_prefill:
            kwargs.update(enable_chunked_prefill=True, max_num_batched_tokens=256)
        if args.ngram_tokens:
            kwargs.update(speculative_config={
                "method": "ngram",
                "num_speculative_tokens": args.ngram_tokens,
                "prompt_lookup_max": 3,
                "prompt_lookup_min": 1,
            },
                          disable_log_stats=False)
        if args.kv_offloading:
            kwargs.update(kv_transfer_config={
                "kv_connector": "OffloadingConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "cpu_bytes_to_use": 1 << 30
                },
            },
                          disable_log_stats=False)
    return kwargs


def _prompts(args: argparse.Namespace) -> list:
    # The long prompt fills whole KV cache blocks, the only ones the offloading connector stores and loads.
    # Its repeated phrases also give the ngram drafter matches.
    with_long_prompt = args.chunked_prefill or args.kv_offloading or args.ngram_tokens
    prompts: list = PROMPTS + [LONG_PROMPT] if with_long_prompt else PROMPTS
    if args.image:
        # Image prompts between text ones, so that batches mix the two.
        image_prompts = [{
            "prompt": IMAGE_PROMPT.format(q),
            "multi_modal_data": {
                "image": _image()
            }
        } for q in IMAGE_QUESTIONS]
        prompts = [p for pair in zip(image_prompts, prompts) for p in pair] + prompts[len(image_prompts):]
    return prompts


def _run_role(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    llm = LLM(**_engine_kwargs(args, args.role))
    config = llm.llm_engine.vllm_config
    if args.pooling:
        embeddings = [o.outputs.embedding for o in llm.embed(_prompts(args))]
        with open(args.out, "w") as f:
            json.dump(
                {
                    "pipeline_parallel_size": config.parallel_config.pipeline_parallel_size,
                    "embeddings": embeddings
                }, f)
        return
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)
    outputs = llm.generate(_prompts(args), params)
    long_prompt_loaded = None
    if args.kv_offloading and args.role == "pp":
        # Drop the device prefix cache and generate again: the long prompt's KV cache now comes back from the CPU
        # on every stage (the short prompts fill no whole block, so they are recomputed).
        assert llm.reset_prefix_cache(), "the device prefix cache was not reset"
        outputs = llm.generate(_prompts(args), params)
        long_prompt_loaded = outputs[_prompts(args).index(LONG_PROMPT)].num_cached_tokens or 0
    spec_tokens = None
    if args.ngram_tokens and args.role == "pp":
        metrics = {m.name: m for m in llm.get_metrics()}
        spec_tokens = {
            kind: int(getattr(metrics.get(f"vllm:spec_decode_num_{kind}_tokens"), "value", 0))
            for kind in ("draft", "accepted")
        }
    agree = _argmax_agreement(llm, args.score, _prompts(args)) if args.score else None
    result = {
        "pipeline_parallel_size": config.parallel_config.pipeline_parallel_size,
        "async_scheduling": config.scheduler_config.async_scheduling,
        "prompt_token_ids": [list(o.prompt_token_ids) for o in outputs],
        "token_ids": [list(o.outputs[0].token_ids) for o in outputs],
        "argmax_agreement": agree,
        "long_prompt_loaded_tokens": long_prompt_loaded,
        "spec_tokens": spec_tokens,
    }
    with open(args.out, "w") as f:
        json.dump(result, f)


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norms = sum(x * x for x in a)**0.5 * sum(y * y for y in b)**0.5
    # A zero embedding (a stage that got no real input) matches nothing.
    return dot / norms if norms else 0.0


def _argmax_agreement(llm, scored_run: str, sources: list) -> list[float]:
    """Per request, the fraction of the scored run's tokens that are the argmax given the true preceding tokens."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    with open(scored_run) as f:
        run = json.load(f)
    prompts = []
    for p, t, source in zip(run["prompt_token_ids"], run["token_ids"], sources, strict=True):
        if isinstance(source, dict):
            # The recorded prompt ids hold the expanded image placeholders; the processor expands them again from
            # the unexpanded ones.
            prompts.append(
                TokensPrompt(prompt_token_ids=llm.get_tokenizer().encode(source["prompt"]) + t,
                             multi_modal_data=source["multi_modal_data"]))
        else:
            prompts.append(TokensPrompt(prompt_token_ids=p + t))
    outputs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1))
    agreement = []
    for out, tokens in zip(outputs, run["token_ids"]):
        # The scored tokens end the prompt; prompt_logprobs[i] holds the logprob and rank of token i given [0, i).
        start = len(out.prompt_token_ids) - len(tokens)
        assert out.prompt_token_ids[start:] == tokens
        ranks = [out.prompt_logprobs[start + j][tok].rank for j, tok in enumerate(tokens)]
        agreement.append(sum(rank == 1 for rank in ranks) / len(tokens))
    return agreement


def _child(args: argparse.Namespace, role: str, extra: list[str] | None = None) -> dict:
    out = f"{args.out_prefix}.{role}.json"
    cmd = [sys.executable, "-u", __file__, "--role", role, "--out", out] + (extra or []) + sys.argv[1:]
    subprocess.run(cmd, check=True)
    with open(out) as f:
        return json.load(f)


def _lcp(a: list[int], b: list[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--pipeline-parallel-size", type=int, default=2)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--async-scheduling", action="store_true", help="request it (the HPU platform turns it off)")
    parser.add_argument("--chunked-prefill", action="store_true", help="add a prompt prefilled in several chunks")
    parser.add_argument("--image", action="store_true", help="add Qwen2.5-VL prompts with an image")
    parser.add_argument("--pooling",
                        action="store_true",
                        help="embed the prompts instead and compare the embeddings with the reference's")
    parser.add_argument("--min-cosine", type=float, default=0.99, help="minimum embedding cosine similarity")
    parser.add_argument("--kv-offloading",
                        action="store_true",
                        help="CPU offloading connector in the split run; the long prompt's KV cache is loaded back")
    parser.add_argument("--ngram-tokens",
                        type=int,
                        default=0,
                        help="ngram speculative decoding with this many drafts in the split run")
    parser.add_argument("--prefix-caching", choices=["on", "off"], help="set prefix caching (default: the engine's)")
    parser.add_argument("--engine-args", default="{}", help="JSON dict of further engine arguments for both runs")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--min-agree", type=float, default=0.9, help="minimum argmax-token fraction per request")
    parser.add_argument("--prefix-tokens", type=int, default=4, help="first tokens compared with the reference")
    parser.add_argument("--min-prefix-match",
                        type=float,
                        default=0.75,
                        help="minimum fraction of requests whose first --prefix-tokens tokens are the reference's")
    parser.add_argument("--out-prefix", default="pipeline_parallel")
    parser.add_argument("--role", choices=["pp", "reference"], help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    parser.add_argument("--score", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.role:
        _run_role(args)
        return

    pp = _child(args, "pp")
    if args.pooling:
        reference = _child(args, "reference")
        assert pp["pipeline_parallel_size"] == args.pipeline_parallel_size > 1, pp["pipeline_parallel_size"]
        cosine = [_cosine(p, r) for p, r in zip(pp["embeddings"], reference["embeddings"], strict=True)]
        print(f"PIPELINE_PARALLEL_POOLING_RESULT min_cosine={min(cosine):.5f}")
        assert min(cosine) >= args.min_cosine, f"embeddings differ (min cosine {min(cosine):.5f} < {args.min_cosine})"
        return
    reference = _child(args, "reference", ["--score", f"{args.out_prefix}.pp.json"])
    assert pp["pipeline_parallel_size"] == args.pipeline_parallel_size > 1, pp["pipeline_parallel_size"]
    # The HPU runner does not support async scheduling with pipeline parallelism: the platform turns it off.
    assert not pp["async_scheduling"], "async scheduling stayed on with pipeline parallelism"
    lcp = [_lcp(p, r) / len(r) for p, r in zip(pp["token_ids"], reference["token_ids"], strict=True)]
    agree = reference["argmax_agreement"]
    for i, (frac, ok) in enumerate(zip(lcp, agree, strict=True)):
        print(f"request {i}: common prefix with the reference {frac:.3f}, argmax tokens {ok:.3f}")
    n = args.prefix_tokens
    prefix = sum(p[:n] == r[:n] for p, r in zip(pp["token_ids"], reference["token_ids"])) / len(lcp)
    print(f"PIPELINE_PARALLEL_RESULT min_agree={min(agree):.4f} mean_agree={sum(agree) / len(agree):.4f} "
          f"min_lcp={min(lcp):.3f} mean_lcp={sum(lcp) / len(lcp):.3f} prefix_match={prefix:.3f}")
    assert all(len(t) == args.max_tokens for t in pp["token_ids"]), "a request did not finish"
    assert min(agree) >= args.min_agree, (f"tokens stop following their context (min argmax fraction "
                                          f"{min(agree):.4f} < {args.min_agree})")
    if args.kv_offloading:
        print(f"long prompt tokens loaded from the CPU: {pp['long_prompt_loaded_tokens']}")
        assert pp["long_prompt_loaded_tokens"] > 0, "the long prompt's KV cache was not loaded back from the CPU"
    if args.ngram_tokens:
        print(f"ngram drafts: {pp['spec_tokens']}")
        assert pp["spec_tokens"]["accepted"] > 0, f"no ngram draft was accepted ({pp['spec_tokens']})"
    assert prefix >= args.min_prefix_match, (f"first {n} tokens differ from the reference ({prefix:.3f} of the "
                                             f"requests agree < {args.min_prefix_match})")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Exit at once: a failed engine can hang in teardown, and the parent waits for each child without a timeout.
        import traceback
        traceback.print_exc()
        os._exit(1)
