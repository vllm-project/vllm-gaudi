# Pipeline Parallelism

Pipeline parallelism is a distributed model parallelization technique that splits the model vertically across its layers, distributing different parts of the model across multiple devices. This approach is particularly useful when a model cannot fit on a single node using tensor parallelism alone and requires a multi-node setup. In such cases, the model’s layers can be split across multiple nodes, allowing each node to handle a segment of the model. For example, if you have two nodes, each equipped with 8 HPUs, you no longer need to set `tensor_parallel_size=16`. Instead, you can configure `tensor_parallel_size=8` and `pipeline_parallel_size=2`.

The following example shows how to use the pipeline parallelism with vLLM on HPU:

```bash
vllm serve <model_path> --tensor-parallel-size 8 --pipeline-parallel-size 2
```

vLLM detects the HPU platform by itself. With pipeline parallelism, the engine keeps up to `pipeline_parallel_size` batches in flight, one per stage. `max_num_seqs` limits the running requests of all these batches together, so with the same `max_num_seqs` each batch holds fewer requests than without pipeline parallelism.

Currently, pipeline parallelism on the lazy mode requires the `PT_HPUGRAPH_DISABLE_TENSOR_CACHE=0` flag.

Limitations:

- Async scheduling is not supported with pipeline parallelism. vLLM enables it by default, so on HPU it is turned off when `pipeline_parallel_size` is greater than 1.
- Speculative decoding supports only the `ngram` method with pipeline parallelism, with the default scheduler or a subclass of `HPUScheduler`. Of the models with recurrent layers it supports only Granite 4.0-H, whose recurrent layers are all Mamba2, and only with prefix caching off: pass `--no-enable-prefix-caching`. Other hybrid and state-space models, such as Qwen3-Next and Qwen3.5, are refused with it. The HPU plugin rejects the other methods (EAGLE, EAGLE3, MTP and draft models) at startup when `pipeline_parallel_size` is greater than 1, as well as Ernie 4.5 VL MoE, sequence-parallel MoE and KV connectors with pooling models.
- With `ngram` and pipeline parallelism the stages do not overlap: without async scheduling, vLLM takes a batch's drafts before it schedules the next batch, and they are ready only once the batch has passed the last stage.
- vLLM rejects pipeline parallelism with the `external_launcher` distributed executor backend on every platform. Use the default `mp` or `ray` backend instead.
