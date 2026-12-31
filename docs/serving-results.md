# Serving measurements

[KVServe](../README.md#serving-results) · [Transfer measurements](https://github.com/HYGON-AI/KVServe-das/blob/main/docs/results/TP8_PD_20261201.json) · [Storage measurements](https://github.com/HYGON-AI/KVServe-das/blob/main/docs/results/TP8_STORE_20261201.json)

These December 2026 runs used Qwen3.8 with SGLang and Mooncake on Hygon accelerators. Each comparison used four timed waves per configuration. Throughput measures generated tokens per second. Each multiplier uses the uncompressed run in the same row as its baseline.

| Scenario | Context | Concurrency | Raw tokens/s | Compressed tokens/s | Throughput | P95 TTFT reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill to decode, compression first | 32K | 40 | 18.28 | 44.95 | 2.46× | 69.6% |
| Prefill to decode, raw first | 32K | 40 | 11.32 | 35.91 | 3.17× | 90.5% |
| NVMe restore | 64K | 8 | 5.41 | 27.89 | 5.16× | 82.1% |
| HBM and CPU cache | 128K | 16 | 2.00 | 28.84 | 14.43× | 94.1% |

The transfer test used two eight-accelerator nodes and generated four tokens per request. Reversing the run order changed the baseline. A slow wave in the raw-first run is included in the reported result. The README shows each run order separately.

Each storage test used one eight-accelerator node and generated 16 tokens per request. The largest gain occurred under cache pressure with natural LRU eviction. Fitting more history in memory changes how often the engine can reuse a prefix. Results depend on the working set and available memory.

## Measuring your own system

Use the [serving guide](serving.md#testing) to compare the same requests with and without compression. Check model quality separately when using quantization.

The [codec benchmark](../scripts/bench_codec_throughput.py) measures local compression and decompression. It estimates transfer times from bandwidth assumptions. The [H200 runtime measurements](benchmarks/h200-runtime-dispatch-20261105/README.md) cover isolated kernels and exclude network and inference time.
