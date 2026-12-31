# KVServe

[![SIGCOMM 2026](https://img.shields.io/badge/ACM_SIGCOMM-2026-173b65)](https://arxiv.org/abs/2605.13734)
[![Talk](https://img.shields.io/badge/SIGCOMM-talk-b42318)](https://www.youtube.com/watch?v=7qpuJ-W4D6w)
[![Runtime](https://img.shields.io/badge/runtime-v0.2.1-18794e)](docs/compression-runtime.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-64748b)](LICENSE)

**KVServe compresses KV caches for transfer between prefill and decode workers and for reuse across memory and storage tiers.**

[Installation](#installation) · [Runtime API](docs/compression-runtime.md) · [Serving results](#serving-results) · [Architecture](#architecture-preview) · [Codec benchmarks](#codec-benchmarks) · [Citation](#citation)

Serving engines keep control of scheduling, cache ownership and transport. KVServe combines transforms, quantization and lossless coding so operators can trade compression cost against bandwidth, available memory and output quality.

## Serving results

The [KVServe-DAS benchmarks](https://github.com/HYGON-AI/KVServe-das/blob/main/docs/BENCHMARKS.md) compare uncompressed and compressed serving on Hygon hardware with SGLang, Mooncake and Qwen3.8. Each run measured four waves. Prefill and decode used eight accelerators each. The two storage tests used eight on one node.

| Workload | Context / concurrency | Output tokens/s, raw → compressed | Throughput | P95 time to first token |
| --- | ---: | ---: | ---: | ---: |
| HBM + CPU cache, natural LRU eviction | 128K / 16 | 2.00 → 28.84 | **14.43×** | ↓ 94.1% |
| NVMe restore | 64K / 8 | 5.41 → 27.89 | **5.16×** | ↓ 82.1% |
| Prefill → decode, KVServe first | 32K / 40 | 18.28 → 44.95 | **2.46×** | ↓ 69.6% |
| Prefill → decode, raw first | 32K / 40 | 11.32 → 35.91 | **3.17×** | ↓ 90.5% |

The largest gain came from expanding effective cache capacity. The transfer test includes both run orders because one uncompressed wave in the raw-first run was slower. [Transfer data](https://github.com/HYGON-AI/KVServe-das/blob/main/docs/results/TP8_PD_20261201.json) · [Storage data](https://github.com/HYGON-AI/KVServe-das/blob/main/docs/results/TP8_STORE_20261201.json)

On **NVIDIA H200 NVL**, the fused C++ backend encoded at **84.11 GB/s** and decoded at **88.92 GB/s** in a [standalone runtime benchmark](docs/benchmarks/h200-runtime-dispatch-20261105/README.md) with 28 layers and 1,024 synthetic BF16 tokens. These rates measure codec work alone.

## Architecture preview

The **v0.3 design** separates paged GPU transfers from host storage and brings KV caches and recurrent linear-attention states into a common compression pipeline. This branch ships **kvserve_v1 0.2.1**. The [installation instructions](#installation) and [runtime guide](docs/compression-runtime.md) apply to that package.

![KVServe design showing framework adapters, paged and host memory paths, codec stages and hardware backends](assets/architecture_4layer.svg)

## Codec benchmarks

The preview compares compression ratio, throughput and output similarity on two isolated workloads. Use the recorded measurements to compare codecs within each workload. Link speedups and break-even bandwidths in the data are estimates.

**Grouped-query attention · 512 tokens** · [Benchmark data](assets/kvserve_pareto_gqa.receipt.json)

![Codec trade-offs for a 512-token grouped-query attention cache](assets/kvserve_pareto_gqa.png)

<details>
<summary><strong>Linear attention · 16 × 128 × 128 recurrent state</strong></summary>

[Benchmark data](assets/kvserve_pareto_linear.receipt.json)

![Codec trade-offs for recurrent linear-attention states](assets/kvserve_pareto_linear.png)

</details>

## 🔥 News

- **[2026-11-23]** Submitted an updated vLLM [RFC for a reusable KV compression layer (#69439)](https://github.com/vllm-project/vllm/issues/69439) and the first [Mooncake P/D compression PR (#69441)](https://github.com/vllm-project/vllm/pull/69441).
- **[2026-11-05]** Submitted the [SGLang integration PR (#48590)](https://github.com/sgl-project/sglang/pull/48590) for optional KVServe compression in Mooncake P/D transfer, following [RFC #39740](https://github.com/sgl-project/sglang/issues/39740).
- **[2026-08-30]** KVServe now accelerates compression with TileLang fused kernels and supports the LC lossless compression backend. ⚡
- **[2026-08-18]** Our team presented KVServe at **ACM SIGCOMM 2026** in Denver! Watch the [presentation video](https://www.youtube.com/watch?v=7qpuJ-W4D6w). 🎥
- **[2026-05-13]** KVServe is now on arXiv! Read the paper here: [arXiv:2605.13734](https://arxiv.org/abs/2605.13734). 🚀
- **[2026-05-12]** KVServe v1 code has been released, with plug-and-play integration with vLLM. ⚡
- **[2026-05-11]** KVServe has been accepted by **ACM SIGCOMM 2026**! 🎉

## Where KVServe Helps

KVServe targets KV transfer and storage bottlenecks: reducing bytes moved between workers, accelerating retrieval from lower memory/storage tiers, and increasing effective cache capacity with compact representations. The upstream storage integration is currently under review.

| Scenario | Bandwidth | Communication Path | KVServe Benefit |
|---|---:|---|---|
| Distributed edge system | ≤10 Gbps | Robot → robot over wireless | Highest |
| Remote KV-cache storage | 5–25 Gbps | Remote storage → HBM over Ethernet | High |
| Cross datacenter / cluster PD serving | 10–100 Gbps | Prefill cluster → decode cluster over Ethernet | High |
| Cross node PD serving | 50–200+ Gbps | Prefill node → decode node over RoCE / InfiniBand | Medium |

When bandwidth is tight, KVServe uses stronger compression to reduce transfer time.
When bandwidth is abundant, KVServe can select lighter compression or disable compression to avoid unnecessary overhead.

## Key Features

- **Reusable compression runtime**: integrate KV compression independently of the transfer or storage backend; see the [runtime API](docs/compression-runtime.md).
- **Serving framework integrations**: an out-of-tree vLLM V1 connector is available; native Mooncake integrations in vLLM and SGLang are under review.
- **KV transfer and storage**: reduce P/D traffic and support compression for hierarchical KV-cache storage through ongoing upstream integration.
- **Service-aware selection**: choose compression profiles based on bandwidth, SLO, and quality budget.
- **Modular compression pipeline**: configure Transform / Quantizer / Codec independently.
- **Support PD + TP**: validated for two-engine PD and homogeneous tensor parallelism.

## Installation

For the out-of-tree vLLM connector and serving examples below, use an environment that already has a compatible vLLM installation, then install KVServe from the repository root. For standalone compression-runtime integration, see the [runtime guide](docs/compression-runtime.md).

```bash
cd /path/to/KVServe
pip install -e .
pip install -r requirements.txt
```

### Optional TileLang fused kernels

The fused path combines the Hadamard transform and quantization. Install its
additional Python dependencies in the same environment as vLLM:

```bash
pip install -e '.[fused]'
```

The extra installs TileLang 0.1.9 and SciPy. TileLang requires a CUDA-enabled
Linux environment and a compatible CUDA toolkit for JIT compilation. The
first request compiles kernels; warm up before measuring throughput.

Select `quantizer_config.impl="tilelang_fused"`. The current implementation
supports `axis_key="channel"`, `axis_value="token"`, `quant_type="minmax"`,
and `split_type="head"` or `"layer"`. Unsupported combinations raise an error.
The fused operator always includes Hadamard. If an existing pipeline has a
Hadamard `transformer` stage, KVServe removes it and preserves its seed;
conflicting explicit transformer and quantizer seeds raise an error.

### Optional LC lossless backend

LC requires the [LC-framework](https://github.com/burtscher/LC-framework),
`nvcc`, and a shared library built for your GPU architecture. Build it on
each deployment machine, using `sm_120` for RTX PRO 6000 Blackwell or `sm_90`
for H100:

```bash
git clone https://github.com/burtscher/LC-framework.git
python scripts/build_lc_runtime.py \
  --lc-dir LC-framework --output-dir build/lc_runtime \
  --arch sm_120 --algorithm "TUPL8_1 BIT_8 RZE_2"
export KVSERVE_LC_META_PATH="$PWD/build/lc_runtime/lc_runtime_meta.json"
python scripts/test_lc_runtime_codec.py
```

Use `codec_config.codec_type="lc"` and
`codec_config.lc_algorithm="TUPL8_1 BIT_8 RZE_2"`. LC has no additional Python
package requirement beyond the base environment; nvCOMP/CuPy are only imported
when the nvCOMP backend is selected. The runtime metadata records local library
paths, so it must be built or configured separately on producer and consumer.
Old LC libraries must be rebuilt for runtime ABI 2, which passes the PyTorch
CUDA stream explicitly and validates decoded byte counts.

### Optional GPU bit packing

Install `pip install -e '.[bitpack]'`, then select
`codec_config={"codec_type": "bitpack", "bitpack_bits": 4}`. This codec uses
Triton on the current PyTorch CUDA stream; nvCOMP and LC are not required.
It preserves bounded **uint8 symbols** exactly, with a 16-byte format header.
For 6 or 12 quantization levels, use at least 3 or 4 bits, respectively. With
mixed precision, choose a width covering the largest symbol from every K/V
section in the payload. The existing quantizer may emit its configured maximum
value inclusively: a maximum of 8 therefore requires 4 bits, not 3.

Both endpoints must use the same width. The default is 8 bits, which accepts
all byte values. Invalid configuration or shape/length is rejected; symbols
outside the configured range or a mismatched header trigger an asynchronous
CUDA assertion rather than silent truncation. Check the quantizer's alphabet
before deployment: a device assertion invalidates that process's CUDA context.
Bit packing is lossless; a preceding quantizer still introduces its own loss.
It trades entropy coding's smaller payload for lower codec overhead, and is
available in the modular component library. The fixed-profile Mooncake runtime
continues to accept ANS only.

Four example profiles are provided in `configs/compression/`: `fused_top_lc.json`,
`fused_top_nvcomp.json`, `original_top_lc.json`, and `original_top_nvcomp.json`.
For a two-GPU fused + LC smoke test:

```bash
KVSERVE_LOAD_TIMEOUT_S=180 python tests/test_kvserve.py --mode tilelang_lc \
  --model /path/to/model --prefill-gpu 0 --decode-gpu 1 \
  --warmup-requests 2 --num-requests 4 --max-tokens 8
```

Both engines must use matching code and compression profiles. The default
compression mode continues to use the original quantizer and nvCOMP.

### Optional DCT, Haar and centered codebook operators

Install `pip install -e '.[operators]'` to use signed DCT-II, Haar random
orthogonal rotations, and calibration-free centered Lloyd–Max quantization.
These components compose through the existing modular pipeline and run on GPU;
they do not change the default profile or the fixed-profile Mooncake runtime.
See the [operator guide](docs/pluggable-operators.md) for configuration,
auxiliary-byte costs and supported boundaries.

### Transport backpressure and benchmarks

Synchronous sending remains the default. Set `KVSERVE_ASYNC_SEND=1` to allow
transfers to overlap scheduler steps, and set `KVSERVE_MAX_INFLIGHT_BYTES` to
bound queued producer payloads. Receiver staging uses vLLM's `kv_buffer_size`.
A single oversized payload is admitted when the staging buffer is empty;
one additional scheduled payload may exceed the budget to prevent starvation.
Credit is released after KV injection completes. A full receiver returns a
retry response so future-step requests cannot block a currently needed transfer.
This control protocol and auxiliary-tensor packing require matching producer
and consumer versions.

`KVSERVE_LOAD_TIMEOUT_S` defaults to 60 seconds. Allow a longer timeout for
first-use TileLang compilation, for example `KVSERVE_LOAD_TIMEOUT_S=180`.
Missing or failed KV transfers stop inference rather than silently producing
outputs with missing cache data.

Use `scripts/bench_codec_throughput.py` for compression-stage measurements,
`scripts/bench_tp2_codec_components.py` for local TP-shard component measurements,
and `tests/test_kvserve_remote.py` for coordinated prefill/decode runs. Component
TP-shard measurements do not replace a full distributed TP=2 inference test.
The serving benchmarks exclude warmup and report measured request throughput;
the transfer-time estimates from the codec benchmark are theoretical.

`scripts/bench_accelerated_stages.py` measures the current CUDA runtime's
per-layer FWHT and quantization kernels plus preallocated nvCOMP ANS. Capture
or provide a BF16 KV fixture and reuse it on both systems. An AMD port can
provide the adapter described in the benchmark documentation. GPU event and
synchronized wall times are reported separately.

```bash
python scripts/capture_kv_fixture.py --model /path/to/model --text input.txt \
  --tokens 8192 --output kv.pt
python scripts/bench_accelerated_stages.py --input kv.pt --tokens 1024 \
  --save-symbols symbols.pt --output nvidia.json
```

For an optional Humming comparison on NVIDIA, install `humming-kernels`
separately and run `scripts/bench_hadamard_compare.py` with the same fixture.
The H100 results and limitations are documented below.

The default runtime transform uses the fused native BF16 Hadamard kernel on
both main and worker threads. `scripts/bench_default_hadamard.py` compares its
Python and C++ per-layer calls on the same fixture and supports a throughput
threshold via `--minimum-gb-s`. See the
[runtime documentation](docs/compression-runtime.md) for build requirements.
The [H100 fused-Hadamard results](docs/benchmarks/h100-fused-hadamard-20261030.md)
include correctness checks, GPU timing and synchronized wall timing.

Pass `--symbols-input symbols.pt` on the other platform to measure its codec
on identical bytes. The benchmark excludes gather/sign, scatter and transport;
it is not a full serving benchmark. The
[benchmark notes and H100 results](docs/benchmarks/h100-accelerated-real-kv-20261029.md)
describe the adapter contract, measurement boundaries and reproducible settings. The older
`bench_compression_stages.py` measures legacy components and is not an
accelerated-runtime comparison.

If you do not install in editable mode, set `PYTHONPATH` before running tests:

```bash
cd /path/to/KVServe
export PYTHONPATH="$(pwd)"
```

## External vLLM Connector

KVServe can be used as an out-of-tree vLLM V1 connector. Install this package in the same Python environment as vLLM, then configure vLLM with:

```python
KVTransferConfig(
    kv_connector="CompressedKVConnector",
    kv_connector_module_path="kvserve_v1.connector.compressed_kv_connector",
    kv_role="kv_producer",  # or "kv_consumer"
    kv_rank=0,              # 0 for producer, 1 for consumer
    kv_parallel_size=2,
    kv_ip="decode-node-ip",
    kv_port=25010,
    kv_connector_extra_config={"compression": None},
)
```

See `examples/external_connector_config.py` for a copyable producer/consumer configuration helper.

For homogeneous TP, use the same tensor parallel size on prefill and decode. KVServe opens one rank-to-rank channel per TP rank:

```text
kv_port + tp_rank
```

`transfer_id` is the stable wire key for one logical request. In production, it should be generated once by the router or request admission layer, then passed to both prefill and decode through `SamplingParams.extra_args`. The connector cannot safely invent matching IDs independently on two different engines.

## Choose a Compression Mode

KVServe supports three compression modes. **Controller mode** is an online
selection prototype that chooses among offline-profiled candidates under
bandwidth, SLO, and quality constraints. The controller uses an analytical
cost model, a lightweight bandit, and optional runtime bandwidth estimates.

For quick experiments, use the built-in
**default mode**. For research or deployment-specific tuning, pass a custom
pipeline.

```python
kv_connector_extra_config={"compression": "default"}
```

**Controller mode** requires an offline-generated profile library. See the
[online controller guide](docs/online-controller.md) for library generation,
feedback semantics, safety fallbacks, and a CPU-only demonstration:

```python
kv_connector_extra_config={
    "compression": {
        "mode": "controller",
        "library_path": "/path/to/profiles.json",
        "service_config": {
            "slo_ms": 200.0,
            "accuracy_requirement": 0.92,
        },
    }
}
```

**Custom mode** directly defines the ordered compression pipeline. The connector
still receives vLLM-managed KV blocks; the pipeline only transforms the
extracted KV payload before transport.

```python
kv_connector_extra_config={
    "compression": {
        "enabled": True,
        "pipeline": ["quantizer", "codec"],
        "quantizer_config": {
            "model_name": "Qwen2.5-7B-Instruct",
            "hybrid_ratio": 0.3,
            "high_key_max_value": 16,
            "high_value_max_value": 16,
            "low_key_max_value": 12,
            "low_value_max_value": 12,
            "axis_key": "channel",
            "axis_value": "token",
            "split_type": "head",
        },
        "codec_config": {
            "codec_type": "nvcomp",
            "nvcomp_algorithm": "ANS",
            "data_type": "|u1",
        },
        "min_compress_size": 1024,
    }
}
```

Add a transform stage when your profile needs one:

```python
"compression": {
    "enabled": True,
    "pipeline": ["transformer", "quantizer", "codec"],
    "transformer_config": {"transform_type": "hadamard", "seed": 0x3333},
    "quantizer_config": {...},
    "codec_config": {...},
}
```

Built-in stages:

- `transformer`: `KVServeTransformer`, currently Hadamard transform.
- `quantizer`: `KVServeQuantizer`, hybrid head/layer precision quantization.
- `codec`: `KVServeCodec`, nvCOMP, LC, or GPU bit packing of bounded uint8 symbols.

### Build Your Own Compression Component

KVServe allows new transformer, quantizer, or codec implementations without
touching vLLM scheduling or KV block allocation. Custom components should follow
the same KV shape contract and be selected inside
`KVCompressionAdapter._build_manager()`.

See `examples/README.md` for the minimal custom quantizer example and wiring
snippet.

## Testing

All commands below should be run from the repository root. Override the model path with `--model /path/to/model` when the default path is not available.

Baseline PD separation:

```bash
python tests/test_pd_prefill_decode.py --model /path/to/model
```

KVServe test without compression:

```bash
python tests/test_kvserve.py --mode none --model /path/to/model
python tests/test_kvserve.py --mode none --model /path/to/model \
  --lmeval-task wikitext --num-requests 20
```

KVServe test with compression:

```bash
python tests/test_kvserve.py --mode custom --model /path/to/model
python tests/test_kvserve.py --mode default --model /path/to/model
```

Controller mode with a profile library:

```bash
python tests/test_kvserve.py --mode controller --model /path/to/model \
  --library-path /path/to/profiles.json
```

`--lmeval-task` requires `lm-eval` and a locally available dataset cache unless `--online` is passed.

## Citation

If you find KVServe useful for your research, please consider citing our paper:

```bibtex
@article{liu2026kvserve,
  title={KVServe: Service-Aware KV Cache Compression for Communication-Efficient Disaggregated LLM Serving},
  author={Liu, Zedong and Ma, Xinyang and Luo, Dejun and Zhao, Hairui and Lu, Bing and Huang, Wenjing and Gu, Yida and Liu, Xingchen and Wei, Zheng and Liu, Jinyang and others},
  journal={arXiv preprint arXiv:2605.13734},
  year={2026}
}
```

## Notes

- KVServe expects the PD orchestration layer to attach a stable `transfer_id` to each logical request. This is handled by the KVServe test; external integrations should do the same in their router or request admission layer.
- Homogeneous TP is supported when prefill and decode use the same TP size.
- The ZMQ/NCCL control plane should run on trusted network interfaces only.

## License

Apache-2.0

### Compression runtime API

A transport-independent fixed-profile runtime for external KV caches, with Python/CUDA backends and bounded buffers, is documented in [the runtime guide](docs/compression-runtime.md). Serving-framework adapters can use it without importing the legacy KVServe connector.
