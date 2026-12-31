<h1 align="center">KVServe</h1>

<p align="center">
  <strong>The compression layer between LLM inference engines, networks and storage</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.13734"><img alt="SIGCOMM 2026 paper" src="https://img.shields.io/badge/SIGCOMM-2026-245483"></a>
  <a href="https://www.youtube.com/watch?v=7qpuJ-W4D6w"><img alt="Watch the talk" src="https://img.shields.io/badge/Video-Talk-b4403b"></a>
  <a href="https://github.com/kvcache-ai/Mooncake/pull/6766"><img alt="Mooncake PR 6766 merged" src="https://img.shields.io/badge/Mooncake-PR%20%236766%20merged-21745a"></a>
  <a href="LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache_2.0-596777"></a>
</p>

<p align="center">
  <a href="#news">News</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#integrations">Integrations</a> ·
  <a href="#algorithm-library">Algorithms</a> ·
  <a href="#serving-results">Results</a> ·
  <a href="docs/compression-runtime.md">Runtime API</a> ·
  <a href="#citation">Citation</a>
</p>

**KVServe** compresses inference state as it leaves GPU memory and restores it when a worker needs it.
The inference engine schedules requests and manages KV blocks.
KVServe chooses how to represent those blocks, while the transport or cache decides where the bytes go.

## News

- **[2026-12-30]** **Mooncake** merged [KVServe’s contribution to its compression layer (#6766)](https://github.com/kvcache-ai/Mooncake/pull/6766), adding a shared Python interface for P/D transfer and Store, plus an asynchronous Store adapter.
- **[2026-11-23]** Submitted an updated vLLM [RFC for a reusable KV compression layer (#69439)](https://github.com/vllm-project/vllm/issues/69439) and the first [Mooncake P/D compression PR (#69441)](https://github.com/vllm-project/vllm/pull/69441).
- **[2026-11-05]** Submitted the [SGLang integration PR (#48590)](https://github.com/sgl-project/sglang/pull/48590) for optional KVServe compression in Mooncake P/D transfer, following [RFC #39740](https://github.com/sgl-project/sglang/issues/39740).

<details>
<summary>Earlier releases, paper and conference talk</summary>

- **[2026-08-30]** KVServe now accelerates compression with TileLang fused kernels and supports the LC lossless compression backend. ⚡
- **[2026-08-18]** Our team presented KVServe at **ACM SIGCOMM 2026** in Denver! Watch the [presentation video](https://www.youtube.com/watch?v=7qpuJ-W4D6w). 🎥
- **[2026-05-13]** KVServe is now on arXiv! Read the paper here: [arXiv:2605.13734](https://arxiv.org/abs/2605.13734). 🚀
- **[2026-05-12]** KVServe v1 code has been released, with plug-and-play integration with vLLM. ⚡
- **[2026-05-11]** KVServe has been accepted by **ACM SIGCOMM 2026**! 🎉

</details>

## Architecture

<p align="center">
  <a href="assets/kvserve.svg"><img src="assets/kvserve-architecture.png" width="900" alt="SGLang and vLLM above KVServe. Framework adapters call a shared compression interface. Mooncake P/D, Mooncake Store and SGLang HiCache move and store payloads across memory, network and SSD tiers."></a>
</p>

KVServe serves two common paths in long-context inference.

- **Prefill to decode (P/D).** The prefill worker encodes the KV blocks for a request.
  The receiver restores them into the decode worker’s cache. Fewer bytes cross the network.
- **Prefix reuse.** A cache can retain compressed history in host memory or on NVMe.
  On a hit, the worker reads the smaller payload and restores the prefix before generation.

The same design extends to hybrid models. In the [SGLang integration][sglang-integration],
full-attention layers produce a growing KV cache while linear-attention layers maintain recurrent state.
KVServe handles these representations separately so the engine can resume from the same prefix.

### Inside KVServe

<table>
  <tr>
    <th align="left">Component</th>
    <th align="left">Responsibility</th>
    <th align="left">Explore</th>
  </tr>
  <tr>
    <td><strong>Core &amp; backends</strong></td>
    <td>Compose compression stages or run a fused GPU pipeline.</td>
    <td><a href="kvserve_v1/compression/runtime">Runtime</a> · <a href="#algorithm-library">Operators</a></td>
  </tr>
  <tr>
    <td><strong>Adapters</strong></td>
    <td>Map cache blocks to payloads and restore them into caller-owned memory.</td>
    <td><a href="examples/external_connector_config.py">vLLM</a> · <a href="kvserve_v1/integrations/mooncake_store">Store</a></td>
  </tr>
  <tr>
    <td><strong>Benchmarks &amp; control</strong></td>
    <td>Measure codec cost and select profiles for different link speeds and quality budgets.</td>
    <td><a href="#benchmarking">Benchmarks</a> · <a href="docs/online-controller.md">Controller</a></td>
  </tr>
</table>

## Quick start

### Try profile selection on a CPU

With Python 3.10 or later, run the controller demo without a model or GPU.

```bash
git clone https://github.com/hpdss-group/KVServe.git
cd KVServe
python -m pip install -e .
python examples/controller_demo.py
```

The demo varies bandwidth while holding the payload size fixed.
With its synthetic profiles, the controller selects raw transfer at 900 MiB/s,
a fast codec at 100 MiB/s and a more compact representation at 10 MiB/s.
These thresholds depend on the profiles supplied to the controller.

### Connect vLLM workers

Install KVServe in the same environment as vLLM using the [serving guide](docs/serving.md#installation).
From the repository root, create a configuration for each worker.

```python
from examples.external_connector_config import make_kv_transfer_config

# Use the decode worker's reachable address on both workers.
common = dict(decode_host="127.0.0.1", base_port=25010, compression="default")
prefill = make_kv_transfer_config(role="kv_producer", **common)
decode = make_kv_transfer_config(role="kv_consumer", **common)
```

Pass the corresponding configuration as `kv_transfer_config` to each engine.
Both workers must receive the same `transfer_id` for a request.
For a two-node deployment, replace the loopback address with the decode node’s address.

[Complete connector example](examples/external_connector_config.py) ·
[Tensor parallelism and ports](docs/serving.md#external-vllm-connector) ·
[Run a P/D test](docs/serving.md#testing)

<details>
<summary><strong>Use the standalone CUDA runtime without vLLM</strong></summary>

Install one variant from a local checkout. The commands below target CUDA 13.
For CUDA 12, replace `cu13` with `cu12`. Both paths require a matching CUDA compiler.

```bash
# Standard backend with nvCOMP 5.3
python -m pip install '.[runtime,runtime-cu13]'

# Alternatively, use the fused backend with nvCOMP 6 in a separate environment
python -m pip install '.[runtime-fused-cu13]'
```

The [runtime example](docs/compression-runtime.md#api-version-1) walks through
memory planning, cache registration, encoding and restoration.
Check [backend requirements](docs/compression-runtime.md#backend-selection)
before selecting a fused implementation.

</details>

## Integrations

Choose the entry point that matches who owns your cache and data movement.

| Integration | Use case | Entry point |
| :--- | :--- | :--- |
| **vLLM** | Transfer KV between prefill and decode workers | [External V1 connector](kvserve_v1/connector/compressed_kv_connector.py) |
| **SGLang** | Disaggregated serving and hierarchical cache reuse | [Integration guide][sglang-integration] · [HiCache and SSD][sglang-store] |
| **Mooncake Transfer Engine** | Negotiate compatible compression profiles for P/D | [Upstream P/D session][mc-pd] |
| **Mooncake Store** | Store compressed K/V parts and restore them into cache blocks | [Store adapter](docs/compression-runtime.md#mooncake-store-adapter) |
| **Custom engine** | Bind existing KV buffers and use your own transport | [Runtime API](docs/compression-runtime.md#api-version-1) |

This checkout includes the vLLM connector, the Mooncake Store adapter and the standalone runtime.
The SGLang links cover the platform-specific integration.
Mooncake discovers compatible compression providers separately through its [provider registry][mc-registry].

**Hardware.** KVServe spans NVIDIA, AMD, Hygon, Ascend, Kunpeng and Sugon 8000 platforms.
The installation commands here cover the CUDA runtime. Available kernels and deployment steps vary by platform.

## Algorithm library

A compression profile combines a transform, a quantizer and a lossless codec.
For example, a Hadamard transform mixes values across a head, the quantizer maps
them to a smaller set of symbols, and ANS encodes those symbols into bytes.

<table>
  <thead>
    <tr>
      <th align="left">Stage</th>
      <th align="left">Available choices</th>
      <th align="left">What changes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="kvserve_v1/compression/transformer"><strong>Transform</strong></a></td>
      <td>Hadamard · Signed DCT-II · Haar rotation</td>
      <td>How values are distributed before quantization</td>
    </tr>
    <tr>
      <td><a href="kvserve_v1/compression/quantizer"><strong>Quantization</strong></a></td>
      <td>Hybrid precision · Min–max · Centered codebook</td>
      <td>Precision by head, layer, channel or token</td>
    </tr>
    <tr>
      <td><a href="kvserve_v1/compression/codec"><strong>Lossless coding</strong></a></td>
      <td>nvCOMP ANS · LC · BitPack</td>
      <td>How symbols are packed for transfer and storage</td>
    </tr>
  </tbody>
</table>

Quantization can change model outputs. Lossless coding preserves the symbols it receives.
Use the [operator evaluation](docs/benchmarks/pluggable-operators-20261030.md) to compare
payload size and task quality before choosing a profile.

<details>
<summary><strong>Six example profiles and how to extend them</strong></summary>

| Transform and quantizer | Encoding | Configuration |
| :--- | :--- | :--- |
| Hadamard + hybrid precision | ANS · LC | [ANS profile](configs/compression/original_top_nvcomp.json) · [LC profile](configs/compression/original_top_lc.json) |
| TileLang fused Hadamard + min–max | ANS · LC | [ANS profile](configs/compression/fused_top_nvcomp.json) · [LC profile](configs/compression/fused_top_lc.json) |
| Signed DCT-II + centered codebook | BitPack | [DCT profile](configs/compression/dct_centered_bitpack.json) |
| Haar rotation + centered codebook | BitPack | [Haar profile](configs/compression/haar_centered_bitpack.json) |

Check the [optional dependencies](docs/serving.md#optional-backends) for each backend.
To implement a new quantizer, start with the [custom component example](examples/README.md#custom-compression-component)
and the [operator interfaces](kvserve_v1/compression/components.py).

</details>

## Serving results

These paired runs used Qwen3.8 with SGLang and Mooncake on Hygon accelerators.
Each row compares the same workload with and without compression.
The two P/D rows reverse the run order. TTFT is time to first token.

<p align="center">
  <a href="docs/serving-results.md"><img src="assets/serving-results.svg" width="900" alt="Output throughput rose 2.46× and 3.17× for the two P/D runs, 5.16× for NVMe restore and 14.43× for HBM plus CPU caching. Open the table for tokens per second and P95 TTFT reductions."></a>
</p>

The largest improvement occurred under memory pressure at 128K context and 16 concurrent requests.
A smaller cache footprint let the system keep more history available for reuse.
The [measurement notes](docs/serving-results.md) include the raw numbers, hardware and run order.

## Benchmarking

Compression helps when the time saved moving fewer bytes exceeds the cost of encoding and restoring them.
For a cached prefix, encoding happens at write time. A cache hit only needs to read and restore the payload.

| Question | Start here |
| :--- | :--- |
| How many bytes move, and how long does the codec take? | [Codec throughput](scripts/bench_codec_throughput.py) |
| Which backend is faster for my cache layout? | [Runtime dispatch benchmark](scripts/bench_runtime_dispatch.py) |
| How does quantization affect answer quality? | [Model evaluation](docs/benchmarks/pluggable-operators-20261030.md#quality-and-representation) |
| When should a worker send raw KV? | [Service-aware controller](docs/online-controller.md) |

<details>
<summary><strong>GPU runtime measurements and reproduction commands</strong></summary>

On an NVIDIA H200 NVL, the fused C++ backend encoded at **84.11 GB/s**
and decoded at **88.92 GB/s** for a 1,024-token view across 28 layers.
This test used synthetic BF16 KV and excluded network transfer and model execution.

[H200 runtime comparison](docs/benchmarks/h200-runtime-dispatch-20261105/README.md) ·
[H100 real KV measurements](docs/benchmarks/h100-accelerated-real-kv-20261029.md) ·
[Capture a KV fixture](scripts/capture_kv_fixture.py)

</details>

## Citation

If you use KVServe in your research, please cite our [paper](https://arxiv.org/abs/2605.13734).

```bibtex
@article{liu2026kvserve,
  title={KVServe: Service-Aware KV Cache Compression for Communication-Efficient Disaggregated LLM Serving},
  author={Liu, Zedong and Ma, Xinyang and Luo, Dejun and Zhao, Hairui and Lu, Bing and Huang, Wenjing and Gu, Yida and Liu, Xingchen and Wei, Zheng and Liu, Jinyang and others},
  journal={arXiv preprint arXiv:2605.13734},
  year={2026}
}
```

[Project history](docs/news.md) · [Apache 2.0 license](LICENSE) · [Notice](NOTICE)

[sglang-integration]: https://github.com/HYGON-AI/KVServe-das/blob/main/docs/INTEGRATION.md
[sglang-store]: https://github.com/HYGON-AI/KVServe-das/blob/main/docs/STORE_TP8.md
[mc-pd]: https://github.com/kvcache-ai/Mooncake/blob/main/python/mooncake/compression/pd_session.py
[mc-registry]: https://github.com/kvcache-ai/Mooncake/blob/main/python/mooncake/compression/registry.py
