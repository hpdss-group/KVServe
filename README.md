<h1 align="center">KVServe</h1>

<p align="center"><strong>The KV cache compression layer for LLM serving</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.13734"><img alt="SIGCOMM 2026 paper" src="https://img.shields.io/badge/SIGCOMM-2026-245483"></a>
  <a href="https://www.youtube.com/watch?v=7qpuJ-W4D6w"><img alt="Watch the talk" src="https://img.shields.io/badge/Video-Talk-b4403b"></a>
  <a href="LICENSE"><img alt="Apache 2.0 license" src="https://img.shields.io/badge/License-Apache_2.0-48665b"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/compression-runtime.md">Runtime API</a> ·
  <a href="docs/serving.md">Serving guide</a> ·
  <a href="#serving-results">Results</a> ·
  <a href="#citation">Citation</a>
</p>

**KVServe sits between inference engines and transport or storage systems.** It compresses KV blocks as they leave GPU memory and restores them for decoding or prefix reuse.

<p align="center">
  <img src="assets/kvserve.svg" width="760" alt="KVServe encodes outgoing KV blocks and restores incoming payloads between the inference engine and the network or storage layer.">
</p>

- **Core and backends** · Choose a [compression profile](configs/compression) or combine [operators](docs/pluggable-operators.md) with the [CUDA runtime](docs/compression-runtime.md#backend-selection).
- **Adapters** · Connect [vLLM workers](docs/serving.md#external-vllm-connector) or cache KV blocks in [Mooncake Store](docs/compression-runtime.md#mooncake-store-adapter).
- **Benchmarks** · [Measure codec throughput](scripts/bench_codec_throughput.py) and [compare profiles](docs/online-controller.md) to see when compression saves time.

## Quick start

With Python 3.10 or later, run the CPU demo to see how bandwidth affects the choice between raw transfer and compression. The demo uses synthetic profiles.

```bash
git clone https://github.com/hpdss-group/KVServe.git
cd KVServe
python -m pip install -e .
python examples/controller_demo.py
```

For GPU serving, follow the [vLLM setup](docs/serving.md#installation) or [install the standalone runtime](docs/compression-runtime.md#installation).

## Serving results

Output throughput relative to uncompressed serving in three Qwen3.8 workloads with SGLang and Mooncake.

| Scenario | Context | Concurrency | Throughput |
| --- | ---: | ---: | ---: |
| Prefill to decode | 32K | 40 | **2.46–3.17×** |
| NVMe cache restore | 64K | 8 | **5.16×** |
| HBM and CPU cache under memory pressure | 128K | 16 | **14.43×** |

[Hardware, run order and raw measurements](docs/serving-results.md)

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@article{liu2026kvserve,
  title={KVServe: Service-Aware KV Cache Compression for Communication-Efficient Disaggregated LLM Serving},
  author={Liu, Zedong and Ma, Xinyang and Luo, Dejun and Zhao, Hairui and Lu, Bing and Huang, Wenjing and Gu, Yida and Liu, Xingchen and Wei, Zheng and Liu, Jinyang and others},
  journal={arXiv preprint arXiv:2605.13734},
  year={2026}
}
```

</details>

[Project history](docs/news.md) · [Apache 2.0 license](LICENSE) · [Notice](NOTICE)
