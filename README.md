# KVServe

**Pluggable state compression runtime and 3D Pareto benchmark suite unifying KV caches and hybrid linear-attention states across Mooncake, vLLM, and SGLang.**

![KVServe 4-Layer Architecture](assets/architecture_4layer.svg)

`import kvserve` finishes in **< 10 ms** with **zero** eager `torch`, `vllm`, `sglang`, or `mooncake` imports. Upstream engines retain 100% buffer lifetime ownership while dispatching GPU paged HBM transfers (`PagedKVCodecProvider`) and host DRAM/NVMe storage (`HostCodecProvider`) over one stateless `Transform -> Quantizer/LowRank -> Packer` core.

## Verified End-to-End & Kernel Gains

All metrics below are measured hardware receipts archived in [`presets/verified_benchmarks.json`](presets/verified_benchmarks.json):

| Scenario & Stack | Hardware & Workload | Codec Preset | Compression | Verified System Gain | Quality / Integrity Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Disaggregated P/D** (`vLLM + Mooncake`) | 4x NVIDIA GPU (GPUDirect IB RDMA), Qwen2.5-7B BF16, 32K x 16 | `kvserve-gpu-3stage` | **6.29x** (-84.1% wire bytes) | **3.73x** throughput; P95 TTFT **5.59s -> 1.44s** | 16/16 32K QA exact match |
| **Hybrid HBM+CPU Offload** (`SGLang HiCache`) | 1x8 Hygon DCU (12G HBM + 16G CPU/rank), Qwen3.8 Hybrid, 128K x 16 | `kvserve-gpu-3stage` (`hipLC` + GDN INT4) | **4.42x** CPU pool (**16.00 -> 3.62 GiB**) | **14.43x** tok/s (**2.00 -> 28.84**); **-94.1%** P95 TTFT | FullAttn FP8 + 36 GDN Linear |
| **Hybrid NVMe L3 Store** (`SGLang + Mooncake`) | 1x8 Hygon DCU (TP8) + NVMe SSD, Qwen3.8 Hybrid, 64K x 8 | `kvserve-gpu-3stage` (4-page `hipLC`) | **-82.0%** SSD payload | **5.16x** tok/s (**5.41 -> 27.89**); **-84.6%** P50 TTFT | HIP Graph zero-alloc replay |
| **Hybrid Multi-Node P/D** (`SGLang + Mooncake`) | 2x8 Hygon DCU (TP8/EP8, 4 HCA/node), Qwen3.8 Hybrid, 32K x 40 | `kvserve-gpu-3stage` (`MixHQ` + `hipLC`) | **-86.0%** RDMA payload | **2.46x** tok/s (**18.28 -> 44.95**); **-69.6%** P95 TTFT | Raw-Tail + `L_PD` passthrough |
| **Cold NVMe Store** (`vLLM + Mooncake Store`) | 1x NVIDIA GPU + Local NVMe, Qwen2.5-7B BF16, 16K x 16 | `kvserve-gpu-3stage` (2-bank overlap) | **5.29x** (-81.1% I/O bytes) | **1.89x** throughput; P95 TTFT **19.09s -> 10.02s** | 16/16 QA exact match |
| **Capacity-Bound DRAM Store** (`Mooncake Store`) | TP=2 GPU + 8-core AVX-512 Host (24 GiB quota), 32K x 8 | `kvserve-cpu-int4-g64` (`G64-O1`) | **3.55x** | **1.31x** throughput; hit rate **0% -> 100%** (**26.34 GB/s** dec) | 810/810 3-ISA bit-exact parity |
| **DCU Paged INT4 Store** (`vLLM + Mooncake`) | 1x Hygon DCU `gfx936`, Qwen3-8B BF16, 8K-32K x 16 | Fused Paged INT4 (`Group128`) | **3.76x** (**353.4 GB/s** PUT) | **3.75x** req/s; P50 TTFT **32.75s -> 8.05s** | **0.214 ms** P50 kernel PUT |

**Kernel & Multi-Model Quality Receipts**:
- **Operator Throughput**: NVIDIA H200 fused C++ 3-stage reaches **84.11 GB/s** encode and **88.92 GB/s** decode (`cu130`, `nvCOMP 6.0`); Hygon DCU `hipLC` + fused INT4 achieves **109.46 GB/s** aggregate hybrid roundtrip (**67.29 GB/s** on `D=256` BF16 KV); host 8-core AVX-512 `G64-O1` achieves **8.03 GB/s** encode and **26.34 GB/s** batch decode with **0 `libgomp`**.
- **Accuracy Floor**: On **Qwen3-32B** (`2.83-3.98x` CR), GSM8K shifts `94.84 -> 95.60` (`+0.76`), Qasper F1 `45.58 -> 45.46` (`-0.12`), HumanEval `87.80 -> 89.02` (`+1.22`). On hybrid **Qwen3.5-35B-A3B** (**50,490** verified standalone linear-state pages at **3.71x** CR), GSM8K shifts `96.44 -> 96.66` (`+0.23`) and Qasper F1 `50.68 -> 50.04` (`-0.64`).

## Quickstart

Install the zero-framework core (`numpy` only; C++17 SIMD auto-compiles on first host INT4 call):

```bash
pip install -e .
```

### 4-Line Standalone Python API

```python
import numpy as np, kvserve
spec = kvserve.StateSpec.for_kv((128, 4, 128), dtype="fp16", component="k")
frame = kvserve.load_codec("kvserve-cpu-int4-g64").encode(np.ones((128, 4, 128), dtype="<f2"), spec=spec)
restored = np.frombuffer(kvserve.load_codec("kvserve-cpu-int4-g64").decode(frame, spec=spec), dtype="<f2").reshape(spec.shape)
```

### Zero-Alloc 16-Slot Host Store Wave & Hybrid Layer Routing

```python
import numpy as np, kvserve

# 1. Zero-allocation 16-slot Store batch decode with per-slot CRC32 fault isolation
host_prov = kvserve.HostCodecProvider("kvserve-cpu-int4-g64", threads=4)
kv_spec = kvserve.StateSpec.for_kv((32, 4, 128), dtype="fp16", component="v")
pages = [np.full((32, 4, 128), i * 0.1, dtype="<f2") for i in range(16)]
frames = host_prov.encode_batch(pages, specs=[kv_spec] * 16)
dsts = [bytearray(kv_spec.nbytes) for _ in range(16)]
statuses = host_prov.decode_into_batch(frames, dsts, specs=[kv_spec] * 16)
assert all(ok and nbytes == kv_spec.nbytes for ok, nbytes, _ in statuses)

# 2. Hybrid model routing: Full-Attention KV -> SIMD INT4 | Linear State -> Standalone SVD
router = kvserve.HybridLayerRouter(
    full_kv_codec="kvserve-cpu-int4-g64",
    linear_state_codec="linear-state-lowrank",
    full_attention_layers={3, 7, 11},
)
state_spec = kvserve.StateSpec.for_linear_state(num_heads=8, d_k=64, d_v=64, dtype="fp32", layer_id=5)
state_frame = router.encode(np.eye(64, dtype="<f4")[None].repeat(8, axis=0), state_spec)
state_rec = np.frombuffer(router.decode(state_frame, state_spec), dtype="<f4").reshape(8, 64, 64)
```

### Upstream Inference Engine Configuration

KVServe registers with Mooncake, vLLM, and SGLang via `pyproject.toml` `entry_points` (**zero overhead** when disabled):

```bash
# vLLM Disaggregated P/D or Mooncake Connector (vLLM PR #61085 / Mooncake RFC #6033)
vllm serve Qwen/Qwen2.5-7B-Instruct --kv-transfer-config '{
  "kv_connector": "MooncakeConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "compression": {"enabled": true, "preset": "kvserve-gpu-3stage", "slot_count": 4, "banks": 2, "l_pd_min_tokens": 32}
  }
}'
```

### Hardware Break-Even Diagnostic & 3D Pareto CLI

```bash
python -m kvserve.cli list-codecs
python -m kvserve.cli verify-codec --preset all
python -m kvserve.cli doctor --threads 4
python -m kvserve.cli bench --arch gqa --tokens 256 --repeats 3
```

## Built-In Algorithm Zoo & 3D Pareto Frontier

![KVServe 3D Pareto Frontier](assets/kvserve_pareto_gqa.png)

Every frame carries a 64-byte self-describing `MCKVHDR1` (host) or `MCSG` (paged inline) header with IEEE CRC32 integrity. Standalone `linear_state` codecs compress single recurrent matrices $S \in \mathbb{R}^{H \times D_k \times D_v}$ directly without cross-checkpoint anchor state machines:

| Preset ID | Category | Domain | Stateless 3-Stage Pipeline (`Transform -> Quant / LowRank -> Packer`) | Target State Kinds |
| :--- | :--- | :--- | :--- | :--- |
| `kvserve-gpu-3stage` | Production | Device + Host | `Signed FWHT -> Axis-Aware MixHQ INT4 -> ANS / hipLC / Zlib` | `paged_kv`, `contiguous_kv`, `linear_state` |
| `kvserve-cpu-int4-g64` | Production | Host SIMD | `None -> Group64 Asym-INT4 + 1 Exact Outlier (G64-O1) -> SIMD BitPack` | `paged_kv`, `contiguous_kv`, `linear_state` |
| `fp8-e4m3-pack` | Production | Device + Host | `None -> Tensor-Scaled FP8 E4M3FN -> Contiguous BytePack` | `paged_kv`, `contiguous_kv`, `linear_state` |
| `passthrough` | Production | Device + Host | `None -> None -> Lossless 64B-Framed Raw Span (CRC32 + L_PD Guard)` | `paged_kv`, `contiguous_kv`, `linear_state` |
| `kivi-asym-int4` | Academic KV | Device + Host | `ChannelTranspose(K) -> Per-Channel K / Per-Token V INT4 -> BitPack` | `paged_kv`, `contiguous_kv`, `linear_state` |
| `hadamard-int4-g64` | Academic KV | Device + Host | `Rademacher Signed FWHT -> Group64 Asym-INT4 -> BitPack` | `paged_kv`, `contiguous_kv`, `linear_state` |
| `streaming-delta-int4` | Academic KV | Host | `Window-8 Anchored TokenDelta -> Group64 Asym-INT4 -> Entropy` | `paged_kv`, `contiguous_kv`, `linear_state` |
| `linear-state-lowrank` | Linear State | Device + Host | `HeadMatrixView -> WEAVE Single-State Truncated SVD (r=24) -> FP16 (U, V)` | `linear_state` ($S \in \mathbb{R}^{H \times D_k \times D_v}$) |
| `linear-state-int4-g64` | Linear State | Device + Host | `Rademacher Signed FWHT -> Group64 Asym-INT4 -> BitPack` | `linear_state` (GDN / Mamba2 / Kimi-Linear) |

## Upstream Ecosystem & Hardware Support Matrix

| Upstream Integration | Target PR / RFC | Physical Contract | Adapter Module & Entry-Point |
| :--- | :--- | :--- | :--- |
| **Mooncake Transfer Engine (P/D)** | Mooncake RFC `#6033` / PR `#6766` | `PagedKVCodecProvider` | `kvserve.adapters.mooncake_pd` (`mooncake.compression.providers`) |
| **Mooncake Store (DRAM / NVMe)** | Mooncake RFC `#6033` / PR `#6767` | `HostCodecProvider` (16-slot wave) | `kvserve.adapters.mooncake_store` (`__mc_codec__/` + `alternatives`) |
| **vLLM KV Connector v1** | vLLM RFC `#59538` / PR `#61085` | `PagedKVCodecProvider` (`ChunkIO`) | `kvserve.adapters.vllm_connector` (`vllm.kv_connector.compression`) |
| **SGLang Disaggregated P/D** | SGLang PR `#48590` | `PagedKVCodecProvider` (`V3` session) | `kvserve.adapters.sglang_disagg` (`sglang.disaggregation.compression`) |
| **SGLang HiCache & LMCache** | SGLang PR `#39740` / LMCache `#4498` | `HostCodecProvider` + `HybridLayerRouter` | `kvserve.adapters.sglang_hicache` (`KV` + `MAMBA` pools) |

| Hardware Backend | Kernel Implementation | Threading / Graph Guarantee | Load Policy |
| :--- | :--- | :--- | :--- |
| **NVIDIA GPU** (H100 / H200 / A100) | CUDA C++ Fused 3-Stage + TileLang + `nvCOMP` ANS | 2-Bank async stream overlap, CUDA Graph fixed-addr safe | Lazy on `bind_kv_caches` |
| **Hygon DCU** (`gfx936` / ROCm) | `hipLC` (`LC67` 4-page grouped lossless) + Fused Paged INT4 | HIP Graph capture safe, page-locked batched H2D | Lazy via `ctypes.CDLL` |
| **x86_64 & ARM64 Host CPU** | C++17 `AVX-512` / `AVX2` / `ARM NEON` / `Scalar` (`G64-O1`) | Cross-ISA bit-exact, `std::thread` condvar pool (**0 `libgomp`**) | Auto-built & cached on first call |

## Documentation & Engineering Deep-Dives

- **[Deep Architecture & Wire Framing Specification](docs/architecture.md)** — Dual-path memory contracts, byte-exact 64B `MCKVHDR1` & `MCSG` layouts, 2-Bank / 16-Slot async pipelines, CUDA/HIP Graph safety, and KV + Linear State isomorphism.
- **[Adding a New Compression Algorithm in 15 Minutes](docs/adding_an_algorithm.md)** — End-to-end plugin tutorial from `@kvserve.register_codec` to `verify-codec` and 3D Pareto plotting (`examples/custom_codec_plugin.py`).
- **[Upstream ABI & Migration Map](docs/upstream_abi_map.md)** — Exact hook signatures for Mooncake, vLLM, and SGLang plus legacy `kvserve_v1` compatibility shims.
- **[Blog 1: Dual-Path Contracts & Hybrid State Unification](docs/blogs/01_dual_path_hybrid_state_architecture.md)** — Why P/D RDMA and tiered storage need distinct memory planes, and unifying KV with Qwen3.5/Qwen3.8/Kimi-Linear states.
- **[Blog 2: Defeating Negative Optimization via 3D Pareto Co-Design](docs/blogs/02_defeating_negative_optimization_3d_pareto.md)** — Break-even bandwidth $B^*$, eliminating `libgomp` spin storms, DCU batched H2D, and `Raw-Tail` / `L_PD` guards.

## Citation & License

```bibtex
@inproceedings{kvserve2026sigcomm,
  title     = {KVServe: Real-Time Network-Aware Adaptive KV Cache Compression and Transfer for Distributed LLM Serving},
  booktitle = {Proceedings of the ACM SIGCOMM 2026 Conference},
  year      = {2026}
}
```

Released under the Apache License 2.0 ([`LICENSE`](LICENSE)).
