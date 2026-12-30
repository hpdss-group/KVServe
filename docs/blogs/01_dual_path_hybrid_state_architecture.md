# One Stateless Pipeline, Two Physical Contracts: Unifying Disaggregated KV Transfer, Tiered Storage, and Hybrid Linear States

![KVServe 4-Layer Architecture](../../assets/architecture_4layer.svg)

Most KV cache compression prototypes die the moment they meet an upstream inference engine's memory allocator.

In a standalone research script, KV compression looks like `compressed_bytes = compress(tensor)` and `tensor = decompress(compressed_bytes)`. Inside production serving stacks—**vLLM** (`KVConnector v1`, PR `#61085`), **SGLang** (`Disaggregated Mooncake`, PR `#48590`; `HiCacheStorage`, PR `#39740`), and **Mooncake** (`mooncake.compression`, RFC `#6033`)—that signature violates every physical invariant on the data path:

1. **Full-Tensor HBM Concatenation Tax**: GPU KV caches live in non-contiguous paged pools (`[num_blocks, page_size, H, D]`). Calling a contiguous `compress(tensor)` API forces an extra `torch.cat` / HBM-to-HBM gather copy across dozens of layers before compression even starts, burning memory bandwidth and blowing out HBM headroom when capacity is already above 90%.
2. **RDMA Memory-Registration & Graph Capture Breakage**: GPUDirect InfiniBand/RoCE NICs (`mlx5` and multi-HCA Hygon nodes) require pre-registered pinned virtual address spans (`ibv_reg_mr`). Allocating fresh output tensors per request breaks `ibv_post_send` zero-copy semantics and invalidates CUDA Graph / HIP Graph pointer capture.
3. **Buffer Lifetime Hijacking**: Research wrappers often try to own eviction, reference counting, or background GC threads over KV blocks. Upstream schedulers already manage prefix trees (`RadixCache`) and block tables; a second lifecycle manager causes double-frees, subtle stream races, and unrecoverable deadlocks under preemption.

While co-designing upstream compression hooks across Mooncake RFC `#6033`, vLLM PR `#61085`, and SGLang PR `#48590` / `#39740`, we refactored **KVServe v0.3** around an asymmetric systems principle: **separate physical memory movement into two zero-ownership contracts, while unifying standard KV caches and hybrid linear-attention states under one stateless 3-stage mathematical pipeline.**

## 1. Why P/D RDMA and Tiered Storage Cannot Share One Buffer Contract

Cross-node Prefill/Decode (P/D) disaggregation and DRAM/NVMe prefix caching move the same logical model states, but they operate in incompatible physical regimes:

| Physical Constraint | Disaggregated P/D Transfer (`PagedKVCodecProvider`) | Tiered DRAM / NVMe Storage (`HostCodecProvider`) |
| :--- | :--- | :--- |
| **Source / Sink Residency** | Non-contiguous GPU/DCU paged HBM blocks indexed by `block_ids` | Contiguous host pinned DRAM pages, `memoryview`, or NVMe read buffers |
| **Allocation Rule** | Pre-registered fixed virtual addresses (`slot_buffers(slot_id)`) sized *before* KV pool allocation | Caller-owned `encode_into` / `decode_into` buffers sized via `max_encoded_size` |
| **Batching Granularity** | Multi-layer chunk (`256` tokens) across 2-Bank async compute/RDMA streams | 16-slot Store retrieval wave (`decode_into_batch`) across host SIMD worker threads |
| **Framing & Tail Discipline** | 64B `MCSG` inline manifest + 3 spans `(codec_arena, aux_arena, raw_tail)` | 64B `MCKVHDR1` self-describing header + payload CRC32 + `__mc_codec__/` routing |

### Path A: `PagedKVCodecProvider` (Zero-Concat Gather/Scatter & Pre-Registered Slots)

Instead of materializing a contiguous KV tensor, `PagedKVCodecProvider` binds directly to the engine's paged HBM pools once at startup (`bind_kv_caches`) after reporting its exact scratchpad footprint (`resource_requirements`). It allocates bounded fixed-address scratchpad slots (`1..16` slots partitioned across `banks=2`), exporting immutable `(addr, capacity)` spans to Mooncake Transfer Engine via `registered_memory()`.

When a prefill worker transfers `block_ids = [7, 2, 19]` with `37` valid tokens (`page_size = 16`):
- The kernel gathers only the requested block indices directly into the active bank's scratchpad, splits the `32` aligned body tokens from the `5` unaligned terminal tokens, compresses the body into `span[0]`, and writes the `5` terminal tokens **bit-exact lossless** into `span[2]` (`Raw-Tail`).
- On the decode node, RDMA lands directly into the peer's pre-registered `slot_buffers(recv_slot)`. `decompress()` validates the 64-byte `MCSG` manifest CRC32 and 32-byte SHA-256 `wire_profile`, decodes the body, and scatters strictly the `37` valid tokens into destination `block_ids`—leaving trailing unused slots (`[5:16]` in the last page) untouched.

On 4x NVIDIA GPUs over GPUDirect InfiniBand RDMA (`vLLM + Mooncake P/D`, `Qwen2.5-7B-Instruct` BF16, `32K` context $\times$ `16` concurrency), `kvserve-gpu-3stage` cuts wire payload by **84.1%** (**6.29x** compression ratio), driving **3.73x** end-to-end throughput speedup and dropping P95 TTFT from **5.59 s to 1.44 s** while preserving `16/16` exact QA match.

### Path B: `HostCodecProvider` (16-Slot Fault-Isolated Store Waves & Rolling Upgrades)

On the host storage path (`Mooncake Store` DRAM quota and `SGLang HiCache` L2/L3), latency is dominated by multi-page retrieval waves and allocator churn. `HostCodecProvider` enforces zero dynamic allocation on the hot path (`encode_into` / `decode_into`) and exposes `decode_into_batch(frames, dsts)` for 16-slot Store waves.

Crucially, distributed caches outlive single model deployments. Every host frame carries a 64-byte cache-line-aligned `MCKVHDR1` header (`magic`, `version`, `dtype_code`, `flags`, `codec_id_tag`, `element_count`, `payload_bytes`, `payload_crc32`, `group_size`, `state_kind`, `component`, 4D `shape`, and `header_crc32`), stored under `__mc_codec__/<format_id>/<logical_key>`. Configuring `alternatives=("passthrough", "fp8-e4m3-pack")` lets new workers transparently read legacy cache entries during rolling upgrades without flushing warm DRAM/NVMe pools. And if slot `#7` in a 16-slot NVMe read suffers a bit flip, `decode_into_batch` isolates the `FormatMismatchError` to index `7` while the other 15 pages decode cleanly in a single C++17 SIMD batch call.

## 2. The Hybrid Model Shift: Unifying Growing KV Caches with Fixed Recurrent States

Modern long-context architectures are rapidly converging on **hybrid attention**—interleaving sparse Full-Attention layers with linear-time recurrent layers such as Gated DeltaNet (GDN), Mamba2, or Lightning/Kimi-Linear:
- **Qwen3.5-35B-A3B**: Full-Attention KV layers interleaved with **30 Linear State layers**.
- **Qwen3.8 Flash Hybrid**: **12 Full-Attention FP8 KV layers** interleaved with **36 GDN Linear layers**.

At the systems level, Full-Attention KV caches and Linear Recurrent States behave like opposites:

1. **Scaling Geometry**: Full-Attention KV grows linearly with sequence length $T$ as $(T, H_{kv}, D)$, whereas each linear layer maintains a **fixed-shape recurrent matrix** $S_t \in \mathbb{R}^{H \times D_k \times D_v}$ (for example, $16 \times 128 \times 128$ in FP32 = `1 MiB` per layer, updated via $S_t = \alpha_t S_{t-1} + k_t v_t^\top$ and queried via $O_t = q_t S_t$).
2. **Prefix-Cache Hit Semantics (`ALL_PAGES` vs. `TRAILING_PAGES`)**: To resume generation from a cached prefix of length $L$, an engine needs **all** historical KV pages $[0 \dots L]$, but **only the trailing checkpoint** of the recurrent state $S_L$. If KV pages exist up to block `h2` (`3` pages) while the recurrent `mamba` pool only checkpointed up to `h1` (`2` pages), SGLang's `HiCacheStorage.batch_exists_v2` must intersect `ALL_PAGES` (KV) with `TRAILING_PAGES` (Linear State) and clamp the usable prefix hit to `2` pages (`kvserve/adapters/sglang_hicache.py`).

### Why Cross-Checkpoint Anchor State Machines Fail in Production

A tempting academic idea is to compress recurrent snapshots via temporal deltas ($S_{t} - \hat{S}_{t-\Delta}$) relative to an earlier checkpoint anchor. In production LRU prefix caches (`HiCache` / `Mooncake Store`), intermediate prefix checkpoints are evicted independently under memory pressure. The moment anchor $\hat{S}_{t-\Delta}$ is evicted, every descendant state in the radix tree becomes undecodable—turning a local LRU eviction into a cascading prefix-tree invalidation.

KVServe v0.3 enforces **strictly stateless single-tensor compression** for `linear_state`—zero cross-checkpoint anchor state machines. Because every frame is self-contained, both growing KV tensors and fixed recurrent matrices share the exact same three-stage execution topology:

$$\text{StateSpec} \xrightarrow{\text{Stage 1}} \text{Transform} \xrightarrow{\text{Stage 2}} \text{Quantizer / LowRank} \xrightarrow{\text{Stage 3}} \text{Lossless Packer}$$

![3D Pareto Frontier for Standalone Linear Recurrent States](../../assets/kvserve_pareto_linear.png)

By parameterizing tensor semantics in `StateSpec(state_kind, dtype, shape, strides, component)`, KVServe dispatches each tensor along its natural physical axis:
- **Full-Attention Key (`component="k"`)**: Persistent per-channel outliers are smoothed either via Rademacher-signed Fast Walsh-Hadamard Transform (`kvserve-gpu-3stage`, `hadamard-int4-g64`) or channel-axis transpose (`kivi-asym-int4`, `quant_axis="channel"`).
- **Full-Attention Value (`component="v"`)**: Quantized directly along token groups (`quant_axis="token"`), or compressed on host DRAM via transform-free `G64-O1` (`kvserve-cpu-int4-g64`: Group64 asymmetric INT4 + 1 exact outlier).
- **Linear Recurrent State (`state_kind="linear_state"`, $S \in \mathbb{R}^{H \times D_k \times D_v}$)**:
  - **WEAVE Single-State Truncated SVD (`linear-state-lowrank`)**: Because $S_t = \sum_{\tau \le t} (\prod \alpha) k_\tau v_\tau^\top$ is an exponentially decayed sum of rank-1 outer products, its per-head singular value spectrum decays steeply. Factorizing each head matrix $S^{(h)} \approx U^{(h)} V^{(h)}$ at rank $r=24$ in FP16 (`FLAG_LOWRANK_FACTOR`) yields **5.33x** wire compression on $16 \times 128 \times 128$ FP32 states with **0.9989** readout cosine similarity $\text{CosSim}(Q S, Q \hat{S})$.
  - **Hadamard + Group64 INT4 (`linear-state-int4-g64`)**: Rotating along $D_v$ via signed FWHT followed by Group64 INT4 bit-packing achieves **6.40x** compression on FP32 states (**0.9961** readout cosine similarity) at `22x` higher encode throughput than SVD.

## 3. Production Results on Hybrid Models (`Qwen3.5` & `Qwen3.8 Flash Hybrid`)

Unifying Full-Attention KV and standalone Linear State compression under `HybridLayerRouter` delivers compounding memory and bandwidth gains in production:

- **50,490 Verified Linear-State Pages on `Qwen3.5-35B-A3B`**: Across `GSM8K (n=1319)`, `Qasper (n=200)`, and `HumanEval (n=164)`, standalone linear-state compression achieves **3.71x** linear-state CR (`2.89x–4.13x` end-to-end payload CR) while GSM8K accuracy shifts from `96.44%` to `96.66%` (`+0.23%`).
- **14.43x Long-Context Throughput on Hygon DCU (`Qwen3.8 Flash Hybrid`, 128K $\times$ 16)**: When serving `128K`-token multi-turn sessions on `1x8` Hygon DCU (`12 GiB` HBM + `16 GiB` CPU pool per rank) via SGLang HiCache, uncompressed hybrid states saturate the `16.00 GiB` host pool, collapsing natural LRU hit rates to **2.00 tok/s**. Routing the 12 FP8 Full-Attention layers through `hipLC` and the 36 GDN Linear layers through fused INT4 shrinks peak CPU pool usage from **16.00 GiB to 3.62 GiB**, lifting output throughput **14.43x** to **28.84 tok/s** and slashing P95 TTFT by **94.1%**.
- **2.46x Multi-Node P/D & 5.16x NVMe L3 Throughput**: On `2x8` Hygon DCU (`TP8/EP8`, 4 HCAs/node) at `32K` shared prefix $\times$ `40` concurrency, hybrid compression cuts RDMA payload by **86.0%** and raises output throughput from **18.28 to 44.95 tok/s** (**-69.6%** P95 TTFT). On `64K` $\times$ `8` local NVMe SSD L3 offload, 4-page grouped `hipLC` + GDN INT4 cuts SSD traffic by **82.0%** and lifts throughput **5.16x** (**5.41 to 27.89 tok/s**).

## 4. Using the Dual-Path SDK Today

Because all five upstream adapters (`mooncake_pd`, `mooncake_store`, `vllm_connector`, `sglang_disagg`, `sglang_hicache`) are thin ~120–160 line bridges over `PagedKVCodecProvider`, `HostCodecProvider`, and `HybridLayerRouter`, researchers can register a custom codec in 50 lines of Python (`@kvserve.register_codec`) and immediately test it across both physical paths—without ever touching RDMA queue pairs or allocator lifetimes. See [`docs/architecture.md`](../architecture.md) and [`docs/adding_an_algorithm.md`](../adding_an_algorithm.md) for the complete byte-level specification.
