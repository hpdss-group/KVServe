# KVServe Deep Architecture & Wire Framing Specification

This document defines KVServe v0.3's physical data-plane contracts, 64-byte self-describing binary wire formats (`MCKVHDR1` and `MCSG`), 2-Bank / 16-Slot asynchronous execution pipelines, CUDA/HIP Graph safety invariants, and the stateless 3-stage pipeline unifying standard attention KV caches with hybrid linear-attention recurrent states.

![KVServe 4-Layer Architecture](../assets/architecture_4layer.svg)

## 1. Core Architectural Invariants

KVServe enforces four non-negotiable systems invariants across every module in `kvserve/`:

1. **Zero Buffer-Ownership Hijacking**: KVServe never wraps upstream KV pools inside custom garbage-collected tensor managers or background eviction daemons. Upstream allocators (`vLLM` BlockManager, `SGLang` `MHATokenToKVPool` / `HostKVCache`, `Mooncake` registered RDMA segments) retain 100% ownership of buffer lifetimes.
2. **Millisecond Cold Import & Lazy Hardware Binding**: `kvserve/__init__.py` uses PEP 562 module-level `__getattr__` lazy loading. `import kvserve` finishes in `< 10 ms` on CPU-only or GPU hosts without importing `torch`, `vllm`, `sglang`, `mooncake`, `triton`, `tilelang`, or `scipy`. CUDA/TileLang (`kvserve/backends/cuda_fused.py`), Hygon DCU `hipLC` (`kvserve/backends/dcu_hiplc.py`), and C++17 host SIMD (`kvserve/backends/cpu_simd.py`) load strictly on demand.
3. **Dual-Path Physical Data Planes**: GPU paged HBM-to-RDMA disaggregation and host DRAM/NVMe object storage obey fundamentally different memory-registration and scatter/gather constraints. KVServe separates them into `PagedKVCodecProvider` and `HostCodecProvider` while sharing a single stateless mathematical codec core.
4. **Stateless Frame Self-Containment**: Every emitted frame embeds its exact codec CRC32 tag, dtype, flags, element count, group size, state kind (`paged_kv`, `contiguous_kv`, `linear_state`), shape, and IEEE CRC32 checksums. Any worker can decode any frame with zero out-of-band session state or cross-checkpoint anchor dependencies.

## 2. Dual-Path Physical Memory Contracts

| Contract Property | `PagedKVCodecProvider` (`kvserve/providers/paged.py`) | `HostCodecProvider` (`kvserve/providers/host.py`) |
| :--- | :--- | :--- |
| **Target Workload** | Cross-node P/D disaggregation (GPUDirect IB/RoCE RDMA) & GPU-direct paged store | Host DRAM / Local NVMe SSD / Distributed object store (`Mooncake Store`, `HiCache`) |
| **Memory Domain** | `device` (NVIDIA HBM / Hygon DCU HBM, with portable host-pinned fallback) | `host` (`memoryview`, `bytearray`, `numpy.ndarray`, CPU `torch.Tensor`, `(addr, size)`) |
| **Scatter / Gather Model** | Direct `block_ids` gather-encode & scatter-decode; **zero** full-tensor HBM concatenation | Zero-allocation `encode_into(src, dst)` & `decode_into(frame, dst)` |
| **Wire Framing** | `manifest_inline`: 64B `MCSG` descriptor + 3 fixed spans `(codec_arena, aux_arena, raw_tail)` | `self_framed`: 64B `MCKVHDR1` header prepended directly to compressed payload |
| **Concurrency Model** | Bounded slots (`1..16`), 2-Bank async stream ping-pong (`bank_id = slot_id % 2`) | 16-slot Store wave `decode_into_batch` over C++17 condvar `std::thread` pool (`0 libgomp`) |
| **Edge-Case Guards** | Lossless `Raw-Tail` span for unaligned tail tokens + `L_PD` short-request raw passthrough | Exact `element_count` SIMD tail handling + per-slot CRC32 fault isolation |
| **Key Namespacing** | `__mc_codec__/<format_id>/<profile_tag16>/<key>:{k,v,state}` | `__mc_codec__/<format_id>/<key>` + ordered `alternatives` read-path fallback |
| **Upstream Adapters** | `mooncake_pd.py` (`#6033`), `vllm_connector.py` (`#61085`), `sglang_disagg.py` (`#48590`) | `mooncake_store.py` (`#6033`), `sglang_hicache.py` (`#39740` / LMCache `#4498`) |

### 2.1 `PagedKVCodecProvider` Lifecycle & RDMA Memory Registration

RDMA NICs (`mlx5` / Hygon multi-HCA RoCE) require memory regions to be pinned and registered (`ibv_reg_mr`) **before** serving begins, and vLLM/SGLang must deduct scratchpad HBM before sizing the KV block pool:

1. **Early Budget Query (`resource_requirements`)**: Computes exact scratchpad footprint `reserved_bytes` across `slot_count * banks` prior to KV cache allocation.
2. **Pool Binding (`bind_kv_caches`)**: Binds layer-wise paged KV pools (`[num_blocks, page_size, H, D]`), pre-allocates fixed-address 3-segment scratchpad slots `(codec_buf, aux_buf, tail_buf)`, and derives a deterministic 64-hex SHA-256 `wire_profile` digest (`kvserve-paged:<preset>:L<layers>:P<page>:H<heads>:D<dim>:<dtype>:G<group>`).
3. **RDMA Registration (`registered_memory` & `slot_buffers`)**: Exports immutable `(virtual_addr, byte_capacity)` spans so Mooncake Transfer Engine registers them once at startup.
4. **In-Place Gather Compress (`plan_chunk -> compress`)**:
   - If `total_valid < l_pd_min_tokens` (short prefill `L_PD`), bypasses lossy quantization and emits a raw passthrough frame (`MCSG` flag `0x02`) under the fallback `passthrough` wire profile, avoiding kernel launch overhead and short-context distortion.
   - Otherwise splits `total_valid` into page-aligned `body_tokens` (compressed into `slot.codec_buf`) and `tail_tokens = total_valid % page_size` (copied **bit-exact lossless** into `slot.tail_buf`).
5. **In-Place Scatter Decompress (`decompress`)**: Validates the 64B `MCSG` CRC32 and `wire_profile`, decodes `body_tokens`, appends lossless `Raw-Tail` tokens, and scatters strictly `[:take]` valid tokens per `block_id` without clobbering trailing unused positions in the terminal page.

### 2.2 `HostCodecProvider` Zero-Allocation Wave Execution & `alternatives` Fallback

Tiered DRAM/NVMe caches (`Mooncake Store`, `SGLang HiCache`) retrieve 16–64 pages per scheduling wave. `HostCodecProvider` eliminates heap churn and rolling-upgrade cache invalidation:

- **Zero Dynamic Allocation**: Callers size buffers via `max_encoded_size(raw_bytes, spec)` (aliased as `encoded_bound`) and pass writable memory views or `(ptr, size)` tuples into `encode_into` / `decode_into`.
- **16-Slot Fault-Isolated Batch Decode (`decode_into_batch`)**: Validates all 16 `MCKVHDR1` headers and payload CRC32s up front, dispatches valid `G64-O1` INT4 payloads in one C++17 `kvs_int4_g64_decode_batch_raw` call across the resident worker pool, and returns `list[tuple[bool, int, Exception | None]]`. A corrupted frame in slot `#7` yields `(False, 0, FormatMismatchError(...))` without touching `dsts[7]` or aborting the remaining 15 slots.
- **Namespace Isolation & Rolling Upgrades (`__mc_codec__/`)**: Keys are stored under `__mc_codec__/<format_id>/<logical_key>`. When rolling out a new codec preset (e.g., migrating from `passthrough` or `fp8-e4m3-pack` to `kvserve-cpu-int4-g64`), `candidate_storage_keys()` and `_resolve_decoder()` automatically probe and decode frames matching any preset listed in `alternatives`.

## 3. Binary Wire Framing Byte-Offset Specifications

### 3.1 `MCKVHDR1` 64-Byte Self-Describing Host Frame Header

Packed in little-endian format (`struct.Struct("<8sHBBIQQIIHBB4II")`, `64` bytes total, cache-line aligned):

| Byte Offset | Width | Type | Field Name | Description & Validation Rule |
| :--- | :--- | :--- | :--- | :--- |
| `0..8` | 8 B | `char[8]` | `magic` | Exact ASCII bytes `b"MCKVHDR1"`. Any mismatch raises `FormatMismatchError`. |
| `8..10` | 2 B | `uint16` | `version` | Wire format version (`1` or `2`). Unsupported versions raise `FormatMismatchError`. |
| `10..11` | 1 B | `uint8` | `dtype_code` | `1=bf16`, `2=fp32`, `3=fp16`, `4=fp8_e4m3`, `5=uint8`, `6=int8`. |
| `11..12` | 1 B | `uint8` | `flags` | Bitmask: `0x01=CRC32_PRESENT`, `0x02=RAW_PASSTHROUGH`, `0x04=HAS_RAW_TAIL`, `0x08=ASYM_OUTLIER`, `0x10=LOWRANK_FACTOR`, `0x20=AXIS_TRANSPOSED`. |
| `12..16` | 4 B | `uint32` | `codec_id_tag` | `crc32(codec_id.lower().encode("utf-8"))` routing tag for multi-codec dispatch. |
| `16..24` | 8 B | `uint64` | `element_count` | Exact logical element count $N = \prod_i \text{shape}[i]$ (handles arbitrary odd tails). |
| `24..32` | 8 B | `uint64` | `payload_bytes` | Exact compressed payload byte length immediately following `payload_offset`. |
| `32..36` | 4 B | `uint32` | `payload_offset` | Byte offset to compressed payload (`64`, preserving 64B SIMD alignment). |
| `36..40` | 4 B | `uint32` | `payload_crc32` | IEEE CRC32 over `frame[payload_offset : payload_offset + payload_bytes]`. |
| `40..42` | 2 B | `uint16` | `group_size` | Quantization group size (e.g., `64` or `128`; clamped to `1..65535`). |
| `42..43` | 1 B | `uint8` | `state_kind_code` | `0=paged_kv`, `1=contiguous_kv`, `2=linear_state`. |
| `43..44` | 1 B | `uint8` | `component_code` | `0=k`, `1=v`, `2=kv`, `3=state`. |
| `44..60` | 16 B | `uint32[4]` | `dim0..dim3` | Up to 4D logical tensor shape (higher ranks flatten trailing axes into `dim3`). |
| `60..64` | 4 B | `uint32` | `header_crc32` | IEEE CRC32 computed over header bytes `0..60`. Checked before reading payload fields. |

#### Rolling upgrades

The CPU G64 writer uses the oldest frame version that can represent each payload.
Upgrade all readers before enabling new layouts. While v1 readers still consume
a shared cache or transfer stream, pass `wire_version=1` to `HostCodecProvider`
or `PagedKVCodecProvider`. The vLLM, SGLang disaggregation and HiCache
adapters also accept this option. BF16 paged G64 receivers advertise both
profiles. Senders require the configured profile at P/D negotiation.
Setting `wire_version=1` forces flat G64 on K, including when
`key_channel_major=True`. Both providers can still read v2. Pre-encoded v2
frames cannot be forwarded by a v1-only host writer. Drain or isolate existing
v2 cache entries before rolling readers back.

| Payload | Version | Interpretation |
| --- | --- | --- |
| Raw, flat G64, V | 1 | Unchanged |
| Legacy transposed K | 1 | Read the original swapped axes and optional padded rows |
| Compact strided K | 2 | Bit 5 set, bits 6–7 encode the token axis plus one |
| Flat paged BF16 K with residuals | 2 | Bit 5 clear, bit 6 set, bit 7 clear |

The last layout appends one bit per element to the original G64-O1 stream.
Each group uses the outlier's bit to enable correction when it reduces squared
error before BF16 rounding. Other bits select a quarter-step up or down.
The outlier and the two endpoint codes stay unchanged. This costs 53 bytes per
full group instead of 45, plus one 64-byte header per frame. CRC covers both
the base payload and the residuals when enabled. A v1 reader rejects version 2
before writing output. The frame version is independent of the runtime API.

### 3.2 `MCSG` 64-Byte Paged Inline Manifest (`PagedStoreManifest`)

Bit-exact compatible with Mooncake `StoreManifest` (`struct.Struct("<4sBBBBI4II32s")`, `64` bytes total):

| Byte Offset | Width | Type | Field Name | Description & Validation Rule |
| :--- | :--- | :--- | :--- | :--- |
| `0..4` | 4 B | `char[4]` | `magic` | Exact ASCII bytes `b"MCSG"`. |
| `4..5` | 1 B | `uint8` | `version` | Manifest protocol version (`1`). |
| `5..6` | 1 B | `uint8` | `component_id` | `0=K`, `1=V`, `2=KV`, `3=Linear State`. Must match `plan.component_id`. |
| `6..7` | 1 B | `uint8` | `segment_count` | Active buffer span count (`1..4`; typically `3` for `(codec, aux, raw_tail)`). |
| `7..8` | 1 B | `uint8` | `flags` | `0x01=CHECKSUM_ENABLED`, `0x02=RAW_PASSTHROUGH` (`L_PD` short-request bypass). Reserved bits `~0x03` must be `0`. |
| `8..12` | 4 B | `uint32` | `decoded_bytes` | Exact uncompressed output byte count verified against `valid_tokens`. |
| `12..28` | 16 B | `uint32[4]` | `lengths[0..3]` | Byte lengths of active RDMA/Store segments; unused trailing entries must be `0`. |
| `28..32` | 4 B | `uint32` | `header_crc32` | IEEE CRC32 over all 64 bytes with bytes `28..32` zeroed prior to hashing. |
| `32..64` | 32 B | `uint8[32]` | `profile` | Raw 32-byte SHA-256 `wire_profile` digest verifying geometry and codec compatibility. |

## 4. Asynchronous Overlap, Threading & CUDA/HIP Graph Safety

### 4.1 2-Bank Ping-Pong Overlap & Graph-Safe Scratchpads (GPU / Hygon DCU)
- **2-Bank Pipeline Overlap**: `PagedKVCodecProvider` partitions slots across `banks=2` (`bank_id = slot_id % 2`). While Bank 0's RDMA NIC or NVMe DMA transfers compressed spans `(codec_addr, codec_bytes)` for chunk $i$, Bank 1's compute stream executes fused Hadamard + quantization or `hipLC` compression for chunk $i+1$.
- **CUDA Graph & HIP Graph Compatibility**: Both NVIDIA CUDA (`kvserve_v1/compression/runtime/csrc/*`) and Hygon DCU (`kvserve/backends/dcu_hiplc_csrc/*.hip`) allocate fixed virtual-address arenas during `bind_kv_caches()`. Zero `cudaMalloc`, `hipMalloc`, or dynamic tensor allocations occur inside `compress()` or `decompress()`, allowing full CUDA/HIP Graph capture and replay without pointer invalidation.
- **Slot Quarantine on Fence Timeout**: If a device stream or RDMA completion fence fails on `slot_id`, `quarantine_slot(slot_id)` permanently isolates that slot and raises `QuarantinedSlotError` on reuse rather than risking silent memory corruption.

### 4.2 Zero-`libgomp` C++17 SIMD Pool & 2-Wave Store Prefetch (Host CPU)
- **Eliminating OpenMP Spin-Wait Storms**: Standard OpenMP (`libgomp` / `libomp`) leaves worker threads spin-waiting for milliseconds after each `#pragma omp parallel for`, starving vLLM/SGLang async ZMQ/Tokio schedulers on multi-rank nodes. `kvserve/backends/csrc/cpu_simd_codec.cpp` compiles with `-pthread` only (**0 `libgomp` linkage**), parking worker threads immediately on a `std::condition_variable` and resetting pool state across `fork()` via `pthread_atfork`.
- **Cross-ISA arithmetic** uses the same rounding and tie-breaking rules for the SIMD and scalar G64-O1 paths. A base group occupies 45 bytes for 64 elements, or 2.84× compression for BF16 before framing.
- **Double-Buffered Store Wave Prefetch**: `MooncakeStoreAdapter.get_batch()` overlaps background Store network/NVMe I/O for wave $w+1$ (`16` keys) with multi-threaded SIMD `decode_into_batch` on wave $w$.

## 5. Unified Stateless Pipeline for KV Cache & Standalone Linear Recurrent State

Hybrid foundation models (`Qwen3.5-35B-A3B`, `Qwen3.8 Flash Hybrid`, `Kimi-Linear`) interleave standard Full-Attention layers (12 layers in Qwen3.8) with linear-attention / Gated DeltaNet / Mamba2 layers (36 layers in Qwen3.8).

### 5.1 Tensor Geometry & Axis Semantics (`StateSpec`)

`StateSpec` captures layout, strides, and physical quantization axes so both growing token caches and fixed-size recurrent states pass through the exact same `StatelessPipelineCodec`:

1. **Full-Attention Key (`paged_kv` / `contiguous_kv`, `component="k"`)**: Exhibits persistent per-channel outlier spikes (`quant_axis = "channel"`). KIVI and MixHQ presets transpose $(T, H, D) \to (H, D, T)$ (`FLAG_AXIS_TRANSPOSED`) so each 64-element quantization group spans tokens *within the same feature channel*, confining channel spikes to uniform scales.
2. **Full-Attention Value (`component="v"`)**: Exhibits smoother channel distributions (`quant_axis = "token"`), quantizing directly along the contiguous head/channel dimension without transpose overhead.
3. **Linear-Attention Recurrent State (`state_kind="linear_state"`, `component="state"`)**: Fixed-shape matrix $S \in \mathbb{R}^{H \times D_k \times D_v}$ (e.g., $16 \times 128 \times 128$ in FP32, `256 KiB` per layer) updated recurrently via $S_t = \alpha_t S_{t-1} + k_t v_t^\top$ and read out via $O_t = q_t S_t$.

### 5.2 Why Standalone Single-Tensor Linear State Compression (Zero Anchor State Machine)

Cross-checkpoint delta compression ($S_{t} - S_{t-\Delta}$) introduces brittle reference-frame chains: evicting a single intermediate prefix node in `HiCache` or `Mooncake Store` renders every downstream checkpoint undecodable. KVServe instead compresses each linear state tensor $S \in \mathbb{R}^{H \times D_k \times D_v}$ **independently**:

- **WEAVE Single-State Truncated SVD (`linear-state-lowrank`)**: Because $S = \sum_{\tau} (\prod \alpha) k_\tau v_\tau^\top$ is a decayed sum of outer products, its singular value spectrum decays rapidly. Reshaping $S$ per head into $H$ matrices of $D_k \times D_v$ and retaining top-$r$ singular triplets ($r=24$, stored as FP16 factors $U \in \mathbb{R}^{H \times D_k \times r}$ and $V \in \mathbb{R}^{H \times r \times D_v}$ with `FLAG_LOWRANK_FACTOR`) achieves **5.33x** compression of FP32 states with **0.9989** readout cosine similarity $\text{CosSim}(Q S, Q \hat{S})$.
- **Hadamard + Group64 INT4 (`linear-state-int4-g64`)**: Applies deterministic Rademacher-signed Fast Walsh-Hadamard rotation (`seed=0x3333`) along $D_v$ followed by asymmetric Group64 INT4 bit-packing, achieving **6.40x** compression on FP32 states (**3.71x** on BF16/mixed pages across **50,490** verified Qwen3.5-35B-A3B pages) with zero SVD latency.

### 5.3 Window-8 Anchored Token-Delta (`streaming-delta-int4`)

Naive prefix token-delta coding ($\Delta_t = x_t - \hat{x}_{t-1}$ or $x_t - x_{t-1}$ without periodic resets) accumulates quantization error as a random walk $\mathcal{O}(\sqrt{T})$, degrading cosine similarity below `0.80` on long sequences. KVServe's `token_delta` stage partitions tokens into independent **Window-8** blocks: token $8k$ is stored as an exact anchor within its group while tokens $8k+1 \dots 8k+7$ encode residuals relative to $x_{8k}$, bounding worst-case error to $\mathcal{O}(1)$ (`> 0.986` attention output cosine similarity at `3.56x` GQA compression) while remaining embarrassingly parallel.
