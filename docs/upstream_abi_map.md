# Upstream ABI & Migration Mapping (`KVServe` v0.3 Industrial Runtime)

This document captures the exact upstream signatures across **Mooncake**, **vLLM**, **SGLang**, and **Hygon DCU (`KVServe-das`)**, and defines the zero-tax migration map from the legacy `kvserve_v1` paper artifact tree to the canonical `kvserve/` industrial SDK.

---

## 1. Dual-Path Upstream ABI Matrix

KVServe separates physical data planes into two orthogonal provider contracts—never wrapping caller buffer ownership or running background garbage-collection threads:

| Dimension | `PagedKVCodecProvider` (GPU Paged Pool $\leftrightarrow$ RDMA / Paged Store) | `HostCodecProvider` (Host Contiguous Buffer $\leftrightarrow$ DRAM / NVMe SSD) |
| :--- | :--- | :--- |
| **Memory Domain** | `device` (CUDA / ROCm / Hygon DCU HBM) | `host` (Pinned DRAM / `memoryview` / raw pointer `(addr, size)`) |
| **Layout Mode** | `kv_paged` (Direct `block_ids` Gather/Scatter, zero full-HBM concat) | `tensor_structured` or `raw_bytes` (`StateSpec` stride-aware grouping) |
| **Wire Framing** | `manifest_inline` (`MCSG` / `KVSSTOR1` 64B inline header + 1–3 spans) | `self_framed` (`MCKVHDR1` 64B aligned self-describing header + CRC32) |
| **Concurrency & Overlap** | Bounded `slot_id` scratchpads (`1..8`), 2-bank async stream ping-pong, CUDA/HIP Graph safe | Zero-alloc `encode_into` / `decode_into` + 16-slot `decode_into_batch` (`std::thread` pool, 0 `libgomp`) |
| **Tail & Short-Prefill Safety** | `Raw-Tail` span for unaligned tail tokens + `L_PD` short-request raw passthrough flag | Exact `element_count` tail handling in C++ SIMD (AVX-512 / AVX2 / NEON / Scalar bit-exact) |
| **Key Namespacing** | `__mc_codec__/<format_id>/<profile_tag16>/<key>:{k,v,state}` + `alternatives` fallback | `__mc_codec__/<format_id>/<key>` + `alternatives` read-path fallback |
| **Upstream Consumers** | Mooncake P/D (`#6033`), vLLM (`PR #61085`), SGLang Disagg (`PR #48590`) | Mooncake Store (`#6033`), SGLang HiCache (`#39740` / LMCache `#4498`) |

---

## 2. Exact Upstream Hook Signatures

### 2.1 Mooncake (`mooncake.compression` — RFC #6033 / PR #6766 & #6767)
- **Entry-Point Discovery**: `[project.entry-points."mooncake.compression.providers"]`
  - `kvserve-paged = "kvserve.adapters.mooncake_pd:create_mooncake_paged_provider"`
  - `kvserve-host = "kvserve.adapters.mooncake_store:create_mooncake_host_provider"`
  - `kvserve-cpu-int4 = "kvserve.adapters.mooncake_store:create_cpu_int4_provider"`
- **`PagedKVCodecProvider` Protocol**:
  - `capabilities: CodecCapabilities` (`format_id="kv-codec-v2"`, `supported_paths=frozenset({"pd", "store"})`, `memory_domain="device"`, `layout_mode="kv_paged"`, `wire_framing="manifest_inline"`)
  - `wire_profile: str` (64-char SHA-256 hex digest) and `alternatives: tuple[str, ...]`
  - `resource_requirements(cache_spec, profile, limits=None) -> ResourceRequirements`
  - `bind_kv_caches(kv_caches, group_indices, *, execution="both") -> PagedKVCodecProvider`
  - `registered_memory() -> list[tuple[int, int]]`
  - `slot_count() -> int` and `slot_buffers(slot_id: int) -> tuple[tuple[int, int], ...]`
  - `plan_chunk(slot_id, blocks, component, valid_tokens) -> ChunkPlan`
  - `compress(plan, *, output_bank=None) -> CompressedChunkResult(buffers, descriptor, decoded_bytes, event)`
  - `decompress(plan, lengths, descriptor, *, synchronize=False) -> Event | None`
  - `synchronize_slot(slot_id: int) -> None` and `shutdown() -> None`
- **`HostCodecProvider` Protocol**:
  - `capabilities: CodecCapabilities` (`memory_domain="host"`, `wire_framing="self_framed"`, `supports_decode_into=True`)
  - `format_id() -> str`
  - `max_encoded_size(raw_bytes: int, spec: StateSpec | None = None) -> int` (aliased as `encoded_bound` for Mooncake `HostStoreAdapter`)
  - `encode_into(src, dst, spec=None) -> int` & `encode(src) -> bytes` & `encode_batch(srcs) -> list[bytes]`
  - `decode_into(frame, dst, spec=None) -> int` & `decode(frame, max_output=None, spec=None) -> bytes`
  - `decode_into_batch(frames, dsts, *, specs=None) -> list[tuple[bool, int, Exception | None]]` (16-slot Store wave execution)

### 2.2 vLLM KV Connector v1 (`RFC #59538` / `PR #61085` — `vllm.distributed.kv_transfer.kv_connector.v1.compression`)
- **`ChunkIO` Protocol**:
  - `slot_buffers(slot_id: int) -> tuple[BufferSpan, ...]`
  - `plan(slot_id: int, blocks: list[list[int]], kv_part: int, valid_tokens: dict[int, int]) -> ChunkPlan`
  - `compress(plan: ChunkPlan) -> CompressedChunk(buffers, descriptor, event)`
  - `decompress(plan: ChunkPlan, lengths: tuple[int, ...], descriptor: bytes) -> Event`
- **Connector Reservation Lifecycle**:
  - Early HBM sizing before KV cache allocation via `resource_requirements(config, kv_cache_specs)`
  - Zero import overhead when `kv_transfer_config.kv_connector_extra_config["compression"]` is absent or `enabled=False`.

### 2.3 SGLang Disaggregated P/D (`PR #48590` — `sglang.srt.disaggregation.mooncake`)
- **Early Reservation & Session Binding**:
  - `is_enabled(env_or_cfg) -> bool` (zero import of CUDA/C++ kernels when disabled)
  - `prepare_runtime(kv_args_or_config)` -> reserves bounded 2-bank / 4-slot arenas prior to `ReqToTokenPool` / `MHATokenToKVPool` sizing
  - `build_registration() -> dict` (`version=3`, `profile`, `alternatives`, `page_size`, `slots=[{"ptrs": [...], "capacities": [...]}]`)
  - `negotiate_peer(peer_reg)` & `encode_frames(...)` / `restore_frame(...)` with deferred decode KV release (`KVSERVE_READY_V3` / `KVSERVE_ACK_V3` semantics).

### 2.4 SGLang HiCache & LMCache Tiered Storage (`#39740` / `LMCache #4498` — `HiCacheStorage`)
- **Storage Hook Interface (`sglang.srt.mem_cache.hicache_storage.HiCacheStorage`)**:
  - `register_mem_pool_host(mem_pool_host)` & `register_mem_host_pool_v2(host_pool, pool_name)` (supports `PoolName.KV` and `PoolName.MAMBA` / linear state)
  - `exists(key) -> bool`, `batch_exists(keys, extra_info=None) -> int`, `batch_exists_v2(keys, pool_transfers, extra_info=None) -> PoolTransferResult`
  - `get(key, target_location, target_sizes=None) -> Tensor | None`, `batch_get_v1(...)`, `batch_get_v2(transfers, extra_info=None) -> dict[str, list[bool]]`
  - `set(key, value, ...) -> bool`, `batch_set_v1(...)`, `batch_set_v2(transfers, extra_info=None) -> dict[str, list[bool]]`
  - Routes `PoolName.KV` and `PoolName.MAMBA` (hybrid linear recurrent states) through `HybridLayerRouter` and `HostCodecProvider` zero-copy `encode_into` / `decode_into_batch`.

---

## 3. Codebase Migration & Hot-Path Preservation Map

All verified hot-path kernels remain untouched and are wrapped behind lazy loaders so `import kvserve` completes in `< 10 ms` on any machine without `torch`, `vllm`, `sglang`, `mooncake`, `nvcc`, or `hipcc`:

| Legacy Path (`kvserve_v1` / `KVServe-das`) | New Canonical Path (`kvserve`) | Status & Preservation Policy |
| :--- | :--- | :--- |
| `kvserve_v1/compression/runtime/csrc/*` (`kvs_compress.cu`, `kvs_fused.cu`, `native_ans.hpp`) | Kept in-place + bridged via `kvserve/backends/cuda_fused.py` | **Hot-path untouched**; lazy JIT/prebuilt load on first CUDA `PagedKVCodecProvider` bind |
| `kvserve_v1/tilelang_ops/kv_hadamard_quant.py` & `tilelang_quantizer.py` | Kept in-place + bridged via `kvserve/backends/cuda_fused.py` | **Hot-path untouched**; lazy `tilelang` import only when `impl="tilelang_fused"` |
| `kvserve_v1/compression/codec/lc_codec.py` & `KVServe-das` `lc67` (`hipLC`) | Kept + bridged via `kvserve/backends/dcu_hiplc.py` | **Hot-path untouched**; lazy `ctypes.CDLL` load of `liblc_runtime.so` / `liblc67-*.so` on Hygon DCU |
| Mooncake `#6767` C++ SIMD `G64-O1` + NEON/AVX2/AVX-512 C++ kernel | `kvserve/backends/csrc/cpu_simd_codec.{h,cpp}` + `kvserve/backends/cpu_simd.py` | Native C++17 `ctypes` shared library (`std::thread` pool, 0 `libgomp`, AVX-512/AVX2/NEON/Scalar bit-exact) with NumPy fallback |
| `kvserve_v1/compression/{transformer,quantizer,codec}/*` | Wrapped by `kvserve/core/{spec,header,pipeline,registry,router}.py` | Stateless `Transform -> Quantizer/LowRank -> Packer` covering `paged_kv`, `contiguous_kv`, and single-tensor `linear_state` |
| `kvserve_v1/integrations/mooncake_store/*` & `mooncake_provider.py` | `kvserve/providers/{paged,host}.py` + `kvserve/adapters/{mooncake_pd,mooncake_store,vllm_connector,sglang_disagg,sglang_hicache}.py` | Ultra-thin 100–180 line adapters + backward-compatible re-exports in `kvserve_v1` |
| `kvsfuse-vllm0.30.0/`, `kvserve_v1/offline_search/`, legacy `scripts/run_*` | Archived to `benchmarks/artifacts/` (`kvserve_v1.offline_search` shim preserved) | Clean root directory; 100% backward import compatibility |
