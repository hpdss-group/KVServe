"""Industrial Contract Unit Tests for KVServe v0.3 (M2-M4 Full Verification).

Covers all 8 mandatory engineering invariants:
1. Subprocess `import kvserve` < 50 ms & zero eager heavy framework imports (`torch`/`vllm`/`sglang`/`mooncake`).
2. `StateSpec` multi-layout (`paged_kv`, `contiguous_kv`, `linear_state`) & non-contiguous strided views.
3. 64B `MCKVHDR1` & `MCSG` header/payload CRC32 corruption rejection (`FormatMismatchError`) & buffer bounds (`CapacityExceededError`).
4. C++17 native SIMD (`neon`/`avx2`/`avx512`) vs `scalar` byte-for-byte bit-exact encoding/decoding & zero `libgomp` linkage.
5. `PagedKVCodecProvider` unaligned `Raw-Tail` lossless protection, short-request `L_PD` passthrough, and 2-Bank multi-threaded concurrency.
6. `HostCodecProvider` 16-slot `decode_into_batch` single-slot fault isolation (slot #7 corrupted) & `__mc_codec__/` + `alternatives` fallback.
7. All 5 upstream Adapters (`mooncake_pd`, `mooncake_store`, `vllm_connector`, `sglang_disagg`, `sglang_hicache`) zero disabled overhead & full roundtrip.
8. `HybridLayerRouter` layer-wise dispatch across Full-Attention KV and standalone `linear_state` ($S \\in \\mathbb{R}^{H \\times D_k \\times D_v}$).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import json
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace
from zlib import crc32

import numpy as np
import pytest

import kvserve
from kvserve.adapters.mooncake_pd import (
    MooncakePDAdapter,
    PD_PROTOCOL_VERSION,
    create_mooncake_paged_provider,
    is_pd_compression_enabled,
)
from kvserve.adapters.mooncake_store import (
    MooncakeStoreAdapter,
    create_cpu_int4_provider,
    create_mooncake_host_provider,
)
from kvserve.adapters.sglang_disagg import (
    SGLangDisaggAdapter,
    is_sglang_disagg_enabled,
)
from kvserve.adapters.sglang_hicache import SGLangHiCacheAdapter
from kvserve.adapters.vllm_connector import (
    VLLMChunkIOAdapter,
    is_vllm_compression_enabled,
)
from kvserve.backends.cpu_simd import (
    default_isa,
    load_cpu_simd_lib,
    supported_isas,
)
from kvserve.core.errors import (
    CapacityExceededError,
    FormatMismatchError,
    QuarantinedSlotError,
)
from kvserve.core.header import (
    FLAG_CRC32_PRESENT,
    FRAME_HEADER_BYTES,
    MANIFEST_HEADER_BYTES,
    FrameHeader,
    PagedStoreManifest,
    codec_tag,
    format_partition_key,
    format_storage_key,
    parse_storage_key,
)
from kvserve.core.registry import HybridLayerRouter, list_codecs, load_codec
from kvserve.core.spec import HostBufferView, StateSpec, coerce_host_view
from kvserve.providers.host import HostCodecProvider
from kvserve.providers.paged import PagedKVCodecProvider

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return 1.0 if denom < 1e-15 else float(np.dot(af, bf) / denom)


def _copy_rdma_spans(
    src_spans: tuple[tuple[int, int], ...],
    dst_spans: tuple[tuple[int, int], ...],
) -> tuple[int, ...]:
    lengths: list[int] = []
    for (src_addr, nbytes), (dst_addr, dst_cap) in zip(src_spans, dst_spans, strict=True):
        assert nbytes <= dst_cap
        if nbytes > 0:
            ctypes.memmove(dst_addr, src_addr, nbytes)
        lengths.append(nbytes)
    return tuple(lengths)


# ==============================================================================
# 1. Subprocess Cold Import Latency (< 50 ms) & Zero Heavy Framework Imports
# ==============================================================================


def test_subprocess_fast_import_and_zero_heavy_dependencies() -> None:
    probe_code = (
        "import json, sys, time\n"
        "t0 = time.perf_counter()\n"
        "import kvserve\n"
        "dt_ms = (time.perf_counter() - t0) * 1000.0\n"
        "forbidden = ['torch', 'vllm', 'sglang', 'mooncake', 'triton', 'tilelang', 'scipy', 'matplotlib']\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "print(json.dumps({'ms': dt_ms, 'loaded': loaded, 'version': kvserve.__version__}))\n"
    )
    # Warm OS dentry cache once, then take best of 3 clean subprocess measurements
    best_ms = 1e9
    last_payload: dict[str, object] = {}
    for _ in range(3):
        proc = subprocess.run(
            [sys.executable, "-c", probe_code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip())
        last_payload = payload
        assert payload["loaded"] == [], f"Forbidden heavy modules eagerly imported: {payload['loaded']}"
        assert payload["version"] == "0.3.0"
        best_ms = min(best_ms, float(payload["ms"]))

    assert best_ms < 50.0, f"`import kvserve` took {best_ms:.2f} ms (budget < 50.0 ms); payload={last_payload}"


# ==============================================================================
# 2. StateSpec Multi-Layout, Axis Semantics & Non-Contiguous Strided Views
# ==============================================================================


def test_statespec_layouts_and_non_contiguous_strides() -> None:
    sp_k = StateSpec.for_kv((64, 4, 128), dtype="bf16", component="k", paged=True)
    sp_v = StateSpec.for_kv((64, 4, 128), dtype="fp16", component="v", strides=(2048, 128, 1))
    sp_lin = StateSpec.for_linear_state(8, 128, 128, dtype="fp32", layer_id=5)

    assert sp_k.state_kind == "paged_kv" and sp_k.quant_axis == "channel" and sp_k.is_c_contiguous
    assert sp_v.state_kind == "contiguous_kv" and sp_v.quant_axis == "token" and not sp_v.is_c_contiguous
    assert sp_lin.state_kind == "linear_state" and sp_lin.quant_axis == "matrix_row" and sp_lin.nbytes == 8 * 128 * 128 * 4

    rng = np.random.default_rng(101)
    base = rng.standard_normal((65, 8, 128)).astype("<f2")  # Odd token count + strided head slice
    strided_k = base[:, ::2, :]
    transposed_v = np.swapaxes(base[:, :4, :], 0, 1)  # (4, 65, 128) non-contiguous
    assert not strided_k.flags["C_CONTIGUOUS"]
    assert not transposed_v.flags["C_CONTIGUOUS"]

    for preset in ("kvserve-cpu-int4-g64", "kivi-asym-int4", "streaming-delta-int4", "fp8-e4m3-pack"):
        codec = load_codec(preset)
        spec_sk = StateSpec.for_kv(strided_k.shape, dtype="fp16", component="k")
        frame_k = codec.encode(strided_k, spec=spec_sk)
        rec_k = np.frombuffer(codec.decode(frame_k, spec=spec_sk), dtype="<f2").reshape(strided_k.shape)
        assert _cosine(strided_k, rec_k) > 0.98, f"{preset} failed on non-contiguous strided Key"

        spec_tv = StateSpec.for_kv(transposed_v.shape, dtype="fp16", component="v", layout="HND")
        frame_v = codec.encode(transposed_v, spec=spec_tv)
        rec_v = np.frombuffer(codec.decode(frame_v, spec=spec_tv), dtype="<f2").reshape(transposed_v.shape)
        assert _cosine(transposed_v, rec_v) > 0.98, f"{preset} failed on transposed HND Value"

    # Raw pointer `(addr, nbytes)` zero-copy HostBufferView check
    contig = np.ascontiguousarray(strided_k)
    ptr_view = HostBufferView(int(contig.ctypes.data), contig.nbytes, spec=StateSpec.for_kv(contig.shape, dtype="fp16"))
    c_simd = load_codec("kvserve-cpu-int4-g64")
    f_ptr = c_simd.encode(ptr_view, spec=ptr_view.spec)
    f_arr = c_simd.encode(contig, spec=ptr_view.spec)
    assert f_ptr == f_arr

    # Optional PyTorch non-contiguous CPU tensor test when running in torch-enabled venv
    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    if torch is not None:
        t_full = torch.randn(32, 8, 64, dtype=torch.bfloat16)
        t_strided = t_full[:, ::2, :]
        assert not t_strided.is_contiguous()
        hv = coerce_host_view(t_strided, component="k")
        frm = c_simd.encode(hv, spec=hv.spec)
        dst_t = torch.empty_like(t_strided.contiguous())
        written = c_simd.decode_into(frm, dst_t, spec=hv.spec)
        assert written == dst_t.numel() * 2
        cos_t = float(
            torch.nn.functional.cosine_similarity(
                t_strided.contiguous().float().flatten(),
                dst_t.float().flatten(),
                dim=0,
            ).item()
        )
        assert cos_t > 0.99


# ==============================================================================
# 3. 64B MCKVHDR1 & MCSG CRC32 Corruption Guards & CapacityExceededError
# ==============================================================================


def test_mckvhdr1_and_mcsg_crc32_and_capacity_guards() -> None:
    assert FRAME_HEADER_BYTES == 64
    assert MANIFEST_HEADER_BYTES == 64

    rng = np.random.default_rng(202)
    arr = rng.standard_normal((33, 4, 64)).astype("<f2")
    spec = StateSpec.for_kv(arr.shape, dtype="fp16", component="k")
    codec = load_codec("kvserve-cpu-int4-g64")
    frame = codec.encode(arr, spec=spec)
    assert len(frame) > FRAME_HEADER_BYTES

    # 1) MCKVHDR1 byte-flip mutations: magic (0), version (8), flags (11), codec_tag (12),
    #    payload_crc32 (36), header_crc32 (61), and payload body (-1)
    for flip_idx in (0, 8, 11, 12, 36, 61, len(frame) - 1):
        mutated = bytearray(frame)
        mutated[flip_idx] ^= 0x41
        with pytest.raises(FormatMismatchError):
            codec.decode(mutated, spec=spec)

    # Truncated MCKVHDR1 header (< 64B) & truncated payload
    with pytest.raises(FormatMismatchError):
        FrameHeader.from_bytes(frame[:48])
    with pytest.raises(FormatMismatchError):
        codec.decode(frame[:-3], spec=spec)

    # 2) MCSG 64B PagedStoreManifest corruption checks
    profile_bytes = bytes(range(32))
    manifest = PagedStoreManifest(
        component_id=0,
        lengths=(1024, 0, 256),
        decoded_bytes=4096,
        profile=profile_bytes,
        raw_passthrough=False,
    )
    mcsg_raw = manifest.to_bytes(checksum=True)
    assert len(mcsg_raw) == 64
    assert PagedStoreManifest.from_bytes(mcsg_raw) == manifest

    # Flip magic (0), version (4), segment_count (6), flags (7), decoded_bytes (9), crc32 (29), profile (48)
    for flip_idx in (0, 4, 6, 7, 9, 29, 48):
        bad_mcsg = bytearray(mcsg_raw)
        bad_mcsg[flip_idx] ^= 0x04
        with pytest.raises(FormatMismatchError):
            PagedStoreManifest.from_bytes(bad_mcsg)

    with pytest.raises(FormatMismatchError):
        PagedStoreManifest.from_bytes(mcsg_raw[:63])

    # 3) CapacityExceededError on undersized encode_into / decode_into / max_output
    tiny_enc = bytearray(FRAME_HEADER_BYTES + 8)
    with pytest.raises(CapacityExceededError):
        codec.encode_into(arr, tiny_enc, spec=spec)

    tiny_dec = bytearray(arr.nbytes - 2)
    with pytest.raises(CapacityExceededError):
        codec.decode_into(frame, tiny_dec, spec=spec)

    with pytest.raises(CapacityExceededError):
        codec.decode(frame, max_output=arr.nbytes - 16, spec=spec)


# ==============================================================================
# 4. C++17 Native SIMD (`neon`/`avx2`/`avx512`) vs `scalar` Bit-Exact Parity
# ==============================================================================


def test_cpp17_simd_vs_scalar_bit_exact_parity_and_zero_libgomp() -> None:
    lib = load_cpu_simd_lib(required=True)
    assert lib is not None

    # Verify zero libgomp / libomp dynamic linkage on compiled C++17 shared library
    so_path = getattr(lib, "_name", "")
    assert so_path and Path(so_path).is_file()
    if platform.system() == "Darwin":
        otool = subprocess.run(["otool", "-L", so_path], capture_output=True, text=True, check=True)
        assert "gomp" not in otool.stdout.lower() and "libomp" not in otool.stdout.lower()
    elif platform.system() == "Linux":
        ldd = subprocess.run(["ldd", so_path], capture_output=True, text=True, check=True)
        assert "gomp" not in ldd.stdout.lower() and "libomp" not in ldd.stdout.lower()

    isas = supported_isas()
    host_simd = default_isa()
    assert "scalar" in isas
    if platform.machine().lower() in ("arm64", "aarch64"):
        assert host_simd == "neon" and "neon" in isas
    elif platform.machine().lower() in ("x86_64", "amd64"):
        assert host_simd in ("avx2", "avx512")

    rng = np.random.default_rng(20261229)
    # Test across bf16, fp16, fp32 with odd unaligned tails, ties, zeros, and sharp outliers
    cases = [
        ("fp16", "<f2", (193,)),         # Odd prime element count (3 full groups + 1 tail elem)
        ("fp16", "<f2", (65, 4, 64)),    # Multi-group realistic GQA tensor
        ("fp32", "<f4", (17, 64)),       # FP32 linear-state / KV slice
        ("bf16", "<u2", (131, 64)),      # Raw BF16 bit-patterns
    ]

    for dtype_name, np_dt, shape in cases:
        if dtype_name == "bf16":
            f32 = rng.standard_normal(shape).astype(np.float32) * 1.7
            f32.reshape(-1)[0::64] = -11.25  # Exact outlier spike per group
            f32.reshape(-1)[13] = 0.0
            raw_words = (f32.view(np.uint32) >> 16).astype("<u2")
            src_bytes = raw_words.tobytes()
        else:
            vals = (rng.standard_normal(shape) * 2.3).astype(np_dt)
            vals.reshape(-1)[0::64] = np.asarray(9.75, dtype=np_dt)
            vals.reshape(-1)[7] = np.asarray(0.0, dtype=np_dt)
            src_bytes = vals.tobytes()

        spec = StateSpec(state_kind="contiguous_kv", dtype=dtype_name, shape=shape, component="k")
        c_scalar = HostCodecProvider("kvserve-cpu-int4-g64", isa="scalar", threads=1)
        frame_scalar = c_scalar.encode(src_bytes, spec=spec)
        dec_scalar_ref = c_scalar.decode(frame_scalar, spec=spec)

        for test_isa in isas:
            c_simd_mt = HostCodecProvider("kvserve-cpu-int4-g64", isa=test_isa, threads=4)
            c_simd_st = HostCodecProvider("kvserve-cpu-int4-g64", isa=test_isa, threads=1)

            frame_simd_mt = c_simd_mt.encode(src_bytes, spec=spec)
            frame_simd_st = c_simd_st.encode(src_bytes, spec=spec)

            # Strict byte-for-byte bit-exact encoded frame parity across AVX-512, AVX2, NEON, Scalar, and Thread counts
            assert frame_simd_mt == frame_scalar, f"Encoded frame mismatch ({test_isa} vs scalar) on {dtype_name} {shape}"
            assert frame_simd_st == frame_scalar, f"Encoded frame thread-count drift ({test_isa}) on {dtype_name} {shape}"

            dec_simd = c_simd_mt.decode(frame_scalar, spec=spec)
            assert dec_simd == dec_scalar_ref, f"Decoded output mismatch ({test_isa} vs scalar) on {dtype_name} {shape}"


# ==============================================================================
# 5. PagedKVCodecProvider: Raw-Tail, Short-Prefill L_PD, 2-Bank Concurrency
# ==============================================================================


def test_paged_provider_raw_tail_lpd_passthrough_and_2bank_concurrency() -> None:
    rng = np.random.default_rng(505)
    num_blocks, page_size, num_heads, head_dim = 24, 16, 4, 64

    def _make_pools(fill: float | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        pools = {}
        for lid in range(2):
            if fill is None:
                kp = (rng.standard_normal((num_blocks, page_size, num_heads, head_dim)) * 0.6).astype("<f2")
                vp = (rng.standard_normal((num_blocks, page_size, num_heads, head_dim)) * 0.4).astype("<f2")
            else:
                kp = np.full((num_blocks, page_size, num_heads, head_dim), fill, dtype="<f2")
                vp = np.full((num_blocks, page_size, num_heads, head_dim), fill, dtype="<f2")
            pools[f"layer.{lid}"] = (kp, vp)
        return pools

    src_pools = _make_pools()
    dst_pools = _make_pools(fill=-777.0)

    sender = PagedKVCodecProvider(
        preset="kvserve-gpu-3stage",
        slot_count=4,
        banks=2,
        chunk_tokens=128,
        l_pd_min_tokens=32,
    ).bind_kv_caches(src_pools, execution="encode")

    receiver = PagedKVCodecProvider(
        preset="kvserve-gpu-3stage",
        slot_count=4,
        banks=2,
        chunk_tokens=128,
        l_pd_min_tokens=32,
    ).bind_kv_caches(dst_pools, execution="decode")

    assert len(sender.wire_profile) == 64
    assert sender.wire_profile == receiver.wire_profile
    assert len(sender.registered_memory()) == 4 * 3  # 4 slots x 3 fixed spans

    # Case A: Unaligned Raw-Tail (37 tokens across 3 pages -> 32 compressed body + 5 lossless Raw-Tail)
    src_blocks = [7, 2, 19]
    dst_blocks = [11, 4, 21]
    for comp in (0, 1):
        plan_enc = sender.plan_chunk(0, [src_blocks], comp, {0: 37})
        res = sender.compress(plan_enc)
        manifest = PagedStoreManifest.from_bytes(res.descriptor)
        assert not manifest.raw_passthrough
        assert manifest.lengths[0] > 0 and manifest.lengths[2] == 5 * 2 * num_heads * head_dim * 2

        lengths = _copy_rdma_spans(res.buffers, receiver.slot_buffers(1))
        plan_dec = receiver.plan_chunk(1, [dst_blocks], comp, {0: 37})
        ev = receiver.decompress(plan_dec, lengths, res.descriptor, synchronize=True)
        assert ev.completed

        for lname in ("layer.0", "layer.1"):
            # Body pages (32 tokens) high-fidelity lossy reconstruction
            assert _cosine(src_pools[lname][comp][7], dst_pools[lname][comp][11]) > 0.99
            assert _cosine(src_pools[lname][comp][2], dst_pools[lname][comp][4]) > 0.99
            # Unaligned 5 Raw-Tail tokens MUST be 100% bit-exact lossless!
            np.testing.assert_array_equal(
                src_pools[lname][comp][19, :5],
                dst_pools[lname][comp][21, :5],
            )
            # Trailing 11 unused token slots in final page MUST remain untouched (-777.0 sentinel)!
            assert np.all(dst_pools[lname][comp][21, 5:] == np.float16(-777.0))

    # Case B: Short-request L_PD automatic raw passthrough (12 tokens < l_pd_min_tokens=32)
    plan_short_enc = sender.plan_chunk(2, [[1]], 0, {0: 12})
    res_short = sender.compress(plan_short_enc)
    man_short = PagedStoreManifest.from_bytes(res_short.descriptor)
    assert res_short.descriptor[7] == 0x01, "MCSG flags must stay 0x01 for Mooncake StoreManifest bit-exact compatibility"
    assert man_short.profile == bytes.fromhex(sender.wire_profile)
    short_hdr = FrameHeader.from_bytes(ctypes.string_at(res_short.buffers[0][0], 64))
    assert short_hdr.codec_id_tag == sender._alt_passthrough.tag
    assert man_short.lengths[2] == 0

    lengths_short = _copy_rdma_spans(res_short.buffers, receiver.slot_buffers(2))
    plan_short_dec = receiver.plan_chunk(2, [[14]], 0, {0: 12})
    receiver.decompress(plan_short_dec, lengths_short, res_short.descriptor, synchronize=True)
    for lname in ("layer.0", "layer.1"):
        np.testing.assert_array_equal(src_pools[lname][0][1, :12], dst_pools[lname][0][14, :12])
        assert np.all(dst_pools[lname][0][14, 12:] == np.float16(-777.0))

    # Case C: 2-Bank 4-Slot Multi-Threaded Concurrent Encode/Restore
    shared_prov = PagedKVCodecProvider(
        preset="kvserve-cpu-int4-g64",
        slot_count=4,
        banks=2,
        chunk_tokens=64,
        l_pd_min_tokens=16,
    ).bind_kv_caches(src_pools, execution="both")

    out_pools = _make_pools(fill=0.0)
    out_prov = PagedKVCodecProvider(
        preset="kvserve-cpu-int4-g64",
        slot_count=4,
        banks=2,
        chunk_tokens=64,
        l_pd_min_tokens=16,
    ).bind_kv_caches(out_pools, execution="both")

    def _worker(slot_id: int) -> float:
        b0, b1 = slot_id * 2, slot_id * 2 + 1
        p_enc = shared_prov.plan_chunk(slot_id, [[b0, b1]], 0, {0: 29})
        assert p_enc.bank_id == (slot_id % 2)
        c_res = shared_prov.compress(p_enc)
        lens = _copy_rdma_spans(c_res.buffers, out_prov.slot_buffers(slot_id))
        p_dec = out_prov.plan_chunk(slot_id, [[b0, b1]], 0, {0: 29})
        out_prov.decompress(p_dec, lens, c_res.descriptor, synchronize=True)
        # Verify lossless 13-token Raw-Tail in b1[:13]
        np.testing.assert_array_equal(src_pools["layer.0"][0][b1, :13], out_pools["layer.0"][0][b1, :13])
        return _cosine(src_pools["layer.0"][0][b0], out_pools["layer.0"][0][b0])

    with ThreadPoolExecutor(max_workers=4) as pool:
        cos_scores = list(pool.map(_worker, range(4)))
    assert all(c > 0.99 for c in cos_scores)

    # Quarantine isolation check
    shared_prov.quarantine_slot(3)
    with pytest.raises(QuarantinedSlotError):
        shared_prov.plan_chunk(3, [[0]], 0, {0: 16})
    # Slot 0 remains healthy
    assert shared_prov.plan_chunk(0, [[0]], 0, {0: 16}).slot_id == 0
    sender.shutdown()
    receiver.shutdown()
    shared_prov.shutdown()
    out_prov.shutdown()


# ==============================================================================
# 6. HostCodecProvider 16-Slot Batch Fault Isolation & `__mc_codec__/` Fallback
# ==============================================================================


def test_host_provider_16slot_fault_isolation_and_alternatives_fallback() -> None:
    rng = np.random.default_rng(606)
    prov = HostCodecProvider(
        "kvserve-cpu-int4-g64",
        threads=4,
        alternatives=("passthrough", "fp8-e4m3-pack"),
    )

    # Verify __mc_codec__/ namespacing & candidate ordering
    assert prov.storage_key("chunk_42") == "__mc_codec__/kvserve-cpu-int4-g64/chunk_42"
    assert prov.candidate_storage_keys("chunk_42") == (
        "__mc_codec__/kvserve-cpu-int4-g64/chunk_42",
        "__mc_codec__/passthrough/chunk_42",
        "__mc_codec__/fp8-e4m3-pack/chunk_42",
    )
    assert prov.parse_key("__mc_codec__/passthrough/chunk_42") == ("passthrough", "chunk_42")
    assert format_partition_key("kv-codec-v2", "req9", profile_tag="ab12cd34", part="k") == (
        "__mc_codec__/kv-codec-v2/ab12cd34/req9:k"
    )

    # 16-slot wave where slot #7 is corrupted; slots 0..6 and 8..15 must succeed cleanly
    spec = StateSpec.for_kv((32, 4, 64), dtype="fp16", component="v")
    items = [(rng.standard_normal((32, 4, 64)) * 0.8).astype("<f2") for _ in range(16)]
    frames = prov.encode_batch(items, specs=[spec] * 16)

    # Also mix an alternative-encoded frame in slot #3 (`fp8-e4m3-pack`) and slot #11 (`passthrough`)
    fp8_prov = HostCodecProvider("fp8-e4m3-pack")
    raw_prov = HostCodecProvider("passthrough")
    frames[3] = fp8_prov.encode(items[3], spec=spec)
    frames[11] = raw_prov.encode(items[11], spec=spec)

    # Corrupt slot #7 payload CRC
    corrupted_7 = bytearray(frames[7])
    corrupted_7[-1] ^= 0xFF
    frames[7] = bytes(corrupted_7)

    dsts = [bytearray(it.nbytes) for it in items]
    sentinel_7 = bytes(b"\xAA" * items[7].nbytes)
    dsts[7][:] = sentinel_7

    batch_res = prov.decode_into_batch(frames, dsts, specs=[spec] * 16)
    assert len(batch_res) == 16

    for idx in range(16):
        ok, nbytes, err = batch_res[idx]
        if idx == 7:
            assert not ok and nbytes == 0 and isinstance(err, FormatMismatchError)
            assert bytes(dsts[7]) == sentinel_7, "Corrupted slot #7 must not clobber destination buffer"
        else:
            assert ok and nbytes == items[idx].nbytes and err is None
            rec = np.frombuffer(dsts[idx], dtype="<f2").reshape(spec.shape)
            if idx == 11:
                np.testing.assert_array_equal(items[11], rec)
            else:
                assert _cosine(items[idx], rec) > 0.99

    # Unlisted codec tag must raise FormatMismatchError
    kivi_frame = load_codec("kivi-asym-int4").encode(items[0], spec=spec)
    with pytest.raises(FormatMismatchError):
        prov.decode(kivi_frame, spec=spec)


# ==============================================================================
# 7. Five Upstream Adapters: Zero Disabled Overhead & Full Enabled Roundtrip
# ==============================================================================


class _InMemoryMooncakeStore:
    """Mock Mooncake distributed store supporting batch put/get/exist."""

    def __init__(self) -> None:
        self.db: dict[str, bytes] = {}

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        return [1 if k in self.db else 0 for k in keys]

    def put_batch(self, keys: list[str], payloads: list[bytes]) -> list[int]:
        for k, v in zip(keys, payloads, strict=True):
            self.db[k] = bytes(v)
        return [0] * len(keys)

    def batch_get_buffer(self, keys: list[str]) -> list[bytes | None]:
        return [self.db.get(k) for k in keys]


def test_five_upstream_adapters_zero_overhead_and_roundtrips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- Part A: Disabled Fast-Gates (Zero runtime allocation / zero framework imports) ---
    assert is_pd_compression_enabled(None) is False
    assert is_pd_compression_enabled({"compression": {"enabled": False}}) is False

    assert is_vllm_compression_enabled(None) is False
    assert VLLMChunkIOAdapter.from_extra_config({"compression": {"enabled": False}}) is None

    monkeypatch.delenv("SGLANG_KVSERVE_CONFIG", raising=False)
    assert is_sglang_disagg_enabled(None) is False
    assert SGLangDisaggAdapter.from_env() is None

    disabled_cfg = tmp_path / "sglang_off.json"
    disabled_cfg.write_text(json.dumps({"enabled": False}), encoding="utf-8")
    monkeypatch.setenv("SGLANG_KVSERVE_CONFIG", str(disabled_cfg))
    assert SGLangDisaggAdapter.from_env() is None

    # --- Part B1: Mooncake P/D Adapter (`mooncake_pd`) ---
    rng = np.random.default_rng(707)
    p_pools = {
        "layer.0": (
            (rng.standard_normal((8, 16, 2, 64)) * 0.5).astype("<f2"),
            (rng.standard_normal((8, 16, 2, 64)) * 0.5).astype("<f2"),
        )
    }
    d_pools = {
        "layer.0": (
            np.zeros((8, 16, 2, 64), dtype="<f2"),
            np.zeros((8, 16, 2, 64), dtype="<f2"),
        )
    }
    mc_prod_prov = create_mooncake_paged_provider(preset="kvserve-cpu-int4-g64", slot_count=2, l_pd_min_tokens=16)
    mc_cons_prov = create_mooncake_paged_provider(preset="kvserve-cpu-int4-g64", slot_count=2, l_pd_min_tokens=16)
    mc_prod_prov.bind_kv_caches(p_pools, execution="encode")
    mc_cons_prov.bind_kv_caches(d_pools, execution="decode")

    pd_prod = MooncakePDAdapter(mc_prod_prov, page_size=16, execution="encode")
    pd_cons = MooncakePDAdapter(mc_cons_prov, page_size=16, execution="decode")
    cons_reg = pd_cons.build_registration()
    assert cons_reg["version"] == PD_PROTOCOL_VERSION
    peer = pd_prod.negotiate_peer(cons_reg, local_role="encode")

    plan_p = mc_prod_prov.plan_chunk(0, [[2, 5]], 0, {0: 25})
    enc_p = mc_prod_prov.compress(plan_p)
    rdma_ops = pd_prod.plan_rdma_blocks(enc_p.buffers, peer, receive_slot_id=1)
    assert len(rdma_ops) == 2  # Body + Raw-Tail (aux is 0 bytes)
    for s_addr, d_addr, nbytes in rdma_ops:
        ctypes.memmove(d_addr, s_addr, nbytes)
    lengths_p = tuple(n for _, n in enc_p.buffers)
    mc_cons_prov.decompress(mc_cons_prov.plan_chunk(1, [[0, 1]], 0, {0: 25}), lengths_p, enc_p.descriptor, synchronize=True)
    assert _cosine(p_pools["layer.0"][0][2], d_pools["layer.0"][0][0]) > 0.99
    np.testing.assert_array_equal(p_pools["layer.0"][0][5, :9], d_pools["layer.0"][0][1, :9])
    pd_prod.close()
    pd_cons.close()

    # --- Part B2: Mooncake Store Adapter (`mooncake_store`, 35 items = 3 waves + alternatives fallback) ---
    backing = _InMemoryMooncakeStore()
    store_adapter = MooncakeStoreAdapter(
        backing,
        provider=create_cpu_int4_provider(threads=2, alternatives=("passthrough",)),
        wave_slots=16,
    )
    sp_s = StateSpec.for_kv((16, 2, 64), dtype="fp16", component="v")
    keys_35 = [f"kv_page_{i}" for i in range(35)]
    vals_35 = [(rng.standard_normal((16, 2, 64)) * 0.6).astype("<f2") for _ in range(35)]
    put_res = store_adapter.put_batch(keys_35, vals_35, specs=[sp_s] * 35)
    assert all(r.ok for r in put_res)

    # Inject a legacy/fallback key written ONLY under `__mc_codec__/passthrough/`
    fallback_val = (rng.standard_normal((16, 2, 64)) * 0.6).astype("<f2")
    raw_host = create_mooncake_host_provider(preset="passthrough")
    backing.db[raw_host.storage_key("kv_page_legacy")] = raw_host.encode(fallback_val, spec=sp_s)

    all_keys = [*keys_35, "kv_page_legacy", "kv_page_missing"]
    exist_vec = store_adapter.batch_is_exist(all_keys)
    assert exist_vec == [1] * 36 + [0]

    dst_bufs: list[bytearray | None] = [bytearray(sp_s.nbytes) for _ in range(36)] + [None]
    got = store_adapter.get_batch(all_keys, dsts=dst_bufs, specs=[sp_s] * 37)
    assert len(got) == 37
    for i in range(35):
        assert got[i].ok and got[i].bytes_read == sp_s.nbytes
        rec_i = np.frombuffer(dst_bufs[i], dtype="<f2").reshape(sp_s.shape)  # type: ignore[arg-type]
        assert _cosine(vals_35[i], rec_i) > 0.99
    # Legacy fallback key must reconstruct lossless
    np.testing.assert_array_equal(
        fallback_val,
        np.frombuffer(dst_bufs[35], dtype="<f2").reshape(sp_s.shape),  # type: ignore[arg-type]
    )
    assert got[36].ok and got[36].data is None and got[36].bytes_read == 0
    store_adapter.close()

    # --- Part B3: vLLM KV Connector v1 ChunkIO Adapter (`vllm_connector`) ---
    vllm_io = VLLMChunkIOAdapter.from_extra_config(
        {"compression": {"enabled": True, "preset": "kvserve-cpu-int4-g64", "slot_count": 2, "chunk_tokens": 64}}
    )
    assert vllm_io is not None
    reqs = vllm_io.resource_requirements({"layer.0": object()})
    assert reqs.reserved_bytes > 0 and reqs.slot_count == 2
    v_src = {"layer.0": ((rng.standard_normal((4, 16, 2, 64))).astype("<f2"), (rng.standard_normal((4, 16, 2, 64))).astype("<f2"))}
    v_dst = {"layer.0": (np.zeros((4, 16, 2, 64), dtype="<f2"), np.zeros((4, 16, 2, 64), dtype="<f2"))}

    vllm_enc = VLLMChunkIOAdapter(preset="kvserve-cpu-int4-g64", slot_count=2, chunk_tokens=64).bind_kv_caches(v_src, is_producer=True)
    vllm_dec = VLLMChunkIOAdapter(preset="kvserve-cpu-int4-g64", slot_count=2, chunk_tokens=64).bind_kv_caches(v_dst, is_producer=False)
    v_plan_e = vllm_enc.plan(0, [[1, 3]], 1, {0: 32})
    v_chunk = vllm_enc.compress(v_plan_e)
    v_lens = _copy_rdma_spans(v_chunk.buffers, vllm_dec.slot_buffers(0))
    v_ev = vllm_dec.decompress(vllm_dec.plan(0, [[0, 2]], 1, {0: 32}), v_lens, v_chunk.descriptor)
    v_ev.synchronize()
    assert _cosine(v_src["layer.0"][1][1], v_dst["layer.0"][1][0]) > 0.99
    assert _cosine(v_src["layer.0"][1][3], v_dst["layer.0"][1][2]) > 0.99
    vllm_io.shutdown()
    vllm_enc.shutdown()
    vllm_dec.shutdown()

    # --- Part B4: SGLang Disaggregated P/D Adapter (`sglang_disagg`) ---
    enabled_cfg = tmp_path / "sglang_on.json"
    enabled_cfg.write_text(
        json.dumps({"enable-compression-pipeline": True, "preset": "kvserve-cpu-int4-g64", "slot_count": 2, "logical_blocks_per_chunk": 64}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SGLANG_KVSERVE_CONFIG", str(enabled_cfg))
    sg_prefill = SGLangDisaggAdapter.from_env(mode="prefill", page_size=16)
    sg_decode = SGLangDisaggAdapter.from_env(mode="decode", page_size=16)
    assert sg_prefill is not None and sg_decode is not None

    sg_k_src = [(rng.standard_normal((4, 16, 2, 64))).astype("<f2")]
    sg_v_src = [(rng.standard_normal((4, 16, 2, 64))).astype("<f2")]
    sg_k_dst = [np.zeros((4, 16, 2, 64), dtype="<f2")]
    sg_v_dst = [np.zeros((4, 16, 2, 64), dtype="<f2")]
    sg_prefill.bind_pools(sg_k_src, sg_v_src)
    sg_decode.bind_pools(sg_k_dst, sg_v_dst)

    sg_peer = sg_prefill.negotiate_peer(sg_decode.registration())
    assert sg_peer.page_size == 16
    sg_enc = sg_prefill.encode_chunk(0, [2, 3], 0, 21)
    sg_lens = _copy_rdma_spans(sg_enc.buffers, sg_decode.provider.slot_buffers(0))
    sg_decode.restore_chunk(0, [0, 1], 0, 21, sg_lens, sg_enc.descriptor)
    assert _cosine(sg_k_src[0][2], sg_k_dst[0][0]) > 0.99
    np.testing.assert_array_equal(sg_k_src[0][3, :5], sg_k_dst[0][1, :5])
    sg_prefill.close()
    sg_decode.close()

    # --- Part B5: SGLang HiCache Tiered Storage Adapter (`sglang_hicache` KV + Mamba Linear State) ---
    hicache = SGLangHiCacheAdapter(
        kv_preset="kvserve-cpu-int4-g64",
        linear_state_preset="linear-state-lowrank",
    )
    hicache.register_mem_pool_host("dummy_kv_pool")
    hicache.register_mem_host_pool_v2("dummy_mamba_pool", "mamba")

    kv_specs = [StateSpec.for_kv((16, 2, 64), dtype="fp16", component="k") for _ in range(3)]
    kv_pages = [(rng.standard_normal((16, 2, 64)) * 0.5).astype("<f2") for _ in range(3)]
    p_keys = ["h0", "h1", "h2"]
    assert hicache.batch_set(p_keys, kv_pages, pool_name="kv", specs=kv_specs)

    # Store trailing Mamba/Linear recurrent state ONLY at prefix page "h1" (simulating checkpointed recurrent state)
    u_m = rng.standard_normal((4, 64, 12)).astype(np.float32) * 0.4
    v_m = rng.standard_normal((4, 12, 64)).astype(np.float32) * 0.4
    mamba_state = np.matmul(u_m, v_m).astype("<f4")
    sp_mamba = StateSpec.for_linear_state(4, 64, 64, dtype="fp32")
    assert hicache.set("h1", mamba_state, pool_name="mamba", spec=sp_mamba)

    # `batch_exists_v2` with TRAILING_PAGES must clamp usable hit length from 3 KV hits down to 2 (where h1 has mamba state)!
    transfer_req = [SimpleNamespace(name="mamba", hit_policy="trailing_pages", keys=["h1"])]
    hit_res = hicache.batch_exists_v2(p_keys, pool_transfers=transfer_req)
    assert hit_res.kv_hit_pages == 2
    assert hit_res.extra_pool_hit_pages["mamba"] == 2

    kv_targets = [bytearray(kv_specs[0].nbytes) for _ in range(2)]
    assert hicache.batch_get(["h0", "h1"], kv_targets, pool_name="kv", specs=kv_specs[:2]) == [True, True]
    assert _cosine(kv_pages[0], np.frombuffer(kv_targets[0], dtype="<f2").reshape(16, 2, 64)) > 0.99

    mamba_target = bytearray(sp_mamba.nbytes)
    hicache.get("h1", target_location=mamba_target, pool_name="mamba", spec=sp_mamba)
    rec_mamba = np.frombuffer(mamba_target, dtype="<f4").reshape(4, 64, 64)
    assert _cosine(mamba_state, rec_mamba) > 0.99
    hicache.clear()
    hicache.close()


# ==============================================================================
# 8. HybridLayerRouter Layer-Wise Dispatch (Full-Attention KV vs. Linear State)
# ==============================================================================


def test_hybrid_layer_router_dispatch_and_roundtrip() -> None:
    assert len(list_codecs()) >= 9

    router = HybridLayerRouter(
        full_kv_codec="kvserve-cpu-int4-g64",
        linear_state_codec="linear-state-lowrank",
        full_attention_layers={3, 7, 11},
        layer_overrides={0: "fp8-e4m3-pack"},
    )

    rng = np.random.default_rng(808)

    # Layer 0 -> Explicit override (`fp8-e4m3-pack`)
    kv0 = (rng.standard_normal((32, 4, 64)) * 0.5).astype("<f2")
    sp0 = StateSpec(state_kind="contiguous_kv", dtype="fp16", shape=kv0.shape, component="k", layer_id=0)
    f0 = router.encode(kv0, sp0)
    assert FrameHeader.from_bytes(f0).codec_id_tag == codec_tag("fp8-e4m3-pack")
    rec0 = np.frombuffer(router.decode(f0, sp0), dtype="<f2").reshape(kv0.shape)
    assert _cosine(kv0, rec0) > 0.999

    # Layer 3 -> Full-Attention KV layer (`kvserve-cpu-int4-g64`)
    kv3 = (rng.standard_normal((64, 4, 64)) * 0.5).astype("<f2")
    sp3 = StateSpec(state_kind="contiguous_kv", dtype="fp16", shape=kv3.shape, component="v", layer_id=3)
    f3 = router.encode(kv3, sp3)
    assert FrameHeader.from_bytes(f3).codec_id_tag == codec_tag("kvserve-cpu-int4-g64")
    rec3 = np.frombuffer(router.decode(f3, sp3), dtype="<f2").reshape(kv3.shape)
    assert _cosine(kv3, rec3) > 0.99

    # Layer 5 -> Hybrid GDN / Mamba2 Recurrent Linear State ($S \in \mathbb{R}^{8 \times 64 \times 64}$)
    u5 = rng.standard_normal((8, 64, 16)).astype(np.float32) * 0.3
    v5 = rng.standard_normal((8, 16, 64)).astype(np.float32) * 0.3
    s5 = (np.matmul(u5, v5) + rng.standard_normal((8, 64, 64)).astype(np.float32) * 0.01).astype("<f4")
    sp5 = StateSpec.for_linear_state(8, 64, 64, dtype="fp32", layer_id=5)
    f5 = router.encode(s5, sp5)
    assert FrameHeader.from_bytes(f5).codec_id_tag == codec_tag("linear-state-lowrank")
    assert (len(s5.tobytes()) / len(f5)) > 2.5
    rec5 = np.frombuffer(router.decode(f5, sp5), dtype="<f4").reshape(s5.shape)
    assert _cosine(s5, rec5) > 0.99


# ==============================================================================
# 9. System-Boundary Adversarial PR Review Regressions (`review-pr` Counterexamples)
# ==============================================================================


def test_pr_review_adversarial_boundary_regressions() -> None:
    from kvserve.core.errors import UnsupportedCapabilityError
    import examples.custom_codec_plugin  # registers asym-int3-g32

    rng = np.random.default_rng(909)

    # (1) Spec-free self-contained Hadamard decode when encoded with non-zero `layer_id`
    for preset in ("kvserve-gpu-3stage", "hadamard-int4-g64", "linear-state-int4-g64"):
        codec = load_codec(preset)
        if preset == "linear-state-int4-g64":
            src = (rng.standard_normal((4, 64, 64)) * 0.5).astype("<f4")
            sp = StateSpec.for_linear_state(4, 64, 64, dtype="fp32", layer_id=19)
            dt = "<f4"
        else:
            src = (rng.standard_normal((32, 4, 64)) * 0.5).astype("<f2")
            sp = StateSpec(
                state_kind="contiguous_kv",
                dtype="fp16",
                shape=src.shape,
                component="k",
                layer_id=19,
            )
            dt = "<f2"
        frame = codec.encode(src, spec=sp)
        # Decode WITHOUT passing `spec` (must reconstruct purely from 64B MCKVHDR1!)
        raw_dec = codec.decode(frame)
        rec = np.frombuffer(raw_dec, dtype=dt).reshape(src.shape)
        assert _cosine(src, rec) > 0.99, f"{preset} failed spec-free self-contained decode for layer_id=19"

    # (2) Explicit StateSpec byte-length mismatch & crafted header shape-product mismatch
    c_had = load_codec("hadamard-int4-g64")
    explicit_sp = StateSpec.for_kv((32, 4, 64), dtype="fp16", component="k")
    wrong_bytes = bytearray(16 * 4 * 64 * 2)  # Half the bytes declared in explicit_sp
    with pytest.raises(FormatMismatchError):
        c_had.encode(wrong_bytes, spec=explicit_sp)

    # Crafted header with valid header CRC32 where prod(dims) != element_count
    bad_shape_hdr = FrameHeader(
        codec_id_tag=codec_tag("passthrough"),
        dtype="fp16",
        flags=0,
        element_count=128,
        payload_bytes=256,
        shape=(8, 8, 8),  # 512 != 128
    ).to_bytes()
    with pytest.raises(FormatMismatchError):
        FrameHeader.from_bytes(bad_shape_hdr)

    # (3) C++17 SIMD G64-O1 corrupted group metadata rejection (when validate_crc=False)
    prov_nocrc = HostCodecProvider("kvserve-cpu-int4-g64", validate_crc=False)
    odd_src = (rng.standard_normal((73,)) * 0.8).astype("<f2")  # Group 0: 64 elems, Group 1: 9 tail elems
    odd_sp = StateSpec.for_kv((73,), dtype="fp16", component="v")
    valid_frm = bytearray(prov_nocrc.encode(odd_src, spec=odd_sp))
    # Corrupt tail group's `out_idx` (last byte of frame) to 55 >= 9 tail elements
    valid_frm[-1] = 55
    with pytest.raises(FormatMismatchError):
        prov_nocrc.decode(bytes(valid_frm), spec=odd_sp)

    batch_out = [bytearray(odd_src.nbytes), bytearray(odd_src.nbytes)]
    good_frm = prov_nocrc.encode(odd_src, spec=odd_sp)
    b_res = prov_nocrc.decode_into_batch([good_frm, bytes(valid_frm)], batch_out, specs=[odd_sp, odd_sp])
    assert b_res[0][0] is True and b_res[1][0] is False and isinstance(b_res[1][2], FormatMismatchError)

    # (4) Cross-layout HND [B, H, P, D] sender -> NHD [B, P, H, D] receiver over PagedKVCodecProvider + Raw-Tail
    # HND pool: (8 blocks, 4 heads, 16 page_size, 64 head_dim)
    logical_pages = (rng.standard_normal((8, 16, 4, 64)) * 0.6).astype("<f2")
    hnd_k = np.ascontiguousarray(np.swapaxes(logical_pages, 1, 2))  # (8, 4, 16, 64)
    hnd_v = np.ascontiguousarray(np.swapaxes(logical_pages * 0.5, 1, 2))
    nhd_dst_k = np.full((8, 16, 4, 64), -99.0, dtype="<f2")
    nhd_dst_v = np.full((8, 16, 4, 64), -99.0, dtype="<f2")

    with (
        PagedKVCodecProvider(preset="kvserve-cpu-int4-g64", slot_count=2, page_size=16, layout="auto", l_pd_min_tokens=16) as p_hnd,
        PagedKVCodecProvider(preset="kvserve-cpu-int4-g64", slot_count=2, page_size=16, layout="NHD", l_pd_min_tokens=16) as p_nhd,
    ):
        p_hnd.bind_kv_caches({"layer.0": (hnd_k, hnd_v)}, execution="encode")
        p_nhd.bind_kv_caches({"layer.0": (nhd_dst_k, nhd_dst_v)}, execution="decode")
        assert p_hnd._layout == "HND" and p_nhd._layout == "NHD"
        assert p_hnd.wire_profile == p_nhd.wire_profile

        # Reject multi-group blocks explicitly rather than silently dropping group 1
        with pytest.raises(UnsupportedCapabilityError):
            p_hnd.compress(p_hnd.plan_chunk(0, [[1], [2]], 0, {0: 16, 1: 16}))

        enc_hnd = p_hnd.compress(p_hnd.plan_chunk(0, [[3, 6]], 0, {0: 21}))
        lens_hnd = _copy_rdma_spans(enc_hnd.buffers, p_nhd.slot_buffers(0))
        p_nhd.decompress(p_nhd.plan_chunk(0, [[1, 2]], 0, {0: 21}), lens_hnd, enc_hnd.descriptor, synchronize=True)
        assert _cosine(logical_pages[3], nhd_dst_k[1]) > 0.99
        np.testing.assert_array_equal(logical_pages[6, :5], nhd_dst_k[2, :5])
        assert np.all(nhd_dst_k[2, 5:] == np.float16(-99.0))

    # (5) MooncakeStoreAdapter multi-wave readonly destination fault isolation & context-manager cleanup
    store_db = _InMemoryMooncakeStore()
    with MooncakeStoreAdapter(store_db, wave_slots=8) as mcs:
        sp_m = StateSpec.for_kv((8, 2, 64), dtype="fp16", component="k")
        m_keys = [f"k_{i}" for i in range(20)]
        m_vals = [(rng.standard_normal((8, 2, 64)) * 0.4).astype("<f2") for _ in range(20)]
        assert all(r.ok for r in mcs.put_batch(m_keys, m_vals, specs=[sp_m] * 20))
        m_dsts: list[object] = [bytearray(sp_m.nbytes) for _ in range(20)]
        m_dsts[9] = bytes(sp_m.nbytes)  # Read-only bytes in wave 1 -> must fail item 9 ONLY!
        m_got = mcs.get_batch(m_keys, dsts=m_dsts, specs=[sp_m] * 20)
        assert not m_got[9].ok and m_got[9].error is not None
        assert all(m_got[i].ok and m_got[i].bytes_read == sp_m.nbytes for i in range(20) if i != 9)
    assert mcs._io_pool is None

    # (6) Reference custom plugin trailing-byte & max_output contract checks
    c_plug = load_codec("asym-int3-g32")
    p_frm = c_plug.encode(odd_src, spec=odd_sp)
    with pytest.raises(FormatMismatchError):
        c_plug.decode(p_frm + b"\x00", spec=odd_sp)
    with pytest.raises(CapacityExceededError):
        c_plug.decode(p_frm, max_output=16, spec=odd_sp)

    # (7) Pre-allocation frame-length & CRC guard against inflated `element_count` OOM in `decode()`
    oom_hdr = FrameHeader(
        codec_id_tag=codec_tag("kvserve-cpu-int4-g64"),
        dtype="fp32",
        flags=FLAG_CRC32_PRESENT,
        element_count=1 << 36,  # 256 GiB if allocated before checking frame length/CRC!
        payload_bytes=1 << 30,
        shape=(),
        payload_crc32=0xDEADBEEF,
    ).to_bytes()
    short_untrusted_frame = oom_hdr + b"\x01\x02\x03\x04"
    with pytest.raises(FormatMismatchError):
        HostCodecProvider("kvserve-cpu-int4-g64").decode(short_untrusted_frame)
    with pytest.raises(FormatMismatchError):
        load_codec("kvserve-cpu-int4-g64").decode(short_untrusted_frame)
