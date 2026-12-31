"""KVServe v0.3 Systems Hardening & Release Closure Verification Suite (T1–T6).

Covers:
- T1: Native C++17 2D strided Channel-Major G64-O1 (zero Python transpose/padding glue),
      cross-ISA bit-exactness, auto raw-passthrough on short sequences, and Qwen2.5 high
      `k_proj.bias` (`80.0–172.0`) sweep across `T in {1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 409, 1463}`.
- T2: Multi-Layer Fused Dispatch (`encode_layers_batch` / `decode_layers_batch`) across 56–160 layer tensors
      and all 5 upstream thin adapters.
- T3: Python GIL release non-blocking `asyncio` event-loop heartbeat concurrency & `PinnedRingBufferPool` reuse.
- T4: Compress-Once, Tier-Through (`MCKVHDR1` zero-recompress passthrough across Paged <-> Store/HiCache <-> Restore).
- T5: Zero-arg `kvserve doctor` (<15s) & `kvserve init-plugin` -> `kvserve verify-codec` out-of-the-box closure.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

import kvserve
from kvserve.adapters.mooncake_pd import MooncakePDAdapter
from kvserve.adapters.mooncake_store import MooncakeStoreAdapter
from kvserve.adapters.sglang_disagg import SGLangDisaggAdapter
from kvserve.adapters.sglang_hicache import SGLangHiCacheAdapter
from kvserve.adapters.vllm_connector import VLLMChunkIOAdapter
from kvserve.backends.cpu_simd import supported_isas
import kvserve.core.pipeline as pipeline_mod
from kvserve.core.errors import FormatMismatchError
from kvserve.core.header import (
    FLAG_AXIS_TRANSPOSED,
    FLAG_RAW_PASSTHROUGH,
    FRAME_HEADER_BYTES,
    FrameHeader,
)
from kvserve.core.spec import StateSpec
from kvserve.providers import HostCodecProvider, PagedKVCodecProvider, PinnedRingBufferPool


REQUIRED_T_SWEEP = (1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 409, 1463)


def _fp32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = x.astype(np.float32).view(np.uint32)
    return (((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16))


def _bf16_u16_to_fp32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return 1.0 if denom < 1e-15 else float(np.dot(af, bf) / denom)


def _softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def test_t1_python_transpose_glue_removed() -> None:
    """Confirm Python-level transpose and 3-point median padding glue are completely removed."""
    assert not hasattr(pipeline_mod, "_transpose_raw_words")
    assert not hasattr(pipeline_mod, "_untranspose_raw_words_into")
    assert not hasattr(pipeline_mod, "_channel_padded_elems")


@pytest.mark.parametrize("shape", [(7, 32, 128), (2, 7, 32, 128)])
def test_t1_explicit_nhd_shorter_than_head_count(shape: tuple[int, ...]) -> None:
    provider = HostCodecProvider("kvserve-cpu-int4-g64", key_channel_major=True)
    sp = StateSpec.for_kv(shape, layout="NHD", dtype="bf16", component="k")
    x = _fp32_to_bf16_u16(np.random.default_rng(7).standard_normal(shape))
    frame = provider.encode(x, spec=sp)
    assert FrameHeader.from_bytes(frame).flags & FLAG_RAW_PASSTHROUGH
    assert provider.decode(frame) == x.tobytes()
    assert provider.encode_batch([x], specs=[sp]) == [frame]


@pytest.mark.parametrize("seq_len", REQUIRED_T_SWEEP)
@pytest.mark.parametrize("layout", ["NHD", "HND"])
def test_t1_native_strided_qwen_high_bias_sweep_and_isa_bit_exact(
    seq_len: int,
    layout: str,
) -> None:
    """Sweep all 12 required T lengths under Qwen2.5-scale channel biases (80–172) & verify 4-ISA parity."""
    rng = np.random.default_rng(1000 + seq_len)
    num_heads, head_dim = 4, 128

    # Inject realistic Qwen2.5 k_proj.bias (12 extreme bias channels ranging 80.0..172.0)
    bias = np.zeros((num_heads, head_dim), dtype=np.float32)
    hot_dims = [0, 3, 11, 19, 27, 45, 63, 64, 79, 95, 112, 127]
    hot_vals = np.linspace(80.0, 172.0, num=len(hot_dims), dtype=np.float32)
    for d_idx, val in zip(hot_dims, hot_vals):
        bias[:, d_idx] = (-val) if (d_idx % 2 == 1) else val

    if layout == "NHD":
        k_f32 = rng.standard_normal((seq_len, num_heads, head_dim)).astype(np.float32) * 0.8 + bias[None, :, :]
        v_f32 = rng.standard_normal((seq_len, num_heads, head_dim)).astype(np.float32) * 0.6
    else:
        k_f32 = rng.standard_normal((num_heads, seq_len, head_dim)).astype(np.float32) * 0.8 + bias[:, None, :]
        v_f32 = rng.standard_normal((num_heads, seq_len, head_dim)).astype(np.float32) * 0.6

    k_u16 = _fp32_to_bf16_u16(k_f32)
    v_u16 = _fp32_to_bf16_u16(v_f32)
    k_ref = _bf16_u16_to_fp32(k_u16)
    v_ref = _bf16_u16_to_fp32(v_u16)

    sp_k = StateSpec.for_kv(k_u16.shape, dtype="bf16", component="k", layout=layout)  # type: ignore[arg-type]
    sp_v = StateSpec.for_kv(v_u16.shape, dtype="bf16", component="v", layout=layout)  # type: ignore[arg-type]

    isas = supported_isas()
    ref_frame_k: bytes | None = None
    ref_rec_k: bytes | None = None
    for isa_name in isas:
        prov = HostCodecProvider("kvserve-cpu-int4-g64", threads=4, isa=isa_name, key_channel_major=True)
        fk = prov.encode(k_u16, spec=sp_k)
        rk = prov.decode(fk, spec=sp_k)
        if ref_frame_k is None:
            ref_frame_k = fk
            ref_rec_k = rk
        else:
            assert fk == ref_frame_k, f"Encode frame bit-mismatch between {isas[0]} and {isa_name} at T={seq_len}"
            assert rk == ref_rec_k, f"Decoded bytes bit-mismatch between {isas[0]} and {isa_name} at T={seq_len}"

    assert ref_frame_k is not None and ref_rec_k is not None
    hdr_k = FrameHeader.from_bytes(ref_frame_k)
    rec_k_u16 = np.frombuffer(ref_rec_k, dtype=np.uint16).reshape(k_u16.shape)
    rec_k_f32 = _bf16_u16_to_fp32(rec_k_u16)

    if seq_len <= 9:
        # Short sequence yields no compression gain -> automatic raw-passthrough
        assert bool(hdr_k.flags & FLAG_RAW_PASSTHROUGH)
        assert len(ref_frame_k) == FRAME_HEADER_BYTES + k_u16.nbytes
        assert np.array_equal(rec_k_u16, k_u16)
    else:
        assert bool(hdr_k.flags & FLAG_AXIS_TRANSPOSED)
        assert len(ref_frame_k) < FRAME_HEADER_BYTES + k_u16.nbytes
        assert _cosine(k_ref, rec_k_f32) > 0.9999

    # Also verify end-to-end GQA attention output cosine (>0.995 across all T)
    prov_auto = HostCodecProvider("kvserve-cpu-int4-g64", threads=4, key_channel_major=True)
    fv = prov_auto.encode(v_u16, spec=sp_v)
    rec_v_f32 = _bf16_u16_to_fp32(np.frombuffer(prov_auto.decode(fv, spec=sp_v), dtype=np.uint16).reshape(v_u16.shape))

    k_hnd_ref = np.swapaxes(k_ref, 0, 1) if layout == "NHD" else k_ref
    v_hnd_ref = np.swapaxes(v_ref, 0, 1) if layout == "NHD" else v_ref
    k_hnd_rec = np.swapaxes(rec_k_f32, 0, 1) if layout == "NHD" else rec_k_f32
    v_hnd_rec = np.swapaxes(rec_v_f32, 0, 1) if layout == "NHD" else rec_v_f32

    q_hnd = rng.standard_normal((num_heads, 4, head_dim)).astype(np.float32) * 0.7
    attn_ref = np.matmul(_softmax(np.matmul(q_hnd, np.swapaxes(k_hnd_ref, -1, -2)) / (head_dim**0.5)), v_hnd_ref)
    attn_rec = np.matmul(_softmax(np.matmul(q_hnd, np.swapaxes(k_hnd_rec, -1, -2)) / (head_dim**0.5)), v_hnd_rec)
    attn_cos = _cosine(attn_ref, attn_rec)
    assert attn_cos > 0.995, f"Attention output cosine {attn_cos:.6f} < 0.995 at T={seq_len}, layout={layout}"


def test_t2_multi_layer_fused_dispatch_parity_80_layers() -> None:
    """Verify 160-tensor (80-layer K+V) fused batch dispatch matches single-tensor encode/decode bit-for-bit."""
    rng = np.random.default_rng(2026)
    num_layers = 80
    seq_len = 333  # Unaligned sequence length exercising per-channel tail + fused wave
    tensors: list[np.ndarray] = []
    specs: list[StateSpec] = []
    for layer_idx in range(num_layers):
        k = _fp32_to_bf16_u16(rng.standard_normal((seq_len, 4, 128)).astype(np.float32) + 60.0)
        v = _fp32_to_bf16_u16(rng.standard_normal((seq_len, 4, 128)).astype(np.float32) * 0.5)
        tensors.extend((k, v))
        specs.append(StateSpec.for_kv((seq_len, 4, 128), dtype="bf16", component="k", layout="NHD"))
        specs.append(StateSpec.for_kv((seq_len, 4, 128), dtype="bf16", component="v", layout="NHD"))

    prov = HostCodecProvider("kvserve-cpu-int4-g64", threads=8, key_channel_major=True, validate_crc=True)
    fused_frames = prov.encode_layers_batch(tensors, specs=specs)
    assert isinstance(fused_frames, list) and len(fused_frames) == 160
    single_frames = [prov.encode(t, spec=sp) for t, sp in zip(tensors, specs)]
    assert fused_frames == single_frames

    dsts_fused = [bytearray(t.nbytes) for t in tensors]
    dsts_single = [bytearray(t.nbytes) for t in tensors]
    res_fused = prov.decode_layers_batch(fused_frames, dsts_fused, specs=specs)
    assert all(ok and nb == tensors[i].nbytes for i, (ok, nb, _) in enumerate(res_fused))
    for i, (frm, sp) in enumerate(zip(single_frames, specs)):
        prov.decode_into(frm, dsts_single[i], spec=sp)
    assert dsts_fused == dsts_single

    # Verify SGLangHiCacheAdapter & MooncakeStoreAdapter batch paths
    hi = SGLangHiCacheAdapter(threads=4, key_channel_major=True)
    keys = [f"p0/L{i // 2}/{'k' if i % 2 == 0 else 'v'}" for i in range(32)]
    assert hi.batch_set(keys, tensors[:32], specs=specs[:32])
    out_hi = [bytearray(t.nbytes) for t in tensors[:32]]
    assert all(hi.batch_get(keys, out_hi, specs=specs[:32]))
    assert out_hi == dsts_fused[:32]


def test_t3_gil_release_non_blocking_asyncio_heartbeat() -> None:
    """Confirm C++17 SIMD batch waves release the Python GIL so asyncio heartbeats keep ticking."""
    rng = np.random.default_rng(77)
    tensors = [
        _fp32_to_bf16_u16(rng.standard_normal((512, 4, 128)).astype(np.float32))
        for _ in range(64)
    ]
    specs = [
        StateSpec.for_kv((512, 4, 128), dtype="bf16", component=("k" if i % 2 == 0 else "v"), layout="NHD")
        for i in range(64)
    ]
    prov = HostCodecProvider("kvserve-cpu-int4-g64", threads=4, key_channel_major=True, validate_crc=True)
    dsts_a = [bytearray(t.nbytes) for t in tensors]
    dsts_b = [bytearray(t.nbytes) for t in tensors]

    def _heavy_cpp_worker(dsts: list[bytearray]) -> int:
        total = 0
        for _ in range(12):
            frames = prov.encode_layers_batch(tensors, specs=specs)
            res = prov.decode_layers_batch(frames, dsts, specs=specs)  # type: ignore[arg-type]
            total += sum(nb for _, nb, _ in res)
        return total

    async def _run() -> tuple[int, float]:
        ticks = 0
        max_gap = 0.0
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = loop.run_in_executor(pool, _heavy_cpp_worker, dsts_a)
            f2 = loop.run_in_executor(pool, _heavy_cpp_worker, dsts_b)
            last = time.perf_counter()
            while not (f1.done() and f2.done()):
                await asyncio.sleep(0.002)
                now = time.perf_counter()
                max_gap = max(max_gap, now - last)
                last = now
                ticks += 1
            b1, b2 = await asyncio.gather(f1, f2)
            assert b1 > 0 and b2 == b1
        return ticks, max_gap

    ticks, max_gap = asyncio.run(_run())
    assert ticks >= 3, f"Expected asyncio heartbeat to tick concurrently during C++ SIMD waves, got {ticks} ticks"
    assert max_gap < 0.25, f"Asyncio event loop stalled for {max_gap:.3f}s (GIL leak suspected)"


def test_t3_pinned_ring_buffer_pool_zero_realloc_reuse() -> None:
    """Confirm `PinnedRingBufferPool` recycles fixed slots with zero hot-path dynamic allocations."""
    pool = PinnedRingBufferPool(65536, ring_size=4, prefer_cuda_pinned=True)
    initial_allocs = pool.alloc_count
    assert initial_allocs == 4
    seen_addrs: set[int] = set()
    for step in range(24):
        with pool.checkout(4096) as slot:
            mv = slot.view(16)
            mv[0] = step & 0xFF
            seen_addrs.add(slot.addr)
    assert pool.alloc_count == initial_allocs == 4
    assert pool.reuse_count == 24
    assert len(seen_addrs) == 4


def test_t4_compress_once_tier_through_paged_to_store_and_hicache() -> None:
    """Verify Compress-Once, Tier-Through (`PagedKV` -> `MooncakeStore` / `HiCache` -> target restore) with 0 re-encode."""
    rng = np.random.default_rng(909)
    # 2-layer paged KV pool: 8 blocks, page_size=16, 4 heads, 128 head_dim (NHD)
    src_pools = {
        "layer.0": (
            _fp32_to_bf16_u16(rng.standard_normal((8, 16, 4, 128)).astype(np.float32) + 50.0),
            _fp32_to_bf16_u16(rng.standard_normal((8, 16, 4, 128)).astype(np.float32) * 0.4),
        ),
        "layer.1": (
            _fp32_to_bf16_u16(rng.standard_normal((8, 16, 4, 128)).astype(np.float32) - 40.0),
            _fp32_to_bf16_u16(rng.standard_normal((8, 16, 4, 128)).astype(np.float32) * 0.4),
        ),
    }
    dst_pools = {
        lname: (np.zeros_like(kp), np.zeros_like(vp))
        for lname, (kp, vp) in src_pools.items()
    }

    class _MemStore:
        def __init__(self) -> None:
            self.db: dict[str, bytes] = {}

        def put_batch(self, ks: list[str], vs: list[bytes]) -> list[int]:
            for k, v in zip(ks, vs, strict=True):
                self.db[k] = bytes(v)
            return [0] * len(ks)

        def get_batch(self, ks: list[str]) -> list[bytes | None]:
            return [self.db.get(k) for k in ks]

        def batch_is_exist(self, ks: list[str]) -> list[int]:
            return [1 if k in self.db else 0 for k in ks]

    mem = _MemStore()
    # Store uses `kvserve-cpu-int4-g64`, while incoming Paged chunk was compressed with `kvserve-gpu-3stage`!
    store_adapter = MooncakeStoreAdapter(mem, HostCodecProvider("kvserve-cpu-int4-g64", threads=2))
    hicache = SGLangHiCacheAdapter(kv_preset="kvserve-cpu-int4-g64", threads=2)

    with (
        PagedKVCodecProvider(preset="kvserve-gpu-3stage", slot_count=2, chunk_tokens=64, l_pd_min_tokens=16) as producer,
        PagedKVCodecProvider(preset="kvserve-gpu-3stage", slot_count=2, chunk_tokens=64, l_pd_min_tokens=16) as consumer,
    ):
        producer.bind_kv_caches(src_pools)
        consumer.bind_kv_caches(dst_pools)

        # Test both aligned chunk (64 tok) and Raw-Tail envelope chunk (53 tok)!
        for valid_tok in (64, 53):
            pl_k = producer.plan_chunk(0, [[0, 1, 2, 3]], 0, {0: valid_tok})
            pl_v = producer.plan_chunk(1, [[0, 1, 2, 3]], 1, {0: valid_tok})
            rk, rv = producer.encode_layers_batch([pl_k, pl_v], synchronize=True)
            tier_fk = producer.export_tier_frame(pl_k, rk)
            tier_fv = producer.export_tier_frame(pl_v, rv)

            keys = [f"tier/tok{valid_tok}/K", f"tier/tok{valid_tok}/V"]
            put_res = store_adapter.put_preencoded(keys, [tier_fk, tier_fv])
            assert all(r.ok for r in put_res)
            # Verify stored under `__mc_codec__/kvserve-gpu-3stage/...` with zero byte alteration!
            expected_pk = "__mc_codec__/kvserve-gpu-3stage/" + keys[0]
            assert expected_pk in mem.db
            assert mem.db[expected_pk] == tier_fk
            assert store_adapter.batch_is_exist(keys) == [1, 1]

            # Also verify SGLangHiCacheAdapter zero-recompress tier-through
            assert hicache.batch_put_preencoded(keys, [tier_fk, tier_fv])
            assert hicache.exists(keys[0]) and hicache.get_raw(keys[0]) == tier_fk

            # Fetch raw opaque frames and restore directly into target PagedKVCodecProvider
            raw_k, raw_v = store_adapter.get_raw_batch(keys)
            assert raw_k == tier_fk and raw_v == tier_fv
            consumer.import_tier_frame(pl_k, raw_k, synchronize=True)
            consumer.import_tier_frame(pl_v, raw_v, synchronize=True)

            # Verify high-fidelity restoration on valid tokens
            k0_src = _bf16_u16_to_fp32(src_pools["layer.0"][0][:4]).reshape(-1, 4, 128)[:valid_tok]
            k0_dst = _bf16_u16_to_fp32(dst_pools["layer.0"][0][:4]).reshape(-1, 4, 128)[:valid_tok]
            assert _cosine(k0_src, k0_dst) > 0.992


def test_t2_paged_pd_adapters_fused_batch() -> None:
    """Check vLLM batch equivalence and the original K cosine gate."""
    rng = np.random.default_rng(314)
    src = {"layer.0": (_fp32_to_bf16_u16(rng.standard_normal((4, 16, 4, 128)).astype(np.float32)),
                       _fp32_to_bf16_u16(rng.standard_normal((4, 16, 4, 128)).astype(np.float32)))}
    dst = {"layer.0": (np.zeros_like(src["layer.0"][0]), np.zeros_like(src["layer.0"][1]))}

    with VLLMChunkIOAdapter(preset="kvserve-cpu-int4-g64", slot_count=2, chunk_tokens=64, l_pd_min_tokens=16) as vllm_src, \
         VLLMChunkIOAdapter(preset="kvserve-cpu-int4-g64", slot_count=2, chunk_tokens=64, l_pd_min_tokens=16) as vllm_dst:
        vllm_src.bind_kv_caches(src, is_producer=True)
        vllm_dst.bind_kv_caches(dst, is_producer=False)
        pk = vllm_src.plan(0, [[0, 1, 2, 3]], 0, {0: 64})
        pv = vllm_src.plan(1, [[0, 1, 2, 3]], 1, {0: 64})
        ck, cv = vllm_src.compress_batch([pk, pv])
        # Simulate RDMA copy between slots
        for sid, chunk in ((0, ck), (1, cv)):
            s_buf = vllm_src.provider._portable_slots[sid]
            d_buf = vllm_dst.provider._portable_slots[sid]
            d_buf.write_codec(s_buf.read_codec(chunk.buffers[0][1]))
        vllm_dst.decompress_batch(
            [pk, pv],
            [tuple(n for _, n in ck.buffers), tuple(n for _, n in cv.buffers)],
            [ck.descriptor, cv.descriptor],
            synchronize=True,
        )
        # The adapter must preserve the codec's reconstruction, independently
        # of the absolute quality gate below.
        for part, role in enumerate(("k", "v")):
            host = HostCodecProvider("kvserve-cpu-int4-g64")
            sp = StateSpec.for_kv((64, 4, 128), dtype="bf16", component=role, paged=True)
            raw = src["layer.0"][part].reshape(sp.shape)
            assert host.decode(host.encode(raw, spec=sp), spec=sp) == dst["layer.0"][part].tobytes()
        assert _cosine(_bf16_u16_to_fp32(src["layer.0"][0]), _bf16_u16_to_fp32(dst["layer.0"][0])) > 0.998


def test_t2_sglang_and_mooncake_batch() -> None:
    rng = np.random.default_rng(314)
    src = {"layer.0": tuple(_fp32_to_bf16_u16(rng.standard_normal((4, 16, 4, 128))) for _ in range(2))}
    with SGLangDisaggAdapter(preset="kvserve-cpu-int4-g64", slot_count=2, chunk_tokens=64) as sg:
        sg.bind_pools([src["layer.0"][0]], [src["layer.0"][1]])
        res = sg.encode_chunks_batch([(0, [0, 1, 2, 3], 0, 64), (1, [0, 1, 2, 3], 1, 64)])
        assert len(res) == 2 and all(r.decoded_bytes > 0 for r in res)

    with MooncakePDAdapter(preset="kvserve-cpu-int4-g64", slot_count=2, chunk_tokens=64) as mpd:
        mpd.provider.bind_kv_caches(src)
        pk = mpd.provider.plan_chunk(0, [[0, 1, 2, 3]], 0, {0: 64})
        pv = mpd.provider.plan_chunk(1, [[0, 1, 2, 3]], 1, {0: 64})
        assert len(mpd.compress_batch([pk, pv])) == 2


def test_t5_cli_doctor_and_init_plugin_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify zero-arg `kvserve doctor` (<15s) and `kvserve init-plugin` -> `kvserve verify-codec`."""
    from kvserve.cli import main as cli_main

    t0 = time.perf_counter()
    rc_doc = cli_main(["doctor", "--json"])
    elapsed = time.perf_counter() - t0
    assert rc_doc == 0
    assert elapsed < 15.0, f"kvserve doctor exceeded 15s budget: {elapsed:.2f}s"
    doc_payload = json.loads(capsys.readouterr().out)
    assert doc_payload["host_int4_1core_decode_gbps"] > 0.0
    assert doc_payload["host_int4_decode_gbps"] > 0.0
    assert doc_payload["memcpy_gbps"] > 0.0
    tiers = [r["tier"] for r in doc_payload["recommendations"]]
    for expected_kw in ("10G TCP", "25G TCP", "NVMe SSD", "100G RDMA", "200G RDMA", "400G RDMA"):
        assert any(expected_kw in t for t in tiers), f"Missing tier {expected_kw!r} in {tiers}"

    # Scaffold third-party plugin and verify immediately via `kvserve verify-codec`
    rc_init = cli_main(["init-plugin", "demo-int3-g32", "--out-dir", str(tmp_path)])
    assert rc_init == 0
    capsys.readouterr()
    plugin_root = tmp_path / "kvserve-plugin-demo-int3-g32"
    assert (plugin_root / "pyproject.toml").is_file()

    rc_ver = cli_main(["verify-codec", "demo-int3-g32", "--plugin-dir", str(plugin_root), "--json"])
    assert rc_ver == 0
    ver_payload = json.loads(capsys.readouterr().out)
    assert len(ver_payload) == 1 and ver_payload[0]["passed"] is True
    assert all(ver_payload[0]["checks"].values())

def test_t2_paged_frames_empty_input_and_bad_size() -> None:
    from kvserve.core.errors import FormatMismatchError

    host = HostCodecProvider(key_channel_major=True)
    page = np.ones((33, 2, 16), dtype=np.float16)
    spec = StateSpec.for_kv(page.shape, dtype="fp16", paged=True)
    frames = host.encode_batch([page, b""], specs=[spec, None])
    out = bytearray(page.nbytes)
    assert host.decode_into_batch(frames, [out, bytearray()]) == [
        (True, page.nbytes, None), (True, 0, None)
    ]
    assert out == page.tobytes()
    with pytest.raises(FormatMismatchError):
        host.encode_batch([page[:1]], specs=[spec])


def test_t4_checks_all_segment_capacities_before_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    from kvserve.core.errors import CapacityExceededError

    pools = {"layer.0": (np.ones((4, 16, 4, 64), dtype=np.float16),) * 2}
    with PagedKVCodecProvider(chunk_tokens=64) as provider:
        provider.bind_kv_caches(pools)
        plan = provider.plan_chunk(0, [[0, 1, 2, 3]], 0, {0: 53})
        frame = provider.export_tier_frame(plan, provider.compress(plan))
        spans = provider.slot_buffers(0)
        monkeypatch.setattr(provider, "slot_buffers", lambda _: (*spans[:2], (spans[2][0], 1)))
        monkeypatch.setattr(provider, "_copy_host_to_span", lambda *_: pytest.fail("partial copy"))
        with pytest.raises(CapacityExceededError):
            provider.import_tier_frame(plan, frame)
        with pytest.raises(ValueError, match="distinct slots"):
            provider.encode_layers_batch([plan, plan])


@pytest.mark.parametrize("seed,shape", [(314, (64, 4, 128)), (42, (33, 5, 127)), (17, (65, 2, 64))])
def test_t2_paged_key_residual_isa_and_batch(seed: int, shape: tuple[int, ...]) -> None:
    src = _fp32_to_bf16_u16(np.random.default_rng(seed).standard_normal(shape))
    sp = StateSpec.for_kv(shape, paged=True)
    legacy = HostCodecProvider(wire_version=1)
    old = legacy.encode(src, spec=sp)
    assert FrameHeader.from_bytes(old).version == 1
    frame = restored = None
    for isa in supported_isas():
        host = HostCodecProvider(isa=isa)
        fk = host.encode(src, spec=sp)
        hdr = FrameHeader.from_bytes(fk)
        assert hdr.version == 2 and not (hdr.flags & (FLAG_RAW_PASSTHROUGH | FLAG_AXIS_TRANSPOSED))
        assert len(fk) == len(old) + (src.size + 7) // 8 < src.nbytes
        assert host.encode_batch([src], specs=[sp]) == [fk]
        rec = host.decode(fk, spec=sp)
        if frame is not None:
            assert frame == fk and restored == rec
        frame, restored = fk, rec
        dst = [bytearray(src.nbytes) for _ in range(2)]
        assert host.decode_into_batch([old, fk], dst, specs=[sp, sp]) == [(True, src.nbytes, None)] * 2
        assert dst[0] == legacy.decode(old, spec=sp) and dst[1] == rec
        assert _cosine(_bf16_u16_to_fp32(src), _bf16_u16_to_fp32(np.frombuffer(rec, np.uint16))) > 0.998
    assert frame is not None
    with pytest.raises(FormatMismatchError):
        legacy.validate_preencoded_frame(frame)


@pytest.mark.parametrize("major", [False, True])
def test_t1_wire_version_rejects_invalid_headers_before_writing(major: bool) -> None:
    from dataclasses import replace

    host = HostCodecProvider(key_channel_major=major)
    x = _fp32_to_bf16_u16(np.random.default_rng(63).standard_normal((63, 4, 128)))
    spec = StateSpec.for_kv(x.shape, paged=True)
    frame = host.encode(x, spec=spec)
    hdr = FrameHeader.from_bytes(frame)
    assert hdr.version == 2
    for invalid in (replace(hdr, version=3), replace(hdr, flags=hdr.flags & 0x3F),
                    replace(hdr, component="v"), replace(hdr, group_size=32)):
        damaged = invalid.to_bytes() + frame[FRAME_HEADER_BYTES:]
        buf = bytearray(b"!" * x.nbytes)
        with pytest.raises(FormatMismatchError):
            host.decode_into(damaged, buf, spec=spec)
        ok, n, err = host.decode_into_batch([damaged], [buf], specs=[spec])[0]
        assert not ok and n == 0 and isinstance(err, FormatMismatchError)
        assert buf == b"!" * x.nbytes


def test_runtime_v1_entry_points() -> None:
    pytest.importorskip("torch")
    from kvserve_v1.compression.runtime import CompressionRuntime
    from kvserve_v1.compression.runtime.fused_runtime import FusedCompressionRuntime
    from kvserve_v1.compression.runtime.operator_runtime import OperatorRuntime

    for cls in (CompressionRuntime, FusedCompressionRuntime, OperatorRuntime):
        assert cls.encode is cls.compress
        assert cls.decode is cls.decompress
    for cls in (CompressionRuntime, FusedCompressionRuntime):
        assert cls.encode_into is cls.compress_into


def test_t2_paged_wire_negotiation_rejects_incompatible_sender() -> None:
    pools = {"layer.0": tuple(np.zeros((4, 16, 4, 128), dtype=np.uint16) for _ in range(2))}
    preset = "kvserve-cpu-int4-g64"
    with PagedKVCodecProvider(preset=preset, wire_version=1) as old, PagedKVCodecProvider(preset=preset) as new:
        old.bind_kv_caches(pools)
        new.bind_kv_caches(pools)
        assert old.wire_profile != new.wire_profile
        assert old.wire_profile in new.alternatives
        receiver = MooncakePDAdapter(new, execution="decode").build_registration()
        sender = MooncakePDAdapter(old, execution="encode")
        assert sender.negotiate_peer(receiver).selected_profile == old.wire_profile
        # Model a frozen receiver advertising only v1 and passthrough.
        frozen = MooncakePDAdapter(old, execution="decode").build_registration()
        frozen["alternatives"] = [a for a in frozen["alternatives"] if a["profile"] != new.wire_profile]
        with pytest.raises(FormatMismatchError):
            MooncakePDAdapter(new, execution="encode").negotiate_peer(frozen)
