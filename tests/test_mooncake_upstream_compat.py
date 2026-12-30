"""Cross-repo upstream integration tests against `mooncake.compression` (RFC #6033 / PR #6766 / #6767).

Auto-skips cleanly in standalone `numpy`-only environments where `mooncake.compression`
is not installed; executes the full PagedStoreAdapter, HostStoreAdapter (multi-wave +
per-slot corruption isolation without memoryview export leaks), and P/D session handshake
contracts whenever `mooncake.compression` is available on `PYTHONPATH`.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

mc = pytest.importorskip("mooncake.compression")

import kvserve
from kvserve.adapters.mooncake_pd import create_mooncake_paged_provider
from kvserve.adapters.mooncake_store import (
    create_cpu_int4_provider,
    create_mooncake_host_provider,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _UpstreamPagedMockStore:
    """Mock Mooncake Store matching `mooncake.compression.PagedStoreAdapter` C++ bindings."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.registered: dict[int, int] = {}
        self.header_reads: list[str] = []
        self.object_reads: list[str] = []

    def register_buffer(self, ptr: int, size: int) -> int:
        assert int(ptr) not in self.registered
        self.registered[int(ptr)] = int(size)
        return 0

    def unregister_buffer(self, ptr: int) -> int:
        assert int(ptr) in self.registered
        del self.registered[int(ptr)]
        return 0

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        return [int(k in self.objects) for k in keys]

    def batch_put_from_multi_buffers(
        self, keys: list[str], ptrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        for key, spans, lengths in zip(keys, ptrs, sizes, strict=True):
            self.objects[key] = b"".join(
                ctypes.string_at(p, n) if n > 0 else b""
                for p, n in zip(spans, lengths, strict=True)
            )
        return [0] * len(keys)

    def get_into_ranges(
        self,
        ptrs: list[int],
        all_keys: list[list[str]],
        all_dst_offsets: list[list[list[int]]],
        all_src_offsets: list[list[list[int]]],
        all_sizes: list[list[list[int]]],
        **_: object,
    ) -> list[list[list[int]]]:
        assert self.registered
        results: list[list[list[int]]] = []
        for ptr, keys, dsts, srcs, sizes in zip(
            ptrs, all_keys, all_dst_offsets, all_src_offsets, all_sizes, strict=True
        ):
            assert len(keys) == 1
            assert dsts == srcs == [[0]]
            assert sizes == [[mc.MANIFEST_HEADER_BYTES]]
            assert any(
                base <= ptr <= base + extent - mc.MANIFEST_HEADER_BYTES
                for base, extent in self.registered.items()
            )
            key = keys[0]
            self.header_reads.append(key)
            payload = self.objects.get(key)
            if payload is None or len(payload) < mc.MANIFEST_HEADER_BYTES:
                results.append([[-1]])
            else:
                ctypes.memmove(ptr, payload, mc.MANIFEST_HEADER_BYTES)
                results.append([[mc.MANIFEST_HEADER_BYTES]])
        return results

    def batch_get_into_multi_buffers(
        self, keys: list[str], ptrs: list[list[int]], sizes: list[list[int]], **_: object
    ) -> list[int]:
        results: list[int] = []
        for key, spans, lengths in zip(keys, ptrs, sizes, strict=True):
            self.object_reads.append(key)
            payload = self.objects.get(key)
            total = sum(lengths)
            if payload is None or len(payload) != total:
                results.append(-1)
                continue
            offset = 0
            for p, n in zip(spans, lengths, strict=True):
                if n > 0:
                    ctypes.memmove(p, payload[offset : offset + n], n)
                offset += n
            results.append(total)
        return results


class _UpstreamHostMockStore:
    """Mock Mooncake Store matching `mooncake.compression.HostStoreAdapter` batch buffer API."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        return [int(k in self.objects) for k in keys]

    def batch_put(self, keys: list[str], values: list[bytes]) -> list[int]:
        for k, v in zip(keys, values, strict=True):
            self.objects[k] = bytes(v)
        return [0] * len(keys)

    def batch_get_buffer(self, keys: list[str]) -> list[memoryview | None]:
        return [
            memoryview(self.objects[k]) if k in self.objects else None
            for k in keys
        ]


def _build_registry() -> mc.CodecRegistry:
    reg = mc.CodecRegistry()
    reg.register("kvserve", create_mooncake_paged_provider)
    reg.register("kvserve-v1", create_mooncake_paged_provider)
    reg.register("kvserve-v2", create_mooncake_paged_provider)
    reg.register("kvserve-host", create_mooncake_host_provider)
    reg.register("kvserve-cpu-int4", create_cpu_int4_provider)
    return reg


def test_upstream_protocol_conformance_and_zero_torch_import() -> None:
    """Verify runtime_checkable Protocol conformance and zero heavy imports."""
    code = (
        "import sys\n"
        "import mooncake.compression as mc\n"
        "from kvserve.adapters.mooncake_pd import create_mooncake_paged_provider\n"
        "from kvserve.adapters.mooncake_store import create_cpu_int4_provider\n"
        "p = create_mooncake_paged_provider(preset='kvserve-cpu-int4-g64')\n"
        "h = create_cpu_int4_provider()\n"
        "assert isinstance(p, mc.PagedKVCodecProvider)\n"
        "assert isinstance(h, mc.HostCodecProvider)\n"
        "for mod in ('torch', 'vllm', 'sglang'):\n"
        "    assert mod not in sys.modules, f'Unexpected import: {mod}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_upstream_paged_store_adapter_inline_mcsg_and_raw_tail() -> None:
    """End-to-end `mc.StoreCompressionAdapter` (`PagedStoreAdapter`) over KVServe PagedKVCodecProvider."""
    rng = np.random.default_rng(20261230)
    src_k = rng.standard_normal((16, 16, 4, 64), dtype=np.float32).astype(np.float16)
    src_v = rng.standard_normal((16, 16, 4, 64), dtype=np.float32).astype(np.float16)
    dst_k = np.zeros_like(src_k)
    dst_v = np.zeros_like(src_v)

    reg = _build_registry()
    enc_prov = reg.resolve("kvserve", discover=False, preset="kvserve-cpu-int4-g64", slot_count=4, l_pd_min_tokens=32)
    dec_prov = reg.resolve("kvserve-v1", discover=False, preset="kvserve-cpu-int4-g64", slot_count=4, l_pd_min_tokens=32)
    enc_prov.bind_kv_caches({"layer_0": (src_k, src_v)}, {"layer_0": 0})
    dec_prov.bind_kv_caches({"layer_0": (dst_k, dst_v)}, {"layer_0": 0})

    store = _UpstreamPagedMockStore()
    put_adapter = mc.StoreCompressionAdapter(store, enc_prov)
    get_adapter = mc.StoreCompressionAdapter(store, dec_prov)
    put_adapter.register_header_buffers()
    get_adapter.register_header_buffers()

    try:
        # Case A: 37 tokens across blocks [2, 5, 9] -> 32 aligned body + 5 lossless Raw-Tail tokens
        opts_tail = {"valid_tokens_by_group": [{0: 37}], "parts": (0, 1)}
        rc_put, written = put_adapter.put_paged_blocks(["req_tail"], [[[2, 5, 9]]], **opts_tail)
        assert rc_put == [0] and written > 0
        for part in (0, 1):
            pkey = put_adapter.key_for_part("req_tail", part)
            assert pkey.startswith("__mc_codec__/kv-codec-v2/")
            manifest = mc.StoreManifest.from_bytes(store.objects[pkey][: mc.MANIFEST_HEADER_BYTES])
            assert manifest.component_id == part
            assert manifest.lengths[2] == 5 * 4 * 64 * 2  # 5 Raw-Tail tokens

        assert get_adapter.batch_is_exist(["req_tail"], parts=(0, 1)) == [1]
        rc_get, _ = get_adapter.get_paged_blocks(["req_tail"], [[[1, 4, 8]]], **opts_tail)
        assert rc_get == [0]
        # The 5 Raw-Tail tokens in block 8[:5] must be 100% bit-exact lossless!
        np.testing.assert_array_equal(dst_k[8, :5], src_k[9, :5])
        np.testing.assert_array_equal(dst_v[8, :5], src_v[9, :5])
        # Aligned body tokens decode with high cosine similarity (> 0.995)
        body_orig = np.concatenate([src_k[2], src_k[5]], axis=0).astype(np.float32).ravel()
        body_rec = np.concatenate([dst_k[1], dst_k[4]], axis=0).astype(np.float32).ravel()
        cos = float(np.dot(body_orig, body_rec) / (np.linalg.norm(body_orig) * np.linalg.norm(body_rec)))
        assert cos > 0.995

        # Case B: Short prefill (12 tokens < L_PD=32) -> automatic raw passthrough accepted by StoreManifest
        opts_short = {"valid_tokens_by_group": [{0: 12}], "parts": (0, 1)}
        rc_s_put, _ = put_adapter.put_paged_blocks(["req_short"], [[[11]]], **opts_short)
        assert rc_s_put == [0]
        rc_s_get, _ = get_adapter.get_paged_blocks(["req_short"], [[[12]]], **opts_short)
        assert rc_s_get == [0]
        np.testing.assert_array_equal(dst_k[12, :12], src_k[11, :12])
        np.testing.assert_array_equal(dst_v[12, :12], src_v[11, :12])
    finally:
        put_adapter.close()
        get_adapter.close()
    assert not store.registered


def test_upstream_host_store_adapter_multi_wave_and_slot7_isolation() -> None:
    """End-to-end `mc.StoreCompressionAdapter` (`HostStoreAdapter`) 36-key multi-wave & corruption isolation."""
    rng = np.random.default_rng(77)
    reg = _build_registry()
    host_prov = reg.resolve("kvserve-cpu-int4", discover=False, threads=2)
    store = _UpstreamHostMockStore()
    adapter = mc.StoreCompressionAdapter(store, host_prov)

    try:
        n_items = 36  # > 2 waves of 16 slots
        keys = [f"chunk_{i:02d}" for i in range(n_items)]
        tensors = [
            rng.standard_normal((16, 4, 64), dtype=np.float32).astype(np.float16)
            for _ in range(n_items)
        ]
        specs = [
            mc.TensorViewSpec(dtype="fp16", element_count=t.size, shape=t.shape, group_size=64)
            for t in tensors
        ]
        put_res = adapter.put_batch(keys, [t.tobytes() for t in tensors], tensor_specs=specs)
        assert all(r.ok for r in put_res)
        assert adapter.batch_is_exist(keys) == [1] * n_items

        # Corrupt slot #7 payload CRC in store; ensure no BufferError on memoryview.release()!
        corrupt_phys = adapter.storage_key(keys[7])
        bad_buf = bytearray(store.objects[corrupt_phys])
        bad_buf[-5] ^= 0xFF
        store.objects[corrupt_phys] = bytes(bad_buf)

        dsts = [bytearray(t.nbytes) for t in tensors]
        get_res = adapter.get_batch(keys, dsts=dsts, tensor_specs=specs, strict=False)
        assert len(get_res) == n_items
        assert not get_res[7].ok and isinstance(get_res[7].error, kvserve.FormatMismatchError)
        for i in range(n_items):
            if i == 7:
                continue
            assert get_res[i].ok and get_res[i].bytes_read == tensors[i].nbytes
            rec = np.frombuffer(dsts[i], dtype=np.float16).astype(np.float32)
            orig = tensors[i].astype(np.float32).ravel()
            cos = float(np.dot(orig, rec) / (np.linalg.norm(orig) * np.linalg.norm(rec)))
            assert cos > 0.995
    finally:
        adapter.close()


def test_upstream_pd_session_handshake_and_rdma_plan() -> None:
    """Verify `mc.build_pd_registration`, `mc.negotiate_pd_peer`, and `mc.plan_pd_transfer_blocks`."""
    rng = np.random.default_rng(99)
    src_pool = (
        rng.standard_normal((8, 16, 4, 64), dtype=np.float32).astype(np.float16),
        rng.standard_normal((8, 16, 4, 64), dtype=np.float32).astype(np.float16),
    )
    dst_pool = (np.zeros_like(src_pool[0]), np.zeros_like(src_pool[1]))

    tx = create_mooncake_paged_provider(preset="kvserve-cpu-int4-g64", slot_count=2)
    rx = create_mooncake_paged_provider(preset="kvserve-cpu-int4-g64", slot_count=2)
    tx.bind_kv_caches({"l0": src_pool}, {"l0": 0}, execution="encode")
    rx.bind_kv_caches({"l0": dst_pool}, {"l0": 0}, execution="decode")

    try:
        rx_reg = mc.build_pd_registration(rx, page_size=16, execution="decode")
        peer = mc.negotiate_pd_peer(
            (tx.wire_profile, *tx.alternatives),
            rx_reg,
            local_role="encode",
            expected_page_size=16,
        )
        assert peer.selected_profile == tx.wire_profile

        tx_plan = tx.plan_chunk(0, [[1, 3]], "k", {0: 29})
        enc = tx.compress(tx_plan)
        with peer.credits.lease() as recv_slot:
            rdma_tuples = mc.plan_pd_transfer_blocks(enc.buffers, peer, receive_slot_id=recv_slot)
            for src_addr, dst_addr, nbytes in rdma_tuples:
                ctypes.memmove(dst_addr, src_addr, nbytes)

            rx_plan = rx.plan_chunk(recv_slot, [[4, 6]], "k", {0: 29})
            lengths = tuple(n for _, n in enc.buffers)
            rx.decompress(rx_plan, lengths, enc.descriptor, synchronize=True)
        # 13 Raw-Tail tokens in block 6[:13] must match block 3[:13] bit-exact
        np.testing.assert_array_equal(dst_pool[0][6, :13], src_pool[0][3, :13])
    finally:
        tx.shutdown()
        rx.shutdown()
