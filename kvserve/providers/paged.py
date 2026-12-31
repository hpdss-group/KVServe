"""PagedKVCodecProvider: GPU Paged Pool <-> RDMA / Paged Store physical contract.

Aligned with Mooncake RFC #6033 (`PagedKVCodecProvider`), vLLM PR #61085 (`ChunkIO`),
and SGLang PR #48590 (`KVServeAdapter`).

Guarantees:
1. Direct `block_ids` gather-encode & scatter-decode (zero full-tensor HBM concat).
2. 2-Bank async stream ping-pong overlap with pre-allocated fixed-address scratchpads (CUDA/HIP Graph safe).
3. Raw-Tail unaligned token span + short-prefill (`L_PD`) automatic raw passthrough.
4. Zero buffer-lifetime hijacking: caller retains KV cache ownership; provider owns bounded slots.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import importlib
import re
import threading
from typing import Any

from ..core.errors import (
    CapacityExceededError,
    FormatMismatchError,
    QuarantinedSlotError,
    UnsupportedCapabilityError,
)
from collections.abc import Sequence

from ..backends.cpu_simd import fast_crc32
from ..core.header import (
    FLAG_CRC32_PRESENT,
    FLAG_HAS_RAW_TAIL,
    FRAME_HEADER_BYTES,
    MANIFEST_HEADER_BYTES,
    FrameHeader,
    PagedStoreManifest,
    codec_tag,
    normalize_component,
)
from ..core.registry import codec_id_for_tag, load_codec
from ..core.spec import (
    BufferSpan,
    CodecCapabilities,
    ExecutionRole,
    StateSpec,
    canonical_dtype,
    element_nbytes,
)
from .pinned_pool import PinnedRingBufferPool

KV_CODEC_FORMAT_ID = "kv-codec-v2"


@dataclass(frozen=True)
class ResourceRequirements:
    reserved_bytes: int = 0
    workspace_bytes: int = 0
    slot_count: int = 0
    requires_registration: bool = True


@dataclass(frozen=True)
class PagedChunkPlan:
    slot_id: int
    blocks: list[list[int]]
    component_id: int
    component_label: str
    valid_tokens: dict[int, int]
    bank_id: int = 0


@dataclass(frozen=True)
class CompressedChunkResult:
    buffers: tuple[BufferSpan, ...]
    descriptor: bytes
    decoded_bytes: int = 0
    event: Any = None


class _HostPinnedScratchSlot:
    """Fixed-address 3-segment host scratchpad (codec_arena, aux_arena, raw_tail) for CPU/portable execution."""

    is_cuda = False

    def __init__(self, codec_cap: int, aux_cap: int, tail_cap: int) -> None:
        self.codec_buf = (ctypes.c_ubyte * max(64, codec_cap))()
        self.aux_buf = (ctypes.c_ubyte * max(64, aux_cap))()
        self.tail_buf = (ctypes.c_ubyte * max(64, tail_cap))()
        self.codec_cap = codec_cap
        self.aux_cap = aux_cap
        self.tail_cap = tail_cap
        self.codec_addr = ctypes.addressof(self.codec_buf)
        self.aux_addr = ctypes.addressof(self.aux_buf)
        self.tail_addr = ctypes.addressof(self.tail_buf)
        self.lock = threading.Lock()
        self.quarantined = False

    def spans(self) -> tuple[BufferSpan, BufferSpan, BufferSpan]:
        return (
            (self.codec_addr, self.codec_cap),
            (self.aux_addr, self.aux_cap),
            (self.tail_addr, self.tail_cap),
        )

    def read_codec(self, nbytes: int) -> bytes:
        return bytes(memoryview(self.codec_buf).cast("B")[:nbytes])

    def write_codec(self, data: bytes | memoryview) -> None:
        mv = memoryview(data).cast("B")
        memoryview(self.codec_buf).cast("B")[: mv.nbytes] = mv

    def read_tail(self, nbytes: int) -> bytes:
        return bytes(memoryview(self.tail_buf).cast("B")[:nbytes])

    def write_tail(self, data: bytes | memoryview) -> None:
        mv = memoryview(data).cast("B")
        memoryview(self.tail_buf).cast("B")[: mv.nbytes] = mv


class _CudaScratchSlot:
    """Fixed-address 3-segment CUDA device scratchpad staged via recycled `PinnedRingBufferPool`."""

    is_cuda = True

    def __init__(
        self,
        codec_cap: int,
        aux_cap: int,
        tail_cap: int,
        device: Any,
        pinned_pool: PinnedRingBufferPool,
    ) -> None:
        import torch

        self.device = device
        self.pinned_pool = pinned_pool
        self.codec_tensor = torch.empty(max(64, codec_cap), dtype=torch.uint8, device=device)
        self.aux_tensor = torch.empty(max(64, aux_cap), dtype=torch.uint8, device=device)
        self.tail_tensor = torch.empty(max(64, tail_cap), dtype=torch.uint8, device=device)
        self.codec_cap = codec_cap
        self.aux_cap = aux_cap
        self.tail_cap = tail_cap
        self.codec_addr = int(self.codec_tensor.data_ptr())
        self.aux_addr = int(self.aux_tensor.data_ptr())
        self.tail_addr = int(self.tail_tensor.data_ptr())
        self.lock = threading.Lock()
        self.quarantined = False

    def spans(self) -> tuple[BufferSpan, BufferSpan, BufferSpan]:
        return (
            (self.codec_addr, self.codec_cap),
            (self.aux_addr, self.aux_cap),
            (self.tail_addr, self.tail_cap),
        )

    def read_codec(self, nbytes: int) -> bytes:
        return self.pinned_pool.copy_device_to_bytes(self.codec_tensor, nbytes)

    def write_codec(self, data: bytes | memoryview) -> None:
        self.pinned_pool.copy_host_into_device(data, self.codec_tensor)

    def read_tail(self, nbytes: int) -> bytes:
        return self.pinned_pool.copy_device_to_bytes(self.tail_tensor, nbytes)

    def write_tail(self, data: bytes | memoryview) -> None:
        self.pinned_pool.copy_host_into_device(data, self.tail_tensor)


class _CompletionEvent:
    """Lightweight event fence matching CUDA/HIP `torch.cuda.Event` `.synchronize()`."""

    def __init__(self, native_event: Any = None) -> None:
        self._ev = native_event
        self.completed = native_event is None

    def synchronize(self) -> None:
        if self._ev is not None and hasattr(self._ev, "synchronize"):
            self._ev.synchronize()
        self.completed = True


class PagedKVCodecProvider:
    """Dual-mode PagedKVCodecProvider delegating to verified CUDA/hipLC runtime or portable fixed-slot paged engine."""

    capabilities = CodecCapabilities(
        format_id=KV_CODEC_FORMAT_ID,
        supported_paths=frozenset({"pd", "store"}),
        memory_domain="device",
        layout_mode="kv_paged",
        wire_framing="manifest_inline",
        supports_decode_into=True,
        requires_registered_slots=True,
        requires_layout_metadata=True,
    )

    def __init__(
        self,
        runtime: Any = None,
        *,
        preset: str = "kvserve-gpu-3stage",
        slot_count: int = 4,
        banks: int = 2,
        chunk_tokens: int = 256,
        logical_blocks_per_chunk: int | None = None,
        group_size: int = 64,
        l_pd_min_tokens: int = 32,
        threads: int = 2,
        layout: str = "auto",
        page_size: int | None = None,
        wire_version: int = 2,
    ) -> None:
        if slot_count not in (1, 2, 4, 8, 16):
            raise ValueError("PagedKVCodecProvider supports 1, 2, 4, 8, or 16 slots")
        if banks not in (1, 2):
            raise ValueError("banks must be 1 or 2 (2-Bank Ping-Pong async overlap)")
        if logical_blocks_per_chunk is not None and int(logical_blocks_per_chunk) < 1:
            raise ValueError("logical_blocks_per_chunk must be >= 1")
        norm_layout = layout.strip().upper()
        if norm_layout not in ("AUTO", "NHD", "HND"):
            raise ValueError(f"Unsupported paged layout {layout!r}; expected 'auto', 'NHD', or 'HND'")
        self.runtime = runtime
        self.preset = preset
        self._configured_slots = slot_count
        self.banks = banks
        self._logical_blocks_per_chunk = (
            int(logical_blocks_per_chunk) if logical_blocks_per_chunk is not None else None
        )
        eff_page = int(page_size) if page_size is not None else 16
        self.chunk_tokens = (
            self._logical_blocks_per_chunk * eff_page
            if self._logical_blocks_per_chunk is not None
            else int(chunk_tokens)
        )
        self.group_size = int(group_size)
        self.l_pd_min_tokens = int(l_pd_min_tokens)
        self._requested_layout = norm_layout
        self._expected_page_size = int(page_size) if page_size is not None else None
        self._codec = load_codec(
            preset,
            group_size=group_size,
            l_pd_min_tokens=0,  # Paged provider manages L_PD passthrough at frame level
            threads=threads,
            **({"wire_version": wire_version} if wire_version != 2 else {}),
        )
        self._alt_passthrough = load_codec("passthrough")
        self._kv_caches: dict[str, tuple[Any, Any]] = {}
        self._group_indices: dict[str, int] = {}
        self._execution: ExecutionRole = "both"
        self._page_size = eff_page
        self._num_heads = 4
        self._head_dim = 128
        self._dtype = "bf16"
        self._elem_bytes = 2
        self._layer_names: list[str] = []
        self._portable_slots: list[_HostPinnedScratchSlot | _CudaScratchSlot] = []
        self._bank_locks = [threading.Lock() for _ in range(banks)]
        self._wire_profile: str | None = None
        self._alt_profile: str | None = None
        self._other_g64_profile: str | None = None
        self._pinned_pool: PinnedRingBufferPool | None = None
        self._threads = max(1, int(threads))

    @property
    def wire_profile(self) -> str:
        if self.runtime is not None:
            wp = getattr(self.runtime, "wire_profile", None)
            if not isinstance(wp, str) or len(wp) != 64:
                raise RuntimeError("Bound GPU runtime did not expose 64-hex wire_profile")
            return wp
        if self._wire_profile is None:
            raise RuntimeError("Call bind_kv_caches() before reading wire_profile")
        return self._wire_profile

    @property
    def alternatives(self) -> tuple[str, ...]:
        if self.runtime is not None:
            alt = getattr(self.runtime, "standard_wire_profile", None)
            return (alt,) if isinstance(alt, str) and alt else ()
        if self._execution == "encode" and self._other_g64_profile:
            return ()  # A portable encoder always emits its configured profile.
        return tuple(p for p in (self._other_g64_profile, self._alt_profile) if p)

    def resource_requirements(
        self, cache_spec: Any, profile: dict[str, Any] | Any = None, limits: Any = None
    ) -> ResourceRequirements:
        if self.runtime is not None:
            from kvserve_v1.compression import runtime as rt_mod

            cfg = profile or {}
            if isinstance(cfg, dict) and "compression" not in cfg:
                cfg = {"compression": cfg}
            comp_cfg = (
                rt_mod.CompressionConfig.from_extra_config(cfg)
                if isinstance(cfg, dict)
                else cfg
            )
            plan = rt_mod.resource_requirements(comp_cfg, cache_spec, **dict(limits or {}))
            return ResourceRequirements(
                reserved_bytes=int(getattr(plan, "reserved_bytes", 0)),
                workspace_bytes=int(getattr(plan, "workspace_bytes", 0)),
                slot_count=int(getattr(plan, "slot_count", self._configured_slots)),
                requires_registration=True,
            )
        # Portable geometry budget calculation
        num_layers = len(cache_spec) if isinstance(cache_spec, dict) else 1
        per_tok = max(1, num_layers) * self._num_heads * self._head_dim * self._elem_bytes
        raw_chunk = self.chunk_tokens * per_tok
        codec_bound = max(
            self._codec.max_encoded_size(raw_chunk),
            self._alt_passthrough.max_encoded_size(raw_chunk),
        )
        per_slot = codec_bound + 4096 + raw_chunk
        total = per_slot * self._configured_slots * self.banks
        return ResourceRequirements(
            reserved_bytes=total,
            workspace_bytes=total,
            slot_count=self._configured_slots,
            requires_registration=True,
        )

    @staticmethod
    def _normalize_pool_entry(entry: Any) -> tuple[Any, Any, bool]:
        """Normalize `(k_pool, v_pool)`, 5D `[2, B, ...]`, or 4D combined `LBHNC` `[B, H, P, 2*D]` into `(k_pool, v_pool, is_combined_lbhnc)`."""
        if isinstance(entry, (tuple, list)):
            if len(entry) != 2:
                raise ValueError(f"Expected (k_pool, v_pool) pair, got tuple of length {len(entry)}")
            k_p, v_p = entry[0], entry[1]
            if len(k_p.shape) != 4 or tuple(k_p.shape) != tuple(v_p.shape):
                raise ValueError(
                    f"Expected matching 4D (k_pool, v_pool) tensors, got {tuple(k_p.shape)} vs {tuple(v_p.shape)}"
                )
            return k_p, v_p, False
        shape = tuple(int(x) for x in entry.shape)
        if len(shape) == 5 and shape[0] == 2:
            return entry[0], entry[1], False
        if len(shape) == 4 and shape[-1] >= 2 and shape[-1] % 2 == 0:
            half_d = shape[-1] // 2
            if hasattr(entry, "narrow") and callable(entry.narrow):
                return entry.narrow(-1, 0, half_d), entry.narrow(-1, half_d, half_d), True
            return entry[..., :half_d], entry[..., half_d:], True
        raise ValueError(
            f"Expected 4D (k_pool, v_pool), 5D [2, B, P/H, H/P, D], or 4D combined LBHNC [B, H, P, 2*D], got {shape}"
        )

    @staticmethod
    def _extract_layer_indices(layer_names: list[str]) -> dict[str, int]:
        parsed: dict[str, int] = {}
        used: set[int] = set()
        for fallback_idx, name in enumerate(layer_names):
            matches = re.findall(r"(?:layers?|l)[._/]?(\d+)", name, flags=re.IGNORECASE)
            if not matches:
                matches = re.findall(r"(\d+)", name)
            idx = int(matches[0]) if matches else fallback_idx
            if idx in used:
                return {n: i for i, n in enumerate(layer_names)}
            used.add(idx)
            parsed[name] = idx
        return parsed

    def _try_auto_bind_gpu_runtime(self, k_sample: Any, execution: ExecutionRole) -> bool:
        """Auto-instantiate verified GPU 3-Stage runtime (`nvcomp>=5.3` ANS + CUDA FWHT) when available."""
        if self.preset != "kvserve-gpu-3stage":
            return False
        dev = getattr(k_sample, "device", None)
        if dev is None or getattr(dev, "type", "cpu") != "cuda":
            return False
        try:
            import torch

            if torch.version.hip is not None or k_sample.dtype != torch.bfloat16:
                return False
            nvcomp_mod = importlib.import_module("nvidia.nvcomp")
            if not hasattr(getattr(nvcomp_mod, "Codec", None), "compression_config"):
                return False
            if self._head_dim not in (64, 128, 256):
                return False
            if self._page_size < 16 or (self._page_size % 16) != 0:
                return False
            if self.chunk_tokens < self._page_size or (self.chunk_tokens % self._page_size) != 0:
                return False
            if set(self._group_indices.values()) != {0}:
                return False

            from kvserve_v1.compression import runtime as rt_mod

            layer_idx_map = self._extract_layer_indices(self._layer_names)
            specs: dict[str, Any] = {}
            hnd_caches: dict[str, tuple[Any, Any]] = {}
            for lname in self._layer_names:
                kp, vp = self._kv_caches[lname]
                if kp.device != dev or vp.device != dev or kp.dtype != torch.bfloat16 or vp.dtype != torch.bfloat16:
                    return False
                if self._layout == "NHD":
                    kh = kp.permute(0, 2, 1, 3)
                    vh = vp.permute(0, 2, 1, 3)
                else:
                    kh, vh = kp, vp
                if tuple(int(x) for x in kh.shape[1:]) != (self._num_heads, self._page_size, self._head_dim):
                    return False
                if kh.stride(-1) != 1 or vh.stride(-1) != 1:
                    return False
                hnd_caches[lname] = (kh, vh)
                specs[lname] = rt_mod.CacheSpec(
                    layer_index=layer_idx_map[lname],
                    block_size=self._page_size,
                    num_kv_heads=self._num_heads,
                    head_size=self._head_dim,
                    dtype=torch.bfloat16,
                )

            chunk_blocks = max(1, self.chunk_tokens // self._page_size)
            comp_cfg = rt_mod.CompressionConfig.from_extra_config(
                {
                    "compression": {
                        "enable-compression-pipeline": True,
                        "pipeline": ["transformer", "quantizer", "codec"],
                        "transformer": "hadamard",
                        "split_type": "layer",
                        "hybrid_ratio": 0.8,
                        "axis_key": "channel",
                        "axis_value": "token",
                        "high_key_num_levels": 12,
                        "high_value_num_levels": 8,
                        "low_key_num_levels": 6,
                        "low_value_num_levels": 4,
                        "codec": "ans",
                        "slot_count": self._configured_slots,
                        "logical_blocks_per_chunk": chunk_blocks,
                    }
                }
            )
            num_layers = max(layer_idx_map.values(), default=-1) + 1
            plan = rt_mod.build_memory_plan(
                comp_cfg,
                specs,
                blocks_per_logical=1,
                num_layers=num_layers,
                device=dev,
            )
            if plan is None:
                return False
            rt = rt_mod.create_runtime(
                plan,
                "HND",
                1,
                dev,
                backend="standard",
                execution=execution,
            )
            rt.bind_kv_caches(hnd_caches, self._group_indices)
            self.runtime = rt
            return True
        except Exception:
            return False

    def bind_kv_caches(
        self,
        kv_caches: dict[str, Any],
        group_indices: dict[str, int] | None = None,
        *,
        execution: ExecutionRole = "both",
    ) -> PagedKVCodecProvider:
        if execution not in ("both", "encode", "decode"):
            raise ValueError(f"Invalid execution role: {execution!r}")
        self._execution = execution
        if self.runtime is not None:
            eff_groups = (
                dict(group_indices)
                if group_indices is not None
                else {k: 0 for k in kv_caches}
            )
            self.runtime.bind_kv_caches(kv_caches, eff_groups)
            return self

        if not kv_caches:
            raise ValueError("kv_caches cannot be empty")
        raw_caches = dict(kv_caches)
        self._layer_names = sorted(raw_caches.keys())
        self._group_indices = (
            dict(group_indices)
            if group_indices is not None
            else {k: 0 for k in self._layer_names}
        )

        normalized_caches: dict[str, tuple[Any, Any]] = {}
        any_combined_lbhnc = False
        for lname in self._layer_names:
            kp, vp, is_lbhnc = self._normalize_pool_entry(raw_caches[lname])
            normalized_caches[lname] = (kp, vp)
            any_combined_lbhnc = any_combined_lbhnc or is_lbhnc
        self._kv_caches = normalized_caches

        k_pool = self._kv_caches[self._layer_names[0]][0]
        shape = tuple(int(x) for x in k_pool.shape)

        # Auto-detect or apply explicit NHD [B, P, H, D] vs HND [B, H, P, D]
        std_pages = (16, 32, 64, 128)
        if any_combined_lbhnc or self._requested_layout == "HND":
            self._layout = "HND"
        elif self._requested_layout == "NHD":
            self._layout = "NHD"
        elif self._expected_page_size is not None:
            self._layout = (
                "HND"
                if (shape[2] == self._expected_page_size and shape[1] != self._expected_page_size)
                else "NHD"
            )
        elif shape[2] in std_pages and shape[1] not in std_pages:
            self._layout = "HND"
        else:
            self._layout = "NHD"

        if self._layout == "HND":
            self._num_blocks, self._num_heads, self._page_size, self._head_dim = shape
        else:
            self._num_blocks, self._page_size, self._num_heads, self._head_dim = shape

        if self._expected_page_size is not None and self._page_size != self._expected_page_size:
            raise FormatMismatchError(
                f"Bound pool page_size {self._page_size} != expected {self._expected_page_size} (layout={self._layout})"
            )
        if self._logical_blocks_per_chunk is not None:
            self.chunk_tokens = self._logical_blocks_per_chunk * self._page_size

        # NumPy represents raw BF16 words as uint16 in portable paged pools.
        self._dtype = "bf16" if str(k_pool.dtype) == "uint16" else canonical_dtype(k_pool.dtype)
        self._elem_bytes = element_nbytes(self._dtype)

        # Auto-wire native GPU 3-Stage runtime (`nvcomp 6.0` ANS + CUDA C++ FWHT) when eligible
        if self._try_auto_bind_gpu_runtime(k_pool, execution):
            return self

        num_layers = len(self._layer_names)
        tok_bytes_per_part = num_layers * self._num_heads * self._head_dim * self._elem_bytes
        max_raw = max(self.chunk_tokens, self._page_size) * tok_bytes_per_part
        codec_cap = max(
            self._codec.max_encoded_size(max_raw),
            self._alt_passthrough.max_encoded_size(max_raw),
        )
        aux_cap = 64
        tail_cap = max(self.group_size, self._page_size) * tok_bytes_per_part

        dev = getattr(k_pool, "device", None)
        is_cuda_pool = dev is not None and getattr(dev, "type", "cpu") == "cuda"
        ring_cap = max(4096, codec_cap, tail_cap)
        self._pinned_pool = PinnedRingBufferPool(
            ring_cap,
            ring_size=max(4, self._configured_slots * self.banks),
            prefer_cuda_pinned=is_cuda_pool,
        )
        if is_cuda_pool:
            self._portable_slots = [
                _CudaScratchSlot(codec_cap, aux_cap, tail_cap, dev, self._pinned_pool)
                for _ in range(self._configured_slots)
            ]
        else:
            self._portable_slots = [
                _HostPinnedScratchSlot(codec_cap, aux_cap, tail_cap)
                for _ in range(self._configured_slots)
            ]

        sig = (
            f"kvserve-paged:{self.preset}:L{num_layers}:P{self._page_size}:"
            f"H{self._num_heads}:D{self._head_dim}:{self._dtype}:G{self.group_size}"
        )
        self._wire_profile = hashlib.sha256(sig.encode("utf-8")).hexdigest()
        self._other_g64_profile = None
        if self._dtype == "bf16" and self._codec.codec_id == "kvserve-cpu-int4-g64":
            extended = hashlib.sha256((sig + ":paged-k-residual-v2").encode("utf-8")).hexdigest()
            if self._codec.wire_version == 2:
                self._other_g64_profile, self._wire_profile = self._wire_profile, extended
            else:
                self._other_g64_profile = extended
        alt_sig = (
            f"kvserve-paged:passthrough:L{num_layers}:P{self._page_size}:"
            f"H{self._num_heads}:D{self._head_dim}:{self._dtype}:G{self.group_size}"
        )
        self._alt_profile = hashlib.sha256(alt_sig.encode("utf-8")).hexdigest()
        return self

    def registered_memory(self) -> list[BufferSpan]:
        if self.runtime is not None:
            addrs, lengths = self.runtime.registered_memory()
            return [(int(a), int(n)) for a, n in zip(addrs, lengths, strict=True)]
        spans: list[BufferSpan] = []
        for s in self._portable_slots:
            spans.extend(s.spans())
        return spans

    def slot_count(self) -> int:
        if self.runtime is not None:
            return len(self.runtime.slots)
        return len(self._portable_slots)

    def slot_buffers(self, slot_id: int) -> tuple[BufferSpan, ...]:
        if self.runtime is not None:
            slot = self.runtime.slots[slot_id]
            return tuple(
                (int(b.data_ptr()), int(b.numel()) * int(b.element_size()))
                if b is not None
                else (0, 0)
                for b in (slot.arena_a, slot.aux, getattr(slot, "raw_tail", None))
            )
        if not 0 <= slot_id < len(self._portable_slots):
            raise IndexError(f"slot_id {slot_id} out of range")
        return self._portable_slots[slot_id].spans()

    def plan_chunk(
        self,
        slot_id: int,
        blocks: list[list[int]],
        component: int | str,
        valid_tokens: dict[int, int],
    ) -> PagedChunkPlan:
        comp_id, comp_label = normalize_component(component)
        if comp_id not in (0, 1, 3):
            raise ValueError(f"Expected K(0), V(1), or State(3), got {component!r}")
        if not 0 <= slot_id < self.slot_count():
            raise IndexError(f"Invalid slot_id: {slot_id}")
        if self.runtime is None and self._portable_slots[slot_id].quarantined:
            raise QuarantinedSlotError(f"Slot {slot_id} is quarantined")
        bank_id = slot_id % self.banks
        return PagedChunkPlan(
            slot_id=slot_id,
            blocks=blocks,
            component_id=comp_id,
            component_label=comp_label,
            valid_tokens=dict(valid_tokens),
            bank_id=bank_id,
        )

    # Alias for vLLM PR #61085 ChunkIO.plan
    plan = plan_chunk

    def compress(
        self,
        plan: PagedChunkPlan,
        *,
        output_bank: tuple[BufferSpan, BufferSpan] | None = None,
        synchronize: bool = True,
    ) -> CompressedChunkResult:
        """In-place `block_ids` gather + compress with Raw-Tail & short-prefill `L_PD` protection."""
        if self.runtime is not None:
            return self._compress_gpu_runtime(
                plan, output_bank=output_bank, synchronize=synchronize
            )

        import numpy as np

        slot = self._portable_slots[plan.slot_id]
        if slot.quarantined:
            raise QuarantinedSlotError(f"Slot {plan.slot_id} is quarantined")

        if len(plan.blocks) > 1:
            raise UnsupportedCapabilityError(
                f"Portable PagedKVCodecProvider supports 1 block-group per plan, got {len(plan.blocks)}"
            )
        block_ids = plan.blocks[0] if plan.blocks else []
        if not block_ids:
            raise ValueError("plan.blocks must contain at least one block id")
        max_possible_tokens = len(block_ids) * self._page_size
        total_valid = int(plan.valid_tokens.get(0, max_possible_tokens))
        if not 0 < total_valid <= max_possible_tokens:
            raise ValueError(
                f"valid_tokens ({total_valid}) outside (0, {max_possible_tokens}]"
            )
        if any(not 0 <= bid < self._num_blocks for bid in block_ids):
            raise IndexError("block_id out of paged pool bounds")

        with self._bank_locks[plan.bank_id], slot.lock:
            # 1. Gather ONLY requested block_ids per layer directly into bounded scratch (no full-pool concat!)
            num_layers = len(self._layer_names)
            tok_elems = self._num_heads * self._head_dim
            gathered = np.empty(
                (total_valid, num_layers, self._num_heads, self._head_dim),
                dtype=self._np_storage_dtype(),
            )
            cursor = 0
            for bid in block_ids:
                take = min(self._page_size, total_valid - cursor)
                if take <= 0:
                    break
                for l_idx, lname in enumerate(self._layer_names):
                    pool_entry = self._kv_caches[lname]
                    part_pool = pool_entry[plan.component_id]
                    page_slice = self._to_np_storage(part_pool[bid])[:take]
                    gathered[cursor : cursor + take, l_idx] = page_slice
                cursor += take

            # 2. Split aligned body vs. unaligned Raw-Tail vs. short-prefill L_PD passthrough
            is_short_l_pd = total_valid < self.l_pd_min_tokens
            if is_short_l_pd:
                body_tokens = total_valid
                tail_tokens = 0
            else:
                tail_tokens = total_valid % self._page_size
                body_tokens = total_valid - tail_tokens
                if body_tokens == 0:
                    # Single unaligned partial block -> short request passthrough
                    is_short_l_pd = True
                    body_tokens = total_valid
                    tail_tokens = 0

            body_arr = np.ascontiguousarray(gathered[:body_tokens])
            tail_arr = np.ascontiguousarray(gathered[body_tokens:]) if tail_tokens else None

            comp_role = "k" if plan.component_id == 0 else ("v" if plan.component_id == 1 else "state")
            body_spec = StateSpec(
                state_kind="paged_kv",
                dtype=self._dtype,
                shape=(body_tokens, num_layers * self._num_heads, self._head_dim),
                component=comp_role,  # type: ignore[arg-type]
                group_size=self.group_size,
            )

            active_codec = self._alt_passthrough if is_short_l_pd else self._codec
            # Encode body into slot buffer (or caller-provided output_bank)
            if output_bank is not None:
                if tail_tokens > 0:
                    raise UnsupportedCapabilityError(
                        "Raw-Tail chunks require retained provider slot buffers"
                    )
                codec_addr, codec_cap = output_bank[0]
                aux_addr, _ = output_bank[1]
                tail_addr = 0
                if slot.is_cuda:
                    assert isinstance(slot, _CudaScratchSlot)
                    with slot.pinned_pool.checkout(codec_cap) as ring_slot:
                        stage_mv = ring_slot.view(codec_cap)
                        codec_bytes = active_codec.encode_into(body_arr, stage_mv, spec=body_spec)
                        cudart = ctypes.CDLL("libcudart.so")
                        rc = cudart.cudaMemcpy(
                            ctypes.c_void_p(codec_addr),
                            ctypes.c_void_p(ring_slot.addr),
                            ctypes.c_size_t(codec_bytes),
                            ctypes.c_int(1),  # cudaMemcpyHostToDevice
                        )
                        if rc != 0:
                            raise RuntimeError(f"cudaMemcpy HostToDevice failed: {rc}")
                else:
                    codec_mv = memoryview((ctypes.c_ubyte * codec_cap).from_address(codec_addr)).cast("B")
                    codec_bytes = active_codec.encode_into(body_arr, codec_mv, spec=body_spec)
            else:
                codec_addr, codec_cap = slot.codec_addr, slot.codec_cap
                aux_addr = slot.aux_addr
                tail_addr = slot.tail_addr
                if slot.is_cuda:
                    assert isinstance(slot, _CudaScratchSlot)
                    with slot.pinned_pool.checkout(codec_cap) as ring_slot:
                        stage_mv = ring_slot.view(codec_cap)
                        codec_bytes = active_codec.encode_into(body_arr, stage_mv, spec=body_spec)
                        if ring_slot.torch_tensor is not None:
                            slot.codec_tensor[:codec_bytes].copy_(ring_slot.torch_tensor[:codec_bytes], non_blocking=False)
                        else:
                            import torch

                            slot.codec_tensor[:codec_bytes].copy_(torch.frombuffer(stage_mv[:codec_bytes], dtype=torch.uint8))
                else:
                    assert isinstance(slot, _HostPinnedScratchSlot)
                    codec_mv = memoryview(slot.codec_buf).cast("B")[:codec_cap]
                    codec_bytes = active_codec.encode_into(body_arr, codec_mv, spec=body_spec)

            raw_tail_bytes = 0
            if tail_arr is not None and tail_tokens > 0:
                tail_raw = memoryview(tail_arr).cast("B")
                raw_tail_bytes = tail_raw.nbytes
                if raw_tail_bytes > slot.tail_cap:
                    raise CapacityExceededError("Raw-Tail exceeds slot tail capacity")
                slot.write_tail(tail_raw)

            decoded_bytes = total_valid * num_layers * tok_elems * self._elem_bytes
            manifest = PagedStoreManifest(
                component_id=plan.component_id,
                lengths=(codec_bytes, 0, raw_tail_bytes),
                decoded_bytes=decoded_bytes,
                profile=bytes.fromhex(self.wire_profile),
                raw_passthrough=is_short_l_pd,
            )
            spans = (
                (codec_addr, codec_bytes),
                (aux_addr, 0),
                (tail_addr if raw_tail_bytes else 0, raw_tail_bytes),
            )
            ev = _CompletionEvent()
            if synchronize:
                ev.synchronize()
            return CompressedChunkResult(
                buffers=spans,
                descriptor=manifest.to_bytes(checksum=True, mooncake_strict_flags=True),
                decoded_bytes=decoded_bytes,
                event=ev,
            )

    def decompress(
        self,
        plan: PagedChunkPlan,
        lengths: tuple[int, ...],
        descriptor: bytes,
        *,
        synchronize: bool = False,
    ) -> Any:
        """Scatter-decode directly from slot buffers back into paged `block_ids`."""
        if self.runtime is not None:
            return self._decompress_gpu_runtime(
                plan, lengths, descriptor, synchronize=synchronize
            )

        import numpy as np

        slot = self._portable_slots[plan.slot_id]
        if slot.quarantined:
            raise QuarantinedSlotError(f"Slot {plan.slot_id} is quarantined")

        manifest = PagedStoreManifest.from_bytes(descriptor)
        accepted = {bytes.fromhex(self.wire_profile)}
        for alt in self.alternatives:
            accepted.add(bytes.fromhex(alt))
        if manifest.component_id != plan.component_id or manifest.profile not in accepted:
            raise FormatMismatchError("Incompatible wire_profile or K/V component in manifest")
        if len(lengths) != 3 or tuple(lengths) != manifest.lengths:
            raise FormatMismatchError("Segment lengths do not match inline MCSG manifest")

        codec_bytes, aux_bytes, raw_tail_bytes = lengths
        if codec_bytes > slot.codec_cap or aux_bytes > slot.aux_cap or raw_tail_bytes > slot.tail_cap:
            raise CapacityExceededError("Incoming segment exceeds slot buffer capacity")

        if len(plan.blocks) > 1:
            raise UnsupportedCapabilityError(
                f"Portable PagedKVCodecProvider supports 1 block-group per plan, got {len(plan.blocks)}"
            )
        block_ids = plan.blocks[0] if plan.blocks else []
        if not block_ids:
            raise ValueError("plan.blocks must contain at least one block id")
        if any(not 0 <= bid < self._num_blocks for bid in block_ids):
            raise IndexError("block_id out of paged pool bounds")
        max_possible_tokens = len(block_ids) * self._page_size
        total_valid = int(plan.valid_tokens.get(0, max_possible_tokens))
        num_layers = len(self._layer_names)
        expected_decoded = total_valid * num_layers * self._num_heads * self._head_dim * self._elem_bytes
        if manifest.decoded_bytes != expected_decoded:
            raise FormatMismatchError(
                f"Decoded byte count mismatch: manifest={manifest.decoded_bytes}, expected={expected_decoded}"
            )

        with self._bank_locks[plan.bank_id], slot.lock:
            per_tok_bytes = num_layers * self._num_heads * self._head_dim * self._elem_bytes
            tail_tokens = raw_tail_bytes // per_tok_bytes
            body_tokens = total_valid - tail_tokens

            restored = np.empty(
                (total_valid, num_layers, self._num_heads, self._head_dim),
                dtype=self._np_storage_dtype(),
            )
            if body_tokens > 0:
                comp_role = "k" if plan.component_id == 0 else ("v" if plan.component_id == 1 else "state")
                body_spec = StateSpec(
                    state_kind="paged_kv",
                    dtype=self._dtype,
                    shape=(body_tokens, num_layers * self._num_heads, self._head_dim),
                    component=comp_role,  # type: ignore[arg-type]
                    group_size=self.group_size,
                )
                frame_raw = (
                    memoryview(slot.read_codec(codec_bytes))
                    if slot.is_cuda
                    else memoryview(slot.codec_buf).cast("B")[:codec_bytes]
                )
                body_dst_mv = memoryview(restored[:body_tokens]).cast("B")
                hdr = FrameHeader.from_bytes(frame_raw)
                is_alt_passthrough = (
                    manifest.raw_passthrough
                    or hdr.codec_id_tag == self._alt_passthrough.tag
                    or (
                        bool(self._alt_profile)
                        and manifest.profile == bytes.fromhex(self._alt_profile)
                    )
                )
                active_decoder = (
                    self._alt_passthrough if is_alt_passthrough else self._codec
                )
                active_decoder.decode_into(frame_raw, body_dst_mv, spec=body_spec)

            if tail_tokens > 0:
                tail_dst_mv = memoryview(restored[body_tokens:]).cast("B")
                tail_dst_mv[:] = (
                    memoryview(slot.read_tail(raw_tail_bytes))
                    if slot.is_cuda
                    else memoryview(slot.tail_buf).cast("B")[:raw_tail_bytes]
                )

            # Scatter directly back into paged pool blocks (leaving trailing tokens beyond valid_tokens untouched!)
            cursor = 0
            for bid in block_ids:
                take = min(self._page_size, total_valid - cursor)
                if take <= 0:
                    break
                for l_idx, lname in enumerate(self._layer_names):
                    part_pool = self._kv_caches[lname][plan.component_id]
                    self._scatter_page_slice(part_pool, bid, take, restored[cursor : cursor + take, l_idx])
                cursor += take

            ev = _CompletionEvent()
            if synchronize:
                ev.synchronize()
            return ev

    def synchronize_slot(self, slot_id: int) -> None:
        if self.runtime is not None:
            streams = getattr(self.runtime, "streams", None)
            if streams is None or not 0 <= slot_id < len(streams):
                raise QuarantinedSlotError(f"Missing stream for slot {slot_id}")
            streams[slot_id].synchronize()
            return
        if not 0 <= slot_id < len(self._portable_slots):
            raise QuarantinedSlotError(f"Invalid slot_id {slot_id}")
        if self._portable_slots[slot_id].quarantined:
            raise QuarantinedSlotError(f"Slot {slot_id} failed fence and is quarantined")

    def quarantine_slot(self, slot_id: int) -> None:
        if self.runtime is None and 0 <= slot_id < len(self._portable_slots):
            self._portable_slots[slot_id].quarantined = True

    @property
    def pinned_pool(self) -> PinnedRingBufferPool:
        if self._pinned_pool is None:
            self._pinned_pool = PinnedRingBufferPool(
                4 * 1024 * 1024,
                ring_size=max(4, self._configured_slots * self.banks),
                prefer_cuda_pinned=True,
            )
        return self._pinned_pool

    def ensure_pinned_pool(self, min_slot_bytes: int) -> PinnedRingBufferPool:
        need = max(64, int(min_slot_bytes))
        if self._pinned_pool is None or self._pinned_pool.slot_bytes < need:
            self._pinned_pool = PinnedRingBufferPool(
                need,
                ring_size=max(4, self._configured_slots * self.banks),
                prefer_cuda_pinned=True,
            )
        return self._pinned_pool

    def encode_layers_batch(
        self,
        plans: Sequence[PagedChunkPlan],
        *,
        output_banks: Sequence[tuple[BufferSpan, BufferSpan] | None] | None = None,
        synchronize: bool = True,
    ) -> list[CompressedChunkResult]:
        """Fused multi-chunk / K+V batch dispatch with single end-of-wave synchronization fence."""
        if not plans:
            return []
        if len({p.slot_id for p in plans}) != len(plans):
            raise ValueError("Concurrent plans must use distinct slots")
        if output_banks is not None and len(output_banks) != len(plans):
            raise ValueError("output_banks length must match plans length")
        results: list[CompressedChunkResult] = []
        for i, pl in enumerate(plans):
            bank = None if output_banks is None else output_banks[i]
            results.append(self.compress(pl, output_bank=bank, synchronize=False))
        if synchronize:
            for res in results:
                if res.event is not None and hasattr(res.event, "synchronize"):
                    res.event.synchronize()
        return results

    def decode_layers_batch(
        self,
        plans: Sequence[PagedChunkPlan],
        lengths_list: Sequence[tuple[int, ...]],
        descriptors: Sequence[bytes],
        *,
        synchronize: bool = False,
    ) -> list[Any]:
        """Fused multi-chunk / K+V batch decode with single end-of-wave synchronization fence."""
        if not (len(plans) == len(lengths_list) == len(descriptors)):
            raise ValueError("plans, lengths_list, and descriptors must have identical length")
        if not plans:
            return []
        if len({p.slot_id for p in plans}) != len(plans):
            raise ValueError("Concurrent plans must use distinct slots")
        events: list[Any] = []
        for pl, lens, desc in zip(plans, lengths_list, descriptors, strict=True):
            events.append(self.decompress(pl, lens, desc, synchronize=False))
        if synchronize:
            for ev in events:
                if ev is not None and hasattr(ev, "synchronize"):
                    ev.synchronize()
        return events

    def supports_codec_tag(self, tag: int) -> bool:
        t = int(tag) & 0xFFFFFFFF
        if self.runtime is not None:
            return t == codec_tag(self.preset) or t == codec_tag("kvserve-gpu-3stage")
        return t in (self._codec.tag, self._alt_passthrough.tag)

    def _copy_span_to_host(self, addr: int, nbytes: int) -> bytes:
        if nbytes <= 0 or addr == 0:
            return b""
        if self.runtime is None:
            slot0 = self._portable_slots[0] if self._portable_slots else None
            if slot0 is not None and not slot0.is_cuda:
                return bytes(memoryview((ctypes.c_ubyte * nbytes).from_address(addr)).cast("B"))
        pool = self.ensure_pinned_pool(max(4096, nbytes))
        with pool.checkout(nbytes) as ring_slot:
            cudart = ctypes.CDLL("libcudart.so")
            rc = cudart.cudaMemcpy(
                ctypes.c_void_p(ring_slot.addr),
                ctypes.c_void_p(addr),
                ctypes.c_size_t(nbytes),
                ctypes.c_int(2),  # cudaMemcpyDeviceToHost
            )
            if rc != 0:
                raise RuntimeError(f"cudaMemcpy DeviceToHost failed: {rc}")
            return bytes(ring_slot.view(nbytes))

    def _copy_host_to_span(self, data: bytes | memoryview, addr: int) -> None:
        mv = data if isinstance(data, memoryview) else memoryview(data)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        if mv.nbytes == 0:
            return
        if self.runtime is None:
            slot0 = self._portable_slots[0] if self._portable_slots else None
            if slot0 is not None and not slot0.is_cuda:
                memoryview((ctypes.c_ubyte * mv.nbytes).from_address(addr)).cast("B")[:] = mv
                return
        pool = self.ensure_pinned_pool(max(4096, mv.nbytes))
        with pool.checkout(mv.nbytes) as ring_slot:
            ring_slot.view(mv.nbytes)[:] = mv
            cudart = ctypes.CDLL("libcudart.so")
            rc = cudart.cudaMemcpy(
                ctypes.c_void_p(addr),
                ctypes.c_void_p(ring_slot.addr),
                ctypes.c_size_t(mv.nbytes),
                ctypes.c_int(1),  # cudaMemcpyHostToDevice
            )
            if rc != 0:
                raise RuntimeError(f"cudaMemcpy HostToDevice failed: {rc}")

    def export_tier_frame(self, plan: PagedChunkPlan, result: CompressedChunkResult) -> bytes:
        """Export an already-compressed chunk as an `MCKVHDR1` frame (Compress-Once, Tier-Through)."""
        if result.event is not None and hasattr(result.event, "synchronize"):
            result.event.synchronize()
        manifest = PagedStoreManifest.from_bytes(result.descriptor)
        c_len, a_len, t_len = manifest.lengths
        seg0 = self._copy_span_to_host(result.buffers[0][0], c_len)

        # Portable slot with no aux/tail is already a self-contained MCKVHDR1 frame!
        if self.runtime is None and a_len == 0 and t_len == 0 and len(seg0) >= FRAME_HEADER_BYTES and seg0[:8] == b"MCKVHDR1":
            return seg0

        seg1 = self._copy_span_to_host(result.buffers[1][0], a_len) if a_len > 0 else b""
        seg2 = self._copy_span_to_host(result.buffers[2][0], t_len) if t_len > 0 else b""
        envelope_payload = result.descriptor + seg0 + seg1 + seg2
        comp_role = "k" if plan.component_id == 0 else ("v" if plan.component_id == 1 else "state")
        elem_count = result.decoded_bytes // max(1, self._elem_bytes)
        pcrc = fast_crc32(envelope_payload)
        hdr = FrameHeader(
            codec_id_tag=codec_tag(self.preset),
            dtype=self._dtype,
            flags=FLAG_HAS_RAW_TAIL | FLAG_CRC32_PRESENT,
            element_count=elem_count,
            payload_bytes=len(envelope_payload),
            group_size=self.group_size,
            state_kind="paged_kv",
            component=comp_role,  # type: ignore[arg-type]
            shape=(elem_count,),
            payload_crc32=pcrc,
        )
        return hdr.to_bytes() + envelope_payload

    def import_tier_frame(
        self,
        plan: PagedChunkPlan,
        frame: bytes | bytearray | memoryview,
        *,
        synchronize: bool = False,
    ) -> Any:
        """Restore an `MCKVHDR1` tier-through frame directly on target device or via `alternatives`."""
        mv = frame if isinstance(frame, memoryview) else memoryview(frame)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        hdr = FrameHeader.from_bytes(mv)
        end = hdr.payload_offset + hdr.payload_bytes
        if mv.nbytes != end:
            raise FormatMismatchError(f"Tier frame size mismatch: {mv.nbytes} != {end}")
        payload_mv = mv[hdr.payload_offset:end]
        if (hdr.flags & FLAG_CRC32_PRESENT) and fast_crc32(payload_mv) != hdr.payload_crc32:
            raise FormatMismatchError("Tier frame payload CRC32 corrupted")

        if hdr.dtype != self._dtype or hdr.component != plan.component_label:
            raise FormatMismatchError("Tier frame dtype or component does not match target")
        # 1. Envelope frame carrying [64B MCSG descriptor || seg0 || seg1 || seg2]
        if hdr.flags & FLAG_HAS_RAW_TAIL:
            if payload_mv.nbytes < MANIFEST_HEADER_BYTES:
                raise FormatMismatchError("Truncated MCSG envelope in tier frame")
            desc = bytes(payload_mv[:MANIFEST_HEADER_BYTES])
            manifest = PagedStoreManifest.from_bytes(desc)
            if len(manifest.lengths) != 3 or manifest.component_id != plan.component_id:
                raise FormatMismatchError("Invalid tier envelope segments or component")
            if manifest.profile.hex() not in (self.wire_profile, *self.alternatives):
                raise FormatMismatchError("Tier envelope wire profile mismatch")
            c_len, a_len, t_len = manifest.lengths
            if payload_mv.nbytes != MANIFEST_HEADER_BYTES + c_len + a_len + t_len:
                raise FormatMismatchError("Tier envelope segment sizes mismatch")
            if self.supports_codec_tag(hdr.codec_id_tag):
                spans = self.slot_buffers(plan.slot_id)
                for size, (addr, cap) in zip(manifest.lengths, spans, strict=True):
                    if size > cap or (size and not addr):
                        raise CapacityExceededError("Incoming tier segment exceeds slot capacity")
                off = MANIFEST_HEADER_BYTES
                if c_len > 0:
                    self._copy_host_to_span(payload_mv[off : off + c_len], spans[0][0])
                    off += c_len
                if a_len > 0:
                    self._copy_host_to_span(payload_mv[off : off + a_len], spans[1][0])
                    off += a_len
                if t_len > 0:
                    self._copy_host_to_span(payload_mv[off : off + t_len], spans[2][0])
                return self.decompress(plan, manifest.lengths, desc, synchronize=synchronize)
            raise FormatMismatchError(
                f"Target PagedKVCodecProvider ({self.preset!r}) cannot natively decode hardware envelope tag {hdr.codec_id_tag:#010x}"
            )

        # 2. Direct single-segment MCKVHDR1 frame: direct slot decode if natively supported
        if self.runtime is None and self.supports_codec_tag(hdr.codec_id_tag):
            slot = self._portable_slots[plan.slot_id]
            if mv.nbytes > slot.codec_cap:
                raise CapacityExceededError("Tier frame exceeds slot codec capacity")
            slot.write_codec(mv)
            is_raw = hdr.codec_id_tag == self._alt_passthrough.tag
            decoded_bytes = hdr.element_count * element_nbytes(hdr.dtype)
            manifest = PagedStoreManifest(
                component_id=plan.component_id,
                lengths=(mv.nbytes, 0, 0),
                decoded_bytes=decoded_bytes,
                profile=bytes.fromhex(self.wire_profile),
                raw_passthrough=is_raw,
            )
            return self.decompress(
                plan,
                manifest.lengths,
                manifest.to_bytes(checksum=True, mooncake_strict_flags=True),
                synchronize=synchronize,
            )

        # 3. Cross-codec fallback via CodecZoo (`alternatives` route -> scatter into paged blocks)
        import numpy as np

        fmt = codec_id_for_tag(hdr.codec_id_tag)
        if fmt is None:
            raise FormatMismatchError(f"Unknown tier frame codec tag {hdr.codec_id_tag:#010x}")
        fallback_dec = load_codec(fmt, threads=self._threads)
        if len(plan.blocks) != 1 or not self._layer_names:
            raise FormatMismatchError("Tier fallback requires one bound block group")
        block_ids = plan.blocks[0]
        total_valid = int(plan.valid_tokens.get(0, len(block_ids) * self._page_size))
        if not 0 < total_valid <= len(block_ids) * self._page_size or any(
            not 0 <= bid < self._num_blocks for bid in block_ids
        ):
            raise FormatMismatchError("Invalid tier fallback block geometry")
        num_layers = len(self._layer_names)
        restored = np.empty(
            (total_valid, num_layers, self._num_heads, self._head_dim),
            dtype=self._np_storage_dtype(),
        )
        if hdr.element_count != restored.size:
            raise FormatMismatchError("Tier frame element count does not match target")
        written = fallback_dec.decode_into(mv, memoryview(restored).cast("B"))
        if written != restored.nbytes:
            raise FormatMismatchError("Incomplete tier frame decode")
        cursor = 0
        for bid in block_ids:
            take = min(self._page_size, total_valid - cursor)
            if take <= 0:
                break
            for l_idx, lname in enumerate(self._layer_names):
                part_pool = self._kv_caches[lname][plan.component_id]
                self._scatter_page_slice(part_pool, bid, take, restored[cursor : cursor + take, l_idx])
            cursor += take
        ev = _CompletionEvent()
        if synchronize:
            ev.synchronize()
        return ev

    def shutdown(self) -> None:
        if self.runtime is not None and hasattr(self.runtime, "shutdown"):
            self.runtime.shutdown()
        self._portable_slots.clear()
        self._kv_caches.clear()

    def __enter__(self) -> PagedKVCodecProvider:
        return self

    def __exit__(self, *_: Any) -> None:
        self.shutdown()

    def _np_storage_dtype(self) -> Any:
        import numpy as np

        if self._dtype == "fp32":
            return np.dtype("<f4")
        if self._dtype == "fp16":
            return np.dtype("<f2")
        if self._dtype == "bf16":
            return np.dtype("<u2")  # Raw 16-bit BF16 storage words
        return np.dtype(np.uint8)

    def _to_np_storage(self, page_obj: Any) -> Any:
        import numpy as np

        if hasattr(page_obj, "detach") and hasattr(page_obj, "cpu"):
            import torch

            t = page_obj.detach().cpu().contiguous()
            arr = t.view(torch.uint16).numpy() if t.dtype == torch.bfloat16 else t.numpy()
        else:
            arr = np.asarray(page_obj).view(self._np_storage_dtype())
        return np.swapaxes(arr, 0, 1) if self._layout == "HND" else arr

    def _scatter_page_slice(self, part_pool: Any, bid: int, take: int, src_np: Any) -> None:
        import numpy as np

        oriented = np.swapaxes(src_np, 0, 1) if self._layout == "HND" else src_np
        if hasattr(part_pool, "detach") and hasattr(part_pool, "device"):
            import torch

            target = part_pool[bid, :, :take] if self._layout == "HND" else part_pool[bid, :take]
            if target.dtype == torch.bfloat16:
                t_src = torch.from_numpy(np.ascontiguousarray(oriented)).view(torch.bfloat16).to(target.device)
            else:
                t_src = torch.from_numpy(np.ascontiguousarray(oriented)).to(target.device, dtype=target.dtype)
            target.copy_(t_src)
        else:
            if self._layout == "HND":
                part_pool[bid, :, :take] = oriented.view(part_pool.dtype)
            else:
                part_pool[bid, :take] = oriented.view(part_pool.dtype)

    def requires_in_place_encode(self, plan: PagedChunkPlan) -> bool:
        if self.runtime is not None:
            tail_fn = getattr(getattr(self.runtime, "layout", None), "raw_tail_bytes", None)
            if callable(tail_fn):
                return int(tail_fn(plan.component_id, plan.valid_tokens)) != 0
            return self.slot_buffers(plan.slot_id)[2][1] != 0
        block_ids = plan.blocks[0] if plan.blocks else []
        total_valid = int(plan.valid_tokens.get(0, len(block_ids) * self._page_size))
        if total_valid < self.l_pd_min_tokens:
            return False
        return (total_valid % self._page_size) != 0

    def _compress_gpu_runtime(
        self,
        plan: PagedChunkPlan,
        *,
        output_bank: Any = None,
        synchronize: bool = True,
    ) -> CompressedChunkResult:
        def _span_of(buf: Any) -> BufferSpan:
            if buf is None:
                return (0, 0)
            if isinstance(buf, tuple) and len(buf) == 2:
                return (int(buf[0]), int(buf[1]))
            return (int(buf.data_ptr()), int(buf.numel()) * int(buf.element_size()))

        if output_bank is not None:
            if self.requires_in_place_encode(plan):
                raise UnsupportedCapabilityError("Raw-tail chunks require a retained codec slot")
            out_buf, aux_buf = output_bank[0], output_bank[1]
            fn = getattr(self.runtime, "compress_into", None) or getattr(self.runtime, "encode_into", None)
            if not callable(fn):
                raise UnsupportedCapabilityError("Runtime lacks compress_into/encode_into")
            enc = fn(
                plan.slot_id,
                plan.blocks,
                plan.component_id,
                valid_tokens_by_group=plan.valid_tokens,
                output=out_buf,
                auxiliary=aux_buf,
            )
            base = (_span_of(out_buf), _span_of(aux_buf), (0, 0))
        else:
            enc = self.runtime.compress(
                plan.slot_id,
                plan.blocks,
                plan.component_id,
                valid_tokens_by_group=plan.valid_tokens,
            )
            base = self.slot_buffers(plan.slot_id)
        ev = getattr(enc, "event", None)
        if synchronize and ev is not None:
            ev.synchronize()
        try:
            c_bytes = int(enc.codec_bytes)
        except RuntimeError:
            if ev is not None:
                ev.synchronize()
            c_bytes = int(enc.codec_bytes)
        aux_bytes = int(self.runtime.aux_bytes(plan.component_id, plan.valid_tokens))
        raw_tail = int(getattr(enc, "raw_tail_bytes", 0))
        if raw_tail and (not base[2][0] or raw_tail > base[2][1]):
            raise FormatMismatchError("Compressed raw_tail exceeds the output span")
        manifest = PagedStoreManifest(
            component_id=plan.component_id,
            lengths=(c_bytes, aux_bytes, raw_tail),
            decoded_bytes=int(enc.u8_bytes),
            profile=bytes.fromhex(self.wire_profile),
        )
        spans = tuple((a, n) for (a, _), n in zip(base, manifest.lengths, strict=True))
        return CompressedChunkResult(
            buffers=spans,
            descriptor=manifest.to_bytes(),
            decoded_bytes=int(enc.u8_bytes),
            event=ev,
        )

    def _decompress_gpu_runtime(
        self,
        plan: PagedChunkPlan,
        lengths: tuple[int, ...],
        descriptor: bytes,
        *,
        synchronize: bool = False,
    ) -> Any:
        manifest = PagedStoreManifest.from_bytes(descriptor)
        primary = bytes.fromhex(self.wire_profile)
        accepted = (primary, *(bytes.fromhex(a) for a in self.alternatives))
        if manifest.component_id != plan.component_id or manifest.profile not in accepted:
            raise FormatMismatchError("Incompatible compressed chunk profile or part")
        if len(manifest.lengths) != 3 or tuple(lengths) != manifest.lengths:
            raise FormatMismatchError("GPU paged manifest mismatch")
        codec_bytes, aux_bytes, raw_tail_bytes = manifest.lengths
        if aux_bytes != int(self.runtime.aux_bytes(plan.component_id, plan.valid_tokens)):
            raise FormatMismatchError("Compressed auxiliary bytes mismatch geometry")
        layout = getattr(self.runtime, "layout", None)
        if (
            getattr(self.runtime.slots[plan.slot_id], "raw_tail", None) is not None
            and hasattr(layout, "raw_tail_bytes")
            and raw_tail_bytes != int(layout.raw_tail_bytes(plan.component_id, plan.valid_tokens))
        ):
            raise FormatMismatchError("Compressed raw_tail bytes mismatch geometry")
        kw: dict[str, Any] = {"valid_tokens_by_group": plan.valid_tokens}
        if manifest.profile != primary:
            kw["wire_profile"] = manifest.profile.hex()
        ev = self.runtime.decompress(
            plan.slot_id,
            plan.blocks,
            plan.component_id,
            codec_bytes,
            manifest.decoded_bytes,
            **kw,
        )
        if synchronize and ev is not None and hasattr(ev, "synchronize"):
            ev.synchronize()
        return ev
