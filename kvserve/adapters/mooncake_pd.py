"""Mooncake Transfer Engine P/D Adapter (fused multi-chunk batch + Tier-Through export/import).

Aligned with Mooncake RFC #6033 (`mooncake.compression.pd_session`, `PD_PROTOCOL_VERSION = 3`).
Registered under `mooncake.compression.providers` entry-point without importing Mooncake.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..core.errors import (
    CapacityExceededError,
    FormatMismatchError,
    UnsupportedCapabilityError,
)
from ..core.spec import BufferSpan, ExecutionRole
from ..providers.paged import CompressedChunkResult, PagedChunkPlan, PagedKVCodecProvider

PD_PROTOCOL_VERSION = 3


def is_pd_compression_enabled(config: dict[str, Any] | None) -> bool:
    """Fast check returning False with zero kernel/provider imports when disabled."""
    if not config:
        return False
    comp = config.get("compression", config)
    if not isinstance(comp, dict):
        return bool(comp)
    return bool(
        comp.get("enabled", False)
        or comp.get("enable-compression-pipeline", False)
        or comp.get("preset")
    )


def create_mooncake_paged_provider(
    runtime: Any = None, **kwargs: Any
) -> PagedKVCodecProvider:
    """Entry-point factory for `mooncake.compression.providers`."""
    return PagedKVCodecProvider(runtime=runtime, **kwargs)


@dataclass(frozen=True)
class PDNegotiatedPeer:
    selected_profile: str
    page_size: int
    slot_ptrs: tuple[tuple[int, ...], ...]
    slot_capacities: tuple[tuple[int, ...], ...]


class MooncakePDAdapter:
    """Ultra-thin Mooncake Transfer Engine P/D bridge over `PagedKVCodecProvider`."""

    def __init__(
        self,
        provider: PagedKVCodecProvider | None = None,
        *,
        page_size: int = 16,
        execution: ExecutionRole = "both",
        epoch: str = "epoch-0",
        **provider_kwargs: Any,
    ) -> None:
        self.provider = provider or PagedKVCodecProvider(**provider_kwargs)
        self.page_size = int(page_size)
        self.execution: ExecutionRole = execution
        self.epoch = str(epoch)

    def build_registration(self, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.page_size <= 0:
            raise ValueError("page_size must be positive")
        slots = [
            {"ptrs": [a for a, _ in bufs], "capacities": [c for _, c in bufs]}
            for bufs in (
                self.provider.slot_buffers(i) for i in range(self.provider.slot_count())
            )
        ]
        reg: dict[str, Any] = {
            "version": PD_PROTOCOL_VERSION,
            "profile": self.provider.wire_profile,
            "execution": self.execution,
            "page_size": self.page_size,
            "static_offset_prefetch_supported": False,
            "slots": slots,
            **(extra or {}),
        }
        if self.execution in ("decode", "both") and self.provider.alternatives:
            reg["alternatives"] = [
                {**reg, "profile": alt}
                for alt in self.provider.alternatives
                if alt != self.provider.wire_profile
            ]
        return reg

    def negotiate_peer(
        self,
        peer_registration: dict[str, Any],
        *,
        local_role: ExecutionRole = "encode",
    ) -> PDNegotiatedPeer:
        if not isinstance(peer_registration, dict):
            raise FormatMismatchError("Peer registration must be a dict")
        supported = (self.provider.wire_profile,)
        if local_role != "encode":
            supported += self.provider.alternatives
        candidates = (peer_registration, *peer_registration.get("alternatives", ()))
        selected = next(
            (
                c
                for c in candidates
                if isinstance(c, dict)
                and c.get("version") == PD_PROTOCOL_VERSION
                and c.get("profile") in supported
            ),
            None,
        )
        if selected is None:
            raise FormatMismatchError(f"No compatible P/D wire_profile in {supported}")
        peer_role = selected.get("execution", "decode")
        if local_role == peer_role != "both":
            raise UnsupportedCapabilityError(f"Incompatible P/D roles: {local_role} vs {peer_role}")
        if int(selected.get("page_size", 0)) != self.page_size:
            raise FormatMismatchError("Peer page_size mismatch")
        slots = selected.get("slots", [])
        if not isinstance(slots, list) or not slots:
            raise FormatMismatchError("Peer exposes no receive slots")
        ptrs = tuple(tuple(int(p) for p in s["ptrs"]) for s in slots)
        caps = tuple(tuple(int(c) for c in s["capacities"]) for s in slots)
        return PDNegotiatedPeer(str(selected["profile"]), self.page_size, ptrs, caps)

    @staticmethod
    def plan_rdma_blocks(
        source_spans: Sequence[BufferSpan],
        peer: PDNegotiatedPeer,
        receive_slot_id: int,
    ) -> list[tuple[int, int, int]]:
        """Build bounds-checked `(src_addr, dst_addr, nbytes)` RDMA transfer tuples."""
        ptrs, caps = peer.slot_ptrs[receive_slot_id], peer.slot_capacities[receive_slot_id]
        if len(source_spans) != len(caps):
            raise FormatMismatchError("Segment count mismatch against peer slot")
        blocks: list[tuple[int, int, int]] = []
        for (src, length), dst, cap in zip(source_spans, ptrs, caps, strict=True):
            if length < 0 or length > cap:
                raise CapacityExceededError(f"Span {length} B > peer slot capacity {cap} B")
            if length > 0:
                if src <= 0 or dst <= 0:
                    raise ValueError("Non-zero RDMA span requires valid pointers")
                blocks.append((src, dst, length))
        return blocks

    def compress_batch(
        self,
        plans: Sequence[PagedChunkPlan],
        *,
        synchronize: bool = True,
    ) -> list[CompressedChunkResult]:
        """Fused multi-chunk / K+V batch dispatch via `PagedKVCodecProvider.encode_layers_batch`."""
        return self.provider.encode_layers_batch(plans, synchronize=synchronize)

    def decompress_batch(
        self,
        plans: Sequence[PagedChunkPlan],
        lengths_list: Sequence[tuple[int, ...]],
        descriptors: Sequence[bytes],
        *,
        synchronize: bool = False,
    ) -> list[Any]:
        """Fused multi-chunk / K+V batch decode via `PagedKVCodecProvider.decode_layers_batch`."""
        return self.provider.decode_layers_batch(
            plans, lengths_list, descriptors, synchronize=synchronize
        )

    def close(self) -> None:
        self.provider.shutdown()

    def __enter__(self) -> MooncakePDAdapter:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
