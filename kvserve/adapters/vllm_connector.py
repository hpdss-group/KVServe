"""vLLM KV Connector v1 Compression Adapter (fused multi-chunk batch + zero overhead when disabled).

Aligned with vLLM RFC #59538 / PR #61085 (`vllm.distributed.kv_transfer.kv_connector.v1.compression.ChunkIO`).
Requires ZERO `import vllm` at module load or runtime.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..core.spec import BufferSpan
from ..providers.paged import PagedChunkPlan, PagedKVCodecProvider, ResourceRequirements


def is_vllm_compression_enabled(kv_transfer_config: Any) -> bool:
    """Fast opt-in gate: returns False with zero runtime allocation when disabled."""
    if kv_transfer_config is None:
        return False
    extra = (
        kv_transfer_config.get("kv_connector_extra_config", kv_transfer_config)
        if isinstance(kv_transfer_config, dict)
        else getattr(kv_transfer_config, "kv_connector_extra_config", None)
    )
    if not isinstance(extra, dict):
        return False
    comp = extra.get("compression")
    if isinstance(comp, dict):
        return bool(comp.get("enabled", False) or comp.get("enable-compression-pipeline", False) or comp.get("preset"))
    return bool(comp)


@dataclass(frozen=True)
class VLLMCompressedChunk:
    """Matches `vllm.distributed.kv_transfer.kv_connector.v1.compression.CompressedChunk`."""

    buffers: tuple[BufferSpan, ...]
    descriptor: bytes
    event: Any


class VLLMChunkIOAdapter:
    """Implements vLLM PR #61085 `ChunkIO` directly atop `PagedKVCodecProvider`."""

    def __init__(
        self,
        provider: PagedKVCodecProvider | None = None,
        *,
        preset: str = "kvserve-gpu-3stage",
        slot_count: int = 4,
        banks: int = 2,
        chunk_tokens: int = 256,
        logical_blocks_per_chunk: int | None = None,
        l_pd_min_tokens: int = 32,
        wire_version: int = 2,
    ) -> None:
        self.provider = provider or PagedKVCodecProvider(
            preset=preset,
            slot_count=slot_count,
            banks=banks,
            chunk_tokens=chunk_tokens,
            logical_blocks_per_chunk=logical_blocks_per_chunk,
            l_pd_min_tokens=l_pd_min_tokens,
            wire_version=wire_version,
        )

    @classmethod
    def from_extra_config(cls, extra_config: dict[str, Any] | None) -> VLLMChunkIOAdapter | None:
        if not is_vllm_compression_enabled(extra_config):
            return None
        root = extra_config or {}
        inner = root.get("kv_connector_extra_config", root) if isinstance(root, dict) else {}
        comp = inner.get("compression", {}) if isinstance(inner, dict) else {}
        if not isinstance(comp, dict):
            comp = {}
        has_explicit_tokens = "chunk_tokens" in comp
        lblocks = (
            None
            if has_explicit_tokens or "logical_blocks_per_chunk" not in comp
            else int(comp["logical_blocks_per_chunk"])
        )
        return cls(
            preset=str(comp.get("preset", "kvserve-gpu-3stage")),
            slot_count=int(comp.get("slot_count", 4)),
            banks=int(comp.get("banks", 2)),
            chunk_tokens=int(comp.get("chunk_tokens", 256)),
            logical_blocks_per_chunk=lblocks,
            l_pd_min_tokens=int(comp.get("l_pd_min_tokens", 32)),
            wire_version=int(comp.get("wire_version", 2)),
        )

    @property
    def wire_profile(self) -> str:
        return self.provider.wire_profile

    def resource_requirements(
        self, kv_cache_specs: dict[str, Any], profile: dict[str, Any] | None = None
    ) -> ResourceRequirements:
        return self.provider.resource_requirements(kv_cache_specs, profile or {})

    def bind_kv_caches(
        self,
        kv_caches: dict[str, Any],
        group_indices: dict[str, int] | None = None,
        *,
        is_producer: bool | None = None,
    ) -> VLLMChunkIOAdapter:
        role = "both" if is_producer is None else ("encode" if is_producer else "decode")
        self.provider.bind_kv_caches(kv_caches, group_indices, execution=role)  # type: ignore[arg-type]
        return self

    def registered_memory(self) -> list[BufferSpan]:
        return self.provider.registered_memory()

    def slot_buffers(self, slot_id: int) -> tuple[BufferSpan, ...]:
        return self.provider.slot_buffers(slot_id)

    def plan(
        self,
        slot_id: int,
        blocks: list[list[int]],
        kv_part: int,
        valid_tokens: dict[int, int],
    ) -> PagedChunkPlan:
        return self.provider.plan_chunk(slot_id, blocks, kv_part, valid_tokens)

    def compress(self, plan: PagedChunkPlan) -> VLLMCompressedChunk:
        res = self.provider.compress(plan)
        return VLLMCompressedChunk(res.buffers, res.descriptor, res.event)

    def compress_batch(
        self, plans: Sequence[PagedChunkPlan], *, synchronize: bool = True
    ) -> list[VLLMCompressedChunk]:
        results = self.provider.encode_layers_batch(plans, synchronize=synchronize)
        return [VLLMCompressedChunk(r.buffers, r.descriptor, r.event) for r in results]

    def decompress(
        self, plan: PagedChunkPlan, lengths: tuple[int, ...], descriptor: bytes
    ) -> Any:
        return self.provider.decompress(plan, lengths, descriptor, synchronize=False)

    def decompress_batch(
        self,
        plans: Sequence[PagedChunkPlan],
        lengths_list: Sequence[tuple[int, ...]],
        descriptors: Sequence[bytes],
        *,
        synchronize: bool = False,
    ) -> list[Any]:
        return self.provider.decode_layers_batch(
            plans, lengths_list, descriptors, synchronize=synchronize
        )

    def shutdown(self) -> None:
        self.provider.shutdown()

    def __enter__(self) -> VLLMChunkIOAdapter:
        return self

    def __exit__(self, *_: Any) -> None:
        self.shutdown()
