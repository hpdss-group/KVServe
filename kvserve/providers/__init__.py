"""Dual-path physical providers: `PagedKVCodecProvider`, `HostCodecProvider`, and `PinnedRingBufferPool`."""

from .host import HostCodecProvider, is_preencoded_frame
from .paged import (
    CompressedChunkResult,
    KV_CODEC_FORMAT_ID,
    PagedChunkPlan,
    PagedKVCodecProvider,
    ResourceRequirements,
)
from .pinned_pool import PinnedRingBufferPool

__all__ = [
    "CompressedChunkResult",
    "HostCodecProvider",
    "KV_CODEC_FORMAT_ID",
    "PagedChunkPlan",
    "PagedKVCodecProvider",
    "PinnedRingBufferPool",
    "ResourceRequirements",
    "is_preencoded_frame",
]
