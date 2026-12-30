"""Dual-path physical providers: `PagedKVCodecProvider` and `HostCodecProvider`."""

from .host import HostCodecProvider
from .paged import (
    CompressedChunkResult,
    KV_CODEC_FORMAT_ID,
    PagedChunkPlan,
    PagedKVCodecProvider,
    ResourceRequirements,
)

__all__ = [
    "CompressedChunkResult",
    "HostCodecProvider",
    "KV_CODEC_FORMAT_ID",
    "PagedChunkPlan",
    "PagedKVCodecProvider",
    "ResourceRequirements",
]
