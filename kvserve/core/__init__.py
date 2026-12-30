"""Core contracts, headers, stateless pipeline, and Algorithm Zoo."""

from __future__ import annotations

from typing import Any

from .errors import (
    BatchItemResult,
    CapacityExceededError,
    CompressionError,
    FormatMismatchError,
    QuarantinedSlotError,
    UnsupportedCapabilityError,
)
from .header import (
    FRAME_HEADER_BYTES,
    MANIFEST_HEADER_BYTES,
    MC_CODEC_PREFIX,
    FrameHeader,
    PagedStoreManifest,
    format_partition_key,
    format_storage_key,
    parse_storage_key,
)
from .spec import (
    BufferSpan,
    CodecCapabilities,
    HostBufferView,
    StateSpec,
    coerce_host_view,
    writable_bytes_view,
)

_REGISTRY_EXPORTS = {
    "CodecPresetInfo",
    "HybridLayerRouter",
    "list_codecs",
    "load_codec",
    "register_codec",
}


def __getattr__(name: str) -> Any:
    if name == "StatelessPipelineCodec":
        from .pipeline import StatelessPipelineCodec

        return StatelessPipelineCodec
    if name in _REGISTRY_EXPORTS:
        from . import registry

        return getattr(registry, name)
    raise AttributeError(f"module 'kvserve.core' has no attribute {name!r}")

__all__ = [
    "BatchItemResult",
    "BufferSpan",
    "CapacityExceededError",
    "CodecCapabilities",
    "CodecPresetInfo",
    "CompressionError",
    "FRAME_HEADER_BYTES",
    "FormatMismatchError",
    "FrameHeader",
    "HostBufferView",
    "HybridLayerRouter",
    "MANIFEST_HEADER_BYTES",
    "MC_CODEC_PREFIX",
    "PagedStoreManifest",
    "QuarantinedSlotError",
    "StateSpec",
    "StatelessPipelineCodec",
    "UnsupportedCapabilityError",
    "coerce_host_view",
    "format_partition_key",
    "format_storage_key",
    "list_codecs",
    "load_codec",
    "parse_storage_key",
    "register_codec",
    "writable_bytes_view",
]
