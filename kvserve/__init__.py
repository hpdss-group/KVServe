"""KVServe: Pluggable State Compression Runtime & 3D Pareto Benchmark Suite for LLM Serving.

Zero eager hardware or framework imports: `import kvserve` runs in milliseconds on CPU-only
or GPU nodes without requiring `torch`, `vllm`, `sglang`, `mooncake`, `nvcomp`, or `hipcc`.
"""

from __future__ import annotations

from typing import Any

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "BatchItemResult",
    "CapacityExceededError",
    "CodecCapabilities",
    "CodecPresetInfo",
    "CompressionError",
    "FormatMismatchError",
    "FrameHeader",
    "HostBufferView",
    "HostCodecProvider",
    "HybridLayerRouter",
    "MooncakePDAdapter",
    "MooncakeStoreAdapter",
    "PagedKVCodecProvider",
    "PagedStoreManifest",
    "QuarantinedSlotError",
    "SGLangDisaggAdapter",
    "SGLangHiCacheAdapter",
    "StateSpec",
    "StatelessPipelineCodec",
    "UnsupportedCapabilityError",
    "VLLMChunkIOAdapter",
    "list_codecs",
    "load_codec",
    "register_codec",
    "verify_codec",
]

_CORE_EXPORTS = {
    "BatchItemResult",
    "CapacityExceededError",
    "CodecCapabilities",
    "CodecPresetInfo",
    "CompressionError",
    "FormatMismatchError",
    "FrameHeader",
    "HostBufferView",
    "HybridLayerRouter",
    "PagedStoreManifest",
    "QuarantinedSlotError",
    "StateSpec",
    "StatelessPipelineCodec",
    "UnsupportedCapabilityError",
    "list_codecs",
    "load_codec",
    "register_codec",
}

_ADAPTER_EXPORTS = {
    "MooncakePDAdapter",
    "MooncakeStoreAdapter",
    "SGLangDisaggAdapter",
    "SGLangHiCacheAdapter",
    "VLLMChunkIOAdapter",
}


def __getattr__(name: str) -> Any:
    if name in _CORE_EXPORTS:
        from . import core

        return getattr(core, name)
    if name in ("HostCodecProvider", "PagedKVCodecProvider"):
        from . import providers

        return getattr(providers, name)
    if name in _ADAPTER_EXPORTS:
        from . import adapters

        return getattr(adapters, name)
    if name == "verify_codec":
        from .bench.verifier import verify_codec

        return verify_codec
    raise AttributeError(f"module 'kvserve' has no attribute {name!r}")
