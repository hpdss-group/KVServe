"""Ultra-thin upstream framework adapters (zero load overhead when disabled)."""

from .mooncake_pd import (
    MooncakePDAdapter,
    PDNegotiatedPeer,
    create_mooncake_paged_provider,
    is_pd_compression_enabled,
)
from .mooncake_store import (
    MooncakeStoreAdapter,
    create_cpu_int4_provider,
    create_mooncake_host_provider,
)
from .sglang_disagg import SGLangDisaggAdapter, is_sglang_disagg_enabled
from .sglang_hicache import HiCacheTransferResult, SGLangHiCacheAdapter
from .vllm_connector import (
    VLLMChunkIOAdapter,
    VLLMCompressedChunk,
    is_vllm_compression_enabled,
)

__all__ = [
    "HiCacheTransferResult",
    "MooncakePDAdapter",
    "MooncakeStoreAdapter",
    "PDNegotiatedPeer",
    "SGLangDisaggAdapter",
    "SGLangHiCacheAdapter",
    "VLLMChunkIOAdapter",
    "VLLMCompressedChunk",
    "create_cpu_int4_provider",
    "create_mooncake_host_provider",
    "create_mooncake_paged_provider",
    "is_pd_compression_enabled",
    "is_sglang_disagg_enabled",
    "is_vllm_compression_enabled",
]
