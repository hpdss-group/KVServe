"""Lazy hardware bridge to KVServe's verified CUDA/C++ & TileLang fused kernels.

Strictly preserves hot-path sources in `kvserve_v1/compression/runtime/csrc/*` and
`kvserve_v1/tilelang_ops/*` without touching kernel code or importing `torch`/`nvcomp`
at package import time.
"""

from __future__ import annotations

from importlib.util import find_spec
import shutil
from typing import Any

from ..core.errors import UnsupportedCapabilityError


def probe_cuda_backend() -> dict[str, Any]:
    """Non-intrusive hardware probe; safe on CPU-only machines."""
    has_torch = find_spec("torch") is not None
    if not has_torch:
        return {
            "available": False,
            "device_name": None,
            "nvcc": shutil.which("nvcc") is not None,
            "nvcomp": find_spec("nvidia.nvcomp") is not None if find_spec("nvidia") else False,
            "tilelang": find_spec("tilelang") is not None,
            "reason": "PyTorch not installed",
        }
    import torch

    cuda_ok = bool(torch.cuda.is_available()) and getattr(torch.version, "hip", None) is None
    dev_name = torch.cuda.get_device_name(0) if cuda_ok else None
    try:
        has_nvcomp = find_spec("nvidia.nvcomp") is not None
    except ModuleNotFoundError:
        has_nvcomp = False
    return {
        "available": cuda_ok,
        "device_name": dev_name,
        "nvcc": shutil.which("nvcc") is not None,
        "nvcomp": has_nvcomp,
        "tilelang": find_spec("tilelang") is not None,
        "reason": None if cuda_ok else "CUDA GPU not available",
    }


def load_cuda_runtime_module() -> Any:
    """Lazy-load the fixed-workspace GPU runtime (`kvserve_v1.compression.runtime`)."""
    info = probe_cuda_backend()
    if not info["available"]:
        raise UnsupportedCapabilityError(
            f"CUDA fused backend unavailable: {info['reason']}"
        )
    from kvserve_v1.compression import runtime as rt_mod

    return rt_mod


def load_tilelang_quantizer(**kwargs: Any) -> Any:
    """Lazy-load the verified TileLang fused Hadamard+Quantizer operator."""
    if find_spec("tilelang") is None:
        raise UnsupportedCapabilityError(
            "TileLang is not installed; install `kvserve[fused]` on CUDA GPU nodes"
        )
    from kvserve_v1.compression.quantizer.tilelang_quantizer import (
        TileLangFusedQuantizer,
    )

    return TileLangFusedQuantizer(**kwargs)
