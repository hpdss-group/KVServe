"""Lazy hardware bridge to Hygon DCU `hipLC` (`LCCodec` & `LC67` HIP Graph runtime).

Preserves the verified Hygon DCU `liblc_runtime.so` and `liblc67-{encode,restore,control}.so`
kernels without touching hot-path `.hip` sources or requiring ROCm/HIP at import time.
"""

from __future__ import annotations

from importlib.util import find_spec
import os
from pathlib import Path
from typing import Any

from ..core.errors import UnsupportedCapabilityError

_HIP_CSRC_DIR = Path(__file__).resolve().parent / "dcu_hiplc_csrc"


def probe_dcu_hiplc_backend() -> dict[str, Any]:
    """Check ROCm/HIP & `hipLC` shared-library availability without failing on CPU/CUDA hosts."""
    meta_path = os.environ.get("KVSERVE_LC_META_PATH", "")
    hcu_dir = os.environ.get("KVSERVE_HCU_NATIVE_DIR", "")
    has_torch = find_spec("torch") is not None
    is_hip = False
    device_name = None
    if has_torch:
        import torch

        is_hip = bool(torch.cuda.is_available()) and getattr(torch.version, "hip", None) is not None
        if is_hip:
            device_name = torch.cuda.get_device_name(0)
    has_lc_lib = bool(meta_path and Path(meta_path).is_file())
    has_lc67_lib = bool(
        hcu_dir
        and (Path(hcu_dir) / "liblc67-encode.so").is_file()
        and (Path(hcu_dir) / "liblc67-restore.so").is_file()
    )
    return {
        "available": is_hip and (has_lc_lib or has_lc67_lib),
        "is_hip_device": is_hip,
        "device_name": device_name,
        "has_lc_runtime": has_lc_lib,
        "has_lc67_runtime": has_lc67_lib,
        "bundled_hip_sources": sorted(p.name for p in _HIP_CSRC_DIR.glob("*.hip")),
    }


def load_hiplc_codec(**kwargs: Any) -> Any:
    """Lazy-load the verified `LCCodec` ctypes wrapper."""
    status = probe_dcu_hiplc_backend()
    if not (status["has_lc_runtime"] or kwargs.get("lc_meta_path")):
        raise UnsupportedCapabilityError(
            "Hygon DCU hipLC runtime library not configured (set KVSERVE_LC_META_PATH)"
        )
    from kvserve_v1.compression.codec.lc_codec import LCCodec

    return LCCodec(**kwargs)
