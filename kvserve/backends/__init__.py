"""Lazy hardware backends: C++17 SIMD, CUDA/TileLang fused, and Hygon DCU hipLC."""

from .cpu_simd import default_isa, load_cpu_simd_lib, supported_isas
from .cuda_fused import probe_cuda_backend
from .dcu_hiplc import probe_dcu_hiplc_backend

__all__ = [
    "default_isa",
    "load_cpu_simd_lib",
    "probe_cuda_backend",
    "probe_dcu_hiplc_backend",
    "supported_isas",
]
