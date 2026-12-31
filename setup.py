"""Build script precompiling KVServe's C++17 4-ISA host SIMD extension into binary wheels.

Compilation rules:
- Zero `-march=native` (prevents `SIGILL` across heterogeneous x86_64 CPUs; AVX-512 / AVX2
  kernels use function-level `__attribute__((target(...)))` + runtime CPUID dispatch, and
  ARM64 compiles baseline ARMv8-A NEON).
- Zero `-fopenmp` (`0 libgomp` linkage; uses internal C++17 `ZeroSpinWorkerPool`).
- Pure `extern "C"` ABI loaded via `ctypes.CDLL` (requires zero `<Python.h>` headers or
  `PyInit_*` symbol exports, ensuring clean builds even without `python3-dev`).
"""

from __future__ import annotations

import os
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CTypesSharedBuildExt(build_ext):
    """Build pure C++17 shared library inside `kvserve/backends/` without Python C-API linkage."""

    def get_export_symbols(self, ext: Extension) -> list[str]:
        return []

    def build_extensions(self) -> None:
        compiler_type = getattr(self.compiler, "compiler_type", "unix")
        # Drop Python header include paths not needed by pure C++17 ctypes library
        for ext in self.extensions:
            if compiler_type == "msvc":
                ext.extra_compile_args = ["/std:c++17", "/O2", "/fp:precise"]
            else:
                ext.extra_compile_args = [
                    "-std=c++17",
                    "-O3",
                    "-ffp-contract=off",
                    "-fPIC",
                    "-pthread",
                ]
                ext.extra_link_args = ["-pthread"]
        try:
            super().build_extensions()
        except Exception:
            if os.environ.get("KVSERVE_ALLOW_PURE_WHEEL") == "1":
                sys.stderr.write("Warning: C++17 compiler unavailable; building pure-Python wheel.\n")
                return
            raise


ext_modules = [
    Extension(
        name="kvserve.backends._cpu_simd_ext",
        sources=["kvserve/backends/csrc/cpu_simd_codec.cpp"],
        include_dirs=["kvserve/backends/csrc"],
        language="c++",
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": CTypesSharedBuildExt},
)
