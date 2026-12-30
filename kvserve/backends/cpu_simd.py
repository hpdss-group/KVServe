"""Lazy-loaded C++17 SIMD (AVX-512 / AVX2 / ARM NEON / Scalar) host INT4 backend.

Strictly zero `libgomp` linkage: multi-threading uses an explicit C++17 `std::thread`
pool with condition-variable parking (0 spin-wait CPU storm).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

from ..core.errors import (
    CapacityExceededError,
    FormatMismatchError,
    UnsupportedCapabilityError,
)
from ..core.spec import DTYPE_CODE, canonical_dtype

ISA_TO_CODE = {"auto": -1, "scalar": 0, "neon": 1, "avx2": 2, "avx512": 5}
CODE_TO_ISA = {0: "scalar", 1: "neon", 2: "avx2", 5: "avx512"}

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_BUILD_CACHE_DIR = Path(
    os.environ.get(
        "KVSERVE_CPU_SIMD_CACHE_DIR",
        str(Path(tempfile.gettempdir()) / f"kvserve_cpu_simd_{os.getuid()}"),
    )
)

_lib_lock = threading.Lock()
_cached_lib: ctypes.CDLL | None = None
_build_attempted = False


def _shared_ext() -> str:
    return ".dylib" if platform.system() == "Darwin" else ".so"


def _find_cxx() -> str | None:
    for cand in (os.environ.get("CXX"), "/usr/bin/clang++", "/usr/bin/g++", "clang++", "g++"):
        if not cand:
            continue
        resolved = cand if os.path.isabs(cand) and os.access(cand, os.X_OK) else shutil.which(cand)
        if resolved:
            return resolved
    return None


def _bind_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.kvs_cpu_default_isa.argtypes = []
    lib.kvs_cpu_default_isa.restype = ctypes.c_int

    lib.kvs_cpu_is_isa_supported.argtypes = [ctypes.c_int]
    lib.kvs_cpu_is_isa_supported.restype = ctypes.c_int

    lib.kvs_cpu_isa_name.argtypes = [ctypes.c_int]
    lib.kvs_cpu_isa_name.restype = ctypes.c_char_p

    lib.kvs_int4_g64_payload_bytes.argtypes = [ctypes.c_uint64]
    lib.kvs_int4_g64_payload_bytes.restype = ctypes.c_uint64

    lib.kvs_int4_g64_encode_raw.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.kvs_int4_g64_encode_raw.restype = ctypes.c_int

    lib.kvs_int4_g64_encode_batch_raw.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.kvs_int4_g64_encode_batch_raw.restype = ctypes.c_int

    lib.kvs_int4_g64_decode_raw.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.kvs_int4_g64_decode_raw.restype = ctypes.c_int

    lib.kvs_int4_g64_decode_batch_raw.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.kvs_int4_g64_decode_batch_raw.restype = ctypes.c_int

    lib.kvs_crc32.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.kvs_crc32.restype = ctypes.c_uint32

    lib.kvs_fwht_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.kvs_fwht_f32.restype = ctypes.c_int

    lib.kvs_asym_int4_pack_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
    ]
    lib.kvs_asym_int4_pack_f32.restype = ctypes.c_int

    lib.kvs_asym_int4_unpack_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.kvs_asym_int4_unpack_f32.restype = ctypes.c_int

    lib.kvs_fp8_e4m3_encode_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.kvs_fp8_e4m3_encode_f32.restype = ctypes.c_int

    lib.kvs_fp8_e4m3_decode_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.kvs_fp8_e4m3_decode_f32.restype = ctypes.c_int
    return lib


def load_cpu_simd_lib(*, required: bool = False) -> ctypes.CDLL | None:
    """Compile once on first call and return the cached ctypes CDLL."""
    global _cached_lib, _build_attempted
    if _cached_lib is not None:
        return _cached_lib
    with _lib_lock:
        if _cached_lib is not None:
            return _cached_lib
        if _build_attempted:
            if required:
                raise UnsupportedCapabilityError("C++ SIMD host extension unavailable")
            return None
        _build_attempted = True

        src_cpp = _CSRC_DIR / "cpu_simd_codec.cpp"
        src_h = _CSRC_DIR / "cpu_simd_codec.h"
        if not src_cpp.is_file() or not src_h.is_file():
            if required:
                raise UnsupportedCapabilityError(f"Missing C++ SIMD source at {src_cpp}")
            return None

        digest = hashlib.sha256(
            src_cpp.read_bytes() + src_h.read_bytes() + platform.machine().encode() + b":fp-contract-off-v2"
        ).hexdigest()[:16]
        _BUILD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        so_path = _BUILD_CACHE_DIR / f"libkvserve_cpu_simd_{digest}{_shared_ext()}"

        if not so_path.is_file():
            cxx = _find_cxx()
            if cxx is None:
                if required:
                    raise UnsupportedCapabilityError("No C++17 compiler found on host")
                return None
            tmp_so = _BUILD_CACHE_DIR / f".tmp_{os.getpid()}_{so_path.name}"
            cmd = [
                cxx,
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                "-pthread",
                f"-I{_CSRC_DIR}",
                str(src_cpp),
                "-o",
                str(tmp_so),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                try:
                    tmp_so.unlink(missing_ok=True)
                except OSError:
                    pass
                if required:
                    raise UnsupportedCapabilityError(
                        f"Failed to compile C++ SIMD codec: {proc.stderr.strip()}"
                    )
                return None
            os.replace(tmp_so, so_path)

        _cached_lib = _bind_symbols(ctypes.CDLL(str(so_path)))
        return _cached_lib


def supported_isas() -> list[str]:
    lib = load_cpu_simd_lib(required=False)
    if lib is None:
        return ["scalar"]
    out: list[str] = []
    for code in (5, 2, 1, 0):
        if lib.kvs_cpu_is_isa_supported(code) == 1:
            out.append(CODE_TO_ISA[code])
    return out


def default_isa() -> str:
    lib = load_cpu_simd_lib(required=False)
    if lib is None:
        return "scalar"
    return CODE_TO_ISA.get(int(lib.kvs_cpu_default_isa()), "scalar")


def resolve_isa_code(isa: str = "auto") -> int:
    key = isa.strip().lower()
    if key not in ISA_TO_CODE:
        raise UnsupportedCapabilityError(f"Unknown CPU ISA: {isa!r}")
    code = ISA_TO_CODE[key]
    lib = load_cpu_simd_lib(required=True)
    assert lib is not None
    if code == -1:
        return int(lib.kvs_cpu_default_isa())
    if lib.kvs_cpu_is_isa_supported(code) != 1:
        raise UnsupportedCapabilityError(f"CPU ISA {isa!r} is not supported on this host")
    return code


def int4_g64_payload_bytes(element_count: int) -> int:
    if element_count <= 0:
        return 0
    groups = (element_count - 1) // 64 + 1
    packed = (element_count - 1) // 2 + 1
    return packed + groups * 13


def _mv_addr(mv: memoryview) -> int:
    if mv.nbytes == 0:
        return 0
    if mv.readonly:
        buf = ctypes.c_char.from_buffer_copy(mv)  # fallback only if needed
        raise ValueError("Internal error: _mv_addr_rw called on readonly view")
    return ctypes.addressof(ctypes.c_char.from_buffer(mv))


def _ptr_from_view(mv: memoryview, *, writable: bool) -> tuple[ctypes.c_void_p, Any]:
    if mv.nbytes == 0:
        return ctypes.c_void_p(0), None
    if not mv.readonly:
        c_buf = (ctypes.c_char * mv.nbytes).from_buffer(mv)
        return ctypes.c_void_p(ctypes.addressof(c_buf)), c_buf
    if writable:
        raise ValueError("Destination memoryview must be writable")
    # Zero-copy read pointer via NumPy array interface over readonly memoryview
    import numpy as np

    arr = np.frombuffer(mv, dtype=np.uint8)
    return ctypes.c_void_p(int(arr.ctypes.data)), arr


def encode_int4_g64_into(
    src_mv: memoryview,
    dst_mv: memoryview,
    *,
    dtype: str = "bf16",
    element_count: int,
    threads: int = 1,
    isa: str = "auto",
) -> int:
    dtype_code = DTYPE_CODE.get(canonical_dtype(dtype))
    if dtype_code not in (1, 2, 3):
        raise UnsupportedCapabilityError(f"G64-O1 INT4 supports bf16/fp16/fp32, got {dtype!r}")
    lib = load_cpu_simd_lib(required=True)
    assert lib is not None
    isa_code = resolve_isa_code(isa)
    needed = int4_g64_payload_bytes(element_count)
    if dst_mv.nbytes < needed:
        raise CapacityExceededError(f"Destination {dst_mv.nbytes} B < required {needed} B")
    src_ptr, src_keep = _ptr_from_view(src_mv, writable=False)
    dst_ptr, dst_keep = _ptr_from_view(dst_mv, writable=True)
    rc = lib.kvs_int4_g64_encode_raw(
        src_ptr,
        ctypes.c_uint64(element_count),
        ctypes.c_int(dtype_code),
        dst_ptr,
        ctypes.c_uint64(dst_mv.nbytes),
        ctypes.c_int(max(1, int(threads))),
        ctypes.c_int(isa_code),
    )
    del src_keep, dst_keep
    if rc == -2:
        raise UnsupportedCapabilityError(f"ISA {isa!r} unsupported")
    if rc == -3:
        raise CapacityExceededError("Destination buffer too small")
    if rc != 0:
        raise FormatMismatchError(f"C++ SIMD encode error: {rc}")
    return needed


def decode_int4_g64_into(
    src_mv: memoryview,
    dst_mv: memoryview,
    *,
    dtype: str = "bf16",
    element_count: int,
    threads: int = 1,
    isa: str = "auto",
) -> int:
    dtype_code = DTYPE_CODE.get(canonical_dtype(dtype))
    if dtype_code not in (1, 2, 3):
        raise UnsupportedCapabilityError(f"G64-O1 INT4 supports bf16/fp16/fp32, got {dtype!r}")
    lib = load_cpu_simd_lib(required=True)
    assert lib is not None
    isa_code = resolve_isa_code(isa)
    elem_bytes = 4 if dtype_code == 2 else 2
    out_bytes = element_count * elem_bytes
    if dst_mv.nbytes < out_bytes:
        raise CapacityExceededError(f"Destination {dst_mv.nbytes} B < decoded {out_bytes} B")
    src_ptr, src_keep = _ptr_from_view(src_mv, writable=False)
    dst_ptr, dst_keep = _ptr_from_view(dst_mv, writable=True)
    rc = lib.kvs_int4_g64_decode_raw(
        src_ptr,
        ctypes.c_uint64(src_mv.nbytes),
        ctypes.c_uint64(element_count),
        ctypes.c_int(dtype_code),
        dst_ptr,
        ctypes.c_uint64(dst_mv.nbytes),
        ctypes.c_int(max(1, int(threads))),
        ctypes.c_int(isa_code),
    )
    del src_keep, dst_keep
    if rc == -2:
        raise UnsupportedCapabilityError(f"ISA {isa!r} unsupported")
    if rc == -3:
        raise CapacityExceededError("Destination buffer too small")
    if rc != 0:
        raise FormatMismatchError(f"C++ SIMD decode error: {rc}")
    return out_bytes


def decode_int4_g64_batch_into(
    payload_mvs: list[memoryview],
    dst_mvs: list[memoryview],
    *,
    dtypes: list[str],
    element_counts: list[int],
    threads: int = 4,
    isa: str = "auto",
) -> list[int]:
    n = len(payload_mvs)
    if n == 0:
        return []
    lib = load_cpu_simd_lib(required=True)
    assert lib is not None
    isa_code = resolve_isa_code(isa)

    src_arr = (ctypes.c_void_p * n)()
    src_len_arr = (ctypes.c_uint64 * n)()
    ec_arr = (ctypes.c_uint64 * n)()
    dt_arr = (ctypes.c_int * n)()
    dst_arr = (ctypes.c_void_p * n)()
    cap_arr = (ctypes.c_uint64 * n)()
    st_arr = (ctypes.c_int * n)()
    keeps: list[Any] = []

    for i in range(n):
        sp, sk = _ptr_from_view(payload_mvs[i], writable=False)
        dp, dk = _ptr_from_view(dst_mvs[i], writable=True)
        keeps.extend((sk, dk))
        src_arr[i] = sp
        src_len_arr[i] = payload_mvs[i].nbytes
        ec_arr[i] = element_counts[i]
        dt_arr[i] = DTYPE_CODE.get(canonical_dtype(dtypes[i]), 0)
        dst_arr[i] = dp
        cap_arr[i] = dst_mvs[i].nbytes

    rc = lib.kvs_int4_g64_decode_batch_raw(
        ctypes.c_int(n),
        src_arr,
        src_len_arr,
        ec_arr,
        dt_arr,
        dst_arr,
        cap_arr,
        st_arr,
        ctypes.c_int(max(1, int(threads))),
        ctypes.c_int(isa_code),
    )
    del keeps
    if rc == -2:
        raise UnsupportedCapabilityError(f"ISA {isa!r} unsupported")
    return [int(st_arr[i]) for i in range(n)]
