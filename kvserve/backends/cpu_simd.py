"""Lazy-loaded C++17 SIMD (AVX-512 / AVX2 / ARM NEON / Scalar) host INT4 backend.

Strictly zero `libgomp` linkage: multi-threading uses a persistent C++17 `std::thread`
pool with condition-variable parking (0 spin-wait CPU storm, 0 hot-path heap allocations)
and full Python GIL release across all `ctypes.CDLL` native calls.
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
import hashlib
from math import prod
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
from ..core.spec import (
    COMPONENT_CODE,
    DTYPE_CODE,
    STATE_KIND_CODE,
    StateSpec,
    canonical_dtype,
)

ISA_TO_CODE = {"auto": -1, "scalar": 0, "neon": 1, "avx2": 2, "avx512": 5}
CODE_TO_ISA = {0: "scalar", 1: "neon", 2: "avx2", 5: "avx512"}

_BACKEND_DIR = Path(__file__).resolve().parent
_CSRC_DIR = _BACKEND_DIR / "csrc"
_BUILD_CACHE_DIR = Path(
    os.environ.get(
        "KVSERVE_CPU_SIMD_CACHE_DIR",
        str(Path(tempfile.gettempdir()) / f"kvserve_cpu_simd_{os.getuid()}"),
    )
)

_lib_lock = threading.Lock()
_cached_lib: ctypes.CDLL | None = None
_loaded_so_path: Path | None = None
_loaded_precompiled: bool = False
_build_attempted = False


class KvsG64EncodeJob(ctypes.Structure):
    _fields_ = [
        ("src_raw", ctypes.c_void_p),
        ("dst_frame", ctypes.c_void_p),
        ("dst_capacity", ctypes.c_uint64),
        ("element_count", ctypes.c_uint64),
        ("outer_count", ctypes.c_uint64),
        ("seq_len", ctypes.c_uint64),
        ("inner_stride", ctypes.c_uint64),
        ("codec_id_tag", ctypes.c_uint32),
        ("dims", ctypes.c_uint32 * 4),
        ("group_size", ctypes.c_uint16),
        ("dtype_code", ctypes.c_uint8),
        ("state_kind_code", ctypes.c_uint8),
        ("component_code", ctypes.c_uint8),
        ("strided_channel_major", ctypes.c_uint8),
        ("token_axis_enc", ctypes.c_uint8),
        ("force_passthrough", ctypes.c_uint8),
        ("validate_crc", ctypes.c_uint8),
        ("refine_k", ctypes.c_uint8),
        ("out_written_bytes", ctypes.c_uint64),
        ("out_status", ctypes.c_int32),
        ("reserved1", ctypes.c_int32),
    ]


class KvsG64DecodeJob(ctypes.Structure):
    _fields_ = [
        ("src_frame", ctypes.c_void_p),
        ("src_frame_bytes", ctypes.c_uint64),
        ("dst_raw", ctypes.c_void_p),
        ("dst_capacity", ctypes.c_uint64),
        ("primary_codec_tag", ctypes.c_uint32),
        ("alt_codec_tag_0", ctypes.c_uint32),
        ("alt_codec_tag_1", ctypes.c_uint32),
        ("expected_dtype_code", ctypes.c_uint8),
        ("validate_crc", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint16),
        ("expected_element_count", ctypes.c_uint64),
        ("out_decoded_bytes", ctypes.c_uint64),
        ("out_status", ctypes.c_int32),
        ("reserved1", ctypes.c_int32),
    ]


def _shared_ext() -> str:
    return ".dylib" if platform.system() == "Darwin" else ".so"


def _find_precompiled_ext() -> Path | None:
    """Locate precompiled `_cpu_simd_ext*.{so,dylib}` built into wheel / editable install."""
    if os.environ.get("KVSERVE_DISABLE_PRECOMPILED_SIMD") == "1":
        return None
    candidates = sorted(
        p
        for pat in ("_cpu_simd_ext*.so", "_cpu_simd_ext*.dylib", "libkvserve_cpu_simd*.so", "libkvserve_cpu_simd*.dylib")
        for p in _BACKEND_DIR.glob(pat)
        if p.is_file()
    )
    return candidates[0] if candidates else None


def _find_cxx() -> str | None:
    for cand in (os.environ.get("CXX"), "clang++", "g++", "c++"):
        if not cand:
            continue
        resolved = cand if os.path.isabs(cand) and os.access(cand, os.X_OK) else shutil.which(cand)
        if resolved:
            return resolved
    return None


def _bind_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    # Never let an older extension stamp a compact K layout as a legacy frame.
    if not hasattr(lib, "kvs_cpu_frame_version") or lib.kvs_cpu_frame_version() != 2:
        raise OSError("Incompatible KVServe SIMD frame version")
    lib.kvs_cpu_default_isa.argtypes = []
    lib.kvs_cpu_default_isa.restype = ctypes.c_int

    lib.kvs_cpu_is_isa_supported.argtypes = [ctypes.c_int]
    lib.kvs_cpu_is_isa_supported.restype = ctypes.c_int

    lib.kvs_cpu_isa_name.argtypes = [ctypes.c_int]
    lib.kvs_cpu_isa_name.restype = ctypes.c_char_p

    lib.kvs_cpu_pool_warmup.argtypes = [ctypes.c_int]
    lib.kvs_cpu_pool_warmup.restype = ctypes.c_int

    lib.kvs_int4_g64_payload_bytes.argtypes = [ctypes.c_uint64]
    lib.kvs_int4_g64_payload_bytes.restype = ctypes.c_uint64

    lib.kvs_int4_g64_strided_payload_bytes.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
    lib.kvs_int4_g64_strided_payload_bytes.restype = ctypes.c_uint64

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

    lib.kvs_int4_g64_encode_strided_raw.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.kvs_int4_g64_encode_strided_raw.restype = ctypes.c_int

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

    lib.kvs_int4_g64_decode_strided_raw.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.kvs_int4_g64_decode_strided_raw.restype = ctypes.c_int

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

    lib.kvs_int4_g64_encode_frames_batch.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(KvsG64EncodeJob),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.kvs_int4_g64_encode_frames_batch.restype = ctypes.c_int

    lib.kvs_int4_g64_decode_frames_batch.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(KvsG64DecodeJob),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.kvs_int4_g64_decode_frames_batch.restype = ctypes.c_int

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
    """Load precompiled wheel binary first; fallback to JIT C++17 build only in dev mode."""
    global _cached_lib, _loaded_so_path, _loaded_precompiled, _build_attempted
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

        precompiled = _find_precompiled_ext()
        if precompiled is not None:
            try:
                _cached_lib = _bind_symbols(ctypes.CDLL(str(precompiled)))
                _loaded_so_path = precompiled
                _loaded_precompiled = True
                return _cached_lib
            except OSError:
                pass

        src_cpp = _CSRC_DIR / "cpu_simd_codec.cpp"
        src_h = _CSRC_DIR / "cpu_simd_codec.h"
        if not src_cpp.is_file() or not src_h.is_file():
            if required:
                raise UnsupportedCapabilityError(f"Missing C++ SIMD source at {src_cpp}")
            return None

        digest = hashlib.sha256(
            src_cpp.read_bytes() + src_h.read_bytes() + platform.machine().encode() + b":strided-v3"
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
        _loaded_so_path = so_path
        _loaded_precompiled = False
        return _cached_lib


def cpu_simd_library_info() -> dict[str, Any]:
    lib = load_cpu_simd_lib(required=False)
    return {
        "loaded": lib is not None,
        "precompiled": _loaded_precompiled,
        "path": str(_loaded_so_path) if _loaded_so_path is not None else None,
        "active_isa": default_isa() if lib is not None else "scalar",
        "supported_isas": supported_isas(),
    }


def is_precompiled_cpu_simd() -> bool:
    load_cpu_simd_lib(required=False)
    return _loaded_precompiled


def warmup_cpu_simd_pool(threads: int = 4) -> None:
    lib = load_cpu_simd_lib(required=False)
    if lib is not None and threads > 1:
        lib.kvs_cpu_pool_warmup(ctypes.c_int(int(threads)))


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


def refine_paged_k(spec: StateSpec) -> bool:
    return spec.state_kind == "paged_kv" and spec.component == "k" and canonical_dtype(spec.dtype) == "bf16"


def int4_g64_strided_payload_bytes(total_channels: int, seq_len: int) -> int:
    if total_channels <= 0 or seq_len <= 0:
        return 0
    return total_channels * int4_g64_payload_bytes(seq_len)


def resolve_channel_major_geometry(spec: StateSpec) -> tuple[bool, int, int, int, int]:
    """Return `(use_strided, token_axis, outer_count, seq_len, inner_stride)` for Key channel-major G64-O1."""
    shape = spec.shape
    if (
        spec.component != "k"
        or spec.state_kind == "linear_state"
        or not (2 <= len(shape) <= 4)
        or shape[-1] <= 1
    ):
        return False, 0, 0, 0, 0

    ax = spec.token_axis
    seq_len = int(shape[ax])
    if seq_len < 1:
        return False, 0, 0, 0, 0
    outer = int(prod(shape[:ax])) if ax > 0 else 1
    inner = int(prod(shape[ax + 1 :]))
    return True, ax, outer, seq_len, inner


def _ptr_from_view(mv: memoryview, *, writable: bool) -> tuple[int, Any]:
    if mv.nbytes == 0:
        return 0, None
    if not mv.readonly:
        c_first = ctypes.c_char.from_buffer(mv)
        return ctypes.addressof(c_first), (mv, c_first)
    if writable:
        raise ValueError("Destination memoryview must be writable")
    import numpy as np

    arr = np.frombuffer(mv, dtype=np.uint8)
    return int(arr.ctypes.data), arr


def fast_crc32(mv: memoryview | bytes | bytearray) -> int:
    view = mv if isinstance(mv, memoryview) else memoryview(mv)
    if view.nbytes == 0:
        return 0
    lib = load_cpu_simd_lib(required=False)
    if lib is None:
        from zlib import crc32

        return crc32(view) & 0xFFFFFFFF
    ptr, keep = _ptr_from_view(view if view.ndim == 1 and view.format == "B" else view.cast("B"), writable=False)
    res = int(lib.kvs_crc32(ctypes.c_void_p(ptr), ctypes.c_size_t(view.nbytes))) & 0xFFFFFFFF
    del keep
    return res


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
        ctypes.c_void_p(src_ptr),
        ctypes.c_uint64(element_count),
        ctypes.c_int(dtype_code),
        ctypes.c_void_p(dst_ptr),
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


def encode_int4_g64_strided_into(
    src_mv: memoryview,
    dst_mv: memoryview,
    *,
    dtype: str = "bf16",
    outer_count: int,
    seq_len: int,
    inner_stride: int,
    threads: int = 1,
    isa: str = "auto",
) -> int:
    dtype_code = DTYPE_CODE.get(canonical_dtype(dtype))
    if dtype_code not in (1, 2, 3):
        raise UnsupportedCapabilityError(f"G64-O1 INT4 supports bf16/fp16/fp32, got {dtype!r}")
    lib = load_cpu_simd_lib(required=True)
    assert lib is not None
    isa_code = resolve_isa_code(isa)
    needed = int4_g64_strided_payload_bytes(outer_count * inner_stride, seq_len)
    if dst_mv.nbytes < needed:
        raise CapacityExceededError(f"Destination {dst_mv.nbytes} B < required {needed} B")
    src_ptr, src_keep = _ptr_from_view(src_mv, writable=False)
    dst_ptr, dst_keep = _ptr_from_view(dst_mv, writable=True)
    rc = lib.kvs_int4_g64_encode_strided_raw(
        ctypes.c_void_p(src_ptr),
        ctypes.c_uint64(outer_count),
        ctypes.c_uint64(seq_len),
        ctypes.c_uint64(inner_stride),
        ctypes.c_int(dtype_code),
        ctypes.c_void_p(dst_ptr),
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
        raise FormatMismatchError(f"C++ SIMD strided encode error: {rc}")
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
        ctypes.c_void_p(src_ptr),
        ctypes.c_uint64(src_mv.nbytes),
        ctypes.c_uint64(element_count),
        ctypes.c_int(dtype_code),
        ctypes.c_void_p(dst_ptr),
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


def decode_int4_g64_strided_into(
    src_mv: memoryview,
    dst_mv: memoryview,
    *,
    dtype: str = "bf16",
    outer_count: int,
    seq_len: int,
    inner_stride: int,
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
    out_bytes = outer_count * seq_len * inner_stride * elem_bytes
    if dst_mv.nbytes < out_bytes:
        raise CapacityExceededError(f"Destination {dst_mv.nbytes} B < decoded {out_bytes} B")
    src_ptr, src_keep = _ptr_from_view(src_mv, writable=False)
    dst_ptr, dst_keep = _ptr_from_view(dst_mv, writable=True)
    rc = lib.kvs_int4_g64_decode_strided_raw(
        ctypes.c_void_p(src_ptr),
        ctypes.c_uint64(src_mv.nbytes),
        ctypes.c_uint64(outer_count),
        ctypes.c_uint64(seq_len),
        ctypes.c_uint64(inner_stride),
        ctypes.c_int(dtype_code),
        ctypes.c_void_p(dst_ptr),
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
        raise FormatMismatchError(f"C++ SIMD strided decode error: {rc}")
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


def encode_int4_g64_frames_batch_into(
    src_mvs: Sequence[memoryview],
    dst_mvs: Sequence[memoryview],
    specs: Sequence[StateSpec],
    *,
    codec_id_tag: int,
    key_channel_major: bool = False,
    wire_version: int = 2,
    l_pd_min_tokens: int = 0,
    validate_crc: bool = True,
    threads: int = 4,
    isa: str = "auto",
) -> list[int]:
    """Single GIL-released C++ wave encoding N tensors directly into self-framed `MCKVHDR1` buffers."""
    n = len(src_mvs)
    if wire_version not in (1, 2):
        raise ValueError("wire_version must be 1 or 2")
    if n == 0:
        return []
    lib = load_cpu_simd_lib(required=True)
    assert lib is not None
    isa_code = resolve_isa_code(isa)

    jobs = (KvsG64EncodeJob * n)()
    keeps: list[Any] = []
    tag_u32 = int(codec_id_tag) & 0xFFFFFFFF
    crc_flag = 1 if validate_crc else 0

    for i in range(n):
        sp = specs[i]
        dt_code = DTYPE_CODE.get(canonical_dtype(sp.dtype), 0)
        if dt_code not in (1, 2, 3):
            raise UnsupportedCapabilityError(f"G64-O1 supports bf16/fp16/fp32, got {sp.dtype!r}")
        if sp.nbytes != src_mvs[i].nbytes:
            raise FormatMismatchError(f"Item {i} byte length does not match its StateSpec")
        src_ptr, sk = _ptr_from_view(src_mvs[i], writable=False)
        dst_ptr, dk = _ptr_from_view(dst_mvs[i], writable=True)
        keeps.extend((sk, dk))

        dims = list(sp.shape[:4])
        if len(sp.shape) > 4:
            dims = [*sp.shape[:3], int(prod(sp.shape[3:]))]
        while len(dims) < 4:
            dims.append(0)

        use_strided = False
        ax = 0
        outer = 0
        seq_len = 0
        inner = 0
        if wire_version == 2 and key_channel_major:
            use_strided, ax, outer, seq_len, inner = resolve_channel_major_geometry(sp)

        force_raw = 0
        if l_pd_min_tokens > 0 and sp.state_kind != "linear_state" and len(sp.shape) >= 2:
            tok_dim = sp.shape[sp.token_axis]
            if tok_dim < l_pd_min_tokens:
                force_raw = 1

        job = jobs[i]
        job.src_raw = src_ptr
        job.dst_frame = dst_ptr
        job.dst_capacity = dst_mvs[i].nbytes
        job.element_count = sp.element_count
        job.outer_count = outer
        job.seq_len = seq_len
        job.inner_stride = inner
        job.codec_id_tag = tag_u32
        for k in range(4):
            job.dims[k] = dims[k]
        job.group_size = 64
        job.dtype_code = dt_code
        job.state_kind_code = STATE_KIND_CODE[sp.state_kind]
        job.component_code = COMPONENT_CODE[sp.component]
        job.strided_channel_major = 1 if use_strided else 0
        job.token_axis_enc = ((ax + 1) & 3) if use_strided else 0
        job.refine_k = int(wire_version == 2 and not use_strided and refine_paged_k(sp))
        job.force_passthrough = force_raw
        job.validate_crc = crc_flag

    rc = lib.kvs_int4_g64_encode_frames_batch(
        ctypes.c_int(n),
        jobs,
        ctypes.c_int(max(1, int(threads))),
        ctypes.c_int(isa_code),
    )
    del keeps
    if rc == -2:
        raise UnsupportedCapabilityError(f"ISA {isa!r} unsupported")
    out_sizes: list[int] = []
    for i in range(n):
        st = int(jobs[i].out_status)
        if st == -3:
            raise CapacityExceededError(f"Batch item {i} destination buffer too small")
        if st != 0:
            raise FormatMismatchError(f"Batch item {i} C++ SIMD encode failed with status {st}")
        out_sizes.append(int(jobs[i].out_written_bytes))
    return out_sizes


def decode_int4_g64_frames_batch_into(
    frame_mvs: Sequence[memoryview],
    dst_mvs: Sequence[memoryview],
    *,
    primary_codec_tag: int,
    alt_codec_tags: Sequence[int] = (),
    specs: Sequence[StateSpec | None] | None = None,
    validate_crc: bool = True,
    threads: int = 4,
    isa: str = "auto",
) -> list[tuple[int, int]]:
    """Single GIL-released C++ wave decoding N `MCKVHDR1` frames (strided K + flat V + raw passthrough).

    Returns list of `(status_code, decoded_bytes)` where `status_code == 0` succeeded and `-5` requests
    Python fallback (e.g. non-G64 codec in extended `alternatives`).
    """
    n = len(frame_mvs)
    if n == 0:
        return []
    lib = load_cpu_simd_lib(required=True)
    assert lib is not None
    isa_code = resolve_isa_code(isa)

    jobs = (KvsG64DecodeJob * n)()
    keeps: list[Any] = []
    p_tag = int(primary_codec_tag) & 0xFFFFFFFF
    a0 = (int(alt_codec_tags[0]) & 0xFFFFFFFF) if len(alt_codec_tags) >= 1 else 0
    a1 = (int(alt_codec_tags[1]) & 0xFFFFFFFF) if len(alt_codec_tags) >= 2 else 0
    crc_flag = 1 if validate_crc else 0

    for i in range(n):
        fmv = frame_mvs[i]
        dmv = dst_mvs[i]
        sp = None if specs is None else specs[i]
        f_ptr, fk = _ptr_from_view(fmv, writable=False)
        d_ptr, dk = _ptr_from_view(dmv, writable=True)
        keeps.extend((fk, dk))

        job = jobs[i]
        job.src_frame = f_ptr
        job.src_frame_bytes = fmv.nbytes
        job.dst_raw = d_ptr
        job.dst_capacity = dmv.nbytes
        job.primary_codec_tag = p_tag
        job.alt_codec_tag_0 = a0
        job.alt_codec_tag_1 = a1
        job.validate_crc = crc_flag
        if sp is not None:
            job.expected_dtype_code = DTYPE_CODE.get(canonical_dtype(sp.dtype), 0)
            job.expected_element_count = sp.element_count
        else:
            job.expected_dtype_code = 0
            job.expected_element_count = 0

    rc = lib.kvs_int4_g64_decode_frames_batch(
        ctypes.c_int(n),
        jobs,
        ctypes.c_int(max(1, int(threads))),
        ctypes.c_int(isa_code),
    )
    del keeps
    if rc == -2:
        raise UnsupportedCapabilityError(f"ISA {isa!r} unsupported")
    return [(int(jobs[i].out_status), int(jobs[i].out_decoded_bytes)) for i in range(n)]
