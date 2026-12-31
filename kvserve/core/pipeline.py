"""Zero-tax stateless 3-stage pipeline: Transform -> Quantizer/LowRank -> Lossless Packer.

Unifies growing KV caches (`paged_kv`, `contiguous_kv`) and standalone single-tensor
Linear-Attention Recurrent States (`linear_state`, $S \\in \\mathbb{R}^{H \\times D_k \\times D_v}$,
WEAVE single-state path with zero cross-checkpoint anchor state machine).
"""

from __future__ import annotations

import ctypes
import struct
from typing import Any
from zlib import compress as zlib_compress, crc32, decompress as zlib_decompress

from .errors import CapacityExceededError, FormatMismatchError, UnsupportedCapabilityError
from .header import (
    FLAG_ASYM_OUTLIER,
    FLAG_AXIS_TRANSPOSED,
    FLAG_CRC32_PRESENT,
    FLAG_LOWRANK_FACTOR,
    FLAG_RAW_PASSTHROUGH,
    FORMAT_VERSION,
    FRAME_HEADER_BYTES,
    G64_EXTENDED_VERSION,
    FrameHeader,
    codec_tag,
)
from .spec import (
    ComponentRole,
    HostBufferView,
    StateSpec,
    canonical_dtype,
    coerce_host_view,
    element_nbytes,
    writable_bytes_view,
)


def _simd():
    from ..backends import cpu_simd

    return cpu_simd


def load_cpu_simd_lib(*, required: bool = False):
    return _simd().load_cpu_simd_lib(required=required)


def int4_g64_payload_bytes(element_count: int) -> int:
    return _simd().int4_g64_payload_bytes(element_count)


def encode_int4_g64_into(*args: Any, **kwargs: Any) -> int:
    return _simd().encode_int4_g64_into(*args, **kwargs)


def decode_int4_g64_into(*args: Any, **kwargs: Any) -> int:
    return _simd().decode_int4_g64_into(*args, **kwargs)


def _fast_crc32(mv: memoryview | bytes | bytearray) -> int:
    return _simd().fast_crc32(mv)


def _np():
    import numpy as np

    return np


def _pick_token_axis_legacy(shape: tuple[int, ...]) -> int:
    """Legacy fallback token-axis selector when header bits 6..7 are 0."""
    if len(shape) <= 2:
        return 0
    if len(shape) == 3:
        return 1 if shape[1] > shape[0] else 0
    return 2 if shape[2] >= shape[1] else 1


def _bytes_to_fp32(raw_mv: memoryview, dtype: str):
    np = _np()
    dt = canonical_dtype(dtype)
    if dt == "fp32":
        return np.frombuffer(raw_mv, dtype="<f4").copy()
    if dt == "fp16":
        return np.frombuffer(raw_mv, dtype="<f2").astype(np.float32)
    if dt == "bf16":
        u16 = np.frombuffer(raw_mv, dtype="<u2")
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    if dt == "fp8_e4m3":
        u8 = np.frombuffer(raw_mv, dtype=np.uint8)
        return _fp8_e4m3_to_fp32(u8)
    raise UnsupportedCapabilityError(f"Unsupported float conversion dtype: {dtype!r}")


def _fp32_to_bytes_into(arr_f32, dst_mv: memoryview, dtype: str) -> int:
    np = _np()
    dt = canonical_dtype(dtype)
    flat = np.asarray(arr_f32, dtype=np.float32).reshape(-1)
    nbytes = flat.size * element_nbytes(dt)
    if dst_mv.nbytes < nbytes:
        raise CapacityExceededError(f"Destination {dst_mv.nbytes} B < required {nbytes} B")
    if dt == "fp32":
        out = flat.astype("<f4", copy=False).view(np.uint8)
    elif dt == "fp16":
        out = flat.astype("<f2").view(np.uint8)
    elif dt == "bf16":
        bits = flat.view(np.uint32)
        is_spec = (bits & 0x7F800000) == 0x7F800000
        lsb = (bits >> 16) & 1
        rounded = np.where(is_spec, bits, bits + 0x7FFF + lsb)
        u16 = (rounded >> 16).astype("<u2")
        out = u16.view(np.uint8)
    elif dt == "fp8_e4m3":
        out = _fp32_to_fp8_e4m3(flat)
    else:
        raise UnsupportedCapabilityError(f"Unsupported target dtype: {dtype!r}")
    np.frombuffer(dst_mv[:nbytes], dtype=np.uint8)[:] = out
    return nbytes


def _fp32_to_fp8_e4m3(x_f32):
    """Vectorized IEEE FP32 -> E4M3FN (bias=7, 1-sign, 4-exp, 3-mantissa, max=448.0)."""
    np = _np()
    x = np.asarray(x_f32, dtype=np.float32)
    bits = x.view(np.uint32)
    sign = ((bits >> 31) & 1).astype(np.uint8) << 7
    ax = np.minimum(np.abs(x), 448.0)
    # Normal range [2^-6, 448], subnormal < 2^-6
    sub_mask = ax < (2.0**-6)
    sub_mant = np.clip(np.rint(ax * (2.0**9)), 0, 7).astype(np.uint8)

    safe_ax = np.where(sub_mask | (ax == 0), 1.0, ax)
    exp_unbiased = np.floor(np.log2(safe_ax)).astype(np.int32)
    exp_biased = np.clip(exp_unbiased + 7, 1, 15)
    scaled = safe_ax / np.ldexp(1.0, exp_unbiased) - 1.0
    mant = np.rint(scaled * 8.0).astype(np.int32)
    carry = mant >= 8
    mant = np.where(carry, 0, mant)
    exp_biased = np.where(carry, exp_biased + 1, exp_biased)
    overflow = exp_biased > 15
    exp_biased = np.where(overflow, 15, exp_biased)
    mant = np.where(overflow, 6, mant)  # E4M3FN max finite is S.1111.110 (448)
    norm_byte = ((exp_biased.astype(np.uint8) << 3) | mant.astype(np.uint8))
    return sign | np.where(sub_mask, sub_mant, norm_byte)


def _fp8_e4m3_to_fp32(u8):
    np = _np()
    b = np.asarray(u8, dtype=np.uint8)
    sign = np.where((b & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    exp = ((b >> 3) & 0x0F).astype(np.int32)
    mant = (b & 0x07).astype(np.float32)
    sub_val = mant * np.float32(2.0**-9)
    norm_val = (1.0 + mant * 0.125) * np.ldexp(np.float32(1.0), exp - 7)
    return sign * np.where(exp == 0, sub_val, norm_val)


def _fwht_inplace(x, signs=None, inverse: bool = False, threads: int = 4):
    """Fast Walsh-Hadamard Transform along the last power-of-two axis with deterministic Rademacher signs."""
    np = _np()
    d = x.shape[-1]
    if d <= 1 or (d & (d - 1)) != 0:
        return x
    lib = load_cpu_simd_lib(required=False)
    if lib is not None:
        out = np.ascontiguousarray(x, dtype=np.float32).copy()
        rows = out.size // d
        s_arr = np.ascontiguousarray(signs, dtype=np.float32) if signs is not None else None
        s_ptr = ctypes.c_void_p(int(s_arr.ctypes.data)) if s_arr is not None else ctypes.c_void_p(0)
        rc = lib.kvs_fwht_f32(
            ctypes.c_void_p(int(out.ctypes.data)),
            ctypes.c_uint64(rows),
            ctypes.c_uint64(d),
            s_ptr,
            ctypes.c_int(1 if inverse else 0),
            ctypes.c_int(max(1, int(threads))),
        )
        if rc == 0:
            return out.reshape(x.shape)
    out = x.copy()
    if not inverse and signs is not None:
        out *= signs
    h = 1
    orig_shape = out.shape
    work = out.reshape(-1, d)
    while h < d:
        work = work.reshape(-1, d // (2 * h), 2, h)
        a = work[:, :, 0, :].copy()
        b = work[:, :, 1, :].copy()
        work[:, :, 0, :] = a + b
        work[:, :, 1, :] = a - b
        work = work.reshape(-1, d)
        h *= 2
    work *= np.float32(1.0 / (d**0.5))
    out = work.reshape(orig_shape)
    if inverse and signs is not None:
        out *= signs
    return out


def _rademacher_signs(dim: int, seed: int = 0x3333):
    np = _np()
    rng = np.random.default_rng(seed)
    return np.where(rng.integers(0, 2, size=(dim,)) == 0, np.float32(-1.0), np.float32(1.0))


def _pack_uint4_groups(x_f32, group_size: int = 64, threads: int = 4) -> bytes:
    """Asymmetric Group INT4 quantization -> [packed_nibbles || fp32(scale, min) per group]."""
    np = _np()
    flat = np.ascontiguousarray(x_f32, dtype=np.float32).reshape(-1)
    n = flat.size
    groups = (n + group_size - 1) // group_size
    lib = load_cpu_simd_lib(required=False)
    if lib is not None and n > 0 and (group_size & 1) == 0:
        needed = ((n + 1) // 2) + groups * 8
        out_buf = bytearray(needed)
        c_dst = (ctypes.c_char * needed).from_buffer(out_buf)
        rc = lib.kvs_asym_int4_pack_f32(
            ctypes.c_void_p(int(flat.ctypes.data)),
            ctypes.c_uint64(n),
            ctypes.c_uint32(group_size),
            ctypes.c_void_p(ctypes.addressof(c_dst)),
            ctypes.c_uint64(needed),
            ctypes.c_int(max(1, int(threads))),
        )
        if rc == 0:
            return bytes(out_buf)
    pad = groups * group_size - n
    padded = np.pad(flat, (0, pad), mode="edge") if pad else flat
    gmat = padded.reshape(groups, group_size)
    lo = gmat.min(axis=1, keepdims=True)
    hi = gmat.max(axis=1, keepdims=True)
    span = hi - lo
    scale = np.where(span > 1e-12, span / 15.0, 0.0).astype(np.float32)
    inv_scale = np.where(span > 1e-12, 15.0 / np.maximum(span, 1e-12), 0.0).astype(np.float32)
    q = np.clip(np.rint((gmat - lo) * inv_scale), 0, 15).astype(np.uint8).reshape(-1)[:n]
    if n & 1:
        q = np.append(q, np.uint8(0))
    nibbles = (q[0::2] & 0x0F) | ((q[1::2] & 0x0F) << 4)
    meta = np.empty((groups, 2), dtype="<f4")
    meta[:, 0] = scale[:, 0]
    meta[:, 1] = lo[:, 0]
    return nibbles.tobytes() + meta.tobytes()


def _unpack_uint4_groups(payload: memoryview, n: int, group_size: int = 64, threads: int = 4):
    np = _np()
    groups = (n + group_size - 1) // group_size
    packed_bytes = (n + 1) // 2
    meta_bytes = groups * 8
    if payload.nbytes != packed_bytes + meta_bytes:
        raise FormatMismatchError(
            f"INT4 payload size mismatch: {payload.nbytes} != {packed_bytes + meta_bytes}"
        )
    lib = load_cpu_simd_lib(required=False)
    if lib is not None and n > 0 and (group_size & 1) == 0:
        src_u8 = np.frombuffer(payload, dtype=np.uint8)
        dst_f32 = np.empty(n, dtype=np.float32)
        rc = lib.kvs_asym_int4_unpack_f32(
            ctypes.c_void_p(int(src_u8.ctypes.data)),
            ctypes.c_uint64(payload.nbytes),
            ctypes.c_uint64(n),
            ctypes.c_uint32(group_size),
            ctypes.c_void_p(int(dst_f32.ctypes.data)),
            ctypes.c_int(max(1, int(threads))),
        )
        if rc == 0:
            return dst_f32
    nibbles = np.frombuffer(payload[:packed_bytes], dtype=np.uint8)
    meta = np.frombuffer(payload[packed_bytes:], dtype="<f4").reshape(groups, 2)
    q = np.empty(packed_bytes * 2, dtype=np.uint8)
    q[0::2] = nibbles & 0x0F
    q[1::2] = (nibbles >> 4) & 0x0F
    q = q[:n]
    pad = groups * group_size - n
    if pad:
        q = np.pad(q, (0, pad), constant_values=0)
    gmat = q.reshape(groups, group_size).astype(np.float32)
    rec = gmat * meta[:, 0:1] + meta[:, 1:2]
    return rec.reshape(-1)[:n]


class StatelessPipelineCodec:
    """Composable `Transform -> Quantizer/LowRank -> Lossless Packer` codec preset.

    Zero-state across calls: every frame is 100% self-contained via its 64-byte
    `MCKVHDR1` header. Supports both token-growing KV tensors and standalone
    fixed-shape Linear-Attention Recurrent States ($S \\in \\mathbb{R}^{H \\times D_k \\times D_v}$).
    """

    def __init__(
        self,
        codec_id: str,
        *,
        transform: str = "none",         # "none" | "hadamard" | "token_delta"
        quantizer: str = "none",         # "none" | "g64_o1_simd" | "asym_int4" | "fp8_e4m3" | "lowrank_svd" | "mixhq_int4"
        packer: str = "bitpack",         # "none" | "bitpack" | "zlib_ans"
        group_size: int = 64,
        rank: int = 24,
        l_pd_min_tokens: int = 0,
        validate_crc: bool = True,
        threads: int = 4,
        isa: str = "auto",
        key_channel_major: bool = False,
        wire_version: int = G64_EXTENDED_VERSION,
        description: str = "",
        supported_state_kinds: tuple[str, ...] = ("paged_kv", "contiguous_kv", "linear_state"),
    ) -> None:
        self.codec_id = codec_id
        self.tag = codec_tag(codec_id)
        self.transform = transform
        self.quantizer = quantizer
        self.packer = packer
        self.group_size = int(group_size)
        self.rank = int(rank)
        self.l_pd_min_tokens = int(l_pd_min_tokens)
        self.validate_crc = bool(validate_crc)
        self.threads = max(1, int(threads))
        self.isa = str(isa)
        if wire_version not in (FORMAT_VERSION, G64_EXTENDED_VERSION):
            raise ValueError("wire_version must be 1 or 2")
        self.wire_version = wire_version
        self.key_channel_major = bool(key_channel_major) and wire_version == G64_EXTENDED_VERSION
        self.description = description
        self.supported_state_kinds = supported_state_kinds

    def max_encoded_size(self, raw_bytes: int, spec: StateSpec | None = None) -> int:
        if raw_bytes < 0:
            raise ValueError("raw_bytes must be non-negative")
        if raw_bytes == 0:
            return FRAME_HEADER_BYTES
        elems = spec.element_count if spec is not None else max(1, (raw_bytes + 1) // 2)
        if self.quantizer == "g64_o1_simd" and self.transform == "none" and self.packer == "bitpack":
            simd = _simd()
            if self.wire_version == G64_EXTENDED_VERSION and (spec is None or simd.refine_paged_k(spec)):
                if spec is None:
                    return FRAME_HEADER_BYTES + raw_bytes
                if not self.key_channel_major or not simd.resolve_channel_major_geometry(spec)[0]:
                    bound = int4_g64_payload_bytes(elems) + (elems + 7) // 8
                    return FRAME_HEADER_BYTES + (raw_bytes if self.l_pd_min_tokens else min(raw_bytes, bound))
            if self.key_channel_major:
                if spec is not None and len(spec.shape) >= 2:
                    use_strided, _, outer, seq_len, inner = simd.resolve_channel_major_geometry(spec)
                    comp_bound = (
                        simd.int4_g64_strided_payload_bytes(outer * inner, seq_len)
                        if use_strided
                        else int4_g64_payload_bytes(elems)
                    )
                    # Auto-passthrough guarantees payload never exceeds raw_bytes even for T <= 9
                    payload_bound = min(raw_bytes, comp_bound)
                else:
                    # Shape-agnostic upper bound covering any 2D-4D channel-major tensor or short T <= 9 passthrough
                    payload_bound = raw_bytes
            else:
                comp_bound = int4_g64_payload_bytes(elems)
                payload_bound = min(raw_bytes, comp_bound)
            return FRAME_HEADER_BYTES + (
                max(raw_bytes, payload_bound) if self.l_pd_min_tokens > 0 else payload_bound
            )
        if self.quantizer in ("asym_int4", "mixhq_int4"):
            groups = (elems + self.group_size - 1) // self.group_size
            payload_bound = (elems + 1) // 2 + groups * 16 + 64
        elif self.quantizer == "fp8_e4m3":
            payload_bound = elems * 2 + 64
        elif self.quantizer == "lowrank_svd":
            # Worst-case fallback or U/V FP16 factors + header
            payload_bound = raw_bytes + 256
        else:
            payload_bound = raw_bytes + 64
        if self.packer == "zlib_ans":
            payload_bound = payload_bound + (payload_bound >> 3) + 64
        return FRAME_HEADER_BYTES + max(raw_bytes, payload_bound)

    def _should_passthrough_short_request(self, spec: StateSpec, raw_bytes: int) -> bool:
        if self.quantizer == "none" and self.transform == "none" and self.packer == "none":
            return True
        if raw_bytes == 0:
            return True
        if self.l_pd_min_tokens > 0 and spec.state_kind != "linear_state" and len(spec.shape) >= 2:
            # Determine sequence token dimension
            tok_dim = spec.shape[spec.token_axis]
            if tok_dim < self.l_pd_min_tokens:
                return True
        return False

    def encode_into(
        self,
        src: Any,
        dst: bytearray | memoryview | HostBufferView | tuple[int, int] | Any,
        *,
        spec: StateSpec | None = None,
    ) -> int:
        view = coerce_host_view(src, spec=spec)
        eff_spec = view.spec or StateSpec(
            state_kind="contiguous_kv",
            dtype="bf16",
            shape=(max(1, view.byte_length // 2),),
        )
        src_mv = view.as_memoryview(writable=False)
        dst_mv = writable_bytes_view(dst)
        raw_bytes = src_mv.nbytes
        if raw_bytes != eff_spec.nbytes and eff_spec.element_count > 0:
            if spec is not None:
                raise FormatMismatchError(
                    f"Input byte length {raw_bytes} does not match explicit StateSpec ({eff_spec.nbytes} B for {eff_spec.shape} {eff_spec.dtype})"
                )
            elem_sz = element_nbytes(eff_spec.dtype)
            if raw_bytes % elem_sz != 0:
                raise FormatMismatchError(
                    f"Input byte length {raw_bytes} is not aligned to {eff_spec.dtype} ({elem_sz} B)"
                )
            eff_spec = StateSpec(
                state_kind=eff_spec.state_kind,
                dtype=eff_spec.dtype,
                shape=(raw_bytes // elem_sz,),
                component=eff_spec.component,
                group_size=eff_spec.group_size,
            )

        def _emit_raw_passthrough() -> int:
            total_raw = FRAME_HEADER_BYTES + raw_bytes
            if dst_mv.nbytes < total_raw:
                raise CapacityExceededError(f"Destination {dst_mv.nbytes} B < {total_raw} B")
            dst_mv[FRAME_HEADER_BYTES:total_raw] = src_mv
            raw_flags = FLAG_RAW_PASSTHROUGH | (FLAG_CRC32_PRESENT if self.validate_crc else 0)
            raw_crc = _fast_crc32(src_mv) if self.validate_crc else 0
            raw_hdr = FrameHeader(
                codec_id_tag=self.tag,
                dtype=eff_spec.dtype,
                flags=raw_flags,
                element_count=raw_bytes // element_nbytes(eff_spec.dtype) if raw_bytes else 0,
                payload_bytes=raw_bytes,
                group_size=self.group_size,
                state_kind=eff_spec.state_kind,
                component=eff_spec.component,
                shape=eff_spec.shape,
                payload_crc32=raw_crc,
            )
            dst_mv[:FRAME_HEADER_BYTES] = raw_hdr.to_bytes()
            return total_raw

        # Short-prefill (L_PD) or explicit passthrough fast path
        if self._should_passthrough_short_request(eff_spec, raw_bytes):
            return _emit_raw_passthrough()

        # Fast C++17 SIMD G64-O1 zero-alloc path (native 2D strided channel-major K & 1D flat V)
        if (
            self.transform == "none"
            and self.quantizer == "g64_o1_simd"
            and self.packer == "bitpack"
            and canonical_dtype(eff_spec.dtype) in ("bf16", "fp16", "fp32")
            and load_cpu_simd_lib(required=False) is not None
        ):
            simd = _simd()
            elems = eff_spec.element_count
            use_strided = False
            ax = 0
            outer = 0
            seq_len = 0
            inner = 0
            if self.key_channel_major:
                use_strided, ax, outer, seq_len, inner = simd.resolve_channel_major_geometry(eff_spec)
            if not use_strided and self.wire_version == G64_EXTENDED_VERSION and simd.refine_paged_k(eff_spec):
                return simd.encode_int4_g64_frames_batch_into(
                    [src_mv], [dst_mv], [eff_spec], codec_id_tag=self.tag,
                    validate_crc=self.validate_crc, threads=self.threads, isa=self.isa,
                )[0]
            plen = (
                simd.int4_g64_strided_payload_bytes(outer * inner, seq_len)
                if use_strided
                else int4_g64_payload_bytes(elems)
            )
            # T1 invariant: when short sequence/tail yields no compression gain, downgrade to raw-passthrough
            if plen >= raw_bytes:
                return _emit_raw_passthrough()
            total = FRAME_HEADER_BYTES + plen
            if dst_mv.nbytes < total:
                raise CapacityExceededError(f"Destination {dst_mv.nbytes} B < {total} B")
            payload_mv = dst_mv[FRAME_HEADER_BYTES:total]
            if use_strided:
                simd.encode_int4_g64_strided_into(
                    src_mv,
                    payload_mv,
                    dtype=eff_spec.dtype,
                    outer_count=outer,
                    seq_len=seq_len,
                    inner_stride=inner,
                    threads=self.threads,
                    isa=self.isa,
                )
                axis_bits = ((ax + 1) & 0x3) << 6
                flags = (
                    FLAG_ASYM_OUTLIER
                    | FLAG_AXIS_TRANSPOSED
                    | axis_bits
                    | (FLAG_CRC32_PRESENT if self.validate_crc else 0)
                )
            else:
                encode_int4_g64_into(
                    src_mv,
                    payload_mv,
                    dtype=eff_spec.dtype,
                    element_count=elems,
                    threads=self.threads,
                    isa=self.isa,
                )
                flags = FLAG_ASYM_OUTLIER | (FLAG_CRC32_PRESENT if self.validate_crc else 0)
            pcrc = _fast_crc32(payload_mv) if self.validate_crc else 0
            hdr = FrameHeader(
                codec_id_tag=self.tag,
                dtype=eff_spec.dtype,
                flags=flags,
                version=G64_EXTENDED_VERSION if use_strided else FORMAT_VERSION,
                element_count=elems,
                payload_bytes=plen,
                group_size=64,
                state_kind=eff_spec.state_kind,
                component=eff_spec.component,
                shape=eff_spec.shape,
                payload_crc32=pcrc,
            )
            dst_mv[:FRAME_HEADER_BYTES] = hdr.to_bytes()
            return total

        # General Stateless 3-Stage Pipeline (Transform -> Quantizer/LowRank -> Packer)
        payload, extra_flags = self._encode_general_stages(src_mv, eff_spec)
        if self.packer == "zlib_ans":
            payload = zlib_compress(payload, level=1)
        plen = len(payload)
        total = FRAME_HEADER_BYTES + plen
        if dst_mv.nbytes < total:
            raise CapacityExceededError(f"Destination {dst_mv.nbytes} B < {total} B")
        dst_mv[FRAME_HEADER_BYTES:total] = payload
        flags = extra_flags | (FLAG_CRC32_PRESENT if self.validate_crc else 0)
        pcrc = crc32(payload) & 0xFFFFFFFF if self.validate_crc else 0
        hdr = FrameHeader(
            codec_id_tag=self.tag,
            dtype=eff_spec.dtype,
            flags=flags,
            element_count=eff_spec.element_count,
            payload_bytes=plen,
            group_size=self.group_size,
            state_kind=eff_spec.state_kind,
            component=eff_spec.component,
            shape=eff_spec.shape,
            payload_crc32=pcrc,
        )
        dst_mv[:FRAME_HEADER_BYTES] = hdr.to_bytes()
        return total

    def _encode_general_stages(self, src_mv: memoryview, spec: StateSpec) -> tuple[bytes, int]:
        np = _np()
        x = _bytes_to_fp32(src_mv, spec.dtype)
        shape = spec.shape if spec.shape else (x.size,)
        x = x.reshape(shape)
        flags = 0

        # Standalone Linear-Attention Recurrent State Low-Rank SVD ($S \in \mathbb{R}^{H \times D_k \times D_v}$)
        if self.quantizer == "lowrank_svd":
            if x.ndim == 2:
                mats = x[None, :, :]
            elif x.ndim >= 3:
                d_k, d_v = x.shape[-2], x.shape[-1]
                mats = x.reshape(-1, d_k, d_v)
            else:
                # 1D fallback to group INT4
                return _pack_uint4_groups(x, self.group_size), 0
            h_cnt, d_k, d_v = mats.shape
            r = min(self.rank, d_k, d_v)
            # Single-call batched 3D LAPACK SVD across all H heads (zero Python head loop!)
            u_all, s_all, vt_all = np.linalg.svd(mats, full_matrices=False)
            sr = np.sqrt(np.maximum(s_all[:, :r], 0.0)).astype(np.float32)  # (H, r)
            u_arr = (u_all[:, :, :r] * sr[:, None, :]).astype("<f2")       # (H, d_k, r)
            v_arr = (sr[:, :, None] * vt_all[:, :r, :]).astype("<f2")      # (H, r, d_v)
            meta = struct.pack("<IIII", h_cnt, d_k, d_v, r)
            return meta + u_arr.tobytes() + v_arr.tobytes(), FLAG_LOWRANK_FACTOR

        # Stage 1: Transform (strictly stateless: canonical Rademacher seed 0x3333)
        if self.transform == "hadamard" and x.ndim >= 1:
            d = x.shape[-1]
            if d > 1 and (d & (d - 1)) == 0:
                signs = _rademacher_signs(d, seed=0x3333)
                x = _fwht_inplace(x, signs=signs, inverse=False, threads=self.threads)
        elif self.transform == "token_delta" and x.ndim >= 2:
            # Vectorized Window-8 anchored token delta (0 Python loops, O(1) bounded error!)
            win = 8
            t_len = x.shape[0]
            delta = x.copy()
            full_w = (t_len // win) * win
            if full_w > 0:
                vw = delta[:full_w].reshape(full_w // win, win, *x.shape[1:])
                vw[:, 1:] = vw[:, 1:] - vw[:, 0:1]
            if t_len > full_w + 1:
                delta[full_w + 1 :] = delta[full_w + 1 :] - delta[full_w : full_w + 1]
            x = delta

        # Axis-aware K/V orientation (KIVI / MixHQ channel-wise K vs token-wise V)
        if (
            self.quantizer in ("asym_int4", "mixhq_int4")
            and spec.component == "k"
            and spec.state_kind != "linear_state"
            and 2 <= x.ndim <= 4
        ):
            # Move token axis to last so group_size groups along tokens per channel!
            ax = _pick_token_axis_legacy(tuple(int(d) for d in x.shape))
            x = np.swapaxes(x, ax, -1).copy()
            flags |= FLAG_AXIS_TRANSPOSED

        # Stage 2: Quantizer
        if self.quantizer == "fp8_e4m3":
            max_abs = float(np.max(np.abs(x))) if x.size else 1.0
            scale = np.float32(max_abs / 448.0) if max_abs > 0 else np.float32(1.0)
            lib = load_cpu_simd_lib(required=False)
            if lib is not None and x.size > 0:
                flat_f32 = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
                q_fp8 = np.empty(flat_f32.size, dtype=np.uint8)
                rc = lib.kvs_fp8_e4m3_encode_f32(
                    ctypes.c_void_p(int(flat_f32.ctypes.data)),
                    ctypes.c_uint64(flat_f32.size),
                    ctypes.c_float(float(1.0 / float(scale))),
                    ctypes.c_void_p(int(q_fp8.ctypes.data)),
                    ctypes.c_int(self.threads),
                )
                if rc == 0:
                    return struct.pack("<f", float(scale)) + q_fp8.tobytes(), flags
            q_fp8 = _fp32_to_fp8_e4m3(x.reshape(-1) / scale)
            return struct.pack("<f", float(scale)) + q_fp8.tobytes(), flags

        if self.quantizer in ("asym_int4", "mixhq_int4", "g64_o1_simd"):
            return _pack_uint4_groups(x, self.group_size, threads=self.threads), flags

        raise UnsupportedCapabilityError(f"Unknown quantizer stage: {self.quantizer!r}")

    def decode_into(
        self,
        frame: bytes | bytearray | memoryview,
        dst: bytearray | memoryview | HostBufferView | tuple[int, int] | Any,
        *,
        spec: StateSpec | None = None,
    ) -> int:
        mv = memoryview(frame)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        hdr = FrameHeader.from_bytes(mv, expected_codec_tag=self.tag)
        end = hdr.payload_offset + hdr.payload_bytes
        if mv.nbytes != end:
            raise FormatMismatchError(
                f"Frame length mismatch: got {mv.nbytes} B, header expects {end} B"
            )
        if spec is not None:
            if canonical_dtype(spec.dtype) != hdr.dtype:
                raise FormatMismatchError(
                    f"Dtype mismatch: frame={hdr.dtype}, expected={spec.dtype}"
                )
            if spec.element_count and spec.element_count != hdr.element_count:
                raise FormatMismatchError(
                    f"Element count mismatch: frame={hdr.element_count}, expected={spec.element_count}"
                )

        if hdr.version == G64_EXTENDED_VERSION:
            if self.quantizer != "g64_o1_simd" or self.packer != "bitpack":
                raise FormatMismatchError("Extended G64 frame requires the G64 codec")
            dst_mv = writable_bytes_view(dst)
            status, size = _simd().decode_int4_g64_frames_batch_into(
                [mv], [dst_mv], primary_codec_tag=self.tag, specs=[spec],
                validate_crc=self.validate_crc, threads=self.threads, isa=self.isa,
            )[0]
            if status == -3:
                raise CapacityExceededError("Destination too small for extended G64 frame")
            if status:
                raise FormatMismatchError("Invalid extended G64 frame or payload CRC32 mismatch")
            return size

        payload_mv = mv[hdr.payload_offset:end]
        if self.validate_crc and (hdr.flags & FLAG_CRC32_PRESENT):
            actual_crc = _fast_crc32(payload_mv)
            if actual_crc != hdr.payload_crc32:
                raise FormatMismatchError("Frame payload CRC32 mismatch")

        dst_mv = writable_bytes_view(dst)
        out_bytes = hdr.element_count * element_nbytes(hdr.dtype)
        if dst_mv.nbytes < out_bytes:
            raise CapacityExceededError(
                f"Destination {dst_mv.nbytes} B < decoded {out_bytes} B"
            )
        if out_bytes == 0:
            return 0

        # Raw passthrough (L_PD short request or incompressible short-tail auto-passthrough)
        if hdr.flags & FLAG_RAW_PASSTHROUGH:
            if payload_mv.nbytes != out_bytes:
                raise FormatMismatchError("Raw passthrough byte length mismatch")
            dst_mv[:out_bytes] = payload_mv
            return out_bytes

        # Fast C++17 SIMD G64-O1 zero-alloc decode (native 2D strided channel-major K & 1D flat V)
        if (
            (hdr.flags & FLAG_ASYM_OUTLIER)
            and self.packer == "bitpack"
            and load_cpu_simd_lib(required=False) is not None
        ):
            if (hdr.flags & FLAG_AXIS_TRANSPOSED) and len(hdr.shape) >= 2:
                from math import prod

                enc_ax = (hdr.flags >> 6) & 0x3
                if enc_ax == 0:
                    # Pre-hardening frames packed swapaxes(token, -1) as a flat
                    # stream, with optional per-row padding. Keep this read-only.
                    np = _np()
                    ax = _pick_token_axis_legacy(hdr.shape)
                    length = hdr.shape[ax]
                    rows = hdr.element_count // length
                    width = (length + 63) // 64 * 64 if length >= 32 else length
                    if hdr.payload_bytes != int4_g64_payload_bytes(rows * width):
                        width = length
                    if hdr.payload_bytes != int4_g64_payload_bytes(rows * width):
                        raise FormatMismatchError("Invalid legacy G64 payload length")
                    word = np.dtype(f"u{element_nbytes(hdr.dtype)}")
                    flat = np.empty((rows, width), dtype=word)
                    decode_int4_g64_into(
                        payload_mv, memoryview(flat).cast("B"), dtype=hdr.dtype,
                        element_count=flat.size, threads=self.threads, isa=self.isa,
                    )
                    out = np.frombuffer(dst_mv, dtype=word, count=hdr.element_count).reshape(hdr.shape)
                    swapped = np.swapaxes(out, ax, -1)
                    swapped[...] = flat[:, :length].reshape(swapped.shape)
                    return out_bytes
                ax = enc_ax - 1
                if ax >= len(hdr.shape) - 1:
                    raise FormatMismatchError("Invalid strided token axis")
                outer = int(prod(hdr.shape[:ax])) if ax > 0 else 1
                seq_len = int(hdr.shape[ax])
                inner = int(prod(hdr.shape[ax + 1 :]))
                return _simd().decode_int4_g64_strided_into(
                    payload_mv,
                    dst_mv,
                    dtype=hdr.dtype,
                    outer_count=outer,
                    seq_len=seq_len,
                    inner_stride=inner,
                    threads=self.threads,
                    isa=self.isa,
                )
            return decode_int4_g64_into(
                payload_mv,
                dst_mv,
                dtype=hdr.dtype,
                element_count=hdr.element_count,
                threads=self.threads,
                isa=self.isa,
            )

        # General 3-stage pipeline decode
        raw_payload: bytes | memoryview = payload_mv
        if self.packer == "zlib_ans":
            try:
                raw_payload = memoryview(zlib_decompress(payload_mv))
            except Exception as exc:
                raise FormatMismatchError(f"Lossless unpack failed: {exc}") from exc

        rec_f32 = self._decode_general_stages(
            memoryview(raw_payload),
            hdr,
        )
        return _fp32_to_bytes_into(rec_f32, dst_mv, hdr.dtype)

    def _decode_general_stages(
        self, payload_mv: memoryview, hdr: FrameHeader
    ):
        np = _np()
        shape = hdr.shape if hdr.shape else (hdr.element_count,)

        if hdr.flags & FLAG_LOWRANK_FACTOR:
            if payload_mv.nbytes < 16:
                raise FormatMismatchError("Truncated low-rank factor payload")
            h_cnt, d_k, d_v, r = struct.unpack("<IIII", bytes(payload_mv[:16]))
            u_bytes = h_cnt * d_k * r * 2
            v_bytes = h_cnt * r * d_v * 2
            if payload_mv.nbytes != 16 + u_bytes + v_bytes:
                raise FormatMismatchError("Low-rank factor byte count mismatch")
            u_arr = (
                np.frombuffer(payload_mv[16 : 16 + u_bytes], dtype="<f2")
                .reshape(h_cnt, d_k, r)
                .astype(np.float32)
            )
            v_arr = (
                np.frombuffer(payload_mv[16 + u_bytes :], dtype="<f2")
                .reshape(h_cnt, r, d_v)
                .astype(np.float32)
            )
            rec = np.matmul(u_arr, v_arr).reshape(shape)
            return rec

        # Inverse Quantizer
        if self.quantizer == "fp8_e4m3":
            if payload_mv.nbytes != 4 + hdr.element_count:
                raise FormatMismatchError("FP8 E4M3 payload length mismatch")
            (scale,) = struct.unpack("<f", bytes(payload_mv[:4]))
            u8 = np.frombuffer(payload_mv[4:], dtype=np.uint8)
            lib = load_cpu_simd_lib(required=False)
            if lib is not None and hdr.element_count > 0:
                x = np.empty(hdr.element_count, dtype=np.float32)
                rc = lib.kvs_fp8_e4m3_decode_f32(
                    ctypes.c_void_p(int(u8.ctypes.data)),
                    ctypes.c_uint64(hdr.element_count),
                    ctypes.c_float(float(scale)),
                    ctypes.c_void_p(int(x.ctypes.data)),
                    ctypes.c_int(self.threads),
                )
                if rc != 0:
                    x = _fp8_e4m3_to_fp32(u8) * np.float32(scale)
            else:
                x = _fp8_e4m3_to_fp32(u8) * np.float32(scale)
        elif self.quantizer in ("asym_int4", "mixhq_int4", "g64_o1_simd"):
            x = _unpack_uint4_groups(payload_mv, hdr.element_count, hdr.group_size, threads=self.threads)
        else:
            raise UnsupportedCapabilityError(f"Unknown quantizer stage: {self.quantizer!r}")

        if hdr.flags & FLAG_AXIS_TRANSPOSED:
            ax = _pick_token_axis_legacy(shape)
            t_shape = list(shape)
            t_shape[ax], t_shape[-1] = t_shape[-1], t_shape[ax]
            x = np.swapaxes(x.reshape(t_shape), ax, -1).copy()
        else:
            x = x.reshape(shape)

        # Inverse Transform
        if self.transform == "hadamard" and x.ndim >= 1:
            d = x.shape[-1]
            if d > 1 and (d & (d - 1)) == 0:
                signs = _rademacher_signs(d, seed=0x3333)
                x = _fwht_inplace(x, signs=signs, inverse=True, threads=self.threads)
        elif self.transform == "token_delta" and x.ndim >= 2:
            win = 8
            t_len = x.shape[0]
            rec_x = x.copy()
            full_w = (t_len // win) * win
            if full_w > 0:
                vw = rec_x[:full_w].reshape(full_w // win, win, *x.shape[1:])
                vw[:, 1:] = vw[:, 0:1] + vw[:, 1:]
            if t_len > full_w + 1:
                rec_x[full_w + 1 :] = rec_x[full_w : full_w + 1] + rec_x[full_w + 1 :]
            x = rec_x

        return x

    def encode(self, src: Any, *, spec: StateSpec | None = None) -> bytes:
        view = coerce_host_view(src, spec=spec)
        bound = self.max_encoded_size(view.byte_length, view.spec)
        buf = bytearray(bound)
        written = self.encode_into(view, buf, spec=view.spec)
        return bytes(memoryview(buf)[:written])

    def decode(
        self,
        frame: bytes | bytearray | memoryview,
        *,
        max_output: int | None = None,
        spec: StateSpec | None = None,
    ) -> bytes:
        mv = memoryview(frame)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        hdr = FrameHeader.from_bytes(mv, expected_codec_tag=self.tag)
        end = hdr.payload_offset + hdr.payload_bytes
        if mv.nbytes != end:
            raise FormatMismatchError(
                f"Frame length mismatch: got {mv.nbytes} B, header expects {end} B"
            )
        if self.validate_crc and (hdr.flags & FLAG_CRC32_PRESENT):
            if (crc32(mv[hdr.payload_offset:end]) & 0xFFFFFFFF) != hdr.payload_crc32:
                raise FormatMismatchError("Frame payload CRC32 mismatch")
        out_bytes = hdr.element_count * element_nbytes(hdr.dtype)
        if max_output is not None and out_bytes > max_output:
            raise CapacityExceededError(f"Decoded {out_bytes} B > max_output {max_output} B")
        out = bytearray(out_bytes)
        self.decode_into(mv, out, spec=spec)
        return bytes(out)

    def compress_tensor(
        self, tensor: Any, *, component: ComponentRole = "k", layer_id: int = 0
    ) -> tuple[bytes, StateSpec]:
        """Convenience 1-call tensor compression preserving dtype/shape/device metadata."""
        is_torch = hasattr(tensor, "detach") and hasattr(tensor, "cpu")
        if is_torch:
            cpu_t = tensor.detach().cpu().contiguous()
            shape = tuple(int(d) for d in cpu_t.shape)
            dtype = canonical_dtype(cpu_t.dtype)
        else:
            np = _np()
            cpu_t = np.ascontiguousarray(tensor)
            shape = tuple(int(d) for d in cpu_t.shape)
            dtype = canonical_dtype(cpu_t.dtype)
        sk = "linear_state" if component == "state" else "contiguous_kv"
        spec = StateSpec(
            state_kind=sk,
            dtype=dtype,
            shape=shape,
            component=component,
            group_size=self.group_size,
            layer_id=layer_id,
        )
        return self.encode(cpu_t, spec=spec), spec

    def decompress_tensor(
        self,
        frame: bytes | bytearray | memoryview,
        *,
        spec: StateSpec | None = None,
        as_torch: bool = False,
    ) -> Any:
        """Convenience 1-call tensor restoration."""
        mv = memoryview(frame)
        hdr = FrameHeader.from_bytes(mv if mv.format == "B" else mv.cast("B"), expected_codec_tag=self.tag)
        eff_spec = spec or hdr.to_spec()
        raw = self.decode(mv, spec=eff_spec)
        if as_torch:
            import torch

            dt_map = {
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
                "fp32": torch.float32,
                "uint8": torch.uint8,
            }
            t_dt = dt_map.get(eff_spec.dtype, torch.float32)
            buf = bytearray(raw)
            return torch.frombuffer(buf, dtype=t_dt).reshape(eff_spec.shape).clone()
        np = _np()
        if eff_spec.dtype == "fp32":
            return np.frombuffer(raw, dtype="<f4").reshape(eff_spec.shape).copy()
        if eff_spec.dtype == "fp16":
            return np.frombuffer(raw, dtype="<f2").reshape(eff_spec.shape).copy()
        # Return bf16/fp8 decoded to float32 ndarray when NumPy lacks native bfloat16
        return _bytes_to_fp32(memoryview(raw), eff_spec.dtype).reshape(eff_spec.shape)
