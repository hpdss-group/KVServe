"""HostCodecProvider: Zero-alloc contiguous host memory <-> DRAM / NVMe SSD contract.

Aligned with Mooncake RFC #6033 (`HostCodecProvider` & `HostStoreAdapter`) and
SGLang HiCache (#39740) / LMCache (#4498).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from zlib import crc32

from ..backends.cpu_simd import decode_int4_g64_batch_into, load_cpu_simd_lib, supported_isas
from ..core.errors import (
    CapacityExceededError,
    FormatMismatchError,
    UnsupportedCapabilityError,
)
from ..core.header import (
    FLAG_ASYM_OUTLIER,
    FLAG_AXIS_TRANSPOSED,
    FLAG_CRC32_PRESENT,
    FRAME_HEADER_BYTES,
    FrameHeader,
    codec_tag,
    format_storage_key,
    parse_storage_key,
)
from ..core.registry import load_codec
from ..core.spec import (
    BufferSpan,
    CodecCapabilities,
    HostBufferView,
    StateSpec,
    canonical_dtype,
    coerce_host_view,
    element_nbytes,
    writable_bytes_view,
)


class HostCodecProvider:
    """Zero-dynamic-allocation HostCodecProvider with 16-slot batch decode & alternatives fallback.

    Exposes both KVServe's `max_encoded_size`/`encode_into`/`decode_into`/`decode_into_batch`
    and Mooncake's `encoded_bound`/`encode`/`decode` protocol surface.
    """

    def __init__(
        self,
        preset: str = "kvserve-cpu-int4-g64",
        *,
        threads: int = 4,
        isa: str = "auto",
        validate_crc: bool = True,
        l_pd_min_tokens: int = 0,
        alternatives: Sequence[str] = ("passthrough", "fp8-e4m3-pack"),
        **codec_kwargs: Any,
    ) -> None:
        self._codec = load_codec(
            preset,
            threads=threads,
            isa=isa,
            validate_crc=validate_crc,
            l_pd_min_tokens=l_pd_min_tokens,
            **codec_kwargs,
        )
        self.preset = self._codec.codec_id
        self.threads = int(threads)
        self.isa = str(isa)
        self.validate_crc = bool(validate_crc)
        self.alternatives: tuple[str, ...] = tuple(
            a for a in alternatives if a and a != self.preset
        )
        self._alt_by_tag: dict[int, Any] = {self._codec.tag: self._codec}
        for alt_name in self.alternatives:
            try:
                alt_c = load_codec(alt_name, threads=threads, isa=isa, validate_crc=validate_crc)
                self._alt_by_tag[alt_c.tag] = alt_c
            except UnsupportedCapabilityError:
                pass

        self.capabilities = CodecCapabilities(
            format_id=self.preset,
            supported_paths=frozenset({"store"}),
            memory_domain="host",
            layout_mode="tensor_structured",
            wire_framing="self_framed",
            supports_decode_into=True,
            requires_registered_slots=False,
            requires_layout_metadata=False,
        )

    def format_id(self) -> str:
        return self.preset

    def supported_isas(self) -> list[str]:
        return supported_isas()

    def storage_key(self, logical_key: str, *, format_override: str | None = None) -> str:
        return format_storage_key(format_override or self.preset, logical_key)

    def candidate_storage_keys(self, logical_key: str) -> tuple[str, ...]:
        """Primary `__mc_codec__/<format_id>/<key>` followed by graceful `alternatives` keys."""
        return tuple(
            format_storage_key(fmt, logical_key)
            for fmt in (self.preset, *self.alternatives)
        )

    @staticmethod
    def parse_key(physical_key: str) -> tuple[str, str] | None:
        return parse_storage_key(physical_key)

    def max_encoded_size(self, raw_bytes: int, spec: StateSpec | Any = None) -> int:
        norm_spec = _coerce_spec(spec, raw_bytes)
        return self._codec.max_encoded_size(raw_bytes, norm_spec)

    # Mooncake HostCodecProvider compatibility alias
    encoded_bound = max_encoded_size

    def encode_into(
        self,
        src: Any,
        dst: bytearray | memoryview | HostBufferView | BufferSpan | Any,
        spec: StateSpec | Any = None,
    ) -> int:
        norm_spec = _coerce_spec(spec)
        return self._codec.encode_into(src, dst, spec=norm_spec)

    def encode(self, src: Any, spec: StateSpec | Any = None) -> bytes:
        norm_spec = _coerce_spec(spec)
        return self._codec.encode(src, spec=norm_spec)

    def encode_batch(
        self,
        srcs: Sequence[Any],
        *,
        specs: Sequence[StateSpec | Any] | None = None,
    ) -> list[bytes]:
        if not srcs:
            return []
        if specs is not None and len(specs) != len(srcs):
            raise ValueError("specs length must match srcs length")
        return [
            self.encode(s, None if specs is None else specs[i])
            for i, s in enumerate(srcs)
        ]

    def _resolve_decoder(self, frame_mv: memoryview) -> tuple[Any, FrameHeader]:
        hdr = FrameHeader.from_bytes(frame_mv)
        decoder = self._alt_by_tag.get(hdr.codec_id_tag)
        if decoder is None:
            raise FormatMismatchError(
                f"Frame codec tag {hdr.codec_id_tag:#010x} not in primary {self.preset!r} "
                f"or alternatives {self.alternatives!r}"
            )
        return decoder, hdr

    def decode_into(
        self,
        frame: bytes | bytearray | memoryview,
        dst: bytearray | memoryview | HostBufferView | BufferSpan | Any,
        spec: StateSpec | Any = None,
    ) -> int:
        mv = memoryview(frame)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        decoder, _ = self._resolve_decoder(mv)
        norm_spec = _coerce_spec(spec)
        return decoder.decode_into(mv, dst, spec=norm_spec)

    def decode(
        self,
        frame: bytes | bytearray | memoryview,
        max_output: int | None = None,
        spec: StateSpec | Any = None,
    ) -> bytes:
        mv = memoryview(frame)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        decoder, hdr = self._resolve_decoder(mv)
        end = hdr.payload_offset + hdr.payload_bytes
        if mv.nbytes != end:
            raise FormatMismatchError(f"Frame length mismatch: {mv.nbytes} != {end}")
        if self.validate_crc and (hdr.flags & FLAG_CRC32_PRESENT):
            if (crc32(mv[hdr.payload_offset:end]) & 0xFFFFFFFF) != hdr.payload_crc32:
                raise FormatMismatchError("Frame payload CRC32 mismatch")
        out_bytes = hdr.element_count * element_nbytes(hdr.dtype)
        if max_output is not None and out_bytes > max_output:
            raise CapacityExceededError(f"Decoded {out_bytes} B > max_output {max_output} B")
        out = bytearray(out_bytes)
        decoder.decode_into(mv, out, spec=_coerce_spec(spec))
        return bytes(out)

    def decode_into_batch(
        self,
        frames: Sequence[bytes | bytearray | memoryview],
        dsts: Sequence[bytearray | memoryview | HostBufferView | BufferSpan | Any],
        *,
        specs: Sequence[StateSpec | Any] | None = None,
    ) -> list[tuple[bool, int, Exception | None]]:
        """16-slot Store wave zero-alloc batch decode with per-item error isolation."""
        if len(frames) != len(dsts):
            raise ValueError("frames and dsts length mismatch")
        if specs is not None and len(specs) != len(frames):
            raise ValueError("specs length mismatch")
        n = len(frames)
        if n == 0:
            return []

        results: list[tuple[bool, int, Exception | None] | None] = [None] * n
        simd_indices: list[int] = []
        simd_payloads: list[memoryview] = []
        simd_dsts: list[memoryview] = []
        simd_dtypes: list[str] = []
        simd_counts: list[int] = []
        has_native_simd = load_cpu_simd_lib(required=False) is not None

        for i in range(n):
            sp = None if specs is None else _coerce_spec(specs[i])
            try:
                mv = memoryview(frames[i])
                if mv.ndim != 1 or mv.format != "B":
                    mv = mv.cast("B")
                decoder, hdr = self._resolve_decoder(mv)
                end = hdr.payload_offset + hdr.payload_bytes
                if mv.nbytes != end:
                    raise FormatMismatchError(f"Frame {i} size mismatch: {mv.nbytes} != {end}")
                if sp is not None:
                    if canonical_dtype(sp.dtype) != hdr.dtype:
                        raise FormatMismatchError(f"Frame {i} dtype mismatch")
                    if sp.element_count and sp.element_count != hdr.element_count:
                        raise FormatMismatchError(f"Frame {i} element_count mismatch")
                dst_mv = writable_bytes_view(dsts[i])
                out_bytes = hdr.element_count * element_nbytes(hdr.dtype)
                if dst_mv.nbytes < out_bytes:
                    raise CapacityExceededError(
                        f"Frame {i} destination {dst_mv.nbytes} B < {out_bytes} B"
                    )
                payload_mv = mv[hdr.payload_offset:end]
                if self.validate_crc and (hdr.flags & FLAG_CRC32_PRESENT):
                    if (crc32(payload_mv) & 0xFFFFFFFF) != hdr.payload_crc32:
                        raise FormatMismatchError(f"Frame {i} payload CRC32 corrupted")

                if (
                    has_native_simd
                    and (hdr.flags & FLAG_ASYM_OUTLIER)
                    and not (hdr.flags & FLAG_AXIS_TRANSPOSED)
                    and decoder.packer == "bitpack"
                    and hdr.element_count > 0
                ):
                    simd_indices.append(i)
                    simd_payloads.append(payload_mv)
                    simd_dsts.append(dst_mv)
                    simd_dtypes.append(hdr.dtype)
                    simd_counts.append(hdr.element_count)
                else:
                    written = decoder.decode_into(mv, dst_mv, spec=sp)
                    results[i] = (True, int(written), None)
            except Exception as exc:
                results[i] = (False, 0, exc.with_traceback(None))

        if simd_indices:
            statuses = decode_int4_g64_batch_into(
                simd_payloads,
                simd_dsts,
                dtypes=simd_dtypes,
                element_counts=simd_counts,
                threads=self.threads,
                isa=self.isa,
            )
            for k, idx in enumerate(simd_indices):
                rc = statuses[k]
                if rc == 0:
                    written = simd_counts[k] * element_nbytes(simd_dtypes[k])
                    results[idx] = (True, written, None)
                elif rc == -3:
                    results[idx] = (False, 0, CapacityExceededError("Destination buffer too small"))
                else:
                    results[idx] = (False, 0, FormatMismatchError(f"SIMD batch decode error {rc}"))

        return [r for r in results if r is not None]


def _coerce_spec(spec: Any, raw_bytes: int | None = None) -> StateSpec | None:
    """Accept either KVServe `StateSpec` or Mooncake `TensorViewSpec` seamlessly."""
    if spec is None or isinstance(spec, StateSpec):
        return spec
    if hasattr(spec, "dtype") and hasattr(spec, "element_count"):
        shape = tuple(getattr(spec, "shape", ()) or ())
        if not shape and spec.element_count > 0:
            shape = (int(spec.element_count),)
        if not shape:
            return None
        return StateSpec(
            state_kind="contiguous_kv",
            dtype=canonical_dtype(spec.dtype),
            shape=shape,
            group_size=int(getattr(spec, "group_size", None) or 64),
        )
    return None
