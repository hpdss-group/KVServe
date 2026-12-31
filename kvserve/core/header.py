"""64-byte aligned self-describing headers (MCKVHDR1 & MCSG) and __mc_codec__/ routing."""

from __future__ import annotations

from dataclasses import dataclass
import struct
from zlib import crc32

from .errors import FormatMismatchError
from .spec import (
    CODE_TO_COMPONENT,
    CODE_TO_DTYPE,
    CODE_TO_STATE_KIND,
    COMPONENT_CODE,
    DTYPE_CODE,
    STATE_KIND_CODE,
    ComponentRole,
    StateKind,
    StateSpec,
    canonical_dtype,
)

MC_CODEC_PREFIX = "__mc_codec__"
MCKVHDR1_MAGIC = b"MCKVHDR1"
MCINT4_MAGIC = b"MCINT4\x00\x00"
MCSG_MAGIC = b"MCSG"

FRAME_HEADER_BYTES = 64
MANIFEST_HEADER_BYTES = 64
FORMAT_VERSION = 1
G64_EXTENDED_VERSION = 2

# Header flags (uint8)
FLAG_CRC32_PRESENT = 0x01
FLAG_RAW_PASSTHROUGH = 0x02  # L_PD short-prefill or incompressible passthrough
FLAG_HAS_RAW_TAIL = 0x04     # Terminal unaligned tokens stored lossless
FLAG_ASYM_OUTLIER = 0x08     # G64-O1 asymmetric INT4 + 1 exact outlier
FLAG_LOWRANK_FACTOR = 0x10   # Standalone SVD / low-rank U, V factor frame
FLAG_AXIS_TRANSPOSED = 0x20  # K channel-axis transposed before group quantization
# Bits 6:7 hold token_axis + 1 for strided K. For flat v2 K, bit 6 marks a residual plane.
FLAG_K_RESIDUAL = 0x40

# 64-byte little-endian MCKVHDR1 layout:
#   0..8   : magic (8s = b"MCKVHDR1")
#   8..10  : version (H = 1 or 2)
#   10     : dtype_code (B)
#   11     : flags (B)
#   12..16 : codec_tag_crc (I) - crc32 of codec_id string
#   16..24 : element_count (Q)
#   24..32 : payload_bytes (Q)
#   32..36 : payload_offset (I = 64)
#   36..40 : payload_crc32 (I)
#   40..44 : group_size (H), state_kind_code (B), component_code (B)
#   44..60 : dim0 (I), dim1 (I), dim2 (I), dim3 (I)  -- up to 4D shape
#   60..64 : header_crc32 (I) -- crc32 over bytes 0..60
_MCKVHDR1_STRUCT = struct.Struct("<8sHBBIQQIIHBB4II")
assert _MCKVHDR1_STRUCT.size == FRAME_HEADER_BYTES

# 64-byte little-endian MCSG Paged Store inline manifest (bit-exact with Mooncake formats.py):
_MCSG_STRUCT = struct.Struct("<4sBBBBI4II32s")
assert _MCSG_STRUCT.size == MANIFEST_HEADER_BYTES


def codec_tag(codec_id: str) -> int:
    return crc32(codec_id.strip().lower().encode("utf-8")) & 0xFFFFFFFF


def _token(value: str, label: str, *, no_colon: bool = False) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "/" in value
        or (no_colon and ":" in value)
        or any(ch.isspace() for ch in value)
    ):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def normalize_component(part: int | str) -> tuple[int, str]:
    if part in (0, "0", "k", "K"):
        return 0, "k"
    if part in (1, "1", "v", "V"):
        return 1, "v"
    if part in (2, "2", "kv", "KV"):
        return 2, "kv"
    if part in (3, "3", "state", "STATE", "mamba", "linear"):
        return 3, "state"
    if isinstance(part, int) and not isinstance(part, bool):
        if not 0 <= part <= 255:
            raise ValueError(f"Component id out of uint8 range: {part!r}")
        return part, str(part)
    label = part.strip().lower() if isinstance(part, str) else str(part)
    return -1, _token(label, "component label", no_colon=True)


def format_partition_key(
    format_id: str,
    logical_key: str,
    *,
    profile_tag: str = "",
    part: int | str | None = None,
) -> str:
    """Build ``__mc_codec__/<format_id>[/<profile_tag>]/<logical_key>[:<component>]``."""
    fmt = _token(format_id, "format_id")
    if not isinstance(logical_key, str) or not logical_key:
        raise ValueError("Compressed logical key must be non-empty")
    scoped = f"{MC_CODEC_PREFIX}/{fmt}" + (
        f"/{_token(profile_tag, 'profile_tag')}" if profile_tag else ""
    )
    return f"{scoped}/{logical_key}" + (
        f":{normalize_component(part)[1]}" if part is not None else ""
    )


def format_storage_key(format_id: str, logical_key: str, *, suffix: str = "") -> str:
    return format_partition_key(format_id, logical_key) + suffix


def parse_storage_key(physical_key: str) -> tuple[str, str] | None:
    prefix = f"{MC_CODEC_PREFIX}/"
    if not physical_key.startswith(prefix):
        return None
    fmt, sep, rest = physical_key[len(prefix) :].partition("/")
    if not sep or not fmt or not rest:
        raise FormatMismatchError(f"Malformed codec storage key: {physical_key!r}")
    return fmt, rest


@dataclass(frozen=True)
class FrameHeader:
    """64-byte aligned self-describing binary frame header (`MCKVHDR1`)."""

    codec_id_tag: int
    dtype: str
    flags: int
    element_count: int
    payload_bytes: int
    group_size: int = 64
    state_kind: StateKind = "contiguous_kv"
    component: ComponentRole = "k"
    shape: tuple[int, ...] = ()
    payload_offset: int = FRAME_HEADER_BYTES
    payload_crc32: int = 0
    version: int = FORMAT_VERSION

    def to_bytes(self) -> bytes:
        dtype_code = DTYPE_CODE[canonical_dtype(self.dtype)]
        sk_code = STATE_KIND_CODE[self.state_kind]
        comp_code = COMPONENT_CODE[self.component]
        dims = list(self.shape[:4])
        if len(self.shape) > 4:
            from math import prod

            dims = [*self.shape[:3], prod(self.shape[3:])]
        while len(dims) < 4:
            dims.append(0)
        prefix = _MCKVHDR1_STRUCT.pack(
            MCKVHDR1_MAGIC,
            self.version,
            dtype_code,
            self.flags & 0xFF,
            self.codec_id_tag & 0xFFFFFFFF,
            self.element_count,
            self.payload_bytes,
            self.payload_offset,
            self.payload_crc32 & 0xFFFFFFFF,
            min(65535, max(1, int(self.group_size))),
            sk_code,
            comp_code,
            dims[0],
            dims[1],
            dims[2],
            dims[3],
            0,
        )
        hdr_crc = crc32(prefix[:60]) & 0xFFFFFFFF
        return prefix[:60] + struct.pack("<I", hdr_crc)

    @classmethod
    def from_bytes(
        cls,
        buf: bytes | bytearray | memoryview,
        *,
        expected_codec_tag: int | None = None,
    ) -> FrameHeader:
        mv = memoryview(buf)
        if mv.nbytes < FRAME_HEADER_BYTES:
            raise FormatMismatchError(
                f"Truncated MCKVHDR1 header: {mv.nbytes} < {FRAME_HEADER_BYTES}"
            )
        raw = bytes(mv[:FRAME_HEADER_BYTES])
        (
            magic,
            version,
            dtype_code,
            flags,
            c_tag,
            elem_count,
            payload_bytes,
            payload_offset,
            payload_crc,
            group_size,
            sk_code,
            comp_code,
            d0,
            d1,
            d2,
            d3,
            hdr_crc,
        ) = _MCKVHDR1_STRUCT.unpack(raw)
        if magic != MCKVHDR1_MAGIC:
            raise FormatMismatchError(f"Invalid frame magic: {magic!r}")
        if version not in (FORMAT_VERSION, G64_EXTENDED_VERSION):
            raise FormatMismatchError(f"Unsupported frame version: {version}")
        calc_hdr_crc = crc32(raw[:60]) & 0xFFFFFFFF
        if hdr_crc != calc_hdr_crc:
            raise FormatMismatchError("MCKVHDR1 header CRC32 corrupted")
        if expected_codec_tag is not None and c_tag != (expected_codec_tag & 0xFFFFFFFF):
            raise FormatMismatchError(
                f"Codec tag mismatch: frame={c_tag:#010x}, expected={expected_codec_tag:#010x}"
            )
        dtype = CODE_TO_DTYPE.get(dtype_code)
        sk = CODE_TO_STATE_KIND.get(sk_code)
        comp = CODE_TO_COMPONENT.get(comp_code)
        if dtype is None or sk is None or comp is None:
            raise FormatMismatchError("Corrupted dtype/state_kind/component code in header")
        if payload_offset < FRAME_HEADER_BYTES:
            raise FormatMismatchError(f"Invalid payload_offset: {payload_offset}")
        dims = tuple(d for d in (d0, d1, d2, d3) if d > 0)
        if dims:
            from math import prod

            if prod(dims) != elem_count:
                raise FormatMismatchError(
                    f"Header shape {dims} product {prod(dims)} != element_count {elem_count}"
                )
        axis = flags >> 6
        if version == G64_EXTENDED_VERSION:
            base = flags & ~(FLAG_CRC32_PRESENT | 0xC0)
            if group_size != 64 or comp != "k" or dtype_code not in (1, 2, 3):
                raise FormatMismatchError("Invalid extended G64 K header")
            if base == (FLAG_ASYM_OUTLIER | FLAG_AXIS_TRANSPOSED):
                if not 1 <= axis < len(dims):
                    raise FormatMismatchError("Invalid strided token axis")
            elif not ((flags & ~FLAG_CRC32_PRESENT) == (FLAG_ASYM_OUTLIER | FLAG_K_RESIDUAL)
                      and sk == "paged_kv" and dtype == "bf16"):
                raise FormatMismatchError("Invalid paged K residual header")
        elif axis and not (flags & FLAG_AXIS_TRANSPOSED):
            raise FormatMismatchError("Unexpected extension on a flat v1 frame")
        return cls(
            codec_id_tag=c_tag,
            dtype=dtype,
            flags=flags,
            element_count=elem_count,
            payload_bytes=payload_bytes,
            group_size=group_size,
            state_kind=sk,
            component=comp,
            shape=dims or ((elem_count,) if elem_count > 0 else ()),
            payload_offset=payload_offset,
            payload_crc32=payload_crc,
            version=version,
        )

    def to_spec(self) -> StateSpec:
        shape = self.shape if self.shape else ((self.element_count,) if self.element_count else (1,))
        return StateSpec(
            state_kind=self.state_kind,
            dtype=self.dtype,
            shape=shape,
            component=self.component,
            group_size=max(1, self.group_size),
        )


@dataclass(frozen=True)
class PagedStoreManifest:
    """64-byte inline paged manifest (`MCSG` v1) compatible with Mooncake `StoreManifest`."""

    component_id: int
    lengths: tuple[int, ...]
    decoded_bytes: int
    profile: bytes
    raw_passthrough: bool = False

    def __post_init__(self) -> None:
        if type(self.component_id) is not int or not 0 <= self.component_id <= 255:
            raise FormatMismatchError(f"Invalid component_id: {self.component_id!r}")
        if not 1 <= len(self.lengths) <= 4 or any(
            type(n) is not int or not 0 <= n < (1 << 32)
            for n in (*self.lengths, self.decoded_bytes)
        ):
            raise FormatMismatchError("Expected 1-4 segments and uint32 byte lengths")
        if not isinstance(self.profile, bytes) or len(self.profile) != 32:
            raise FormatMismatchError("Expected 32-byte SHA-256 wire_profile digest")

    def to_bytes(self, *, checksum: bool = True, mooncake_strict_flags: bool = True) -> bytes:
        count = len(self.lengths)
        flags = (1 if checksum else 0) | (
            0 if mooncake_strict_flags else (2 if self.raw_passthrough else 0)
        )
        raw = _MCSG_STRUCT.pack(
            MCSG_MAGIC,
            1,
            self.component_id,
            count,
            flags,
            self.decoded_bytes,
            *self.lengths,
            *([0] * (4 - count)),
            0,
            self.profile,
        )
        if not checksum:
            return raw
        return raw[:28] + struct.pack("<I", crc32(raw) & 0xFFFFFFFF) + raw[32:]

    @classmethod
    def from_bytes(cls, value: bytes | bytearray | memoryview) -> PagedStoreManifest:
        raw = bytes(value)
        if len(raw) != MANIFEST_HEADER_BYTES:
            raise FormatMismatchError(f"Invalid MCSG header length: {len(raw)}")
        magic, version, part, count, flags, decoded, *lengths, crc, profile = (
            _MCSG_STRUCT.unpack(raw)
        )
        if (
            magic != MCSG_MAGIC
            or version != 1
            or (flags & ~0x03) != 0
            or not 1 <= count <= 4
            or any(lengths[count:])
        ):
            raise FormatMismatchError("Invalid MCSG inline header")
        if flags & 0x01:
            expected = crc32(raw[:28] + bytes(4) + raw[32:]) & 0xFFFFFFFF
            if crc != expected:
                raise FormatMismatchError("MCSG header CRC32 mismatch")
        elif crc != 0:
            raise FormatMismatchError("Unexpected non-zero CRC on unchecksummed MCSG header")
        return cls(
            component_id=part,
            lengths=tuple(lengths[:count]),
            decoded_bytes=decoded,
            profile=profile,
            raw_passthrough=bool(flags & 0x02),
        )
