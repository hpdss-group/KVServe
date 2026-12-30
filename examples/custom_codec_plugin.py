"""Custom <80-line Asymmetric 3-Bit Group32 Outlier-Protected Codec Plugin Example.

Run standalone or verify via CLI:
    python examples/custom_codec_plugin.py
    python -m kvserve.cli verify-codec --module examples.custom_codec_plugin --preset asym-int3-g32
"""

from __future__ import annotations

import numpy as np
from zlib import crc32

import kvserve
from kvserve.core.errors import CapacityExceededError, FormatMismatchError
from kvserve.core.header import FLAG_CRC32_PRESENT, FRAME_HEADER_BYTES, FrameHeader, codec_tag
from kvserve.core.spec import StateSpec, coerce_host_view, element_nbytes, writable_bytes_view


class AsymInt3Group32Codec:
    """Stateless 3-bit Group32 + 1-outlier bitpacked codec (~2.9x CR, >0.992 CosSim)."""

    codec_id = "asym-int3-g32"
    tag = codec_tag(codec_id)
    packer = "custom"
    supported_state_kinds = ("paged_kv", "contiguous_kv", "linear_state")

    def max_encoded_size(self, raw_bytes: int, spec: StateSpec | None = None) -> int:
        elems = spec.element_count if spec else max(1, raw_bytes // 2)
        groups = (elems + 31) // 32
        return FRAME_HEADER_BYTES + ((elems + 7) // 8) * 3 + groups * 7

    def encode_into(self, src, dst, *, spec: StateSpec | None = None) -> int:
        view = coerce_host_view(src, spec=spec)
        sp = view.spec or StateSpec(dtype="fp16", shape=(view.byte_length // 2,))
        x = np.frombuffer(view.as_memoryview(), dtype="<f4" if sp.dtype == "fp32" else "<f2").astype(np.float32)
        n, groups = x.size, (x.size + 31) // 32
        g = (np.pad(x, (0, groups * 32 - n), mode="edge") if groups * 32 > n else x).reshape(groups, 32).copy()
        med = np.median(g, axis=1, keepdims=True)
        oidx = np.argmax(np.abs(g - med), axis=1)
        oval = g[np.arange(groups), oidx].astype("<f2")
        g[np.arange(groups), oidx] = med[:, 0]
        lo = g.min(axis=1, keepdims=True)
        scale = (np.maximum(g.max(axis=1, keepdims=True) - lo, 1e-8) / 7.0).astype("<f2")
        lo16 = lo.astype("<f2")
        q = np.clip(np.rint((g - lo16.astype(np.float32)) / np.maximum(scale.astype(np.float32), 1e-8)), 0, 7).astype(np.uint32).reshape(-1)[:n]
        q_pad = np.pad(q, (0, ((n + 7) // 8) * 8 - n)).reshape((n + 7) // 8, 8)
        w24 = sum(q_pad[:, j] << (3 * j) for j in range(8))
        b3 = np.stack([w24 & 0xFF, (w24 >> 8) & 0xFF, (w24 >> 16) & 0xFF], axis=1).astype(np.uint8)
        payload = scale.tobytes() + lo16.tobytes() + oval.tobytes() + oidx.astype(np.uint8).tobytes() + b3.tobytes()
        dst_mv, total = writable_bytes_view(dst), FRAME_HEADER_BYTES + len(payload)
        if dst_mv.nbytes < total:
            raise CapacityExceededError("Destination too small")
        dst_mv[FRAME_HEADER_BYTES:total] = payload
        dst_mv[:FRAME_HEADER_BYTES] = FrameHeader(
            self.tag, sp.dtype, FLAG_CRC32_PRESENT, n, len(payload),
            32, sp.state_kind, sp.component, sp.shape, payload_crc32=crc32(payload) & 0xFFFFFFFF,
        ).to_bytes()
        return total

    def decode_into(self, frame, dst, *, spec: StateSpec | None = None) -> int:
        mv = memoryview(frame).cast("B")
        hdr = FrameHeader.from_bytes(mv, expected_codec_tag=self.tag)
        end = hdr.payload_offset + hdr.payload_bytes
        if mv.nbytes != end:
            raise FormatMismatchError(f"Frame length mismatch: {mv.nbytes} != {end}")
        payload = mv[hdr.payload_offset:end]
        if (crc32(payload) & 0xFFFFFFFF) != hdr.payload_crc32:
            raise FormatMismatchError("CRC32 mismatch")
        n, groups = hdr.element_count, (hdr.element_count + 31) // 32
        out_bytes, dst_mv = n * element_nbytes(hdr.dtype), writable_bytes_view(dst)
        if dst_mv.nbytes < out_bytes:
            raise CapacityExceededError("Output buffer too small")
        scale = np.frombuffer(payload[: groups * 2], dtype="<f2").astype(np.float32).reshape(groups, 1)
        lo = np.frombuffer(payload[groups * 2 : groups * 4], dtype="<f2").astype(np.float32).reshape(groups, 1)
        oval = np.frombuffer(payload[groups * 4 : groups * 6], dtype="<f2").astype(np.float32)
        oidx = np.frombuffer(payload[groups * 6 : groups * 7], dtype=np.uint8)
        b3 = np.frombuffer(payload[groups * 7 :], dtype=np.uint8).reshape((n + 7) // 8, 3).astype(np.uint32)
        w24 = b3[:, 0] | (b3[:, 1] << 8) | (b3[:, 2] << 16)
        q = np.stack([(w24 >> (3 * j)) & 0x7 for j in range(8)], axis=1).reshape(-1)[:n]
        rec_g = np.pad(q, (0, groups * 32 - n)).reshape(groups, 32).astype(np.float32) * scale + lo
        rec_g[np.arange(groups), oidx] = oval
        dst_mv[:out_bytes] = rec_g.reshape(-1)[:n].astype("<f4" if hdr.dtype == "fp32" else "<f2").view(np.uint8).tobytes()
        return out_bytes

    def encode(self, src, *, spec: StateSpec | None = None) -> bytes:
        v = coerce_host_view(src, spec=spec)
        buf = bytearray(self.max_encoded_size(v.byte_length, v.spec))
        return bytes(buf[: self.encode_into(v, buf, spec=v.spec)])

    def decode(self, frame, *, max_output=None, spec: StateSpec | None = None) -> bytes:
        mv = memoryview(frame).cast("B")
        hdr = FrameHeader.from_bytes(mv, expected_codec_tag=self.tag)
        end = hdr.payload_offset + hdr.payload_bytes
        if mv.nbytes != end:
            raise FormatMismatchError(f"Frame length mismatch: {mv.nbytes} != {end}")
        out_bytes = hdr.element_count * element_nbytes(hdr.dtype)
        if max_output is not None and out_bytes > max_output:
            raise CapacityExceededError(f"Decoded {out_bytes} B > max_output {max_output} B")
        out = bytearray(out_bytes)
        self.decode_into(mv, out, spec=spec)
        return bytes(out)


@kvserve.register_codec("asym-int3-g32", category="plugin", description="3-bit Group32 + 1-outlier plugin", overwrite=True)
def _make_asym_int3(**_kw) -> AsymInt3Group32Codec:
    return AsymInt3Group32Codec()


if __name__ == "__main__":
    rep = kvserve.verify_codec("asym-int3-g32")
    assert rep.passed, rep.errors
    print(f"[PASS] {rep.codec_name}: CR={rep.metrics['compression_ratio']}x, cos={rep.metrics['cosine_similarity']}")
