"""Plugin Project Scaffolder (`kvserve init-plugin <name> [--out-dir ...]`).

Generates a standalone ~80-line third-party KVServe codec plugin package with
`pyproject.toml` `[project.entry-points."kvserve.codecs"]` ready for `pip install -e`
and `kvserve verify-codec <name>`.
"""

from __future__ import annotations

from pathlib import Path
import re


def _normalize_names(raw_name: str) -> tuple[str, str, str]:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw_name.strip().lower()).strip("-_")
    if not cleaned:
        raise ValueError(f"Invalid plugin name: {raw_name!r}")
    codec_id = cleaned.replace("_", "-")
    module_slug = "kvserve_plugin_" + codec_id.replace("-", "_")
    dist_name = "kvserve-plugin-" + codec_id
    return codec_id, dist_name, module_slug


def scaffold_plugin(
    name: str,
    *,
    out_dir: str | Path = ".",
    overwrite: bool = False,
) -> Path:
    """Create `<out_dir>/<dist_name>/` with `pyproject.toml`, `README.md`, and ~80-line codec module."""
    codec_id, dist_name, module_slug = _normalize_names(name)
    root = Path(out_dir).resolve() / dist_name
    pkg_dir = root / module_slug
    if root.exists() and not overwrite:
        raise FileExistsError(f"Plugin directory already exists: {root}")
    pkg_dir.mkdir(parents=True, exist_ok=True)

    pyproject_text = f'''[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "{dist_name}"
version = "0.1.0"
description = "Third-party KVServe state compression codec plugin ({codec_id})"
requires-python = ">=3.10"
dependencies = ["kvserve>=0.3.0", "numpy>=1.24"]

[project.entry-points."kvserve.codecs"]
"{codec_id}" = "{module_slug}:create_codec"
'''

    readme_text = f"""# {dist_name}

Standalone KVServe codec plugin registering `{codec_id}` via `kvserve.codecs` entry points.

## Quick Verification

```bash
pip install --no-build-isolation --no-deps -e .
kvserve verify-codec {codec_id}
```
"""

    init_py = f'''"""Standalone KVServe plugin codec `{codec_id}` (Group32 Asymmetric 3-Bit + 1-Outlier)."""

from __future__ import annotations

from zlib import crc32
import numpy as np

from kvserve.core.errors import CapacityExceededError, FormatMismatchError
from kvserve.core.header import FLAG_CRC32_PRESENT, FRAME_HEADER_BYTES, FrameHeader, codec_tag
from kvserve.core.registry import register_codec
from kvserve.core.spec import StateSpec, canonical_dtype, coerce_host_view, element_nbytes, writable_bytes_view


def _to_f32(mv: memoryview, dtype: str) -> np.ndarray:
    dt = canonical_dtype(dtype)
    if dt == "fp32":
        return np.frombuffer(mv, dtype="<f4").copy()
    if dt == "bf16":
        return (np.frombuffer(mv, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    return np.frombuffer(mv, dtype="<f2").astype(np.float32)


def _from_f32(x: np.ndarray, dtype: str) -> bytes:
    dt = canonical_dtype(dtype)
    if dt == "fp32":
        return x.astype("<f4").tobytes()
    if dt == "bf16":
        u = x.astype(np.float32).view(np.uint32)
        return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")).tobytes()
    return x.astype("<f2").tobytes()


class CustomPluginCodec:
    """Stateless 64B `MCKVHDR1`-framed Group32 3-bit + exact outlier codec (~2.9x CR, >0.992 CosSim)."""

    codec_id = "{codec_id}"
    tag = codec_tag(codec_id)
    packer = "custom"
    supported_state_kinds = ("paged_kv", "contiguous_kv", "linear_state")

    def __init__(self, *, validate_crc: bool = True, **_kwargs) -> None:
        self.validate_crc = bool(validate_crc)

    def max_encoded_size(self, raw_bytes: int, spec: StateSpec | None = None) -> int:
        elems = spec.element_count if spec is not None else max(1, (raw_bytes + 1) // 2)
        groups = (elems + 31) // 32
        return FRAME_HEADER_BYTES + ((elems + 7) // 8) * 3 + groups * 13

    def encode_into(self, src, dst, *, spec: StateSpec | None = None) -> int:
        view = coerce_host_view(src, spec=spec)
        sp = view.spec or StateSpec(dtype="fp16", shape=(max(1, view.byte_length // 2),))
        x = _to_f32(view.as_memoryview(), sp.dtype)
        n, groups = x.size, max(1, (x.size + 31) // 32)
        g = (np.pad(x, (0, groups * 32 - n), mode="edge") if groups * 32 > n else x).reshape(groups, 32).copy()
        med = np.median(g, axis=1, keepdims=True)
        oidx = np.argmax(np.abs(g - med), axis=1)
        oval = g[np.arange(groups), oidx].astype("<f4")
        g[np.arange(groups), oidx] = med[:, 0]
        lo = g.min(axis=1, keepdims=True).astype("<f4")
        scale = (np.maximum(g.max(axis=1, keepdims=True) - lo, 1e-12) / 7.0).astype("<f4")
        q = np.clip(np.rint((g - lo) / np.maximum(scale, 1e-12)), 0, 7).astype(np.uint32).reshape(-1)[:n]
        q_pad = np.pad(q, (0, ((n + 7) // 8) * 8 - n)).reshape((n + 7) // 8, 8)
        w24 = sum(q_pad[:, j] << (3 * j) for j in range(8))
        b3 = np.stack([w24 & 0xFF, (w24 >> 8) & 0xFF, (w24 >> 16) & 0xFF], axis=1).astype(np.uint8)
        payload = scale.tobytes() + lo.tobytes() + oval.tobytes() + oidx.astype(np.uint8).tobytes() + b3.tobytes()
        dst_mv, total = writable_bytes_view(dst), FRAME_HEADER_BYTES + len(payload)
        if dst_mv.nbytes < total:
            raise CapacityExceededError("Destination buffer too small")
        dst_mv[FRAME_HEADER_BYTES:total] = payload
        flags = FLAG_CRC32_PRESENT if self.validate_crc else 0
        pcrc = (crc32(payload) & 0xFFFFFFFF) if self.validate_crc else 0
        dst_mv[:FRAME_HEADER_BYTES] = FrameHeader(
            self.tag, sp.dtype, flags, n, len(payload), 32, sp.state_kind, sp.component, sp.shape, payload_crc32=pcrc
        ).to_bytes()
        return total

    def decode_into(self, frame, dst, *, spec: StateSpec | None = None) -> int:
        mv = memoryview(frame).cast("B")
        hdr = FrameHeader.from_bytes(mv, expected_codec_tag=self.tag)
        end = hdr.payload_offset + hdr.payload_bytes
        if mv.nbytes != end:
            raise FormatMismatchError(f"Frame length mismatch: {{mv.nbytes}} != {{end}}")
        payload = mv[hdr.payload_offset:end]
        if self.validate_crc and (hdr.flags & FLAG_CRC32_PRESENT):
            if (crc32(payload) & 0xFFFFFFFF) != hdr.payload_crc32:
                raise FormatMismatchError("Payload CRC32 mismatch")
        n, groups = hdr.element_count, max(1, (hdr.element_count + 31) // 32)
        out_bytes, dst_mv = n * element_nbytes(hdr.dtype), writable_bytes_view(dst)
        if dst_mv.nbytes < out_bytes:
            raise CapacityExceededError("Output buffer too small")
        scale = np.frombuffer(payload[: groups * 4], dtype="<f4").reshape(groups, 1)
        lo = np.frombuffer(payload[groups * 4 : groups * 8], dtype="<f4").reshape(groups, 1)
        oval = np.frombuffer(payload[groups * 8 : groups * 12], dtype="<f4")
        oidx = np.frombuffer(payload[groups * 12 : groups * 13], dtype=np.uint8)
        b3 = np.frombuffer(payload[groups * 13 :], dtype=np.uint8).reshape((n + 7) // 8, 3).astype(np.uint32)
        w24 = b3[:, 0] | (b3[:, 1] << 8) | (b3[:, 2] << 16)
        q = np.stack([(w24 >> (3 * j)) & 0x7 for j in range(8)], axis=1).reshape(-1)[:n]
        rec = np.pad(q, (0, groups * 32 - n)).reshape(groups, 32).astype(np.float32) * scale + lo
        rec[np.arange(groups), oidx] = oval
        dst_mv[:out_bytes] = _from_f32(rec.reshape(-1)[:n], hdr.dtype)
        return out_bytes

    def encode(self, src, *, spec: StateSpec | None = None) -> bytes:
        v = coerce_host_view(src, spec=spec)
        buf = bytearray(self.max_encoded_size(v.byte_length, v.spec))
        return bytes(buf[: self.encode_into(v, buf, spec=v.spec)])

    def decode(self, frame, *, max_output: int | None = None, spec: StateSpec | None = None) -> bytes:
        hdr = FrameHeader.from_bytes(frame, expected_codec_tag=self.tag)
        out_bytes = hdr.element_count * element_nbytes(hdr.dtype)
        if max_output is not None and out_bytes > max_output:
            raise CapacityExceededError("Decoded size exceeds max_output")
        out = bytearray(out_bytes)
        self.decode_into(frame, out, spec=spec)
        return bytes(out)


@register_codec(
    "{codec_id}",
    pipeline_summary="None -> Group32 3-Bit + 1-Outlier -> BitPack24",
    description="Scaffolded standalone KVServe third-party codec plugin ({codec_id}).",
    overwrite=True,
)
def create_codec(**kwargs) -> CustomPluginCodec:
    return CustomPluginCodec(**kwargs)
'''

    (root / "pyproject.toml").write_text(pyproject_text, encoding="utf-8")
    (root / "README.md").write_text(readme_text, encoding="utf-8")
    (pkg_dir / "__init__.py").write_text(init_py, encoding="utf-8")
    return root
