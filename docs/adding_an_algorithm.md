# Adding a New Compression Algorithm in 15 Minutes

KVServe decouples compression math from upstream framework plumbing. Any custom algorithm that implements KVServe's stateless 64-byte framed buffer contract automatically works across **Mooncake**, **vLLM**, **SGLang**, `HybridLayerRouter`, `kvserve verify-codec`, and `kvserve bench` without modifying a single line of adapter code.

This guide walks through the complete workflow using the reference `<100`-line 3-bit outlier-protected plugin in [`examples/custom_codec_plugin.py`](../examples/custom_codec_plugin.py).

## 1. Understand the 4-Method Stateless Codec Contract

A KVServe host/portable codec is any Python object exposing:

1. `codec_id: str` and `tag: int = codec_tag(codec_id)` (4-byte CRC32 routing tag stored in bytes `12..16` of `MCKVHDR1`).
2. `max_encoded_size(raw_bytes: int, spec: StateSpec | None = None) -> int`: Worst-case upper bound (including the 64-byte `MCKVHDR1` header) so callers pre-allocate destination buffers with zero heap resizing.
3. `encode_into(src, dst, *, spec: StateSpec | None = None) -> int`: Reads `src` via `coerce_host_view(src, spec=spec)` (which transparently handles contiguous or strided NumPy arrays, CPU PyTorch tensors, `memoryview`, or raw `(ptr, nbytes)` spans), writes a 64-byte `FrameHeader` + compressed payload into `dst`, and returns exact bytes written. Must raise `CapacityExceededError` if `dst` is too small.
4. `decode_into(frame, dst, *, spec: StateSpec | None = None) -> int`: Parses and validates the 64-byte `FrameHeader` (header CRC32 + codec tag + payload CRC32), reconstructs raw tensor bytes into `dst`, and returns exact decoded bytes. Must raise `FormatMismatchError` on any header/CRC mismatch and `CapacityExceededError` if `dst` is too small.

Convenience wrappers `encode(src, *, spec=None) -> bytes` and `decode(frame, *, max_output=None, spec=None) -> bytes` allocate a `bytearray` using `max_encoded_size` / `hdr.element_count` and delegate directly to `encode_into` / `decode_into`.

## 2. Write and Register Your Custom Codec (`@kvserve.register_codec`)

Below is a complete, runnable custom **Group32 Asymmetric INT4** plugin demonstrating zero-copy view coercion, 64B `MCKVHDR1` framing, CRC32 integrity, and decorator registration:

```python
import numpy as np
from zlib import crc32

import kvserve
from kvserve.core.errors import CapacityExceededError, FormatMismatchError
from kvserve.core.header import FLAG_CRC32_PRESENT, FRAME_HEADER_BYTES, FrameHeader, codec_tag
from kvserve.core.spec import StateSpec, coerce_host_view, element_nbytes, writable_bytes_view


class DemoGroup32Int4Codec:
    codec_id = "demo-int4-g32"
    tag = codec_tag(codec_id)
    packer = "custom"
    supported_state_kinds = ("paged_kv", "contiguous_kv", "linear_state")

    def max_encoded_size(self, raw_bytes: int, spec: StateSpec | None = None) -> int:
        elems = spec.element_count if spec else max(1, raw_bytes // 2)
        groups = (elems + 31) // 32
        return FRAME_HEADER_BYTES + ((elems + 1) // 2) + groups * 4

    def encode_into(self, src, dst, *, spec: StateSpec | None = None) -> int:
        view = coerce_host_view(src, spec=spec)
        sp = view.spec or StateSpec(dtype="fp16", shape=(view.byte_length // 2,))
        dt = "<f4" if sp.dtype == "fp32" else "<f2"
        x = np.frombuffer(view.as_memoryview(), dtype=dt).astype(np.float32)
        n, groups = x.size, (x.size + 31) // 32
        padded = np.pad(x, (0, groups * 32 - n), mode="edge") if groups * 32 > n else x
        g = padded.reshape(groups, 32)
        lo = g.min(axis=1, keepdims=True)
        scale = (np.maximum(g.max(axis=1, keepdims=True) - lo, 1e-8) / 15.0).astype("<f2")
        lo16 = lo.astype("<f2")
        q = np.clip(
            np.rint((g - lo16.astype(np.float32)) / np.maximum(scale.astype(np.float32), 1e-8)),
            0,
            15,
        ).astype(np.uint8).reshape(-1)[:n]
        if n & 1:
            q = np.append(q, np.uint8(0))
        packed = ((q[0::2] & 0x0F) | ((q[1::2] & 0x0F) << 4)).tobytes()
        payload = scale.tobytes() + lo16.tobytes() + packed

        dst_mv = writable_bytes_view(dst)
        total = FRAME_HEADER_BYTES + len(payload)
        if dst_mv.nbytes < total:
            raise CapacityExceededError(f"Destination {dst_mv.nbytes} B < {total} B")
        dst_mv[FRAME_HEADER_BYTES:total] = payload
        dst_mv[:FRAME_HEADER_BYTES] = FrameHeader(
            self.tag,
            sp.dtype,
            FLAG_CRC32_PRESENT,
            n,
            len(payload),
            32,
            sp.state_kind,
            sp.component,
            sp.shape,
            payload_crc32=crc32(payload) & 0xFFFFFFFF,
        ).to_bytes()
        return total

    def decode_into(self, frame, dst, *, spec: StateSpec | None = None) -> int:
        mv = memoryview(frame).cast("B")
        hdr = FrameHeader.from_bytes(mv, expected_codec_tag=self.tag)
        end = hdr.payload_offset + hdr.payload_bytes
        if mv.nbytes != end:
            raise FormatMismatchError("Truncated or trailing bytes in frame")
        payload = mv[hdr.payload_offset:end]
        if (crc32(payload) & 0xFFFFFFFF) != hdr.payload_crc32:
            raise FormatMismatchError("Payload CRC32 mismatch")

        n, groups = hdr.element_count, (hdr.element_count + 31) // 32
        out_bytes = n * element_nbytes(hdr.dtype)
        dst_mv = writable_bytes_view(dst)
        if dst_mv.nbytes < out_bytes:
            raise CapacityExceededError(f"Output buffer {dst_mv.nbytes} B < {out_bytes} B")

        scale = np.frombuffer(payload[: groups * 2], dtype="<f2").astype(np.float32).reshape(groups, 1)
        lo = np.frombuffer(payload[groups * 2 : groups * 4], dtype="<f2").astype(np.float32).reshape(groups, 1)
        nibbles = np.frombuffer(payload[groups * 4 :], dtype=np.uint8)
        q = np.empty(nibbles.size * 2, dtype=np.uint8)
        q[0::2] = nibbles & 0x0F
        q[1::2] = (nibbles >> 4) & 0x0F
        rec = np.pad(q[:n], (0, groups * 32 - n)).reshape(groups, 32).astype(np.float32) * scale + lo
        dt = "<f4" if hdr.dtype == "fp32" else "<f2"
        dst_mv[:out_bytes] = rec.reshape(-1)[:n].astype(dt).view(np.uint8).tobytes()
        return out_bytes

    def encode(self, src, *, spec: StateSpec | None = None) -> bytes:
        v = coerce_host_view(src, spec=spec)
        buf = bytearray(self.max_encoded_size(v.byte_length, v.spec))
        return bytes(buf[: self.encode_into(v, buf, spec=v.spec)])

    def decode(self, frame, *, max_output: int | None = None, spec: StateSpec | None = None) -> bytes:
        hdr = FrameHeader.from_bytes(memoryview(frame).cast("B"), expected_codec_tag=self.tag)
        out_bytes = hdr.element_count * element_nbytes(hdr.dtype)
        if max_output is not None and out_bytes > max_output:
            raise CapacityExceededError("Decoded size exceeds max_output")
        out = bytearray(out_bytes)
        self.decode_into(frame, out, spec=spec)
        return bytes(out)


@kvserve.register_codec(
    "demo-int4-g32",
    category="plugin",
    pipeline_summary="None -> Group32 Asym-INT4 -> BitPack",
    description="Tutorial Group32 INT4 plugin",
    overwrite=True,
)
def _make_demo_codec(**_kw) -> DemoGroup32Int4Codec:
    return DemoGroup32Int4Codec()


report = kvserve.verify_codec("demo-int4-g32")
assert report.passed, report.errors
```

For an outlier-protected **3-bit** variant (`asym-int3-g32`, `~2.94x` CR on FP16 with `>0.996` cosine similarity), inspect [`examples/custom_codec_plugin.py`](../examples/custom_codec_plugin.py).

## 3. Run the 5-Gate Physical Contract Verifier (`verify-codec`)

Run `kvserve verify-codec` against `examples.custom_codec_plugin` from the terminal. It automatically tests:
1. Odd-token heavy-tailed outlier KV roundtrip (`129 x 4 x 128`) & `max_encoded_size` bound compliance.
2. Header magic & payload CRC32 bit-flip rejection (`FormatMismatchError`).
3. Undersized destination buffer protection (`CapacityExceededError`).
4. Non-contiguous strided slice coercion (`full[:, ::2, :]`).
5. 16-slot `HostCodecProvider.decode_into_batch` single-slot corruption isolation (corrupting slot `#7` while verifying the other 15 slots succeed).

```bash
python examples/custom_codec_plugin.py
python -m kvserve.cli verify-codec --module examples.custom_codec_plugin --preset asym-int3-g32
```

## 4. Evaluate on the 3D Pareto Frontier (`kvserve bench`)

Compare your custom codec head-to-head against KVServe's production and academic presets across **effective wire compression ratio**, **encode/decode GB/s & break-even bandwidth $B^*$**, and **scaled dot-product attention output fidelity** $\text{CosSim}(\text{Attn}(Q,K,V), \text{Attn}(Q,\hat{K},\hat{V}))$:

```bash
python -m kvserve.cli bench \
  --module examples.custom_codec_plugin \
  --arch gqa \
  --tokens 256 \
  --presets passthrough,kvserve-cpu-int4-g64,kivi-asym-int4,asym-int3-g32 \
  --repeats 3
```

Add `--plot-dir ./out_plots --stem my_custom_pareto` (when `matplotlib` is installed) to render publication-grade `#FFFFFF` vector `PDF`/`PNG` Pareto charts alongside `.source_data.csv` and `.provenance.json` audit receipts.

## 5. Use Immediately in Providers, Hybrid Routers, or Packaging Entry-Points

Once registered, your preset works across both physical data planes and hybrid models with zero adapter changes:

```python
import numpy as np
import examples.custom_codec_plugin  # registers "asym-int3-g32"
import kvserve

# 1. Host DRAM / NVMe Store 16-slot provider with fallback to passthrough
provider = kvserve.HostCodecProvider("asym-int3-g32", alternatives=("passthrough",))
spec = kvserve.StateSpec.for_kv((64, 4, 128), dtype="fp16", component="k")
raw = (np.random.default_rng(0).standard_normal((64, 4, 128)) * 0.5).astype("<f2")
frame = provider.encode(raw, spec=spec)
restored = np.frombuffer(provider.decode(frame, spec=spec), dtype="<f2").reshape(spec.shape)

# 2. Hybrid model router: custom 3-bit KV + standalone SVD Linear State
router = kvserve.HybridLayerRouter(
    full_kv_codec="asym-int3-g32",
    linear_state_codec="linear-state-lowrank",
)
assert router.select_codec(spec).codec_id == "asym-int3-g32"
```

To distribute your codec as an external pip package auto-discovered by `kvserve.list_codecs()` without explicit `--module` imports, declare an entry-point in your package's `pyproject.toml`:

```toml
[project.entry-points."kvserve.codecs"]
asym-int3-g32 = "my_kvserve_plugin:make_asym_int3"
```
