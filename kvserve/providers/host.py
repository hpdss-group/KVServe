"""HostCodecProvider: Zero-alloc contiguous host memory <-> DRAM / NVMe SSD contract.

Aligned with Mooncake RFC #6033 (`HostCodecProvider` & `HostStoreAdapter`) and
SGLang HiCache (#39740) / LMCache (#4498).

Supports:
- Multi-Layer Fused Dispatch (`encode_layers_batch` / `decode_layers_batch`) across 56–160 tensors in a single GIL-released C++17 SIMD wave;
- Pre-allocated `PinnedRingBufferPool` reuse for CUDA <-> Host KV offload staging;
- Compress-Once, Tier-Through (`validate_preencoded_frame` / `is_preencoded_frame`) zero-recompress `MCKVHDR1` passthrough.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..backends.cpu_simd import (
    decode_int4_g64_frames_batch_into,
    encode_int4_g64_frames_batch_into,
    fast_crc32,
    load_cpu_simd_lib,
    supported_isas,
    warmup_cpu_simd_pool,
)
from ..core.errors import (
    CapacityExceededError,
    FormatMismatchError,
    UnsupportedCapabilityError,
)
from ..core.header import (
    FLAG_CRC32_PRESENT,
    FRAME_HEADER_BYTES,
    MCKVHDR1_MAGIC,
    FrameHeader,
    format_storage_key,
    parse_storage_key,
)
from ..core.registry import codec_id_for_tag, load_codec
from ..core.spec import (
    BufferSpan,
    CodecCapabilities,
    HostBufferView,
    StateSpec,
    canonical_dtype,
    coerce_host_view,
    element_nbytes,
    infer_kv_layout,
    writable_bytes_view,
)
from .pinned_pool import PinnedRingBufferPool


def is_preencoded_frame(value: Any) -> bool:
    """Fast O(1) check whether `value` is already a self-framed `MCKVHDR1` byte buffer."""
    if isinstance(value, (bytes, bytearray)):
        return len(value) >= FRAME_HEADER_BYTES and value[:8] == MCKVHDR1_MAGIC
    if isinstance(value, memoryview):
        mv = value if value.ndim == 1 and value.format == "B" else value.cast("B")
        return mv.nbytes >= FRAME_HEADER_BYTES and bytes(mv[:8]) == MCKVHDR1_MAGIC
    return False


class HostCodecProvider:
    """Zero-dynamic-allocation HostCodecProvider with fused multi-layer batch dispatch & tier-through."""

    def __init__(
        self,
        preset: str = "kvserve-cpu-int4-g64",
        *,
        threads: int = 4,
        isa: str = "auto",
        validate_crc: bool = True,
        l_pd_min_tokens: int = 0,
        alternatives: Sequence[str] = ("passthrough", "fp8-e4m3-pack"),
        allow_tier_through: bool = True,
        pinned_ring_slots: int = 4,
        pinned_slot_bytes: int = 4 * 1024 * 1024,
        **codec_kwargs: Any,
    ) -> None:
        self._codec_kwargs = dict(codec_kwargs)
        self._codec = load_codec(
            preset,
            threads=threads,
            isa=isa,
            validate_crc=validate_crc,
            l_pd_min_tokens=l_pd_min_tokens,
            **codec_kwargs,
        )
        self.preset = self._codec.codec_id
        self.threads = max(1, int(threads))
        self.isa = str(isa)
        self.validate_crc = bool(validate_crc)
        self.allow_tier_through = bool(allow_tier_through)
        self._pinned_ring_slots = max(1, int(pinned_ring_slots))
        self._pinned_slot_bytes = max(4096, int(pinned_slot_bytes))
        self._pinned_pool: PinnedRingBufferPool | None = None

        self.alternatives: tuple[str, ...] = tuple(
            a for a in alternatives if a and a != self.preset
        )
        self._alt_by_tag: dict[int, Any] = {self._codec.tag: self._codec}
        self._tier_through_formats: list[str] = []
        for alt_name in self.alternatives:
            try:
                alt_c = load_codec(
                    alt_name,
                    threads=threads,
                    isa=isa,
                    validate_crc=validate_crc,
                )
                self._alt_by_tag[alt_c.tag] = alt_c
            except UnsupportedCapabilityError:
                pass

        if self._is_native_g64_codec() and self.threads > 1:
            warmup_cpu_simd_pool(self.threads)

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

    def _is_native_g64_codec(self) -> bool:
        c = self._codec
        return (
            getattr(c, "transform", None) == "none"
            and getattr(c, "quantizer", None) == "g64_o1_simd"
            and getattr(c, "packer", None) == "bitpack"
            and load_cpu_simd_lib(required=False) is not None
        )

    @property
    def pinned_pool(self) -> PinnedRingBufferPool:
        if self._pinned_pool is None:
            self._pinned_pool = PinnedRingBufferPool(
                self._pinned_slot_bytes,
                ring_size=self._pinned_ring_slots,
                prefer_cuda_pinned=True,
            )
        return self._pinned_pool

    def ensure_pinned_pool(self, min_slot_bytes: int) -> PinnedRingBufferPool:
        need = max(self._pinned_slot_bytes, int(min_slot_bytes))
        if self._pinned_pool is None or self._pinned_pool.slot_bytes < need:
            self._pinned_slot_bytes = need
            self._pinned_pool = PinnedRingBufferPool(
                need,
                ring_size=self._pinned_ring_slots,
                prefer_cuda_pinned=True,
            )
        return self._pinned_pool

    def format_id(self) -> str:
        return self.preset

    def supported_isas(self) -> list[str]:
        return supported_isas()

    def supports_codec_tag(self, tag: int) -> bool:
        t = int(tag) & 0xFFFFFFFF
        if t in self._alt_by_tag:
            return True
        if self.allow_tier_through:
            return codec_id_for_tag(t) is not None
        return False

    def register_tier_through_format(self, format_id: str) -> None:
        if not format_id or format_id == self.preset or format_id in self.alternatives:
            return
        if format_id not in self._tier_through_formats:
            self._tier_through_formats.append(format_id)

    def storage_key(self, logical_key: str, *, format_override: str | None = None) -> str:
        return format_storage_key(format_override or self.preset, logical_key)

    def candidate_storage_keys(self, logical_key: str) -> tuple[str, ...]:
        """Primary `__mc_codec__/<format_id>/<key>` followed by tier-through & `alternatives` keys."""
        seen: list[str] = []
        for fmt in (self.preset, *self._tier_through_formats, *self.alternatives):
            if fmt and fmt not in seen:
                seen.append(fmt)
        return tuple(format_storage_key(fmt, logical_key) for fmt in seen)

    @staticmethod
    def parse_key(physical_key: str) -> tuple[str, str] | None:
        return parse_storage_key(physical_key)

    def validate_preencoded_frame(
        self,
        frame: bytes | bytearray | memoryview,
    ) -> tuple[FrameHeader, str]:
        """Validate an `MCKVHDR1` frame for Compress-Once Tier-Through without decoding or re-encoding."""
        mv = frame if isinstance(frame, memoryview) else memoryview(frame)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        hdr = FrameHeader.from_bytes(mv)
        if getattr(self._codec, "wire_version", 2) == 1 and (hdr.version != 1 or hdr.flags >> 6):
            raise FormatMismatchError("Cannot forward an extended K frame to a v1 reader")
        end = hdr.payload_offset + hdr.payload_bytes
        if mv.nbytes != end:
            raise FormatMismatchError(f"Pre-encoded frame length mismatch: {mv.nbytes} != {end}")
        if self.validate_crc and (hdr.flags & FLAG_CRC32_PRESENT):
            if fast_crc32(mv[hdr.payload_offset:end]) != hdr.payload_crc32:
                raise FormatMismatchError("Pre-encoded frame payload CRC32 corrupted")

        decoder = self._alt_by_tag.get(hdr.codec_id_tag)
        if decoder is not None:
            fmt = decoder.codec_id
        else:
            resolved_fmt = codec_id_for_tag(hdr.codec_id_tag) if self.allow_tier_through else None
            if resolved_fmt is None:
                raise FormatMismatchError(
                    f"Pre-encoded frame codec tag {hdr.codec_id_tag:#010x} is neither in "
                    f"primary/alternatives nor registered in KVServe CodecZoo"
                )
            fmt = resolved_fmt
            try:
                dyn_dec = load_codec(
                    fmt,
                    threads=self.threads,
                    isa=self.isa,
                    validate_crc=self.validate_crc,
                )
                self._alt_by_tag[dyn_dec.tag] = dyn_dec
            except UnsupportedCapabilityError:
                pass
        self.register_tier_through_format(fmt)
        return hdr, fmt

    def max_encoded_size(self, raw_bytes: int, spec: StateSpec | Any = None) -> int:
        norm_spec = _coerce_spec(spec, raw_bytes)
        return self._codec.max_encoded_size(raw_bytes, norm_spec)

    # Mooncake HostCodecProvider compatibility alias
    encoded_bound = max_encoded_size

    def _coerce_source_with_pinned_staging(
        self,
        src: Any,
        spec: StateSpec | None,
    ) -> tuple[HostBufferView, Any]:
        """Coerce host or CUDA tensor into a contiguous `HostBufferView`, recycling pinned ring slots for CUDA."""
        dev = getattr(src, "device", None)
        if dev is not None and getattr(dev, "type", "cpu") == "cuda":
            if not src.is_contiguous():
                src = src.contiguous()
            nbytes = int(src.numel()) * int(src.element_size())
            dt = canonical_dtype(spec.dtype) if spec is not None else canonical_dtype(src.dtype)
            eff_sp = spec or StateSpec(
                state_kind="contiguous_kv",
                dtype=dt,
                shape=tuple(int(d) for d in src.shape) or (max(1, int(src.numel())),),
                layout=infer_kv_layout(tuple(src.shape)),
                group_size=int(getattr(self._codec, "group_size", 64)),
            )
            pool = self.ensure_pinned_pool(max(4096, nbytes))
            import torch

            dev_u8 = src.view(torch.uint8).reshape(-1)
            raw_copy = pool.copy_device_to_bytes(dev_u8, nbytes)
            mv = memoryview(raw_copy)
            return HostBufferView(data=mv, byte_length=nbytes, spec=eff_sp, owner=raw_copy), raw_copy
        view = coerce_host_view(src, spec=spec)
        return view, view.owner

    def encode_into(
        self,
        src: Any,
        dst: bytearray | memoryview | HostBufferView | BufferSpan | Any,
        spec: StateSpec | Any = None,
    ) -> int:
        norm_spec = _coerce_spec(spec)
        view, keep = self._coerce_source_with_pinned_staging(src, norm_spec)
        res = self._codec.encode_into(view, dst, spec=view.spec)
        del keep
        return res

    def encode(self, src: Any, spec: StateSpec | Any = None) -> bytes:
        norm_spec = _coerce_spec(spec)
        view, keep = self._coerce_source_with_pinned_staging(src, norm_spec)
        res = self._codec.encode(view, spec=view.spec)
        del keep
        return res

    def encode_layers_batch(
        self,
        srcs: Sequence[Any],
        *,
        dsts: Sequence[bytearray | memoryview | HostBufferView | BufferSpan | Any] | None = None,
        specs: Sequence[StateSpec | Any | None] | None = None,
        passthrough_preencoded: bool = False,
    ) -> list[bytes] | list[int]:
        """Fused multi-layer batch encode across 56–160 K/V tensors in a single GIL-released C++ wave."""
        n = len(srcs)
        if n == 0:
            return []
        if dsts is not None and len(dsts) != n:
            raise ValueError("dsts length must match srcs length")
        if specs is not None and len(specs) != n:
            raise ValueError("specs length must match srcs length")

        if passthrough_preencoded and dsts is None and all(is_preencoded_frame(s) for s in srcs):
            out_frames: list[bytes] = []
            for s in srcs:
                self.validate_preencoded_frame(s)
                out_frames.append(s if isinstance(s, bytes) else bytes(s))
            return out_frames

        views: list[HostBufferView] = []
        keeps: list[Any] = []
        eff_specs: list[StateSpec] = []
        can_fuse_g64 = self._is_native_g64_codec()

        for i in range(n):
            if passthrough_preencoded and is_preencoded_frame(srcs[i]):
                can_fuse_g64 = False
                break
            sp = None if specs is None else _coerce_spec(specs[i])
            v, kp = self._coerce_source_with_pinned_staging(srcs[i], sp)
            views.append(v)
            keeps.append(kp)
            v_sp = v.spec
            if v_sp is None:
                elem_sz = 2
                v_sp = StateSpec(
                    state_kind="contiguous_kv",
                    dtype="bf16",
                    shape=(v.byte_length // elem_sz,) if v.byte_length else (),
                    group_size=64,
                )
            elif len(v_sp.shape) == 0 and v.byte_length > 0:
                elem_sz = element_nbytes(v_sp.dtype)
                if v.byte_length % elem_sz != 0:
                    raise FormatMismatchError(f"Item {i} byte length {v.byte_length} unaligned to {v_sp.dtype}")
                v_sp = StateSpec(
                    state_kind=v_sp.state_kind,
                    dtype=v_sp.dtype,
                    shape=(v.byte_length // elem_sz,),
                    component=v_sp.component,
                    group_size=v_sp.group_size,
                )
            if canonical_dtype(v_sp.dtype) not in ("bf16", "fp16", "fp32"):
                can_fuse_g64 = False
            eff_specs.append(v_sp)

        if can_fuse_g64 and len(views) == n:
            src_mvs = [v.as_memoryview() for v in views]
            if dsts is not None:
                dst_mvs = [writable_bytes_view(d) for d in dsts]
                sizes = encode_int4_g64_frames_batch_into(
                    src_mvs,
                    dst_mvs,
                    eff_specs,
                    codec_id_tag=self._codec.tag,
                    key_channel_major=bool(getattr(self._codec, "key_channel_major", False)),
                    wire_version=self._codec.wire_version,
                    l_pd_min_tokens=int(getattr(self._codec, "l_pd_min_tokens", 0)),
                    validate_crc=self.validate_crc,
                    threads=self.threads,
                    isa=self.isa,
                )
                del keeps
                return sizes

            bounds = [self._codec.max_encoded_size(v.byte_length, sp) for v, sp in zip(views, eff_specs)]
            offsets: list[int] = []
            total_cap = 0
            for b in bounds:
                offsets.append(total_cap)
                total_cap += b
            arena = bytearray(total_cap)
            arena_mv = memoryview(arena)
            dst_mvs = [arena_mv[offsets[i] : offsets[i] + bounds[i]] for i in range(n)]
            sizes = encode_int4_g64_frames_batch_into(
                src_mvs,
                dst_mvs,
                eff_specs,
                codec_id_tag=self._codec.tag,
                key_channel_major=bool(getattr(self._codec, "key_channel_major", False)),
                wire_version=self._codec.wire_version,
                l_pd_min_tokens=int(getattr(self._codec, "l_pd_min_tokens", 0)),
                validate_crc=self.validate_crc,
                threads=self.threads,
                isa=self.isa,
            )
            del keeps
            return [bytes(arena_mv[offsets[i] : offsets[i] + sizes[i]]) for i in range(n)]

        del keeps
        if dsts is not None:
            written_list: list[int] = []
            for i in range(n):
                if passthrough_preencoded and is_preencoded_frame(srcs[i]):
                    self.validate_preencoded_frame(srcs[i])
                    fmv = memoryview(srcs[i]).cast("B")
                    dmv = writable_bytes_view(dsts[i])
                    if dmv.nbytes < fmv.nbytes:
                        raise CapacityExceededError(f"Destination {dmv.nbytes} B < {fmv.nbytes} B")
                    dmv[: fmv.nbytes] = fmv
                    written_list.append(fmv.nbytes)
                else:
                    sp = None if specs is None else specs[i]
                    written_list.append(self.encode_into(srcs[i], dsts[i], spec=sp))
            return written_list

        out_bytes_list: list[bytes] = []
        for i in range(n):
            if passthrough_preencoded and is_preencoded_frame(srcs[i]):
                self.validate_preencoded_frame(srcs[i])
                out_bytes_list.append(srcs[i] if isinstance(srcs[i], bytes) else bytes(srcs[i]))
            else:
                sp = None if specs is None else specs[i]
                out_bytes_list.append(self.encode(srcs[i], spec=sp))
        return out_bytes_list

    def encode_batch(
        self,
        srcs: Sequence[Any],
        *,
        specs: Sequence[StateSpec | Any] | None = None,
        passthrough_preencoded: bool = False,
    ) -> list[bytes]:
        res = self.encode_layers_batch(
            srcs,
            dsts=None,
            specs=specs,
            passthrough_preencoded=passthrough_preencoded,
        )
        assert isinstance(res, list)
        return res  # type: ignore[return-value]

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
        decoder, hdr = self._resolve_decoder(mv)
        norm_spec = _coerce_spec(spec)
        dev = getattr(dst, "device", None)
        if dev is not None and getattr(dev, "type", "cpu") == "cuda":
            if not dst.is_contiguous():
                raise ValueError("Destination CUDA tensor for decode_into must be contiguous")
            out_bytes = hdr.element_count * element_nbytes(hdr.dtype)
            cap = int(dst.numel()) * int(dst.element_size())
            if cap < out_bytes:
                raise CapacityExceededError(f"CUDA destination {cap} B < decoded {out_bytes} B")
            pool = self.ensure_pinned_pool(max(4096, out_bytes))
            with pool.checkout(out_bytes) as slot:
                written = decoder.decode_into(mv, slot.view(out_bytes), spec=norm_spec)
                import torch

                dev_u8 = dst.view(torch.uint8).reshape(-1)
                if slot.torch_tensor is not None:
                    dev_u8[:written].copy_(slot.torch_tensor[:written], non_blocking=False)
                elif written:
                    dev_u8[:written].copy_(torch.frombuffer(slot.view(written), dtype=torch.uint8))
                return int(written)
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
            if fast_crc32(mv[hdr.payload_offset:end]) != hdr.payload_crc32:
                raise FormatMismatchError("Frame payload CRC32 mismatch")
        out_bytes = hdr.element_count * element_nbytes(hdr.dtype)
        if max_output is not None and out_bytes > max_output:
            raise CapacityExceededError(f"Decoded {out_bytes} B > max_output {max_output} B")
        out = bytearray(out_bytes)
        decoder.decode_into(mv, out, spec=_coerce_spec(spec))
        return bytes(out)

    def decode_layers_batch(
        self,
        frames: Sequence[bytes | bytearray | memoryview],
        dsts: Sequence[bytearray | memoryview | HostBufferView | BufferSpan | Any],
        *,
        specs: Sequence[StateSpec | Any] | None = None,
    ) -> list[tuple[bool, int, Exception | None]]:
        """Fused multi-layer wave zero-alloc batch decode (strided K + flat V + raw passthrough + alternatives)."""
        if len(frames) != len(dsts):
            raise ValueError("frames and dsts length mismatch")
        if specs is not None and len(specs) != len(frames):
            raise ValueError("specs length mismatch")
        n = len(frames)
        if n == 0:
            return []

        results: list[tuple[bool, int, Exception | None] | None] = [None] * n
        has_native_simd = load_cpu_simd_lib(required=False) is not None

        cand_idx: list[int] = []
        cand_fmvs: list[memoryview] = []
        cand_dmvs: list[memoryview] = []
        cand_specs: list[StateSpec | None] = []

        for i in range(n):
            sp = None if specs is None else _coerce_spec(specs[i])
            target = dsts[i]
            dev = getattr(target, "device", None)
            is_cuda_dst = dev is not None and getattr(dev, "type", "cpu") == "cuda"
            if is_cuda_dst or not has_native_simd:
                try:
                    written = self.decode_into(frames[i], target, spec=sp)
                    results[i] = (True, int(written), None)
                except Exception as exc:
                    results[i] = (False, 0, exc.with_traceback(None))
                continue
            try:
                fmv = frames[i] if isinstance(frames[i], memoryview) else memoryview(frames[i])
                if fmv.ndim != 1 or fmv.format != "B":
                    fmv = fmv.cast("B")
                dmv = writable_bytes_view(target)
                cand_idx.append(i)
                cand_fmvs.append(fmv)
                cand_dmvs.append(dmv)
                cand_specs.append(sp)
            except Exception as exc:
                results[i] = (False, 0, exc.with_traceback(None))

        if cand_idx:
            g64_tags = [
                tag
                for tag, dec in self._alt_by_tag.items()
                if (
                    (getattr(dec, "quantizer", None) == "g64_o1_simd" and getattr(dec, "packer", None) == "bitpack")
                    or (getattr(dec, "quantizer", None) == "none" and getattr(dec, "transform", None) == "none")
                )
            ]
            primary_tag = self._codec.tag if self._codec.tag in g64_tags else (g64_tags[0] if g64_tags else 0)
            extra_tags = [t for t in g64_tags if t != primary_tag]

            if primary_tag != 0:
                outcomes = decode_int4_g64_frames_batch_into(
                    cand_fmvs,
                    cand_dmvs,
                    primary_codec_tag=primary_tag,
                    alt_codec_tags=extra_tags[:2],
                    specs=cand_specs,
                    validate_crc=self.validate_crc,
                    threads=self.threads,
                    isa=self.isa,
                )
                for k, orig_i in enumerate(cand_idx):
                    st, dec_bytes = outcomes[k]
                    if st == 0:
                        results[orig_i] = (True, dec_bytes, None)
                    elif st == -3:
                        results[orig_i] = (False, 0, CapacityExceededError(f"Frame {orig_i} destination buffer too small"))
                    elif st == -4:
                        results[orig_i] = (False, 0, FormatMismatchError(f"Frame {orig_i} header/CRC/format mismatch"))
                    else:
                        # Status -5: non-G64 codec (e.g. GPU 3-stage / FP8 / LowRank tier-through alternative)
                        try:
                            written = self.decode_into(cand_fmvs[k], cand_dmvs[k], spec=cand_specs[k])
                            results[orig_i] = (True, int(written), None)
                        except Exception as exc:
                            results[orig_i] = (False, 0, exc.with_traceback(None))
            else:
                for k, orig_i in enumerate(cand_idx):
                    try:
                        written = self.decode_into(cand_fmvs[k], cand_dmvs[k], spec=cand_specs[k])
                        results[orig_i] = (True, int(written), None)
                    except Exception as exc:
                        results[orig_i] = (False, 0, exc.with_traceback(None))

        return [r for r in results if r is not None]

    # Backward-compatible 16-slot Store wave alias routing directly through fused multi-layer batch decode
    decode_into_batch = decode_layers_batch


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
