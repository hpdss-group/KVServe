"""Explicit Algorithm Zoo (`list_codecs`, `load_codec`, `@register_codec`) and `HybridLayerRouter`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
import threading
from typing import Any

from .errors import UnsupportedCapabilityError
from .pipeline import StatelessPipelineCodec
from .spec import StateSpec

CODEC_ENTRY_POINT_GROUP = "kvserve.codecs"
CodecFactory = Callable[..., Any]


def _norm_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Codec name must be a non-empty string, got {name!r}")
    return name.strip().lower()


@dataclass(frozen=True)
class CodecPresetInfo:
    name: str
    category: str              # "production" | "academic_kv" | "linear_state" | "plugin"
    pipeline_summary: str      # e.g. "Hadamard -> MixHQ INT4 -> ANS/Zlib"
    target_domain: str         # "device+host" | "host"
    supported_states: tuple[str, ...]
    aliases: tuple[str, ...]
    description: str
    factory: CodecFactory


class CodecZoo:
    """Thread-safe codec registry backing KVServe's Algorithm Zoo and third-party plugins."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._presets: dict[str, CodecPresetInfo] = {}
        self._aliases: dict[str, str] = {}
        self._ep_loaded = False

    def register(
        self,
        name: str,
        factory: CodecFactory,
        *,
        category: str = "plugin",
        pipeline_summary: str = "Custom -> Quantizer -> Packer",
        target_domain: str = "host",
        supported_states: tuple[str, ...] = ("paged_kv", "contiguous_kv", "linear_state"),
        aliases: tuple[str, ...] = (),
        description: str = "",
        overwrite: bool = False,
    ) -> None:
        key = _norm_name(name)
        if not callable(factory):
            raise TypeError(f"Codec factory for {name!r} must be callable")
        norm_aliases = tuple(_norm_name(a) for a in aliases)
        with self._lock:
            if not overwrite and key in self._presets:
                raise ValueError(f"Codec {key!r} is already registered")
            for al in norm_aliases:
                if not overwrite and self._aliases.get(al, key) != key:
                    raise ValueError(f"Alias {al!r} already points to {self._aliases[al]!r}")
            info = CodecPresetInfo(
                name=key,
                category=category,
                pipeline_summary=pipeline_summary,
                target_domain=target_domain,
                supported_states=supported_states,
                aliases=norm_aliases,
                description=description,
                factory=factory,
            )
            self._presets[key] = info
            for k in (key, *norm_aliases):
                self._aliases[k] = key

    def discover_plugins(self, *, force: bool = False) -> None:
        with self._lock:
            if self._ep_loaded and not force:
                return
            self._ep_loaded = True
        for ep in entry_points(group=CODEC_ENTRY_POINT_GROUP):
            key = _norm_name(ep.name)
            with self._lock:
                if key in self._aliases:
                    continue
            self.register(
                key,
                lambda _ep=ep, **kw: _ep.load()(**kw),
                category="plugin",
                description=f"Plugin entry-point {ep.value}",
            )

    def list_codecs(self, *, category: str | None = None) -> dict[str, CodecPresetInfo]:
        self.discover_plugins()
        with self._lock:
            if category is None:
                return dict(self._presets)
            return {k: v for k, v in self._presets.items() if v.category == category}

    def codec_id_for_tag(self, tag: int) -> str | None:
        from .header import codec_tag

        self.discover_plugins()
        target_tag = int(tag) & 0xFFFFFFFF
        with self._lock:
            for name, info in self._presets.items():
                if codec_tag(name) == target_tag:
                    return name
                for al in info.aliases:
                    if codec_tag(al) == target_tag:
                        return name
        return None

    def load_codec(self, name: str, **kwargs: Any) -> Any:
        self.discover_plugins()
        key = _norm_name(name)
        with self._lock:
            target = self._aliases.get(key)
            if target is None:
                known = ", ".join(sorted(self._presets))
                raise UnsupportedCapabilityError(
                    f"Unknown codec preset {name!r}. Registered presets: [{known}]"
                )
            info = self._presets[target]
        return info.factory(**kwargs)


_ZOO = CodecZoo()


def _register_builtin_presets() -> None:
    # 1. Production Recipe: KVServe 3-Stage (Hadamard -> Axis-Aware MixHQ INT4 -> Entropy Packer)
    _ZOO.register(
        "kvserve-gpu-3stage",
        lambda **kw: StatelessPipelineCodec(
            "kvserve-gpu-3stage",
            transform="hadamard",
            quantizer="mixhq_int4",
            packer="zlib_ans",
            group_size=int(kw.pop("group_size", 64)),
            l_pd_min_tokens=int(kw.pop("l_pd_min_tokens", 16)),
            description="Production 3-stage Hadamard + K/V axis-aware INT4 + entropy packer (CUDA/hipLC/CPU fallback)",
            **kw,
        ),
        category="production",
        pipeline_summary="Hadamard -> Axis-Aware INT4 -> Entropy (ANS/hipLC/Zlib)",
        target_domain="device+host",
        aliases=("kv-codec-v2", "kvserve-default", "kvserve-3stage"),
        description="Production 3-stage KVServe codec (~4.8-6.3x CR) with CUDA/TileLang, Hygon hipLC, and portable CPU execution.",
    )

    # 2. Production Recipe: Transform-Free C++ SIMD Group64 INT4 + 1 Outlier (G64-O1)
    def _make_cpu_int4_g64(**kw: Any) -> StatelessPipelineCodec:
        gs = int(kw.pop("group_size", 64))
        if gs != 64:
            raise UnsupportedCapabilityError(f"kvserve-cpu-int4-g64 requires group_size=64, got {gs}")
        return StatelessPipelineCodec(
            "kvserve-cpu-int4-g64",
            transform="none",
            quantizer="g64_o1_simd",
            packer="bitpack",
            group_size=64,
            description="Transform-free C++17 SIMD (AVX-512/AVX2/NEON) Group64 INT4 + 1 exact outlier",
            **kw,
        )

    _ZOO.register(
        "kvserve-cpu-int4-g64",
        _make_cpu_int4_g64,
        category="production",
        pipeline_summary="None -> Group64 Asym-INT4 + 1-Outlier -> SIMD BitPack",
        target_domain="host",
        aliases=("cpu-int4-g64-v1", "g64-o1", "cpu-int4"),
        description="High-throughput host DRAM/NVMe codec (26+ GB/s 8-core decode, 0 libgomp, cross-ISA bit-exact).",
    )

    # 3. Production Recipe: Low-Distortion FP8 E4M3 Pack
    _ZOO.register(
        "fp8-e4m3-pack",
        lambda **kw: StatelessPipelineCodec(
            "fp8-e4m3-pack",
            transform="none",
            quantizer="fp8_e4m3",
            packer="bitpack",
            description="Low-latency FP8 E4M3 tensor scaling + contiguous byte pack (~2.0x CR)",
            **kw,
        ),
        category="production",
        pipeline_summary="None -> Scaled FP8 E4M3 -> BytePack",
        target_domain="device+host",
        aliases=("fp8", "fp8-e4m3"),
        description="Ultra-low distortion 2.0x byte reducer for high-bandwidth RDMA/DRAM tiers.",
    )

    # 4. Production Recipe: Lossless Self-Framed Passthrough (Zero-Distortion Baseline / L_PD guard)
    _ZOO.register(
        "passthrough",
        lambda **kw: StatelessPipelineCodec(
            "passthrough",
            transform="none",
            quantizer="none",
            packer="none",
            description="Lossless 64B-framed raw passthrough (1.0x CR, CRC32 integrity)",
            **kw,
        ),
        category="production",
        pipeline_summary="None -> None -> Raw 64B Frame",
        target_domain="device+host",
        aliases=("raw", "identity"),
        description="Zero-distortion framed passthrough for short prefills (L_PD) and ABI sanity checks.",
    )

    # 5. Classic Academic KV Baseline: KIVI Asymmetric INT4 (Per-Channel K / Per-Token V)
    _ZOO.register(
        "kivi-asym-int4",
        lambda **kw: StatelessPipelineCodec(
            "kivi-asym-int4",
            transform="none",
            quantizer="asym_int4",
            packer="bitpack",
            group_size=int(kw.pop("group_size", 64)),
            description="KIVI-style per-channel Key / per-token Value asymmetric Group-INT4",
            **kw,
        ),
        category="academic_kv",
        pipeline_summary="AxisTranspose(K) -> Asym Group-INT4 -> BitPack",
        target_domain="device+host",
        aliases=("kivi-int4",),
        description="Academic baseline: KIVI asymmetric per-channel Key & per-token Value INT4 quantization.",
    )

    # 6. Classic Academic KV Baseline: Hadamard Rotation + Group64 INT4 (QuaRot / SpinQuant style)
    _ZOO.register(
        "hadamard-int4-g64",
        lambda **kw: StatelessPipelineCodec(
            "hadamard-int4-g64",
            transform="hadamard",
            quantizer="asym_int4",
            packer="bitpack",
            group_size=int(kw.pop("group_size", 64)),
            description="Signed FWHT Hadamard outlier smoothing + Group64 INT4 bitpack",
            **kw,
        ),
        category="academic_kv",
        pipeline_summary="Signed FWHT -> Group64 INT4 -> BitPack",
        target_domain="device+host",
        aliases=("quarot-kv-int4",),
        description="Academic baseline: Rademacher-signed Fast Walsh-Hadamard rotation + Group64 INT4.",
    )

    # 7. Classic Academic KV Baseline: Streaming Token-Delta + INT4 + Entropy (KVQuant / Delta-KV style)
    _ZOO.register(
        "streaming-delta-int4",
        lambda **kw: StatelessPipelineCodec(
            "streaming-delta-int4",
            transform="token_delta",
            quantizer="asym_int4",
            packer="zlib_ans",
            group_size=int(kw.pop("group_size", 64)),
            description="Adjacent token delta transform + Group INT4 + lossless entropy coding",
            **kw,
        ),
        category="academic_kv",
        pipeline_summary="TokenDelta -> Asym Group-INT4 -> Entropy",
        target_domain="host",
        aliases=("delta-int4",),
        description="Academic baseline: inter-token delta decorrelation + Group INT4 + entropy packing.",
    )

    # 8. Hybrid Linear-Attention Standalone State Preset: Low-Rank SVD Factor Compression (WEAVE Single-State)
    _ZOO.register(
        "linear-state-lowrank",
        lambda **kw: StatelessPipelineCodec(
            "linear-state-lowrank",
            transform="none",
            quantizer="lowrank_svd",
            packer="bitpack",
            rank=int(kw.pop("rank", 24)),
            supported_state_kinds=("linear_state",),
            description="Standalone single-tensor SVD low-rank (r=24) FP16 factor compression for recurrent state S in R^(H x Dk x Dv)",
            **kw,
        ),
        category="linear_state",
        pipeline_summary="HeadMatrixView -> Truncated SVD (r=24) -> FP16 (U, V) Pack",
        target_domain="device+host",
        supported_states=("linear_state",),
        aliases=("weave-single-lowrank", "linear-svd-r24"),
        description="Standalone WEAVE single-state low-rank factorization for hybrid linear-attention states (e.g. Qwen3.5/Kimi-Linear, 0 anchor state machine).",
    )

    # 9. Hybrid Linear-Attention Standalone State Preset: High-Fidelity Group128 Outlier-Protected INT4
    _ZOO.register(
        "linear-state-int4-g64",
        lambda **kw: StatelessPipelineCodec(
            "linear-state-int4-g64",
            transform="hadamard",
            quantizer="asym_int4",
            packer="bitpack",
            group_size=int(kw.pop("group_size", 64)),
            supported_state_kinds=("linear_state",),
            description="Standalone Hadamard + Group64 INT4 compression for recurrent/conv linear states",
            **kw,
        ),
        category="linear_state",
        pipeline_summary="Signed FWHT -> Group64 INT4 -> BitPack",
        target_domain="device+host",
        supported_states=("linear_state",),
        aliases=("gdn-int4",),
        description="Fast standalone Hadamard + Group64 INT4 codec for FP32/BF16 recurrent matrices (GDN/Mamba2).",
    )


_register_builtin_presets()


def list_codecs(*, category: str | None = None) -> dict[str, CodecPresetInfo]:
    """Return all registered KVServe codec presets (built-in Zoo + entry-point plugins)."""
    return _ZOO.list_codecs(category=category)


def codec_id_for_tag(tag: int) -> str | None:
    """Resolve canonical registered `format_id` from a 32-bit `FrameHeader.codec_id_tag`."""
    return _ZOO.codec_id_for_tag(tag)


def discover_plugins(*, force: bool = False) -> None:
    """Discover `kvserve.codecs` entry-point plugins (re-scanning if `force=True`)."""
    _ZOO.discover_plugins(force=force)


def load_codec(name: str, **kwargs: Any) -> Any:
    """Instantiate a named codec preset by canonical ID or alias."""
    return _ZOO.load_codec(name, **kwargs)


def register_codec(
    name: str,
    *,
    category: str = "plugin",
    pipeline_summary: str = "Custom -> Quantizer -> Packer",
    target_domain: str = "host",
    supported_states: tuple[str, ...] = ("paged_kv", "contiguous_kv", "linear_state"),
    aliases: tuple[str, ...] = (),
    description: str = "",
    overwrite: bool = False,
) -> Callable[[CodecFactory], CodecFactory]:
    """Decorator or direct registration helper for custom third-party codecs."""

    def _decorator(factory: CodecFactory) -> CodecFactory:
        _ZOO.register(
            name,
            factory,
            category=category,
            pipeline_summary=pipeline_summary,
            target_domain=target_domain,
            supported_states=supported_states,
            aliases=aliases,
            description=description or (factory.__doc__ or "").strip().splitlines()[0]
            if (description or factory.__doc__)
            else "",
            overwrite=overwrite,
        )
        return factory

    return _decorator


class HybridLayerRouter:
    """Lightweight stateless router dispatching Full-Attention KV vs. Linear Recurrent State layers.

    Designed for hybrid architectures (e.g., Qwen3.5 / Qwen3.8 Flash / Kimi-Linear / Jamba)
    where Full-Attention KV caches grow with sequence length while Linear-Attention
    states remain fixed-shape $S \\in \\mathbb{R}^{H \\times D_k \\times D_v}$ matrices.
    """

    def __init__(
        self,
        *,
        full_kv_codec: str | Any = "kvserve-cpu-int4-g64",
        linear_state_codec: str | Any = "linear-state-lowrank",
        layer_overrides: dict[int, str | Any] | None = None,
        full_attention_layers: set[int] | None = None,
    ) -> None:
        self._full_codec = (
            load_codec(full_kv_codec) if isinstance(full_kv_codec, str) else full_kv_codec
        )
        self._linear_codec = (
            load_codec(linear_state_codec)
            if isinstance(linear_state_codec, str)
            else linear_state_codec
        )
        self._overrides: dict[int, Any] = {}
        for lid, c in (layer_overrides or {}).items():
            self._overrides[int(lid)] = load_codec(c) if isinstance(c, str) else c
        self._full_layers = set(full_attention_layers) if full_attention_layers is not None else None

    def select_codec(self, spec: StateSpec) -> Any:
        if spec.layer_id in self._overrides:
            return self._overrides[spec.layer_id]
        if spec.state_kind == "linear_state" or spec.component == "state":
            return self._linear_codec
        if self._full_layers is not None and spec.layer_id not in self._full_layers:
            return self._linear_codec
        return self._full_codec

    def encode(self, tensor_or_buf: Any, spec: StateSpec) -> bytes:
        codec = self.select_codec(spec)
        return codec.encode(tensor_or_buf, spec=spec)

    def decode(self, frame: bytes | bytearray | memoryview, spec: StateSpec) -> bytes:
        codec = self.select_codec(spec)
        return codec.decode(frame, spec=spec)
