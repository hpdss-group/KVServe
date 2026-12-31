"""Unified semantic tensor descriptor (StateSpec) and zero-copy host/device views."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field, replace
from math import prod
from typing import Any, Literal

StateKind = Literal["paged_kv", "contiguous_kv", "linear_state"]
AttentionArch = Literal["mha", "gqa", "mla", "linear"]
ComponentRole = Literal["k", "v", "kv", "state"]
MemoryDomain = Literal["host", "device"]
LayoutMode = Literal["raw_bytes", "tensor_structured", "kv_paged"]
WireFraming = Literal["self_framed", "manifest_inline"]
ExecutionRole = Literal["both", "encode", "decode"]
BufferSpan = tuple[int, int]

DTYPE_CODE: dict[str, int] = {
    "bf16": 1,
    "bfloat16": 1,
    "fp32": 2,
    "float32": 2,
    "fp16": 3,
    "float16": 3,
    "fp8_e4m3": 4,
    "fp8_e4m3fn": 4,
    "float8_e4m3fn": 4,
    "fp8": 4,
    "uint8": 5,
    "int8": 6,
}

CODE_TO_DTYPE: dict[int, str] = {
    1: "bf16",
    2: "fp32",
    3: "fp16",
    4: "fp8_e4m3",
    5: "uint8",
    6: "int8",
}

_DTYPE_BYTES: dict[str, int] = {
    "bf16": 2,
    "bfloat16": 2,
    "fp16": 2,
    "float16": 2,
    "fp32": 4,
    "float32": 4,
    "fp8": 1,
    "fp8_e4m3": 1,
    "fp8_e4m3fn": 1,
    "float8_e4m3fn": 1,
    "uint8": 1,
    "int8": 1,
}

STATE_KIND_CODE: dict[str, int] = {
    "paged_kv": 0,
    "contiguous_kv": 1,
    "linear_state": 2,
}
CODE_TO_STATE_KIND: dict[int, StateKind] = {
    0: "paged_kv",
    1: "contiguous_kv",
    2: "linear_state",
}

COMPONENT_CODE: dict[str, int] = {"k": 0, "v": 1, "kv": 2, "state": 3}
CODE_TO_COMPONENT: dict[int, ComponentRole] = {0: "k", 1: "v", 2: "kv", 3: "state"}


def canonical_dtype(dtype: Any) -> str:
    if hasattr(dtype, "__name__"):
        raw = str(dtype.__name__)
    else:
        raw = str(dtype)
    clean = raw.strip().lower().removeprefix("torch.").removeprefix("numpy.")
    code = DTYPE_CODE.get(clean)
    if code is None:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    return CODE_TO_DTYPE[code]


def element_nbytes(dtype: Any) -> int:
    clean = canonical_dtype(dtype)
    return _DTYPE_BYTES[clean]


def contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    out = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        out[i] = acc
        acc *= shape[i]
    return tuple(out)


@dataclass(frozen=True)
class CodecCapabilities:
    format_id: str
    supported_paths: frozenset[str]
    memory_domain: MemoryDomain
    layout_mode: LayoutMode
    wire_framing: WireFraming
    supports_decode_into: bool = True
    requires_registered_slots: bool = False
    requires_layout_metadata: bool = False

    def __post_init__(self) -> None:
        if not self.format_id or any(c.isspace() for c in self.format_id):
            raise ValueError(f"Invalid format_id: {self.format_id!r}")
        paths = frozenset(self.supported_paths)
        if not paths or not paths.issubset({"pd", "store"}):
            raise ValueError(f"Invalid supported_paths: {self.supported_paths!r}")
        object.__setattr__(self, "supported_paths", paths)

    def supports_path(self, path: str) -> bool:
        return path in self.supported_paths


@dataclass(frozen=True)
class StateSpec:
    """Unified layout & stride descriptor covering MHA/GQA/MLA KV and Linear Recurrent State.

    - ``paged_kv``: shape e.g. ``(num_blocks, block_size, num_heads, head_dim)`` or HND
    - ``contiguous_kv``: shape e.g. ``(num_tokens, num_heads, head_dim)`` or ``(2, T, H, D)``
    - ``linear_state``: fixed recurrent matrix ``(num_heads, d_k, d_v)`` (e.g. ``(H, 128, 128)``)
    """

    state_kind: StateKind = "contiguous_kv"
    dtype: str = "bf16"
    shape: tuple[int, ...] = ()
    strides: tuple[int, ...] | None = None
    component: ComponentRole = "k"
    arch: AttentionArch = "gqa"
    layout: str = "NHD"
    group_size: int = 64
    page_size: int = 16
    layer_id: int = 0

    def __post_init__(self) -> None:
        if self.state_kind not in STATE_KIND_CODE:
            raise ValueError(f"Invalid state_kind: {self.state_kind!r}")
        if self.component not in COMPONENT_CODE:
            raise ValueError(f"Invalid component: {self.component!r}")
        cdtype = canonical_dtype(self.dtype)
        object.__setattr__(self, "dtype", cdtype)
        norm_shape = tuple(int(d) for d in self.shape)
        if any(d <= 0 for d in norm_shape):
            raise ValueError(f"Shape dimensions must be positive, got {norm_shape}")
        object.__setattr__(self, "shape", norm_shape)
        if self.strides is None:
            object.__setattr__(self, "strides", contiguous_strides(norm_shape))
        else:
            norm_strides = tuple(int(s) for s in self.strides)
            if norm_shape and len(norm_strides) != len(norm_shape):
                raise ValueError("strides rank must match shape rank")
            object.__setattr__(self, "strides", norm_strides)
        if self.group_size <= 0:
            raise ValueError("group_size must be positive")

    @property
    def element_count(self) -> int:
        return prod(self.shape) if self.shape else 0

    @property
    def itemsize(self) -> int:
        return element_nbytes(self.dtype)

    @property
    def nbytes(self) -> int:
        return self.element_count * self.itemsize

    @property
    def is_c_contiguous(self) -> bool:
        return self.strides == contiguous_strides(self.shape)

    @property
    def token_axis(self) -> int:
        """Token dimension for [T,D], [...,T,H,D] or [...,H,T,D]."""
        if len(self.shape) < 3:
            return 0
        return len(self.shape) - (2 if self.layout == "HND" else 3)

    @property
    def quant_axis(self) -> str:
        """Axis-aware default grouping: Key -> channel (token-axis group), Value -> token (channel-axis group)."""
        if self.state_kind == "linear_state":
            return "matrix_row"
        if self.component == "k":
            return "channel"
        return "token"

    @classmethod
    def for_kv(
        cls,
        shape: tuple[int, ...],
        *,
        dtype: Any = "bf16",
        component: ComponentRole = "k",
        paged: bool = False,
        layout: str = "NHD",
        arch: AttentionArch = "gqa",
        group_size: int = 64,
        strides: tuple[int, ...] | None = None,
    ) -> StateSpec:
        return cls(
            state_kind="paged_kv" if paged else "contiguous_kv",
            dtype=canonical_dtype(dtype),
            shape=tuple(shape),
            strides=strides,
            component=component,
            arch=arch,
            layout=layout,
            group_size=group_size,
        )

    @classmethod
    def for_linear_state(
        cls,
        num_heads: int,
        d_k: int,
        d_v: int,
        *,
        dtype: Any = "fp32",
        group_size: int = 64,
        layer_id: int = 0,
    ) -> StateSpec:
        return cls(
            state_kind="linear_state",
            dtype=canonical_dtype(dtype),
            shape=(int(num_heads), int(d_k), int(d_v)),
            component="state",
            arch="linear",
            layout="HDK_DV",
            group_size=group_size,
            layer_id=layer_id,
        )


def _byte_view(data: Any, *, writable: bool = False) -> memoryview:
    mv = memoryview(data)
    if not mv.c_contiguous or (writable and mv.readonly):
        raise ValueError(
            "Buffer must be C-contiguous" + (" and writable" if writable else "")
        )
    return mv if mv.format == "B" and mv.ndim == 1 else mv.cast("B")


@dataclass(frozen=True)
class HostBufferView:
    """Zero-ownership view over host memory (bytes, bytearray, memoryview, ndarray, tensor, or raw pointer)."""

    data: bytes | bytearray | memoryview | int
    nbytes: int | None = None
    spec: StateSpec | None = None
    writable: bool = False
    owner: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.data, int):
            if self.data <= 0 or self.nbytes is None or self.nbytes < 0:
                raise ValueError("Pointer view requires addr > 0 and nbytes >= 0")
            return
        if not isinstance(self.data, (bytes, bytearray, memoryview)):
            raise TypeError("HostBufferView expects bytes, bytearray, memoryview, or int")
        mv = _byte_view(self.data, writable=self.writable)
        if self.nbytes is not None and self.nbytes != mv.nbytes:
            raise ValueError(f"HostBufferView nbytes ({self.nbytes}) != {mv.nbytes}")
        object.__setattr__(self, "nbytes", mv.nbytes)

    @property
    def tensor_spec(self) -> StateSpec | None:
        """Mooncake TensorViewSpec compatibility alias."""
        return self.spec

    @property
    def byte_length(self) -> int:
        assert self.nbytes is not None
        return self.nbytes

    def as_memoryview(self, *, writable: bool = False) -> memoryview:
        if isinstance(self.data, int):
            assert self.nbytes is not None
            buf = (ctypes.c_ubyte * self.nbytes).from_address(self.data)
            buf._owner = self.owner  # type: ignore[attr-defined]
            return _byte_view(buf, writable=writable)
        return _byte_view(self.data, writable=writable)


def writable_bytes_view(
    dst: bytearray | memoryview | HostBufferView | BufferSpan | Any,
) -> memoryview:
    if isinstance(dst, HostBufferView) or (
        hasattr(dst, "as_memoryview") and hasattr(dst, "byte_length")
    ):
        return dst.as_memoryview(writable=True)
    if isinstance(dst, tuple) and len(dst) == 2:
        addr, size = int(dst[0]), int(dst[1])
        if size < 0:
            raise ValueError("Destination buffer size must be non-negative")
        if size == 0:
            return memoryview(bytearray(0))
        if addr <= 0:
            raise ValueError("Destination pointer must be non-null when size > 0")
        buf = (ctypes.c_ubyte * size).from_address(addr)
        return _byte_view(buf, writable=True)
    try:
        return _byte_view(dst, writable=True)
    except TypeError:
        if all(hasattr(dst, a) for a in ("data_ptr", "numel", "element_size")):
            dev = getattr(dst, "device", None)
            if dev is not None and getattr(dev, "type", "cpu") != "cpu":
                raise TypeError("Host destination rejected non-CPU tensor")
            if hasattr(dst, "is_contiguous") and callable(dst.is_contiguous) and not dst.is_contiguous():
                raise ValueError("Destination tensor must be C-contiguous for in-place decode_into")
            size = int(dst.numel()) * int(dst.element_size())
            if size == 0:
                return memoryview(bytearray(0))
            buf = (ctypes.c_ubyte * size).from_address(int(dst.data_ptr()))
            buf._owner = dst  # type: ignore[attr-defined]
            return _byte_view(buf, writable=True)
        raise


def infer_kv_layout(shape: tuple[int, ...]) -> str:
    """Preserve the short-head heuristic only for inputs without a declared layout."""
    if len(shape) in (3, 4) and shape[-3] <= 8 and shape[-2] > shape[-3]:
        return "HND"
    return "NHD"


def coerce_host_view(
    value: Any,
    *,
    writable: bool = False,
    spec: StateSpec | None = None,
    component: ComponentRole = "k",
) -> HostBufferView:
    """Coerce bytes, memoryview, external Mooncake HostBufferView, NumPy ndarray, or CPU PyTorch tensor into HostBufferView."""
    if isinstance(value, HostBufferView):
        return (
            value
            if (spec is None or value.spec is not None)
            else replace(value, spec=spec, writable=value.writable or writable)
        )
    # Duck-type external `mooncake.compression.HostBufferView` seamlessly
    if hasattr(value, "as_memoryview") and hasattr(value, "byte_length"):
        ext_ts = getattr(value, "tensor_spec", None)
        coerced_spec = spec
        if coerced_spec is None and ext_ts is not None and hasattr(ext_ts, "dtype"):
            t_shape = tuple(getattr(ext_ts, "shape", ()) or ())
            ec = int(getattr(ext_ts, "element_count", 0) or 0)
            if not t_shape and ec > 0:
                t_shape = (ec,)
            if t_shape and all(int(d) > 0 for d in t_shape):
                coerced_spec = StateSpec(
                    state_kind="linear_state" if component == "state" else "contiguous_kv",
                    dtype=canonical_dtype(ext_ts.dtype),
                    shape=t_shape,
                    component=component,
                    layout=getattr(ext_ts, "layout", None) or infer_kv_layout(t_shape),
                    group_size=int(getattr(ext_ts, "group_size", None) or 64),
                )
        # Preserve original tensor/array dtype & shape when Mooncake HostBufferView wrapped an owner tensor without TensorViewSpec
        owner_obj = getattr(value, "owner", None)
        if coerced_spec is None and owner_obj is not None and hasattr(owner_obj, "shape") and hasattr(owner_obj, "dtype"):
            o_shape = tuple(int(d) for d in owner_obj.shape)
            if o_shape and all(d > 0 for d in o_shape):
                try:
                    o_dt = canonical_dtype(owner_obj.dtype)
                    coerced_spec = StateSpec(
                        state_kind="linear_state" if component == "state" else "contiguous_kv",
                        dtype=o_dt,
                        shape=o_shape,
                        component=component,
                        layout=infer_kv_layout(o_shape),
                    )
                except ValueError:
                    pass
        mv = value.as_memoryview(writable=writable)
        if coerced_spec is None and mv.nbytes > 0 and mv.nbytes % 2 == 0:
            coerced_spec = StateSpec(
                state_kind="contiguous_kv",
                dtype="bf16",
                shape=(mv.nbytes // 2,),
                component=component,
            )
        return HostBufferView(mv, spec=coerced_spec, writable=writable, owner=value)
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], int):
        addr, nbytes = int(value[0]), int(value[1])
        if nbytes == 0 and addr == 0:
            return HostBufferView(memoryview(bytearray(0)) if writable else b"", spec=spec, writable=writable)
        return HostBufferView(addr, nbytes, spec=spec, writable=writable)
    if isinstance(value, (bytes, bytearray, memoryview)):
        mv = _byte_view(value, writable=writable)
        inferred = spec
        if inferred is None and mv.nbytes > 0 and mv.nbytes % 2 == 0:
            inferred = StateSpec(
                state_kind="contiguous_kv",
                dtype="bf16",
                shape=(mv.nbytes // 2,),
                component=component,
            )
        return HostBufferView(mv, spec=inferred, writable=writable, owner=value)

    dev = getattr(value, "device", None)
    if (dev is not None and getattr(dev, "type", "cpu") != "cpu") or bool(
        getattr(value, "is_cuda", False)
    ):
        raise TypeError("Host path rejected non-CPU device tensor")

    # Handle strided / non-contiguous NumPy arrays or PyTorch tensors cleanly
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        shape = tuple(int(d) for d in value.shape)
        if not shape or any(d == 0 for d in shape):
            empty_buf = memoryview(bytearray(0)) if writable else b""
            return HostBufferView(empty_buf, spec=spec, writable=writable, owner=value)
        if spec is not None:
            inferred_spec = spec
        else:
            dtype_str = canonical_dtype(value.dtype)
            sk: StateKind = "linear_state" if component == "state" else "contiguous_kv"
            inferred_spec = StateSpec(
                state_kind=sk,
                dtype=dtype_str,
                shape=shape,
                component=component,
                layout=infer_kv_layout(shape),
            )
        if hasattr(value, "is_contiguous") and callable(value.is_contiguous):
            if not value.is_contiguous():
                if writable:
                    raise ValueError("Writable host tensor view must be C-contiguous")
                value = value.contiguous()
            ptr = int(value.data_ptr())
            nbytes = int(value.numel()) * int(value.element_size())
            if nbytes == 0:
                empty_buf = memoryview(bytearray(0)) if writable else b""
                return HostBufferView(empty_buf, spec=inferred_spec, writable=writable, owner=value)
            return HostBufferView(
                ptr, nbytes, spec=inferred_spec, writable=writable, owner=value
            )
        # NumPy ndarray
        if hasattr(value, "flags") and not value.flags["C_CONTIGUOUS"]:
            if writable:
                raise ValueError("Writable host ndarray view must be C-contiguous")
            import numpy as np

            value = np.ascontiguousarray(value)
        return HostBufferView(
            _byte_view(value, writable=writable),
            spec=inferred_spec,
            writable=writable,
            owner=value,
        )

    raise TypeError(f"Unsupported host buffer object: {type(value).__name__}")
