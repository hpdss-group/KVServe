"""Pre-allocated page-locked (pinned) host memory ring-buffer pool (`PinnedRingBufferPool`).

Eliminates repeated page-pinning (`cudaHostAlloc` / `pin_memory()`) and transient host
buffer allocations on GPU <-> Host staging and tiered KV offload paths.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import threading
from typing import Any


@dataclass
class _PinnedRingSlot:
    slot_id: int
    capacity: int
    is_pinned: bool
    torch_tensor: Any  # Pinned `torch.uint8` 1D tensor when CUDA is active, else None
    raw_buf: Any       # `ctypes` buffer when CPU-only, else None
    addr: int
    lock: threading.Lock

    def view(self, length: int | None = None) -> memoryview:
        n = self.capacity if length is None else int(length)
        if self.torch_tensor is not None:
            mv = memoryview(self.torch_tensor.numpy()).cast("B")
            return mv[:n]
        mv = memoryview(self.raw_buf).cast("B")
        return mv[:n]


class PinnedRingBufferPool:
    """Thread-safe circular ring pool of pre-allocated page-locked host staging buffers."""

    def __init__(
        self,
        slot_bytes: int,
        *,
        ring_size: int = 4,
        prefer_cuda_pinned: bool = True,
    ) -> None:
        self.slot_bytes = max(64, int(slot_bytes))
        self.ring_size = max(1, int(ring_size))
        self._cursor_lock = threading.Lock()
        self._cursor = 0
        self._alloc_count = 0
        self._reuse_count = 0
        self._is_pinned = False
        self._slots: list[_PinnedRingSlot] = []

        use_pinned = False
        torch_mod: Any = None
        if prefer_cuda_pinned:
            try:
                import torch as _torch

                if _torch.cuda.is_available():
                    use_pinned = True
                    torch_mod = _torch
            except Exception:
                use_pinned = False

        for idx in range(self.ring_size):
            t_buf = None
            c_buf = None
            pinned_ok = False
            if use_pinned and torch_mod is not None:
                try:
                    t_buf = torch_mod.empty(self.slot_bytes, dtype=torch_mod.uint8, pin_memory=True)
                    addr = int(t_buf.data_ptr())
                    pinned_ok = bool(t_buf.is_pinned())
                except Exception:
                    t_buf = None
            if t_buf is None:
                c_buf = (ctypes.c_ubyte * self.slot_bytes)()
                addr = ctypes.addressof(c_buf)
            self._alloc_count += 1
            self._is_pinned = pinned_ok and (idx == 0 or self._is_pinned)
            self._slots.append(
                _PinnedRingSlot(
                    slot_id=idx,
                    capacity=self.slot_bytes,
                    is_pinned=pinned_ok,
                    torch_tensor=t_buf,
                    raw_buf=c_buf,
                    addr=addr,
                    lock=threading.Lock(),
                )
            )

    @property
    def is_pinned(self) -> bool:
        return self._is_pinned

    @property
    def alloc_count(self) -> int:
        return self._alloc_count

    @property
    def reuse_count(self) -> int:
        return self._reuse_count

    def stats(self) -> dict[str, int | bool]:
        return {
            "ring_size": self.ring_size,
            "slot_bytes": self.slot_bytes,
            "is_pinned": self._is_pinned,
            "alloc_count": self._alloc_count,
            "reuse_count": self._reuse_count,
        }

    @contextmanager
    def checkout(self, min_bytes: int = 0) -> Iterator[_PinnedRingSlot]:
        if min_bytes > self.slot_bytes:
            raise ValueError(
                f"Requested staging size {min_bytes} B exceeds pinned ring slot capacity {self.slot_bytes} B"
            )
        with self._cursor_lock:
            idx = self._cursor % self.ring_size
            self._cursor += 1
            self._reuse_count += 1
        slot = self._slots[idx]
        with slot.lock:
            yield slot

    def copy_device_to_bytes(self, dev_tensor_u8: Any, nbytes: int) -> bytes:
        """DMA `nbytes` from a 1D `uint8` CUDA tensor through a recycled pinned ring slot."""
        if nbytes <= 0:
            return b""
        if nbytes > self.slot_bytes:
            return bytes(dev_tensor_u8[:nbytes].detach().cpu().numpy().tobytes())
        with self.checkout(nbytes) as slot:
            if slot.torch_tensor is not None:
                slot.torch_tensor[:nbytes].copy_(dev_tensor_u8[:nbytes], non_blocking=False)
                return bytes(slot.view(nbytes))
            return bytes(dev_tensor_u8[:nbytes].detach().cpu().numpy().tobytes())

    def copy_host_into_device(self, data: bytes | bytearray | memoryview, dev_tensor_u8: Any) -> int:
        """DMA host bytes into a 1D `uint8` CUDA tensor through a recycled pinned ring slot."""
        mv = data if isinstance(data, memoryview) else memoryview(data)
        if mv.ndim != 1 or mv.format != "B":
            mv = mv.cast("B")
        n = mv.nbytes
        if n == 0:
            return 0
        if n <= self.slot_bytes:
            with self.checkout(n) as slot:
                if slot.torch_tensor is not None:
                    slot.view(n)[:] = mv
                    dev_tensor_u8[:n].copy_(slot.torch_tensor[:n], non_blocking=False)
                    return n
        import numpy as np
        import torch

        arr = np.frombuffer(mv, dtype=np.uint8)
        dev_tensor_u8[:n].copy_(torch.from_numpy(arr.copy()), non_blocking=False)
        return n
