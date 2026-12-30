"""Compression errors and per-item batch diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class CompressionError(RuntimeError):
    """Base exception for KVServe compression contract errors."""


class FormatMismatchError(CompressionError, ValueError):
    """Frame magic, version, CRC32, dtype, shape, or wire profile mismatch."""


class CapacityExceededError(CompressionError, BufferError):
    """Destination buffer is too small for the encoded or decoded payload."""


class UnsupportedCapabilityError(CompressionError):
    """Requested hardware backend, ISA, or physical contract path is unavailable."""


class QuarantinedSlotError(CompressionError):
    """Paged codec scratchpad slot failed fence synchronization and cannot be reused."""


@dataclass(frozen=True)
class BatchItemResult:
    key: str
    ok: bool
    data: bytes | None = None
    bytes_read: int = 0
    error: Exception | None = None
