"""Backward-compatible shim pointing to archived paper offline_search artifacts."""

from __future__ import annotations

from pathlib import Path

_ARCHIVE_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "artifacts" / "offline_search"
if _ARCHIVE_DIR.is_dir():
    __path__.append(str(_ARCHIVE_DIR))
