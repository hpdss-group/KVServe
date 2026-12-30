"""Pytest collection configuration supporting zero-framework (`numpy`-only), `torch`, and `nvcomp>=5.3` environments."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pytest


def _has_module(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _has_nvcomp_53() -> bool:
    if not _has_module("nvidia.nvcomp"):
        return False
    try:
        from nvidia import nvcomp  # type: ignore[import]

        return hasattr(getattr(nvcomp, "Codec", None), "compression_config")
    except Exception:
        return False


_HAS_TORCH = _has_module("torch")
_HAS_NVCOMP_53 = _has_nvcomp_53()

_LEGACY_TORCH_ONLY_RELPATHS = {
    "test_bitpack_codec.py",
    "test_compression_regressions.py",
    "test_nccl_transport_regressions.py",
    "test_receiver_credits.py",
}


def pytest_ignore_collect(collection_path: Path) -> bool:
    """Skip legacy `kvserve_v1` PyTorch-only test files cleanly in zero-torch (`numpy`-only) test environments."""
    if _HAS_TORCH:
        return False
    tests_root = Path(__file__).resolve().parent
    try:
        rel = collection_path.resolve().relative_to(tests_root)
    except ValueError:
        return False
    if rel.parts and rel.parts[0] == "runtime":
        return True
    if rel.as_posix() in _LEGACY_TORCH_ONLY_RELPATHS:
        return True
    return False


def pytest_collection_modifyitems(items: list[Any]) -> None:
    """Auto-skip legacy `nvcomp>=5.3` ANS GPU tests when host/container ships older `nvcomp<5.3`."""
    if _HAS_NVCOMP_53:
        return
    skip_mark = pytest.mark.skip(
        reason="Requires nvidia-nvcomp >= 5.3.0 (Codec.compression_config)"
    )
    for item in items:
        if Path(str(item.fspath)).name == "test_gpu.py":
            item.add_marker(skip_mark)
