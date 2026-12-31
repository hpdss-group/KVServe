"""Bundled verified hardware benchmark receipts (`verified_benchmarks.json`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_verified_benchmarks() -> dict[str, Any]:
    path = Path(__file__).resolve().parent / "verified_benchmarks.json"
    return json.loads(path.read_text(encoding="utf-8"))
