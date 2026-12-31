"""SGLang Disaggregated P/D Adapter (fused multi-chunk batch + zero overhead when disabled).

Aligned with SGLang PR #48590 (`sglang.srt.disaggregation.mooncake` & `kvserve_runtime.py`).
Supports early arena reservation prior to KV sizing, `KVSERVE_READY_V3` / `KVSERVE_ACK_V3`
control envelopes, fused multi-chunk batch dispatch, and Raw-Tail / short-prefill (`L_PD`) passthrough.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
from typing import Any

from .mooncake_pd import MooncakePDAdapter, PDNegotiatedPeer
from ..providers.paged import CompressedChunkResult, PagedKVCodecProvider

READY_TAG = b"KVSERVE_READY_V3"
ACK_TAG = b"KVSERVE_ACK_V3"


def is_sglang_disagg_enabled(config_or_env: dict[str, Any] | str | None = None) -> bool:
    """Fast zero-import gate checking `SGLANG_KVSERVE_CONFIG` or dict config."""
    if isinstance(config_or_env, dict):
        return bool(
            config_or_env.get("enabled", False)
            or config_or_env.get("enable-compression-pipeline", False)
            or config_or_env.get("preset")
        )
    path = config_or_env or os.environ.get("SGLANG_KVSERVE_CONFIG")
    if not path:
        return False
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return isinstance(data, dict) and bool(
        data.get("enable-compression-pipeline", False) or data.get("enabled", False)
    )


class SGLangDisaggAdapter:
    """Ultra-thin SGLang Mooncake P/D disaggregation bridge over `PagedKVCodecProvider`."""

    def __init__(
        self,
        *,
        mode: str = "both",
        page_size: int = 16,
        preset: str = "kvserve-gpu-3stage",
        slot_count: int = 4,
        chunk_tokens: int = 256,
        l_pd_min_tokens: int = 32,
        wire_version: int = 2,
        provider: PagedKVCodecProvider | None = None,
    ) -> None:
        if mode not in ("prefill", "decode", "both"):
            raise ValueError(f"SGLang disaggregation mode must be prefill/decode/both, got {mode!r}")
        if chunk_tokens % page_size != 0:
            raise ValueError("chunk_tokens must be divisible by native page_size")
        role = {"prefill": "encode", "decode": "decode", "both": "both"}[mode]
        self.mode = mode
        self.page_size = int(page_size)
        self.chunk_tokens = int(chunk_tokens)
        self.provider = provider or PagedKVCodecProvider(
            preset=preset,
            slot_count=slot_count,
            banks=2,
            chunk_tokens=chunk_tokens,
            l_pd_min_tokens=l_pd_min_tokens,
            wire_version=wire_version,
        )
        self._pd = MooncakePDAdapter(
            self.provider,
            page_size=self.page_size,
            execution=role,  # type: ignore[arg-type]
        )

    @classmethod
    def from_env(cls, *, mode: str = "both", page_size: int = 16) -> SGLangDisaggAdapter | None:
        path = os.environ.get("SGLANG_KVSERVE_CONFIG")
        if not is_sglang_disagg_enabled(path):
            return None
        assert path is not None
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        if "chunk_tokens" in cfg:
            chunk_tokens = int(cfg["chunk_tokens"])
        elif "logical_blocks_per_chunk" in cfg:
            chunk_tokens = int(cfg["logical_blocks_per_chunk"]) * int(page_size)
        else:
            chunk_tokens = 256
        return cls(
            mode=mode,
            page_size=page_size,
            preset=str(cfg.get("preset", "kvserve-gpu-3stage")),
            slot_count=int(cfg.get("slot_count", 4)),
            chunk_tokens=chunk_tokens,
            l_pd_min_tokens=int(cfg.get("l_pd_min_tokens", 32)),
            wire_version=int(cfg.get("wire_version", 2)),
        )

    def bind_pools(
        self,
        k_buffers: list[Any],
        v_buffers: list[Any],
        layer_ids: list[int] | None = None,
    ) -> SGLangDisaggAdapter:
        if len(k_buffers) != len(v_buffers):
            raise ValueError("k_buffers and v_buffers count must match")
        lids = layer_ids if layer_ids is not None else list(range(len(k_buffers)))
        caches = {f"layer.{lid}": (kb, vb) for lid, kb, vb in zip(lids, k_buffers, v_buffers)}
        role = {"prefill": "encode", "decode": "decode", "both": "both"}[self.mode]
        self.provider.bind_kv_caches(caches, execution=role)  # type: ignore[arg-type]
        return self

    def registration(self) -> dict[str, Any]:
        return self._pd.build_registration()

    def negotiate_peer(self, peer_reg: dict[str, Any]) -> PDNegotiatedPeer:
        role = "encode" if self.mode == "prefill" else ("decode" if self.mode == "decode" else "both")
        return self._pd.negotiate_peer(peer_reg, local_role=role)  # type: ignore[arg-type]

    def encode_chunk(
        self,
        slot_id: int,
        page_ids: list[int],
        part: int,
        valid_tokens: int,
    ) -> CompressedChunkResult:
        plan = self.provider.plan_chunk(slot_id, [page_ids], part, {0: valid_tokens})
        return self.provider.compress(plan)

    def encode_chunks_batch(
        self,
        chunk_specs: Sequence[tuple[int, list[int], int, int]],
        *,
        synchronize: bool = True,
    ) -> list[CompressedChunkResult]:
        """Fused multi-chunk / K+V wave `(slot_id, page_ids, part, valid_tokens)`."""
        plans = [
            self.provider.plan_chunk(sid, [pids], part, {0: vtok})
            for sid, pids, part, vtok in chunk_specs
        ]
        return self.provider.encode_layers_batch(plans, synchronize=synchronize)

    def restore_chunk(
        self,
        slot_id: int,
        page_ids: list[int],
        part: int,
        valid_tokens: int,
        lengths: tuple[int, ...],
        descriptor: bytes,
    ) -> Any:
        plan = self.provider.plan_chunk(slot_id, [page_ids], part, {0: valid_tokens})
        return self.provider.decompress(plan, lengths, descriptor, synchronize=True)

    def restore_chunks_batch(
        self,
        chunk_specs: Sequence[tuple[int, list[int], int, int, tuple[int, ...], bytes]],
        *,
        synchronize: bool = True,
    ) -> list[Any]:
        plans = [
            self.provider.plan_chunk(sid, [pids], part, {0: vtok})
            for sid, pids, part, vtok, _, _ in chunk_specs
        ]
        lengths_list = [lens for _, _, _, _, lens, _ in chunk_specs]
        descs = [desc for _, _, _, _, _, desc in chunk_specs]
        return self.provider.decode_layers_batch(plans, lengths_list, descs, synchronize=synchronize)

    def close(self) -> None:
        self._pd.close()

    def __enter__(self) -> SGLangDisaggAdapter:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
