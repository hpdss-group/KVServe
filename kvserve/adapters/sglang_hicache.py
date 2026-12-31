"""SGLang HiCache & LMCache Tiered Storage Adapter (fused multi-layer wave + Tier-Through).

Aligned with SGLang #39740 (`HiCacheStorage` v1/v2 `PoolTransfer` covering `PoolName.KV` and
`PoolName.MAMBA` hybrid recurrent states) and LMCache #4498.
Routes KV pages and standalone Linear-Attention Recurrent States through `HybridLayerRouter`
and `HostCodecProvider` fused `encode_layers_batch` / `decode_layers_batch`, plus Compress-Once
Tier-Through (`put_preencoded` / `batch_put_preencoded` / `get_raw`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..core.registry import HybridLayerRouter
from ..core.spec import StateSpec, coerce_host_view, writable_bytes_view
from ..providers.host import HostCodecProvider, is_preencoded_frame


@dataclass(frozen=True)
class HiCacheTransferResult:
    kv_hit_pages: int
    extra_pool_hit_pages: dict[str, int]


class SGLangHiCacheAdapter:
    """Drop-in compressed `HiCacheStorage` wrapper for DRAM/NVMe/Mooncake L3 backends."""

    def __init__(
        self,
        backing_store: dict[str, bytes] | Any | None = None,
        *,
        kv_preset: str = "kvserve-cpu-int4-g64",
        linear_state_preset: str = "linear-state-lowrank",
        threads: int = 4,
        isa: str = "auto",
        key_channel_major: bool = True,
        wire_version: int = 2,
        alternatives: Sequence[str] = ("passthrough", "fp8-e4m3-pack"),
    ) -> None:
        self._store = backing_store if backing_store is not None else {}
        self.kv_provider = HostCodecProvider(
            kv_preset,
            threads=threads,
            isa=isa,
            key_channel_major=key_channel_major,
            wire_version=wire_version,
            alternatives=alternatives,
        )
        self.state_provider = HostCodecProvider(
            linear_state_preset, threads=threads, isa=isa, alternatives=alternatives
        )
        self.router = HybridLayerRouter(
            full_kv_codec=self.kv_provider._codec,
            linear_state_codec=self.state_provider._codec,
        )
        self.registered_pools: dict[str, Any] = {}

    def register_mem_pool_host(self, mem_pool_host: Any) -> None:
        self.registered_pools["kv"] = mem_pool_host

    def register_mem_host_pool_v2(self, host_pool: Any, host_pool_name: str) -> None:
        self.registered_pools[str(host_pool_name)] = host_pool

    def _provider_for_pool(self, pool_name: str) -> HostCodecProvider:
        if str(pool_name).lower() in ("mamba", "linear", "state", "gdn"):
            return self.state_provider
        return self.kv_provider

    def _logical_key(self, key: str, pool_name: str = "kv") -> str:
        return key if pool_name == "kv" else f"{key}.{pool_name}"

    def _physical_keys(self, key: str, pool_name: str = "kv") -> tuple[str, ...]:
        prov = self._provider_for_pool(pool_name)
        return prov.candidate_storage_keys(self._logical_key(key, pool_name))

    def _store_get(self, phys_key: str) -> bytes | None:
        if isinstance(self._store, dict):
            return self._store.get(phys_key)
        return self._store.get(phys_key)

    def _store_put(self, phys_key: str, data: bytes) -> bool:
        if isinstance(self._store, dict):
            self._store[phys_key] = data
            return True
        rc = self._store.put(phys_key, data)
        return rc in (0, True, None)

    def _store_exists(self, phys_key: str) -> bool:
        if isinstance(self._store, dict):
            return phys_key in self._store
        return bool(self._store.exists(phys_key))

    def exists(self, key: str, *, pool_name: str = "kv") -> bool:
        return any(self._store_exists(pk) for pk in self._physical_keys(key, pool_name))

    def batch_exists(self, keys: Sequence[str], *, pool_name: str = "kv") -> int:
        """Return longest consecutive existing prefix length (SGLang `HiCacheStorage.batch_exists`)."""
        for i, k in enumerate(keys):
            if not self.exists(k, pool_name=pool_name):
                return i
        return len(keys)

    def batch_exists_v2(
        self,
        keys: Sequence[str],
        pool_transfers: Sequence[Any] | None = None,
    ) -> HiCacheTransferResult:
        """Support hybrid `ALL_PAGES` (KV) + `TRAILING_PAGES` (Mamba/Linear recurrent state)."""
        kv_hits = self.batch_exists(keys, pool_name="kv")
        extra_hits: dict[str, int] = {"kv": kv_hits} if kv_hits else {}
        usable = kv_hits
        for tr in pool_transfers or []:
            pname = str(getattr(tr, "name", "mamba"))
            policy = str(getattr(tr, "hit_policy", "trailing_pages")).lower()
            t_keys = getattr(tr, "keys", None) or keys
            if "trailing" in policy:
                tail_n = max(1, len(t_keys))
                best = 0
                for plen in range(usable, 0, -1):
                    if all(
                        self.exists(keys[j], pool_name=pname)
                        for j in range(max(0, plen - tail_n), plen)
                    ):
                        best = plen
                        break
                usable = best
                if best:
                    extra_hits[pname] = best
            else:
                h = self.batch_exists(keys[:usable], pool_name=pname)
                usable = min(usable, h)
                if h:
                    extra_hits[pname] = h
        return HiCacheTransferResult(usable, extra_hits)

    def put_preencoded(
        self,
        key: str,
        frame: bytes | bytearray | memoryview,
        *,
        pool_name: str = "kv",
    ) -> bool:
        """Compress-Once, Tier-Through: validate `MCKVHDR1` frame and persist zero-recompress."""
        prov = self._provider_for_pool(pool_name)
        _, fmt = prov.validate_preencoded_frame(frame)
        phys_key = prov.storage_key(self._logical_key(key, pool_name), format_override=fmt)
        return self._store_put(phys_key, frame if isinstance(frame, bytes) else bytes(frame))

    def batch_put_preencoded(
        self,
        keys: Sequence[str],
        frames: Sequence[bytes | bytearray | memoryview],
        *,
        pool_name: str = "kv",
    ) -> bool:
        if len(keys) != len(frames):
            raise ValueError("keys and frames length must match")
        return all(
            self.put_preencoded(k, f, pool_name=pool_name)
            for k, f in zip(keys, frames, strict=True)
        )

    def get_raw(self, key: str, *, pool_name: str = "kv") -> bytes | None:
        """Fetch raw `MCKVHDR1` frame without CPU decode (for direct GPU restore)."""
        return next(
            (val for pk in self._physical_keys(key, pool_name) if (val := self._store_get(pk)) is not None),
            None,
        )

    def set(
        self,
        key: str,
        value: Any,
        *,
        pool_name: str = "kv",
        spec: StateSpec | None = None,
        passthrough_preencoded: bool = False,
    ) -> bool:
        if passthrough_preencoded and is_preencoded_frame(value):
            return self.put_preencoded(key, value, pool_name=pool_name)
        prov = self._provider_for_pool(pool_name)
        is_state = str(pool_name).lower() in ("mamba", "linear", "state", "gdn")
        view = coerce_host_view(
            value,
            spec=spec,
            component="state" if is_state else "k",
        )
        frame = prov.encode(view, spec=view.spec)
        primary_key = prov.storage_key(self._logical_key(key, pool_name))
        return self._store_put(primary_key, frame)

    def get(
        self,
        key: str,
        target_location: Any = None,
        *,
        pool_name: str = "kv",
        spec: StateSpec | None = None,
    ) -> Any:
        prov = self._provider_for_pool(pool_name)
        frame = self.get_raw(key, pool_name=pool_name)
        if frame is None:
            return None
        if target_location is None:
            return prov.decode(frame, spec=spec)
        dev = getattr(target_location, "device", None)
        if dev is not None and getattr(dev, "type", "cpu") == "cuda":
            prov.decode_into(frame, target_location, spec=spec)
        else:
            prov.decode_into(frame, writable_bytes_view(target_location), spec=spec)
        return target_location

    def batch_set(
        self,
        keys: Sequence[str],
        values: Sequence[Any],
        *,
        pool_name: str = "kv",
        specs: Sequence[StateSpec | None] | None = None,
        passthrough_preencoded: bool = False,
    ) -> bool:
        """Fused multi-page / multi-layer wave encode via `HostCodecProvider.encode_layers_batch`."""
        if len(keys) != len(values):
            raise ValueError("keys and values length must match")
        if not keys:
            return True
        if passthrough_preencoded and all(is_preencoded_frame(v) for v in values):
            return self.batch_put_preencoded(keys, values, pool_name=pool_name)

        prov = self._provider_for_pool(pool_name)
        is_state = str(pool_name).lower() in ("mamba", "linear", "state", "gdn")
        views = [
            v
            if (passthrough_preencoded and is_preencoded_frame(v))
            else coerce_host_view(
                v,
                spec=None if specs is None else specs[i],
                component="state" if is_state else ("v" if k.lower().endswith(("/v", ":v", "_v", ".v")) else "k"),
            )
            for i, (k, v) in enumerate(zip(keys, values, strict=True))
        ]
        frames = prov.encode_layers_batch(views, passthrough_preencoded=passthrough_preencoded)
        assert isinstance(frames, list)
        ok_all = True
        for k, v, frm in zip(keys, values, frames, strict=True):
            if passthrough_preencoded and is_preencoded_frame(v):
                _, fmt = prov.validate_preencoded_frame(frm)  # type: ignore[arg-type]
                pk = prov.storage_key(self._logical_key(k, pool_name), format_override=fmt)
            else:
                pk = prov.storage_key(self._logical_key(k, pool_name))
            ok_all = self._store_put(pk, frm) and ok_all  # type: ignore[arg-type]
        return ok_all

    def batch_get(
        self,
        keys: Sequence[str],
        target_locations: Sequence[Any],
        *,
        pool_name: str = "kv",
        specs: Sequence[StateSpec | None] | None = None,
    ) -> list[bool]:
        """Fused multi-page / multi-layer batch decode directly into SGLang HostKVCache buffers."""
        prov = self._provider_for_pool(pool_name)
        found_idx: list[int] = []
        frames: list[bytes] = []
        dsts: list[Any] = []
        f_specs: list[StateSpec | None] = []
        ok_flags = [False] * len(keys)
        for i, (k, dst) in enumerate(zip(keys, target_locations, strict=True)):
            frm = self.get_raw(k, pool_name=pool_name)
            if frm is not None:
                found_idx.append(i)
                frames.append(frm)
                dev = getattr(dst, "device", None)
                dsts.append(dst if (dev is not None and getattr(dev, "type", "cpu") == "cuda") else writable_bytes_view(dst))
                f_specs.append(None if specs is None else specs[i])
        if found_idx:
            res = prov.decode_layers_batch(frames, dsts, specs=f_specs)
            for idx, (ok, _, _) in zip(found_idx, res, strict=True):
                ok_flags[idx] = ok
        return ok_flags

    def clear(self) -> None:
        if isinstance(self._store, dict):
            self._store.clear()
        elif hasattr(self._store, "clear"):
            self._store.clear()

    def close(self) -> None:
        if hasattr(self._store, "close"):
            self._store.close()

    def __enter__(self) -> SGLangHiCacheAdapter:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
