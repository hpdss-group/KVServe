"""Mooncake Store Adapter (fused multi-layer batch dispatch + 2-bank async prefetch + Tier-Through).

Aligned with Mooncake RFC #6033 (`HostStoreAdapter` & `__mc_codec__/` namespacing + `alternatives` fallback).
Supports Compress-Once, Tier-Through (`put_preencoded` / `passthrough_preencoded=True` & `get_raw_batch`).
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from ..core.errors import BatchItemResult, CompressionError
from ..core.spec import StateSpec, coerce_host_view, writable_bytes_view
from ..providers.host import HostCodecProvider, is_preencoded_frame

DEFAULT_WAVE_SLOTS = 16


def create_mooncake_host_provider(**kwargs: Any) -> HostCodecProvider:
    """Entry-point factory for `mooncake.compression.providers`."""
    return HostCodecProvider(**kwargs)


def create_cpu_int4_provider(**kwargs: Any) -> HostCodecProvider:
    kwargs.setdefault("preset", "kvserve-cpu-int4-g64")
    return HostCodecProvider(**kwargs)


class MooncakeStoreAdapter:
    """Ultra-thin Mooncake Store compression bridge with fused multi-layer wave & Tier-Through."""

    def __init__(
        self,
        store: Any,
        provider: HostCodecProvider | None = None,
        *,
        wave_slots: int = DEFAULT_WAVE_SLOTS,
        max_batch_items: int | None = None,
        **provider_kwargs: Any,
    ) -> None:
        self.store = store
        self.provider = provider or HostCodecProvider(**provider_kwargs)
        eff_slots = wave_slots if max_batch_items is None else max_batch_items
        self.wave_slots = max(1, int(eff_slots))
        self._io_pool: ThreadPoolExecutor | None = None

    def _pool(self) -> ThreadPoolExecutor:
        if self._io_pool is None:
            self._io_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kvs-store-io")
        return self._io_pool

    def storage_key(self, logical_key: str, *, format_override: str | None = None) -> str:
        return self.provider.storage_key(logical_key, format_override=format_override)

    def _candidate_formats(self) -> tuple[str, ...]:
        seen: list[str] = []
        for fmt in (
            self.provider.format_id(),
            *getattr(self.provider, "_tier_through_formats", ()),
            *self.provider.alternatives,
        ):
            if fmt and fmt not in seen:
                seen.append(fmt)
        return tuple(seen)

    def batch_is_exist(self, keys: Sequence[str]) -> list[int]:
        """Check primary `__mc_codec__/<format_id>/<key>`, tier-through formats, then `alternatives`."""
        if not keys:
            return []
        exist_fn = getattr(self.store, "batch_is_exist", None)
        if not callable(exist_fn):
            out: list[int] = []
            for k in keys:
                hit = any(self.store.exists(pk) for pk in self.provider.candidate_storage_keys(k))
                out.append(1 if hit else 0)
            return out
        results = [0] * len(keys)
        pending = list(range(len(keys)))
        for fmt in self._candidate_formats():
            if not pending:
                break
            phys = [self.provider.storage_key(keys[i], format_override=fmt) for i in pending]
            statuses = list(exist_fn(phys))
            still_missing: list[int] = []
            for idx, st in zip(pending, statuses, strict=True):
                if st == 1:
                    results[idx] = 1
                elif st < 0:
                    results[idx] = st
                else:
                    still_missing.append(idx)
            pending = still_missing
        return results

    def _write_physical_waves(
        self,
        keys: Sequence[str],
        phys_keys: Sequence[str],
        payloads: Sequence[bytes | memoryview],
        *,
        replicate_config: Any = None,
        per_item_fallback: bool = True,
    ) -> list[BatchItemResult]:
        batch_put = getattr(self.store, "put_batch", None) or getattr(self.store, "batch_put", None)
        out: list[BatchItemResult] = []
        for s in range(0, len(keys), self.wave_slots):
            e = min(len(keys), s + self.wave_slots)
            if callable(batch_put):
                rc = (
                    batch_put(list(phys_keys[s:e]), list(payloads[s:e]))
                    if replicate_config is None
                    else batch_put(list(phys_keys[s:e]), list(payloads[s:e]), replicate_config)
                )
                if (
                    per_item_fallback
                    and (e - s) > 1
                    and isinstance(rc, int)
                    and rc != 0
                    and hasattr(self.store, "put")
                ):
                    for k, pk, p in zip(keys[s:e], phys_keys[s:e], payloads[s:e], strict=True):
                        irc = (
                            self.store.put(pk, p)
                            if replicate_config is None
                            else self.store.put(pk, p, replicate_config)
                        )
                        out.append(BatchItemResult(k, ok=(irc in (0, True, None))))
                    continue
                rcs = [rc] * (e - s) if isinstance(rc, int) else list(rc)
                for k, code in zip(keys[s:e], rcs, strict=True):
                    out.append(BatchItemResult(k, ok=(code == 0), bytes_read=0))
            else:
                for k, pk, p in zip(keys[s:e], phys_keys[s:e], payloads[s:e], strict=True):
                    rc = (
                        self.store.put(pk, p)
                        if replicate_config is None
                        else self.store.put(pk, p, replicate_config)
                    )
                    out.append(BatchItemResult(k, ok=(rc in (0, True, None))))
        return out

    def put_preencoded(
        self,
        keys: Sequence[str],
        frames: Sequence[bytes | bytearray | memoryview],
        *,
        replicate_config: Any = None,
        per_item_fallback: bool = True,
    ) -> list[BatchItemResult]:
        """Compress-Once, Tier-Through: validate `MCKVHDR1` frames and store opaque blocks (0 re-encode)."""
        if len(keys) != len(frames):
            raise ValueError("keys and frames length must match")
        if not keys:
            return []
        phys_keys: list[str] = []
        payloads: list[bytes] = []
        for k, frm in zip(keys, frames, strict=True):
            _, fmt = self.provider.validate_preencoded_frame(frm)
            phys_keys.append(self.provider.storage_key(k, format_override=fmt))
            payloads.append(frm if isinstance(frm, bytes) else bytes(frm))
        return self._write_physical_waves(
            keys,
            phys_keys,
            payloads,
            replicate_config=replicate_config,
            per_item_fallback=per_item_fallback,
        )

    def put_batch(
        self,
        keys: Sequence[str],
        values: Sequence[Any],
        *,
        specs: Sequence[StateSpec | Any | None] | None = None,
        tensor_specs: Sequence[StateSpec | Any | None] | None = None,
        replicate_config: Any = None,
        per_item_fallback: bool = True,
        passthrough_preencoded: bool = False,
    ) -> list[BatchItemResult]:
        if len(keys) != len(values):
            raise ValueError("keys and values length must match")
        if not keys:
            return []
        if passthrough_preencoded and all(is_preencoded_frame(v) for v in values):
            return self.put_preencoded(
                keys,
                values,
                replicate_config=replicate_config,
                per_item_fallback=per_item_fallback,
            )

        eff_specs = specs if specs is not None else tensor_specs
        if eff_specs is None and getattr(getattr(self.provider, "_codec", None), "key_channel_major", False):
            coerced_vals = [
                v
                if (passthrough_preencoded and is_preencoded_frame(v))
                else coerce_host_view(
                    v,
                    component="v" if k.lower().endswith(("/v", ":v", "_v", ".v")) else "k",
                )
                for k, v in zip(keys, values, strict=True)
            ]
            payloads = self.provider.encode_layers_batch(
                coerced_vals, passthrough_preencoded=passthrough_preencoded
            )
        else:
            payloads = self.provider.encode_layers_batch(
                values, specs=eff_specs, passthrough_preencoded=passthrough_preencoded
            )
        assert isinstance(payloads, list)
        phys: list[str] = []
        for k, v, p in zip(keys, values, payloads, strict=True):
            if passthrough_preencoded and is_preencoded_frame(v):
                _, fmt = self.provider.validate_preencoded_frame(p)  # type: ignore[arg-type]
                phys.append(self.provider.storage_key(k, format_override=fmt))
            else:
                phys.append(self.storage_key(k))
        return self._write_physical_waves(
            keys,
            phys,
            payloads,  # type: ignore[arg-type]
            replicate_config=replicate_config,
            per_item_fallback=per_item_fallback,
        )

    def _fetch_wave(self, logical_keys: Sequence[str]) -> list[bytes | memoryview | None]:
        """Fetch compressed frames from Store across primary, tier-through, and `alternatives`."""
        batch_get = (
            getattr(self.store, "batch_get_buffer", None)
            or getattr(self.store, "get_batch", None)
            or getattr(self.store, "batch_get", None)
        )
        fmts = self._candidate_formats()
        primary_phys = [self.provider.storage_key(k, format_override=fmts[0]) for k in logical_keys]
        frames: list[Any] = (
            list(batch_get(primary_phys))
            if callable(batch_get)
            else [self.store.get(pk) for pk in primary_phys]
        )
        for alt in fmts[1:]:
            miss = [i for i, f in enumerate(frames) if f is None or len(f) == 0]
            if not miss:
                break
            alt_phys = [self.provider.storage_key(logical_keys[i], format_override=alt) for i in miss]
            alt_vals = (
                list(batch_get(alt_phys))
                if callable(batch_get)
                else [self.store.get(pk) for pk in alt_phys]
            )
            for idx, val in zip(miss, alt_vals, strict=True):
                if val is not None and len(val) > 0:
                    frames[idx] = val
        return frames

    def get_raw_batch(self, keys: Sequence[str]) -> list[bytes | memoryview | None]:
        """Fetch opaque `MCKVHDR1` compact frames without CPU decompression (for direct GPU restore)."""
        if not keys:
            return []
        out: list[bytes | memoryview | None] = []
        for s in range(0, len(keys), self.wave_slots):
            e = min(len(keys), s + self.wave_slots)
            out.extend(self._fetch_wave(keys[s:e]))
        return out

    def get_batch(
        self,
        keys: Sequence[str],
        *,
        dsts: Sequence[Any] | None = None,
        specs: Sequence[StateSpec | Any | None] | None = None,
        tensor_specs: Sequence[StateSpec | Any | None] | None = None,
        max_output: int | None = None,
        strict: bool = False,
    ) -> tuple[BatchItemResult, ...]:
        """2-bank double-buffered Store fetch + fused `decode_layers_batch` overlap."""
        if not keys:
            return ()
        eff_specs = specs if specs is not None else tensor_specs
        if dsts is not None and len(dsts) != len(keys):
            raise ValueError("dsts length must match keys")
        if eff_specs is not None and len(eff_specs) != len(keys):
            raise ValueError("specs length must match keys")

        waves = [(s, min(len(keys), s + self.wave_slots)) for s in range(0, len(keys), self.wave_slots)]
        out: list[BatchItemResult] = []
        pool = self._pool() if len(waves) > 1 else None
        pending: Future[list[Any]] | None = None

        try:
            for w_idx, (s, e) in enumerate(waves):
                frames = pending.result() if pending is not None else self._fetch_wave(keys[s:e])
                pending = None
                if pool is not None and w_idx + 1 < len(waves):
                    ns, ne = waves[w_idx + 1]
                    pending = pool.submit(self._fetch_wave, keys[ns:ne])
                out.extend(self._decode_wave(keys[s:e], frames, s, dsts, eff_specs, max_output))
        finally:
            if pending is not None:
                pending.cancel()
                try:
                    pending.result()
                except Exception:
                    pass
        res = tuple(out)
        if strict:
            bad = [i for i, r in enumerate(res) if not r.ok]
            if bad:
                first_err = res[bad[0]].error
                raise CompressionError(
                    f"Batch decode failed at indices {bad}: {first_err}"
                ) from first_err
        return res

    def _decode_wave(self, skeys, frames, off, dsts, specs, max_output=None) -> list[BatchItemResult]:
        wave_out: list[BatchItemResult | None] = [None] * len(skeys)
        b_idx, b_frm, b_dst, b_sp = [], [], [], []
        for i, key in enumerate(skeys):
            frm = frames[i]
            if frm is None or len(frm) == 0:
                wave_out[i] = BatchItemResult(key, ok=True, data=None, bytes_read=0)
                continue
            sp = None if specs is None else specs[off + i]
            target = None if dsts is None else dsts[off + i]
            if target is not None:
                try:
                    dev = getattr(target, "device", None)
                    if dev is not None and getattr(dev, "type", "cpu") == "cuda":
                        dst_arg: Any = target
                    else:
                        dst_mv = writable_bytes_view(target)
                        if max_output is not None:
                            if max_output < 0:
                                raise ValueError("max_output must be non-negative")
                            dst_mv = dst_mv[:max_output]
                        dst_arg = dst_mv
                except Exception as exc:
                    wave_out[i] = BatchItemResult(key, ok=False, error=exc.with_traceback(None))
                    continue
                b_idx.append(i)
                b_frm.append(frm)
                b_dst.append(dst_arg)
                b_sp.append(sp)
            else:
                try:
                    raw = self.provider.decode(frm, max_output=max_output, spec=sp)
                    wave_out[i] = BatchItemResult(key, ok=True, data=raw, bytes_read=len(raw))
                except Exception as exc:
                    wave_out[i] = BatchItemResult(key, ok=False, error=exc.with_traceback(None))

        if b_idx:
            batch_res = self.provider.decode_layers_batch(b_frm, b_dst, specs=b_sp)
            for pos, (ok, written, err) in zip(b_idx, batch_res, strict=True):
                wave_out[pos] = BatchItemResult(skeys[pos], ok=ok, bytes_read=written, error=err)
        return [r for r in wave_out if r is not None]

    def close(self) -> None:
        if self._io_pool is not None:
            self._io_pool.shutdown(wait=True)
            self._io_pool = None

    def __enter__(self) -> MooncakeStoreAdapter:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
