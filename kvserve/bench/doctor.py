"""15-Second Local Hardware & Break-Even Diagnostic Tool (`kvserve doctor`).

Probes host CPU SIMD (single-core & multi-core), precompiled vs. JIT binary status,
host memory copy bandwidth, local disk sequential read/write bandwidth, and available
NVIDIA CUDA (`nvcomp`) / Hygon DCU (`hipLC`) backends, computing breakeven bandwidth
$B^*$ per preset and emitting a decision table across 10G/25G TCP, PCIe NVMe SSD,
and 100G/200G/400G RDMA tiers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import platform
import tempfile
import time
from typing import Any

from ..backends.cpu_simd import (
    default_isa,
    is_precompiled_cpu_simd,
    load_cpu_simd_lib,
    supported_isas,
)
from ..backends.cuda_fused import probe_cuda_backend
from ..backends.dcu_hiplc import probe_dcu_hiplc_backend
from ..core.spec import StateSpec
from ..providers.host import HostCodecProvider


@dataclass(frozen=True)
class PresetThroughputSummary:
    preset: str
    domain: str
    compression_ratio: float
    encode_1c_gbps: float
    decode_1c_gbps: float
    encode_mc_gbps: float
    decode_mc_gbps: float
    roundtrip_breakeven_gbps: float
    restore_breakeven_gbps: float


@dataclass(frozen=True)
class TierRecommendation:
    tier: str
    bandwidth_gbps: float
    recommended_codec: str
    expected_net_speedup_x: float
    verdict: str


@dataclass(frozen=True)
class DoctorReport:
    os_arch: str
    cpu_cores: int
    threads_used: int
    active_cpu_isa: str
    supported_cpu_isas: list[str]
    native_cpp_simd_loaded: bool
    precompiled_simd: bool
    cuda_available: bool
    cuda_device: str | None
    cuda_nvcomp_available: bool
    dcu_hiplc_available: bool
    dcu_device: str | None
    memcpy_gbps: float
    disk_write_gbps: float
    disk_read_gbps: float
    host_int4_cr: float
    host_int4_1core_encode_gbps: float
    host_int4_1core_decode_gbps: float
    host_int4_encode_gbps: float
    host_int4_decode_gbps: float
    host_int4_breakeven_gbps: float
    host_int4_store_breakeven_gbps: float
    gpu_3stage_cr: float | None
    gpu_3stage_encode_gbps: float | None
    gpu_3stage_decode_gbps: float | None
    gpu_3stage_breakeven_gbps: float | None
    preset_summaries: list[PresetThroughputSummary]
    recommendations: list[TierRecommendation]
    elapsed_s: float


def _probe_memcpy_bw_gbps(payload_mb: int = 16, iters: int = 8) -> float:
    nbytes = payload_mb * 1024 * 1024
    src = bytearray(b"\x5a" * nbytes)
    dst = bytearray(nbytes)
    mv_src = memoryview(src)
    mv_dst = memoryview(dst)
    mv_dst[:] = mv_src
    t0 = time.perf_counter()
    for _ in range(iters):
        mv_dst[:] = mv_src
    dt = max(time.perf_counter() - t0, 1e-9)
    return round((nbytes * iters / 1e9) / dt, 2)


def _probe_disk_bw_gbps(payload_mb: int = 16) -> tuple[float, float]:
    data = os.urandom(payload_mb * 1024 * 1024)
    nbytes = len(data)
    with tempfile.NamedTemporaryFile(prefix="kvserve_doc_", delete=True) as f:
        t0 = time.perf_counter()
        f.write(data)
        f.flush()
        write_s = max(time.perf_counter() - t0, 1e-6)

        f.seek(0)
        t1 = time.perf_counter()
        _ = f.read()
        read_s = max(time.perf_counter() - t1, 1e-6)
    return round((nbytes / 1e9) / write_s, 2), round((nbytes / 1e9) / read_s, 2)


def _measure_host_preset(
    preset: str,
    items: list[Any],
    specs: list[StateSpec],
    *,
    mc_threads: int,
    iters_1c: int = 3,
    iters_mc: int = 6,
) -> PresetThroughputSummary:
    raw_wave_bytes = sum(int(it.nbytes) for it in items)
    dsts = [bytearray(int(it.nbytes)) for it in items]

    prov_1c = HostCodecProvider(preset, threads=1, key_channel_major=True, validate_crc=False)
    frames_1c = prov_1c.encode_layers_batch(items, specs=specs)
    assert isinstance(frames_1c, list)
    prov_1c.decode_layers_batch(frames_1c, dsts, specs=specs)

    t0 = time.perf_counter()
    for _ in range(iters_1c):
        frames_1c = prov_1c.encode_layers_batch(items, specs=specs)
    enc_1c = (raw_wave_bytes * iters_1c / 1e9) / max(time.perf_counter() - t0, 1e-9)

    t1 = time.perf_counter()
    for _ in range(iters_1c):
        prov_1c.decode_layers_batch(frames_1c, dsts, specs=specs)  # type: ignore[arg-type]
    dec_1c = (raw_wave_bytes * iters_1c / 1e9) / max(time.perf_counter() - t1, 1e-9)

    prov_mc = HostCodecProvider(preset, threads=mc_threads, key_channel_major=True, validate_crc=False)
    frames_mc = prov_mc.encode_layers_batch(items, specs=specs)
    assert isinstance(frames_mc, list)
    prov_mc.decode_layers_batch(frames_mc, dsts, specs=specs)

    t2 = time.perf_counter()
    for _ in range(iters_mc):
        frames_mc = prov_mc.encode_layers_batch(items, specs=specs)
    enc_mc = (raw_wave_bytes * iters_mc / 1e9) / max(time.perf_counter() - t2, 1e-9)

    t3 = time.perf_counter()
    for _ in range(iters_mc):
        prov_mc.decode_layers_batch(frames_mc, dsts, specs=specs)  # type: ignore[arg-type]
    dec_mc = (raw_wave_bytes * iters_mc / 1e9) / max(time.perf_counter() - t3, 1e-9)

    comp_wave_bytes = sum(len(fr) for fr in frames_mc)  # type: ignore[arg-type]
    cr = raw_wave_bytes / max(1, comp_wave_bytes)
    gain = max(1.0 - 1.0 / max(cr, 1.0001), 1e-6)
    be_rt = gain / ((1.0 / max(enc_mc, 1e-6)) + (1.0 / max(dec_mc, 1e-6)))
    be_restore = gain * dec_mc
    return PresetThroughputSummary(
        preset=preset,
        domain="host",
        compression_ratio=round(cr, 2),
        encode_1c_gbps=round(enc_1c, 2),
        decode_1c_gbps=round(dec_1c, 2),
        encode_mc_gbps=round(enc_mc, 2),
        decode_mc_gbps=round(dec_mc, 2),
        roundtrip_breakeven_gbps=round(be_rt, 2),
        restore_breakeven_gbps=round(be_restore, 2),
    )


def _try_probe_live_gpu_3stage(cuda_info: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """Safely measure live GPU 3-Stage throughput (~0.5s, <32 MiB VRAM) when CUDA + nvcomp are active."""
    if not (cuda_info.get("available") and cuda_info.get("nvcomp")):
        return None
    try:
        import torch
        from ..providers.paged import PagedKVCodecProvider

        # Pick least-occupied visible GPU so we never disturb active jobs
        best_idx = 0
        best_free = -1
        for idx in range(torch.cuda.device_count()):
            free_b, _ = torch.cuda.mem_get_info(idx)
            if free_b > best_free:
                best_free = free_b
                best_idx = idx
        if best_free < 512 * 1024 * 1024:
            return None
        dev = torch.device(f"cuda:{best_idx}")
        pools = {
            f"layer.{l}": torch.randn(2, 16, 16, 4, 128, device=dev, dtype=torch.bfloat16) * 0.4
            for l in range(8)
        }
        with PagedKVCodecProvider(preset="kvserve-gpu-3stage", slot_count=2, chunk_tokens=256) as prov:
            prov.bind_kv_caches(pools, execution="both")
            if prov.runtime is None:
                return None
            pl_k = prov.plan_chunk(0, [list(range(16))], 0, {0: 256})
            pl_v = prov.plan_chunk(1, [list(range(16))], 1, {0: 256})
            # Warmup
            rk, rv = prov.encode_layers_batch([pl_k, pl_v], synchronize=True)
            prov.decode_layers_batch(
                [pl_k, pl_v],
                [tuple(n for _, n in rk.buffers), tuple(n for _, n in rv.buffers)],
                [rk.descriptor, rv.descriptor],
                synchronize=True,
            )
            raw_bytes = sum(t.numel() * t.element_size() for t in pools.values())
            comp_bytes = sum(n for _, n in rk.buffers) + sum(n for _, n in rv.buffers)
            cr = raw_bytes / max(1, comp_bytes)
            iters = 6
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(iters):
                rk, rv = prov.encode_layers_batch([pl_k, pl_v], synchronize=True)
            enc_gbps = (raw_bytes * iters / 1e9) / max(time.perf_counter() - t0, 1e-9)

            lens_k = tuple(n for _, n in rk.buffers)
            lens_v = tuple(n for _, n in rv.buffers)
            # Decode reuses arena_a as scratch. Restore the encoded input before
            # each independent decode and keep the device copy outside timing.
            encoded = [
                slot.arena_a[:lengths[0]].clone()
                for slot, lengths in zip(prov.runtime.slots, (lens_k, lens_v), strict=True)
            ]
            decode_s = 0.0
            for _ in range(iters):
                for slot, data in zip(prov.runtime.slots, encoded, strict=True):
                    slot.arena_a[:data.numel()].copy_(data)
                torch.cuda.synchronize(dev)
                t1 = time.perf_counter()
                prov.decode_layers_batch([pl_k, pl_v], [lens_k, lens_v], [rk.descriptor, rv.descriptor], synchronize=True)
                decode_s += time.perf_counter() - t1
            dec_gbps = (raw_bytes * iters / 1e9) / max(decode_s, 1e-9)
            gain = max(1.0 - 1.0 / max(cr, 1.0001), 1e-6)
            be = gain / ((1.0 / max(enc_gbps, 1e-6)) + (1.0 / max(dec_gbps, 1e-6)))
            return round(cr, 2), round(enc_gbps, 2), round(dec_gbps, 2), round(be, 2)
    except ImportError:
        return None


def run_doctor(*, threads: int | None = None) -> DoctorReport:
    import numpy as np

    t_start = time.perf_counter()
    cores = os.cpu_count() or 1
    use_threads = min(cores, max(1, int(threads) if threads is not None else min(8, cores)))
    lib = load_cpu_simd_lib(required=False)
    precompiled = is_precompiled_cpu_simd()
    isas = supported_isas()
    act_isa = default_isa()

    cuda_info = probe_cuda_backend()
    dcu_info = probe_dcu_hiplc_backend()
    memcpy_bw = _probe_memcpy_bw_gbps(payload_mb=16, iters=6)
    disk_w, disk_r = _probe_disk_bw_gbps(payload_mb=16)

    # Realistic 16-slot GQA K+V wave (256 tokens, 4 KV heads, 128 head_dim, BF16/FP16 = 4.0 MiB wave)
    rng = np.random.default_rng(7)
    items: list[Any] = []
    specs: list[StateSpec] = []
    for i in range(16):
        arr = (rng.standard_normal((256, 4, 128)) * 0.5).astype("<f2")
        if i % 2 == 0:
            arr[:, :, :4] += 40.0  # Channel bias / outlier realistic for Qwen2.5 Key
            specs.append(StateSpec.for_kv((256, 4, 128), dtype="fp16", component="k", layout="NHD"))
        else:
            specs.append(StateSpec.for_kv((256, 4, 128), dtype="fp16", component="v", layout="NHD"))
        items.append(arr)

    g64_sum = _measure_host_preset("kvserve-cpu-int4-g64", items, specs, mc_threads=use_threads)
    fp8_sum = _measure_host_preset("fp8-e4m3-pack", items[:8], specs[:8], mc_threads=use_threads, iters_1c=2, iters_mc=3)
    summaries = [g64_sum, fp8_sum]

    gpu_live = _try_probe_live_gpu_3stage(cuda_info)
    gpu_cr = gpu_enc = gpu_dec = gpu_be = None
    if gpu_live is not None:
        gpu_cr, gpu_enc, gpu_dec, gpu_be = gpu_live
        summaries.append(
            PresetThroughputSummary(
                preset="kvserve-gpu-3stage",
                domain="device (CUDA+nvCOMP)",
                compression_ratio=gpu_cr,
                encode_1c_gbps=gpu_enc,
                decode_1c_gbps=gpu_dec,
                encode_mc_gbps=gpu_enc,
                decode_mc_gbps=gpu_dec,
                roundtrip_breakeven_gbps=gpu_be,
                restore_breakeven_gbps=round((1.0 - 1.0 / max(gpu_cr, 1.01)) * gpu_dec, 2),
            )
        )

    cr = g64_sum.compression_ratio
    enc_gbps = g64_sum.encode_mc_gbps
    dec_gbps = g64_sum.decode_mc_gbps
    be_rt = g64_sum.roundtrip_breakeven_gbps
    be_store = g64_sum.restore_breakeven_gbps

    has_gpu_fast = gpu_live is not None
    eff_gpu_cr = gpu_cr if gpu_cr is not None else 0.0
    eff_gpu_enc = gpu_enc if gpu_enc is not None else 0.0
    eff_gpu_dec = gpu_dec if gpu_dec is not None else 0.0

    ssd_bw = min(max(disk_r, 1.5), 14.0)
    tiers = [
        ("10G TCP Ethernet", 1.15, "roundtrip"),
        ("25G TCP Ethernet", 2.90, "roundtrip"),
        ("PCIe NVMe SSD (modeled)", ssd_bw, "decode_only"),
        ("100G RDMA (RoCEv2 / IB)", 11.80, "roundtrip"),
        ("200G RDMA (InfiniBand)", 23.50, "roundtrip"),
        ("400G RDMA (NDR InfiniBand)", 47.00, "roundtrip"),
    ]

    recs: list[TierRecommendation] = []
    for label, bw, mode in tiers:
        t_raw = 1.0 / bw
        if mode == "decode_only":
            t_host = (1.0 / (cr * bw)) + (1.0 / max(dec_gbps, 1e-6))
            sp_host = t_raw / t_host
            sp_gpu = (t_raw / ((1.0 / (eff_gpu_cr * bw)) + (1.0 / eff_gpu_dec))) if has_gpu_fast else 0.0
            if has_gpu_fast and sp_gpu > sp_host and sp_gpu > 1.05:
                codec, sp, verdict = "kvserve-gpu-3stage", sp_gpu, "ENABLE (Tier-Through GPU)"
            elif sp_host >= 1.05:
                codec, sp, verdict = "kvserve-cpu-int4-g64", sp_host, "ENABLE (Host SIMD Store)"
            else:
                codec, sp, verdict = "raw-passthrough", 1.00, "BYPASS (Raw Direct)"
        else:
            t_cpu = (1.0 / max(enc_gbps, 1e-6)) + (1.0 / (cr * bw)) + (1.0 / max(dec_gbps, 1e-6))
            sp_cpu = t_raw / t_cpu
            sp_gpu = (
                t_raw / ((1.0 / eff_gpu_enc) + (1.0 / (eff_gpu_cr * bw)) + (1.0 / eff_gpu_dec))
                if has_gpu_fast
                else 0.0
            )
            if has_gpu_fast and sp_gpu >= max(sp_cpu, 1.08):
                codec, sp, verdict = "kvserve-gpu-3stage", sp_gpu, "ENABLE (GPU Paged P/D)"
            elif sp_cpu >= 1.08:
                codec, sp, verdict = "kvserve-cpu-int4-g64", sp_cpu, "ENABLE (Host SIMD)"
            else:
                codec, sp, verdict = "raw-passthrough", 1.00, "BYPASS (Raw Direct > B*)"
        recs.append(
            TierRecommendation(
                tier=label,
                bandwidth_gbps=round(bw, 2),
                recommended_codec=codec,
                expected_net_speedup_x=round(sp, 2),
                verdict=verdict,
            )
        )

    elapsed = round(time.perf_counter() - t_start, 2)
    return DoctorReport(
        os_arch=f"{platform.system()} {platform.machine()}",
        cpu_cores=cores,
        threads_used=use_threads,
        active_cpu_isa=act_isa,
        supported_cpu_isas=isas,
        native_cpp_simd_loaded=(lib is not None),
        precompiled_simd=precompiled,
        cuda_available=bool(cuda_info["available"]),
        cuda_device=cuda_info["device_name"],
        cuda_nvcomp_available=bool(cuda_info.get("nvcomp", False)),
        dcu_hiplc_available=bool(dcu_info["available"]),
        dcu_device=dcu_info["device_name"],
        memcpy_gbps=memcpy_bw,
        disk_write_gbps=disk_w,
        disk_read_gbps=disk_r,
        host_int4_cr=g64_sum.compression_ratio,
        host_int4_1core_encode_gbps=g64_sum.encode_1c_gbps,
        host_int4_1core_decode_gbps=g64_sum.decode_1c_gbps,
        host_int4_encode_gbps=enc_gbps,
        host_int4_decode_gbps=dec_gbps,
        host_int4_breakeven_gbps=be_rt,
        host_int4_store_breakeven_gbps=be_store,
        gpu_3stage_cr=gpu_cr,
        gpu_3stage_encode_gbps=gpu_enc,
        gpu_3stage_decode_gbps=gpu_dec,
        gpu_3stage_breakeven_gbps=gpu_be,
        preset_summaries=summaries,
        recommendations=recs,
        elapsed_s=elapsed,
    )


def format_doctor_table(rep: DoctorReport) -> str:
    simd_mode = (
        "Precompiled Wheel Binary"
        if rep.precompiled_simd
        else ("C++17 Dev JIT" if rep.native_cpp_simd_loaded else "Python Fallback")
    )
    cuda_str = (
        f"READY ({rep.cuda_device}, nvCOMP={'yes' if rep.cuda_nvcomp_available else 'no'})"
        if rep.cuda_available
        else "Not detected (lazy-disabled)"
    )
    lines = [
        f"=== KVServe Hardware & Break-Even Diagnostic (`kvserve doctor`, {rep.elapsed_s:.2f}s) ===",
        f"Host Platform      : {rep.os_arch} ({rep.cpu_cores} logical cores, bench threads={rep.threads_used})",
        f"CPU SIMD Backend   : {simd_mode} [active={rep.active_cpu_isa}, supported={','.join(rep.supported_cpu_isas)}]",
        f"NVIDIA CUDA Fused  : {cuda_str}",
        f"Hygon DCU hipLC    : {'READY (' + str(rep.dcu_device) + ')' if rep.dcu_hiplc_available else 'Not detected (lazy-disabled)'}",
        f"Host Bandwidths    : Memcpy {rep.memcpy_gbps:.2f} GB/s | Buffered Read {rep.disk_read_gbps:.2f} GB/s | Buffered Write {rep.disk_write_gbps:.2f} GB/s",
        "",
        f"{'Preset':<23} {'Domain':<21} {'CR':>6} {'1C Enc/Dec (GB/s)':>19} {'MC Enc/Dec (GB/s)':>19} {'P/D B*':>9} {'Store B*':>10}",
        "-" * 113,
    ]
    for s in rep.preset_summaries:
        c1 = f"{s.encode_1c_gbps:>6.2f} / {s.decode_1c_gbps:<6.2f}"
        cm = f"{s.encode_mc_gbps:>6.2f} / {s.decode_mc_gbps:<6.2f}"
        lines.append(
            f"{s.preset:<23} {s.domain:<21} {s.compression_ratio:>5.2f}x {c1:>19} {cm:>19} "
            f"{s.roundtrip_breakeven_gbps:>7.2f}G {s.restore_breakeven_gbps:>8.2f}G"
        )
    lines.extend(
        [
            "",
            f"{'Interconnect / Storage Tier':<30} {'Link BW (GB/s)':>14} {'Recommended Preset':<22} {'Est. Speedup':>12} {'Decision':<28}",
            "-" * 113,
        ]
    )
    for r in rep.recommendations:
        lines.append(
            f"{r.tier:<30} {r.bandwidth_gbps:>14.2f} {r.recommended_codec:<22} "
            f"{r.expected_net_speedup_x:>11.2f}x {r.verdict:<28}"
        )
    return "\n".join(lines)


def doctor_to_dict(rep: DoctorReport) -> dict[str, Any]:
    return asdict(rep)
