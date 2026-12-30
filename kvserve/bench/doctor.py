"""15-Second Local Hardware & Break-Even Diagnostic Tool (`kvserve doctor`).

Probes host CPU SIMD ISAs, CUDA/ROCm/Hygon DCU backends, local disk sequential I/O,
and live C++17 SIMD `kvserve-cpu-int4-g64` encode/decode throughput to recommend
optimal codecs per interconnect/storage bandwidth tier.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import platform
import tempfile
import time
from typing import Any

from ..backends.cpu_simd import default_isa, load_cpu_simd_lib, supported_isas
from ..backends.cuda_fused import probe_cuda_backend
from ..backends.dcu_hiplc import probe_dcu_hiplc_backend
from ..core.spec import StateSpec
from ..providers.host import HostCodecProvider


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
    active_cpu_isa: str
    supported_cpu_isas: list[str]
    native_cpp_simd_loaded: bool
    cuda_available: bool
    cuda_device: str | None
    dcu_hiplc_available: bool
    dcu_device: str | None
    disk_write_gbps: float
    disk_read_gbps: float
    host_int4_cr: float
    host_int4_encode_gbps: float
    host_int4_decode_gbps: float
    host_int4_breakeven_gbps: float
    recommendations: list[TierRecommendation]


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


def run_doctor(*, threads: int = 4) -> DoctorReport:
    import numpy as np

    cores = os.cpu_count() or 1
    use_threads = min(cores, max(1, threads))
    lib = load_cpu_simd_lib(required=False)
    isas = supported_isas()
    act_isa = default_isa()

    cuda_info = probe_cuda_backend()
    dcu_info = probe_dcu_hiplc_backend()
    disk_w, disk_r = _probe_disk_bw_gbps(payload_mb=16)

    # Measure 16-slot host INT4 G64-O1 encode & batch decode (4 MiB wave, realistic GQA KV)
    rng = np.random.default_rng(7)
    spec = StateSpec.for_kv((128, 4, 128), dtype="fp16", component="k")
    items = [(rng.standard_normal((128, 4, 128)) * 0.5).astype("<f2") for _ in range(16)]
    prov = HostCodecProvider("kvserve-cpu-int4-g64", threads=use_threads)

    # Warmup
    frames = prov.encode_batch(items, specs=[spec] * 16)
    dsts = [bytearray(it.nbytes) for it in items]
    prov.decode_into_batch(frames, dsts, specs=[spec] * 16)

    raw_wave_bytes = sum(it.nbytes for it in items)
    comp_wave_bytes = sum(len(fr) for fr in frames)
    cr = raw_wave_bytes / max(1, comp_wave_bytes)

    iters = 8
    t0 = time.perf_counter()
    for _ in range(iters):
        frames = prov.encode_batch(items, specs=[spec] * 16)
    enc_s = max((time.perf_counter() - t0) / iters, 1e-9)

    t1 = time.perf_counter()
    for _ in range(iters):
        prov.decode_into_batch(frames, dsts, specs=[spec] * 16)
    dec_s = max((time.perf_counter() - t1) / iters, 1e-9)

    enc_gbps = (raw_wave_bytes / 1e9) / enc_s
    dec_gbps = (raw_wave_bytes / 1e9) / dec_s
    be_bw = (1.0 - 1.0 / cr) / ((1.0 / enc_gbps) + (1.0 / dec_gbps))

    has_gpu_fast = bool(cuda_info["available"] or dcu_info["available"])
    tiers = [
        ("Local NVMe SSD (Cold Restore)", min(max(disk_r, 1.5), 7.0), "decode_only"),
        ("PCIe Gen4 / TCP Store (25-50G)", 5.0, "roundtrip"),
        ("100G RoCE / IB RDMA", 11.5, "roundtrip"),
        ("200G InfiniBand RDMA", 23.0, "roundtrip"),
        ("400G NDR InfiniBand / NVLink", 46.0, "roundtrip"),
    ]
    recs: list[TierRecommendation] = []
    for label, bw, mode in tiers:
        if mode == "decode_only":
            # Store cold restore: encode was amortized offline; online latency pays SSD read + decode!
            t_raw = 1.0 / bw
            t_host = (1.0 / (cr * bw)) + (1.0 / dec_gbps)
            sp = t_raw / t_host
            codec = "kvserve-gpu-3stage" if has_gpu_fast else "kvserve-cpu-int4-g64"
            verdict = "ENABLE (Strong Win)" if sp >= 1.25 else ("ENABLE" if sp > 1.02 else "BYPASS (Raw)")
        else:
            if has_gpu_fast:
                # Reference verified GPU fused kernel ~84/89 GB/s, CR=5.2x
                t_raw = 1.0 / bw
                t_gpu = (1.0 / 84.0) + (1.0 / (5.2 * bw)) + (1.0 / 89.0)
                sp = t_raw / t_gpu
                codec = "kvserve-gpu-3stage" if sp >= 1.08 else "fp8-e4m3-pack"
                verdict = "ENABLE (GPU Paged)" if sp >= 1.08 else "CAUTION (Near Break-Even)"
            else:
                t_raw = 1.0 / bw
                t_cpu = (1.0 / enc_gbps) + (1.0 / (cr * bw)) + (1.0 / dec_gbps)
                sp = t_raw / t_cpu
                if sp >= 1.10:
                    codec = "kvserve-cpu-int4-g64"
                    verdict = "ENABLE (Host SIMD)"
                else:
                    codec = "passthrough"
                    verdict = "BYPASS (Avoid Negative Opt)"
        recs.append(
            TierRecommendation(
                tier=label,
                bandwidth_gbps=round(bw, 2),
                recommended_codec=codec,
                expected_net_speedup_x=round(sp, 2),
                verdict=verdict,
            )
        )

    return DoctorReport(
        os_arch=f"{platform.system()} {platform.machine()}",
        cpu_cores=cores,
        active_cpu_isa=act_isa,
        supported_cpu_isas=isas,
        native_cpp_simd_loaded=(lib is not None),
        cuda_available=bool(cuda_info["available"]),
        cuda_device=cuda_info["device_name"],
        dcu_hiplc_available=bool(dcu_info["available"]),
        dcu_device=dcu_info["device_name"],
        disk_write_gbps=disk_w,
        disk_read_gbps=disk_r,
        host_int4_cr=round(cr, 2),
        host_int4_encode_gbps=round(enc_gbps, 2),
        host_int4_decode_gbps=round(dec_gbps, 2),
        host_int4_breakeven_gbps=round(be_bw, 2),
        recommendations=recs,
    )


def format_doctor_table(rep: DoctorReport) -> str:
    lines = [
        "=== KVServe Hardware & Break-Even Diagnostic (`kvserve doctor`) ===",
        f"Host Platform      : {rep.os_arch} ({rep.cpu_cores} logical cores)",
        f"CPU SIMD Backend   : {'C++17 Native' if rep.native_cpp_simd_loaded else 'Python Fallback'} "
        f"[active={rep.active_cpu_isa}, supported={','.join(rep.supported_cpu_isas)}, libgomp=0]",
        f"NVIDIA CUDA Fused  : {'READY (' + str(rep.cuda_device) + ')' if rep.cuda_available else 'Not detected (lazy-disabled)'}",
        f"Hygon DCU hipLC    : {'READY (' + str(rep.dcu_device) + ')' if rep.dcu_hiplc_available else 'Not detected (lazy-disabled)'}",
        f"Local Disk Probe   : Read {rep.disk_read_gbps:.2f} GB/s | Write {rep.disk_write_gbps:.2f} GB/s",
        f"Host G64-O1 INT4   : {rep.host_int4_cr:.2f}x CR | Encode {rep.host_int4_encode_gbps:.2f} GB/s | "
        f"16-Slot Decode {rep.host_int4_decode_gbps:.2f} GB/s | Serial Break-Even B* = {rep.host_int4_breakeven_gbps:.2f} GB/s",
        "",
        f"{'Interconnect / Storage Tier':<33} {'BW (GB/s)':>10} {'Recommended Preset':<22} {'Net Speedup':>12} {'Policy Verdict':<26}",
        "-" * 107,
    ]
    for r in rep.recommendations:
        lines.append(
            f"{r.tier:<33} {r.bandwidth_gbps:>10.2f} {r.recommended_codec:<22} "
            f"{r.expected_net_speedup_x:>11.2f}x {r.verdict:<26}"
        )
    return "\n".join(lines)


def doctor_to_dict(rep: DoctorReport) -> dict[str, Any]:
    return asdict(rep)
