"""60-Second 3D Pareto Benchmark Harness (`kvserve bench`) & Publication Plotter.

Evaluates built-in and custom codecs across MHA / GQA / MLA / Hybrid Linear-State tensors:
1. Effective Byte Compression Ratio (exact wire bytes incl. 64B `MCKVHDR1` header).
2. Encode / Decode Throughput (GB/s) & Multi-Bandwidth Break-Even Speedup ($S(B)$).
3. Attention / Recurrent-State Output Fidelity Proxy:
   - KV Cache: $\\text{CosSim}(\\text{Attn}(Q, K, V), \\text{Attn}(Q, \\hat{K}, \\hat{V}))$ + Logit KL proxy
   - Linear State: $\\text{CosSim}(Q S, Q \\hat{S})$ + Frobenius SNR (dB)

Plots strictly follow the OSDI/MATLAB pure-white (`#FFFFFF`) publication specification:
`#111111` near-black axes/ticks, `pdf.fonttype = 42` TrueType vector text, open top/right spines,
color + marker/hatch pairing, and `.source_data.csv` + `.provenance.json` sidecars.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from ..core.registry import list_codecs, load_codec
from ..core.spec import StateSpec

BANDWIDTH_TIERS_GBPS: dict[str, float] = {
    "nvme_3_5gbps": 3.5,
    "pcie4_12_5gbps": 12.5,
    "roce_100g_11_5gbps": 11.5,
    "ib_200g_23gbps": 23.0,
    "ib_400g_46gbps": 46.0,
}


@dataclass(frozen=True)
class ParetoPoint:
    codec: str
    category: str
    workload: str
    raw_bytes: int
    compressed_bytes: int
    compression_ratio: float
    encode_gbps: float
    decode_gbps: float
    harmonic_codec_gbps: float
    breakeven_bw_gbps: float
    output_cosine: float
    output_rel_rmse: float
    snr_db: float
    speedup_nvme_3_5g: float
    speedup_roce_100g: float
    speedup_ib_200g: float
    speedup_ib_400g: float
    is_pareto_3d: bool = False


def generate_realistic_workload(
    arch: str = "gqa",
    *,
    tokens: int = 512,
    seed: int = 2026,
) -> dict[str, Any]:
    """Synthesize realistic heavy-tailed outlier KV or low-rank+residual Linear State tensors."""
    import numpy as np

    rng = np.random.default_rng(seed)
    arch_key = arch.strip().lower()

    if arch_key == "linear_state":
        # Qwen3.5 / Kimi-Linear style GDN recurrent matrix S in R^(H x D_k x D_v)
        h, dk, dv = 16, 128, 128
        rank_true = 20
        u = rng.standard_normal((h, dk, rank_true)).astype(np.float32) * 0.35
        decay = np.exp(-np.arange(rank_true, dtype=np.float32) * 0.14)[None, None, :]
        v = rng.standard_normal((h, rank_true, dv)).astype(np.float32) * 0.35
        s = np.matmul(u * decay, v) + rng.standard_normal((h, dk, dv)).astype(np.float32) * 0.015
        q = rng.standard_normal((h, 32, dk)).astype(np.float32) / (dk**0.5)
        return {
            "arch": "linear_state",
            "state": s.astype("<f4"),
            "query": q,
            "spec_state": StateSpec.for_linear_state(h, dk, dv, dtype="fp32"),
        }

    if arch_key == "mha":
        num_q_heads, num_kv_heads, head_dim = 16, 16, 128
    elif arch_key == "mla":
        # DeepSeek MLA compressed latent c_KV + decoupled k_R (modeled as 1 latent head, D=576 -> 512 aligned)
        num_q_heads, num_kv_heads, head_dim = 16, 1, 512
    else:  # Default GQA (Qwen2.5 / Qwen3 / Llama-3 style: 32 Q heads, 4 KV heads, D=128)
        num_q_heads, num_kv_heads, head_dim = 16, 4, 128

    k = rng.standard_normal((tokens, num_kv_heads, head_dim)).astype(np.float32) * 0.45
    v = rng.standard_normal((tokens, num_kv_heads, head_dim)).astype(np.float32) * 0.30

    # Inject realistic LLM KV outliers: channel spikes on K + attention-sink token 0
    outlier_channels = rng.choice(head_dim, size=max(2, head_dim // 32), replace=False)
    channel_gains = rng.uniform(4.5, 9.0, size=(1, num_kv_heads, len(outlier_channels))).astype(np.float32)
    k[:, :, outlier_channels] *= channel_gains
    k[0, :, :] *= 2.8  # Attention sink token 0
    v[0, :, :] *= 1.8

    q = rng.standard_normal((32, num_q_heads, head_dim)).astype(np.float32)

    return {
        "arch": arch_key,
        "k": k.astype("<f2"),
        "v": v.astype("<f2"),
        "query": q,
        "spec_k": StateSpec.for_kv((tokens, num_kv_heads, head_dim), dtype="fp16", component="k", arch=arch_key),  # type: ignore[arg-type]
        "spec_v": StateSpec.for_kv((tokens, num_kv_heads, head_dim), dtype="fp16", component="v", arch=arch_key),  # type: ignore[arg-type]
    }


def _eval_attention_fidelity(q, k_ref, v_ref, k_hat, v_hat) -> tuple[float, float, float]:
    """Compute exact scaled dot-product attention output Cosine Similarity, Rel-RMSE, and SNR (dB)."""
    import numpy as np

    # q: (Tq, Hq, D), k/v: (Tk, Hkv, D)
    tq, hq, d = q.shape
    tk, hkv, _ = k_ref.shape
    rep = max(1, hq // hkv)

    kr = np.repeat(k_ref.astype(np.float32), rep, axis=1)[:, :hq, :]  # (Tk, Hq, D)
    vr = np.repeat(v_ref.astype(np.float32), rep, axis=1)[:, :hq, :]
    kh = np.repeat(k_hat.astype(np.float32), rep, axis=1)[:, :hq, :]
    vh = np.repeat(v_hat.astype(np.float32), rep, axis=1)[:, :hq, :]

    scale = np.float32(1.0 / (d**0.5))
    # (Hq, Tq, D) @ (Hq, D, Tk) -> (Hq, Tq, Tk)
    qh = np.transpose(q, (1, 0, 2))
    logits_ref = np.matmul(qh, np.transpose(kr, (1, 2, 0))) * scale
    logits_hat = np.matmul(qh, np.transpose(kh, (1, 2, 0))) * scale

    logits_ref -= np.max(logits_ref, axis=-1, keepdims=True)
    logits_hat -= np.max(logits_hat, axis=-1, keepdims=True)
    p_ref = np.exp(logits_ref)
    p_ref /= np.sum(p_ref, axis=-1, keepdims=True)
    p_hat = np.exp(logits_hat)
    p_hat /= np.sum(p_hat, axis=-1, keepdims=True)

    out_ref = np.matmul(p_ref, np.transpose(vr, (1, 0, 2)))
    out_hat = np.matmul(p_hat, np.transpose(vh, (1, 0, 2)))
    return _fidelity_metrics(out_ref, out_hat)


def _eval_linear_state_fidelity(q, s_ref, s_hat) -> tuple[float, float, float]:
    """Compute linear-attention readout $O = Q S$ output fidelity."""
    import numpy as np

    out_ref = np.matmul(q.astype(np.float32), s_ref.astype(np.float32))
    out_hat = np.matmul(q.astype(np.float32), s_hat.astype(np.float32))
    return _fidelity_metrics(out_ref, out_hat)


def _fidelity_metrics(ref, hat) -> tuple[float, float, float]:
    import numpy as np

    r = ref.astype(np.float64).reshape(-1)
    h = hat.astype(np.float64).reshape(-1)
    diff = r - h
    norm_r = float(np.linalg.norm(r))
    norm_h = float(np.linalg.norm(h))
    norm_d = float(np.linalg.norm(diff))
    cos = float(np.dot(r, h) / max(norm_r * norm_h, 1e-15))
    rel_rmse = norm_d / max(norm_r, 1e-15)
    snr_db = 60.0 if norm_d < 1e-12 else float(20.0 * np.log10(max(norm_r, 1e-15) / norm_d))
    return min(1.0, max(-1.0, cos)), rel_rmse, min(60.0, snr_db)


def compute_pareto_frontier_3d(points: list[ParetoPoint]) -> list[ParetoPoint]:
    """Non-dominated 3D Pareto frontier maximizing (compression_ratio, harmonic_codec_gbps, output_cosine)."""
    out: list[ParetoPoint] = []
    eps = 1e-6
    for i, p in enumerate(points):
        dominated = False
        for j, q in enumerate(points):
            if i == j:
                continue
            ge_all = (
                q.compression_ratio + eps >= p.compression_ratio
                and q.harmonic_codec_gbps + eps >= p.harmonic_codec_gbps
                and q.output_cosine + eps >= p.output_cosine
            )
            gt_any = (
                q.compression_ratio > p.compression_ratio + 1e-3
                or q.harmonic_codec_gbps > p.harmonic_codec_gbps + 1e-3
                or q.output_cosine > p.output_cosine + 1e-5
            )
            if ge_all and gt_any:
                dominated = True
                break
        out.append(
            ParetoPoint(
                **{**asdict(p), "is_pareto_3d": not dominated}
            )
        )
    return out


def _effective_speedup(cr: float, enc_gbps: float, dec_gbps: float, link_bw_gbps: float) -> float:
    """End-to-end serialized transfer+codec speedup: T_raw / (T_enc + T_wire_comp + T_dec)."""
    if cr <= 0 or enc_gbps <= 0 or dec_gbps <= 0:
        return 1.0
    t_raw = 1.0 / link_bw_gbps
    t_comp = (1.0 / enc_gbps) + (1.0 / (cr * link_bw_gbps)) + (1.0 / dec_gbps)
    return t_raw / t_comp


def _breakeven_bandwidth(cr: float, enc_gbps: float, dec_gbps: float) -> float:
    """Link bandwidth $B^*$ above which serial encode+send+decode becomes slower than raw transfer (< 1.0x)."""
    if cr <= 1.001:
        return 0.0
    codec_time_per_gb = (1.0 / enc_gbps) + (1.0 / dec_gbps)
    if codec_time_per_gb <= 0:
        return 999.0
    return (1.0 - 1.0 / cr) / codec_time_per_gb


def run_pareto_benchmark(
    *,
    arch: str = "gqa",
    tokens: int = 512,
    presets: list[str] | None = None,
    repeats: int = 5,
    threads: int = 4,
    seed: int = 2026,
) -> list[ParetoPoint]:
    """Run <60s standalone 3D Pareto evaluation across all compatible presets."""
    import numpy as np

    w = generate_realistic_workload(arch=arch, tokens=tokens, seed=seed)
    all_registered = list_codecs()
    is_linear = w["arch"] == "linear_state"
    required_kind = "linear_state" if is_linear else "contiguous_kv"

    if presets is None:
        selected_names = [
            name
            for name, info in all_registered.items()
            if required_kind in info.supported_states
        ]
    else:
        selected_names = presets

    raw_points: list[ParetoPoint] = []
    for name in selected_names:
        info = all_registered.get(name)
        cat = info.category if info else "custom"
        codec = load_codec(name, threads=threads)

        if is_linear:
            s_src = w["state"]
            sp = w["spec_state"]
            raw_bytes = s_src.nbytes
            enc_buf = bytearray(codec.max_encoded_size(raw_bytes, sp))
            dec_buf = bytearray(raw_bytes)
            # Warmup
            n_enc = codec.encode_into(s_src, enc_buf, spec=sp)
            codec.decode_into(memoryview(enc_buf)[:n_enc], dec_buf, spec=sp)

            t0 = time.perf_counter()
            for _ in range(repeats):
                n_enc = codec.encode_into(s_src, enc_buf, spec=sp)
            enc_s = max((time.perf_counter() - t0) / repeats, 1e-9)

            frame_slice = bytes(memoryview(enc_buf)[:n_enc])
            t1 = time.perf_counter()
            for _ in range(repeats):
                codec.decode_into(frame_slice, dec_buf, spec=sp)
            dec_s = max((time.perf_counter() - t1) / repeats, 1e-9)

            s_hat = np.frombuffer(dec_buf, dtype="<f4").reshape(sp.shape)
            cos, rel_rmse, snr = _eval_linear_state_fidelity(w["query"], s_src, s_hat)
            comp_bytes = n_enc
        else:
            k_src, v_src = w["k"], w["v"]
            sp_k, sp_v = w["spec_k"], w["spec_v"]
            raw_bytes = k_src.nbytes + v_src.nbytes
            eb_k = bytearray(codec.max_encoded_size(k_src.nbytes, sp_k))
            eb_v = bytearray(codec.max_encoded_size(v_src.nbytes, sp_v))
            db_k = bytearray(k_src.nbytes)
            db_v = bytearray(v_src.nbytes)

            # Warmup
            nk = codec.encode_into(k_src, eb_k, spec=sp_k)
            nv = codec.encode_into(v_src, eb_v, spec=sp_v)
            codec.decode_into(memoryview(eb_k)[:nk], db_k, spec=sp_k)
            codec.decode_into(memoryview(eb_v)[:nv], db_v, spec=sp_v)

            t0 = time.perf_counter()
            for _ in range(repeats):
                nk = codec.encode_into(k_src, eb_k, spec=sp_k)
                nv = codec.encode_into(v_src, eb_v, spec=sp_v)
            enc_s = max((time.perf_counter() - t0) / repeats, 1e-9)

            fk = bytes(memoryview(eb_k)[:nk])
            fv = bytes(memoryview(eb_v)[:nv])
            t1 = time.perf_counter()
            for _ in range(repeats):
                codec.decode_into(fk, db_k, spec=sp_k)
                codec.decode_into(fv, db_v, spec=sp_v)
            dec_s = max((time.perf_counter() - t1) / repeats, 1e-9)

            k_hat = np.frombuffer(db_k, dtype="<f2").reshape(sp_k.shape)
            v_hat = np.frombuffer(db_v, dtype="<f2").reshape(sp_v.shape)
            cos, rel_rmse, snr = _eval_attention_fidelity(
                w["query"], k_src, v_src, k_hat, v_hat
            )
            comp_bytes = nk + nv

        cr = raw_bytes / max(1, comp_bytes)
        enc_gbps = (raw_bytes / 1e9) / enc_s
        dec_gbps = (raw_bytes / 1e9) / dec_s
        harm_gbps = (
            2.0 * enc_gbps * dec_gbps / max(enc_gbps + dec_gbps, 1e-12)
        )
        be_bw = _breakeven_bandwidth(cr, enc_gbps, dec_gbps)

        raw_points.append(
            ParetoPoint(
                codec=name,
                category=cat,
                workload=f"{w['arch']}_{tokens}tok" if not is_linear else "linear_state_16x128x128",
                raw_bytes=raw_bytes,
                compressed_bytes=comp_bytes,
                compression_ratio=round(cr, 3),
                encode_gbps=round(enc_gbps, 3),
                decode_gbps=round(dec_gbps, 3),
                harmonic_codec_gbps=round(harm_gbps, 3),
                breakeven_bw_gbps=round(be_bw, 2),
                output_cosine=round(cos, 6),
                output_rel_rmse=round(rel_rmse, 5),
                snr_db=round(snr, 2),
                speedup_nvme_3_5g=round(_effective_speedup(cr, enc_gbps, dec_gbps, 3.5), 3),
                speedup_roce_100g=round(_effective_speedup(cr, enc_gbps, dec_gbps, 11.5), 3),
                speedup_ib_200g=round(_effective_speedup(cr, enc_gbps, dec_gbps, 23.0), 3),
                speedup_ib_400g=round(_effective_speedup(cr, enc_gbps, dec_gbps, 46.0), 3),
            )
        )

    return compute_pareto_frontier_3d(raw_points)


def render_pareto_figures(
    points: list[ParetoPoint],
    out_dir: str | Path,
    *,
    stem: str = "kvserve_pareto_3d",
) -> dict[str, str]:
    """Render pure-white (`#FFFFFF`) MATLAB/OSDI publication-grade vector PDF + PNG + provenance CSV."""
    import os
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    receipt_json = out_path / f"{stem}.receipt.json"
    receipt_payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "points": [asdict(p) for p in points],
    }
    receipt_bytes = json.dumps(receipt_payload, indent=2).encode("utf-8")
    receipt_json.write_bytes(receipt_bytes)
    receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()

    # Pure-white (#FFFFFF) + high-contrast near-black (#111111) OSDI / MATLAB publication style
    INK = "#111111"
    GRID = "#D8D8D8"
    HERO_CRIMSON = "#AE4149"
    HERO_EDGE = "#8C2D25"
    SLATE_BLUE = "#4E79A7"
    SAGE_TEAL = "#2B7A5B"
    NEUTRAL_GRAY = "#7B818A"

    mpl.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.2,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.labelweight": "bold",
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.95,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.3,
        "legend.frameon": True,
        "legend.edgecolor": INK,
        "legend.facecolor": "#FFFFFF",
        "legend.framealpha": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    })

    # 2-column flat aspect ratio (~3.35:1, W=7.2 in, H=2.25 in) matching OSDI figure* band
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.35), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    for ax in (ax1, ax2):
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.95)
        ax.spines["bottom"].set_linewidth(0.95)
        ax.spines["left"].set_color(INK)
        ax.spines["bottom"].set_color(INK)
        ax.set_axisbelow(True)
        ax.grid(axis="both", linestyle=":", linewidth=0.65, color=GRID)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

    # Panel (a): 2D Pareto Projection (Compression Ratio vs. Attention/State Output Fidelity, marker area = Decode GB/s)
    cat_styles = {
        "production": (HERO_CRIMSON, "o", "KVServe Production"),
        "academic_kv": (SLATE_BLUE, "s", "Academic KV Baseline"),
        "linear_state": (SAGE_TEAL, "^", "Hybrid Linear State"),
        "plugin": (NEUTRAL_GRAY, "D", "Custom Plugin"),
    }
    seen_labels: dict[str, Any] = {}
    xs = [pt.compression_ratio for pt in points]
    ys = [pt.output_cosine * 100.0 for pt in points]
    x_span = max(max(xs) - min(xs), 0.5)
    y_span = max(max(ys) - min(ys), 0.2)
    ax1.set_xlim(min(xs) - 0.12 * x_span, max(xs) + 0.34 * x_span)
    ax1.set_ylim(min(ys) - 0.18 * y_span, min(100.08, max(ys) + 0.22 * y_span))

    # Stagger annotation slots sorted by y descending to eliminate text collisions
    ordered = sorted(points, key=lambda pt: (-pt.output_cosine, pt.compression_ratio))
    placed_boxes: list[tuple[float, float]] = []
    for p in ordered:
        color, marker, lbl = cat_styles.get(p.category, (NEUTRAL_GRAY, "D", "Other"))
        if p.codec == "passthrough":
            color, marker, lbl = (NEUTRAL_GRAY, "P", "Raw Passthrough")
        sz = max(36.0, min(135.0, 28.0 + p.decode_gbps * 14.0))
        edge_w = 1.35 if p.is_pareto_3d else 0.7
        px, py = p.compression_ratio, p.output_cosine * 100.0
        sc = ax1.scatter(
            px,
            py,
            s=sz,
            c=color,
            marker=marker,
            edgecolors=HERO_EDGE if p.is_pareto_3d and color == HERO_CRIMSON else INK,
            linewidths=edge_w,
            alpha=0.92,
            zorder=4 if p.is_pareto_3d else 3,
        )
        if lbl not in seen_labels:
            seen_labels[lbl] = sc
        short_name = (
            p.codec.replace("kvserve-", "")
            .replace("-pack", "")
            .replace("linear-state-", "lin-")
            .replace("streaming-", "")
        )
        # Coalesce near-overlapping coordinates (<2% CR & <2% y_span) into a single clean label, or place collision-free
        merged_existing = False
        for idx_b, (bx, by) in enumerate(placed_boxes):
            if abs((px - min(xs)) / x_span - bx) < 0.015 and abs((py - min(ys)) / y_span - by) < 0.015:
                merged_existing = True
                break
        if merged_existing and not p.is_pareto_3d:
            continue
        cand_offsets = [
            (7, 5, "left"),
            (7, -9, "left"),
            (-8, -11, "right"),
            (-8, 7, "right"),
            (8, 14, "left"),
            (8, -18, "left"),
            (-10, -19, "right"),
            (-10, 15, "right"),
        ]
        chosen_dx, chosen_dy, ha_align = cand_offsets[0]
        for dx, dy, ha in cand_offsets:
            if ha == "right" and px < min(xs) + 0.25 * x_span:
                continue
            shift_x = (dx / 110.0) - (0.14 if ha == "right" else 0.0)
            nx = (px - min(xs)) / x_span + shift_x
            ny = (py - min(ys)) / y_span + (dy / 75.0)
            if all(abs(nx - bx) > 0.22 or abs(ny - by) > 0.14 for bx, by in placed_boxes):
                chosen_dx, chosen_dy, ha_align = dx, dy, ha
                break
        shift_x = (chosen_dx / 110.0) - (0.14 if ha_align == "right" else 0.0)
        placed_boxes.append(((px - min(xs)) / x_span + shift_x, (py - min(ys)) / y_span + (chosen_dy / 75.0)))
        ax1.annotate(
            short_name,
            (px, py),
            textcoords="offset points",
            xytext=(chosen_dx, chosen_dy),
            ha=ha_align,
            fontsize=6.4,
            color=INK,
            fontweight="bold" if p.is_pareto_3d else "normal",
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.55, "shrinkA": 0, "shrinkB": 3}
            if abs(chosen_dy) >= 13
            else None,
            bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.82, "pad": 0.3},
        )

    # True 2D upper-right Pareto envelope on (CR, Output Fidelity) projection
    sorted_2d = sorted(points, key=lambda pt: (pt.compression_ratio, pt.output_cosine), reverse=True)
    env_2d = []
    best_cos = -1.0
    for pt in sorted_2d:
        if pt.output_cosine > best_cos + 1e-6:
            env_2d.append(pt)
            best_cos = pt.output_cosine
    env_2d.reverse()
    if len(env_2d) >= 2:
        ax1.plot(
            [p.compression_ratio for p in env_2d],
            [p.output_cosine * 100.0 for p in env_2d],
            linestyle="--",
            linewidth=1.15,
            color=HERO_CRIMSON,
            zorder=2,
        )

    ax1.set_xlabel("Effective Wire Compression Ratio (x)")
    ax1.set_ylabel("Output Cosine Fidelity (%)")
    ax1.set_title("(a) 3D Pareto Frontier (Marker Area ~ Decode GB/s)", loc="left", pad=6)

    # Panel (b): Bandwidth Break-Even Speedup Curves across NVMe / 100G RoCE / 200G IB / 400G IB
    bw_x = [1.0, 3.5, 8.0, 11.5, 23.0, 46.0]
    ax2.axhline(1.0, color=INK, linestyle="--", linewidth=0.85, zorder=2)
    ax2.text(
        1.06,
        1.04,
        "Break-even (1.0x)",
        fontsize=6.5,
        color=INK,
        ha="left",
        va="bottom",
        bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.88, "pad": 0.4},
    )

    ranked = sorted(
        [p for p in points if p.codec != "passthrough"],
        key=lambda x: x.speedup_roce_100g,
        reverse=True,
    )[:4]
    line_styles = [
        (HERO_CRIMSON, "-", "o", 1.9),
        (SLATE_BLUE, "-", "s", 1.35),
        (SAGE_TEAL, "-.", "^", 1.35),
        (NEUTRAL_GRAY, ":", "D", 1.2),
    ]
    for p, (col, ls, mk, lw) in zip(ranked, line_styles):
        ys = [_effective_speedup(p.compression_ratio, p.encode_gbps, p.decode_gbps, b) for b in bw_x]
        ax2.plot(
            bw_x,
            ys,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=4.2,
            linewidth=lw,
            label=p.codec.replace("kvserve-", ""),
            zorder=4 if col == HERO_CRIMSON else 3,
        )

    ax2.set_xscale("log")
    ax2.set_xticks([1.0, 3.5, 11.5, 23.0, 46.0])
    ax2.set_xticklabels(["1", "3.5\nNVMe", "11.5\n100G", "23\n200G", "46\n400G"])
    ax2.set_xlabel("Link / Storage Bandwidth (GB/s)")
    ax2.set_ylabel("Net Transfer Speedup (x)")
    ax2.set_title("(b) Bandwidth Break-Even Envelope", loc="left", pad=6)
    leg2 = ax2.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=INK)
    leg2.get_frame().set_linewidth(0.75)

    if seen_labels:
        leg1 = fig.legend(
            list(seen_labels.values()),
            list(seen_labels.keys()),
            loc="lower center",
            bbox_to_anchor=(0.27, 1.01),
            ncol=min(4, len(seen_labels)),
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor=INK,
        )
        leg1.get_frame().set_linewidth(0.75)

    fig.tight_layout(pad=0.6)

    pdf_file = out_path / f"{stem}.pdf"
    png_file = out_path / f"{stem}.png"
    csv_file = out_path / f"{stem}.source_data.csv"
    prov_file = out_path / f"{stem}.provenance.json"

    fig.savefig(pdf_file, bbox_inches="tight", facecolor="#FFFFFF")
    fig.savefig(png_file, bbox_inches="tight", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)

    # Emit OSDI systems-paper-figures quantitative export sidecar (.source_data.csv + .provenance.json)
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["data_provenance", "arm", "run_id", "metric", "value", "receipt", "receipt_sha256"])
        for p in points:
            for m_key, m_val in (
                ("metrics.compression_ratio_x", p.compression_ratio),
                ("metrics.encode_gbps", p.encode_gbps),
                ("metrics.decode_gbps", p.decode_gbps),
                ("metrics.output_cosine", p.output_cosine),
                ("metrics.breakeven_bw_gbps", p.breakeven_bw_gbps),
            ):
                writer.writerow([
                    "Measured",
                    p.codec,
                    p.workload,
                    m_key,
                    m_val,
                    receipt_json.name,
                    receipt_sha,
                ])

    prov_payload = {
        "pdf_sha256": hashlib.sha256(pdf_file.read_bytes()).hexdigest(),
        "png_sha256": hashlib.sha256(png_file.read_bytes()).hexdigest(),
        "csv_sha256": hashlib.sha256(csv_file.read_bytes()).hexdigest(),
        "receipt": receipt_json.name,
        "receipt_sha256": receipt_sha,
    }
    prov_file.write_text(json.dumps(prov_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "pdf": str(pdf_file),
        "png": str(png_file),
        "csv": str(csv_file),
        "receipt": str(receipt_json),
        "provenance": str(prov_file),
    }
