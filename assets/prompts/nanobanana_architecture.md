# NanoBanana 3 Architecture Diagram Generation Specification (`KVServe` v0.3)

Use this specification with NanoBanana 3 (`4K`, pure white `#FFFFFF` canvas, `3.15:1` flat USENIX/OSDI `figure*` aspect ratio) to generate high-resolution press/slide variants matching `assets/architecture_4layer.svg`.

## Prompt (`nanobanana-3-pro`, 4K, 16:5 / 21:9 wide)

```text
Create a crisp, minimalist OSDI/SIGCOMM systems architecture diagram on a pure solid white background (#FFFFFF), using universal sans-serif typography (Arial), sharp 1px charcoal borders (#1F2937), rectangular modules with 1px corner radius (no drop shadows, no 3D gradients, no decorative icons, no top logos, no subtitle under the main title, straight orthogonal arrows only).

Organize horizontally-aligned 4 strata from top to bottom, with a left stratum header rail (width 18%) and main module workspace (width 82%):

Stratum 1 (Top, Slate tint #F7F8FB, header #E2E7F1): "Layer 1: Ultra-Thin Ecosystem Adapters"
Four equal white cards side-by-side:
- "vLLM KVConnector v1" (PR #61085 ChunkIO)
- "Mooncake P/D Engine" (RFC #6033 GPUDirect RDMA)
- "SGLang Disagg & HiCache" (PR #48590 & #39740)
- "Mooncake Store / LMCache" (DRAM / NVMe L3)

Stratum 2 (Split Data Plane): "Layer 2: Dual-Path Physical Contracts"
- Left half (Glacier steel tint #F4F8FC, header #C7DCF0, border #1E5573): "PagedKVCodecProvider (GPU Paged HBM <-> RDMA)" showing "In-place block_ids Gather/Scatter | 2-Bank Async Stream Overlap | Graph-Safe Scratchpads | Raw-Tail & L_PD Passthrough".
- Right half (Sage mint tint #F3FAF6, header #C8E4D4, border #1F6E4F): "HostCodecProvider (Contiguous DRAM <-> NVMe SSD)" showing "Zero-Alloc encode_into / 16-Slot decode_into_batch | 64B MCKVHDR1 Header + CRC32 | __mc_codec__/ & Alternatives".

Stratum 3 (Core Mechanism, muted crimson border #8C2D25, header tint #F8E2E0): "Layer 3: Stateless Unified Pipeline"
Left input descriptor card "StateSpec & HybridLayerRouter (paged_kv | contiguous_kv | linear_state S in R^(H x Dk x Dv))" feeding a clean left-to-right 3-stage pipeline connected by straight dark-crimson arrows:
- "[1] Transform" (Signed FWHT / DCT / Window-8 TokenDelta / None)
- "[2] Quantizer / LowRank" (MixHQ / G64-O1 INT4 / Standalone SVD (U,V) / FP8)
- "[3] Lossless Packer" (SIMD BitPack / nvCOMP ANS / Hygon hipLC)

Stratum 4 (Bottom, Warm ochre header #F2DFC0): "Layer 4: Lazy-Loaded Hardware Kernels"
Three white hardware cards:
- "NVIDIA CUDA & TileLang Fused" (84.1 / 88.9 GB/s on H200)
- "Hygon DCU ROCm / hipLC" (109.5 GB/s Hybrid Roundtrip, HIP Graph)
- "Host C++17 SIMD (0 libgomp)" (AVX-512 / AVX2 / ARM NEON, 26.3 GB/s)
```

## Design Guardrails (OSDI `systems-paper-figures` Compliance)
- **Canvas**: Pure `#FFFFFF` background; zero gray box fills behind text labels; zero cartoon pills.
- **Color Budget**: Muted crimson (`#8C2D25` / `#AE4149`) strictly reserved for the core stateless 3-stage pipeline and `Raw-Tail / L_PD` safety callouts.
- **Typography**: `Arial` bold for module headers, regular for sub-captions, zero orphan single-word line wraps.
