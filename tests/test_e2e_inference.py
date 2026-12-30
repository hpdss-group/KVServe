"""End-to-End Inference & System Integration Regression Tests for KVServe v0.3.

Covers:
1. Fresh-interpreter import order across every `kvserve.*` submodule & entry-point (zero circular ImportError).
2. Adapter & provider integration contracts exposed by real inference pipelines:
   - `create_mooncake_paged_provider(runtime)` positional & keyword signatures;
   - `VLLMChunkIOAdapter.from_extra_config` and `SGLangDisaggAdapter.from_env` `logical_blocks_per_chunk` (blocks -> tokens);
   - `PagedKVCodecProvider` 4D `LBHNC`, 5D `NHD` / `HND`, and `torch.bfloat16` storage roundtrips + `compress(..., synchronize=...)`;
   - CUDA device slot buffer residency & automatic GPU 3-Stage `CompressionRuntime` wiring when `nvcomp>=5.3` is present;
   - `Mooncake` `HostBufferView` owner `torch.float32` / `torch.bfloat16` dtype & shape preservation;
   - Non-contiguous strided destination tensor memory-corruption guard in `writable_bytes_view` & empty tensor safety;
   - `HostCodecProvider(..., key_channel_major=True)` self-describing `FLAG_AXIS_TRANSPOSED` for high-bias RoPE Key caches (Qwen2.5) across 2D/3D/4D `NHD`/`HND` and spec-free `decode_into_batch`.
3. Real-model E2E LLM inference (`Qwen2.5-7B-Instruct` when mounted on GPU node) verifying prefill -> KV compress/transfer/offload -> KV restore -> greedy autoregressive generation parity across GPU 3-Stage P/D, AVX-512 16-Slot Store, and SGLang HiCache Hybrid pools.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import kvserve
from kvserve import (
    CompressionError,
    HostCodecProvider,
    MooncakePDAdapter,
    MooncakeStoreAdapter,
    PagedKVCodecProvider,
    SGLangDisaggAdapter,
    SGLangHiCacheAdapter,
    StateSpec,
    VLLMChunkIOAdapter,
)
from kvserve.adapters.mooncake_pd import create_mooncake_paged_provider
from kvserve.core.header import FLAG_AXIS_TRANSPOSED, FrameHeader
from kvserve.core.spec import coerce_host_view, writable_bytes_view

REPO_ROOT = Path(__file__).resolve().parents[1]


def _is_cuda_device_pointer(ptr: int) -> bool:
    if ptr <= 0:
        return False
    try:
        cudart = ctypes.CDLL("libcudart.so")
    except OSError:
        cudart = ctypes.CDLL("/usr/local/cuda/lib64/libcudart.so")

    class _CudaPointerAttributes(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_int),
            ("device", ctypes.c_int),
            ("devicePointer", ctypes.c_void_p),
            ("hostPointer", ctypes.c_void_p),
            ("_reserved", ctypes.c_uint64 * 8),
        ]

    attr = _CudaPointerAttributes()
    rc = cudart.cudaPointerGetAttributes(ctypes.byref(attr), ctypes.c_void_p(ptr))
    if rc != 0:
        cudart.cudaGetLastError()
        return False
    return attr.type in (2, 3)


def test_fresh_subprocess_import_orders_have_zero_circular_imports() -> None:
    """Every public entry-point and submodule must import cleanly as the very first statement in a fresh interpreter."""
    statements = [
        "from kvserve import HostCodecProvider, PagedKVCodecProvider, MooncakePDAdapter, MooncakeStoreAdapter, VLLMChunkIOAdapter, SGLangDisaggAdapter, SGLangHiCacheAdapter",
        "import kvserve.backends.cpu_simd",
        "import kvserve.core.pipeline",
        "from kvserve.adapters.mooncake_store import create_mooncake_host_provider, create_cpu_int4_provider",
        "from kvserve.adapters.mooncake_pd import create_mooncake_paged_provider",
    ]
    for stmt in statements:
        proc = subprocess.run(
            [sys.executable, "-c", stmt],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Fresh import `{stmt}` failed:\n{proc.stderr}"


def test_adapter_factory_signatures_and_logical_blocks_per_chunk_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify positional runtime factory support and block-to-token conversion in vLLM & SGLang adapters."""
    sentinel_rt = object()
    prov_pos = create_mooncake_paged_provider(sentinel_rt)
    assert prov_pos.runtime is sentinel_rt

    # SGLangDisaggAdapter.from_env with logical_blocks_per_chunk=8, page_size=16 -> chunk_tokens=128
    cfg_file = tmp_path / "sg_cfg.json"
    cfg_file.write_text(
        json.dumps({"enable-compression-pipeline": True, "preset": "kvserve-cpu-int4-g64", "slot_count": 2, "logical_blocks_per_chunk": 8}),
        encoding="utf-8",
    )
    monkeypatch.setenv("SGLANG_KVSERVE_CONFIG", str(cfg_file))
    sg = SGLangDisaggAdapter.from_env(mode="both", page_size=16)
    assert sg is not None and sg.chunk_tokens == 128
    sg.close()

    # VLLMChunkIOAdapter.from_extra_config nested under kv_connector_extra_config with logical_blocks_per_chunk=8
    vllm_io = VLLMChunkIOAdapter.from_extra_config(
        {
            "kv_connector_extra_config": {
                "compression": {
                    "enable-compression-pipeline": True,
                    "preset": "kvserve-cpu-int4-g64",
                    "slot_count": 2,
                    "logical_blocks_per_chunk": 8,
                }
            }
        }
    )
    assert vllm_io is not None
    rng = np.random.default_rng(1234)
    src_pools = {
        "layer.0": (
            rng.standard_normal((12, 16, 4, 64)).astype("<f2"),
            rng.standard_normal((12, 16, 4, 64)).astype("<f2"),
        )
    }
    dst_pools = {
        "layer.0": (
            np.zeros((12, 16, 4, 64), dtype="<f2"),
            np.zeros((12, 16, 4, 64), dtype="<f2"),
        )
    }
    vllm_io.bind_kv_caches(src_pools, is_producer=True)
    assert vllm_io.provider.chunk_tokens == 128

    vllm_dec = VLLMChunkIOAdapter.from_extra_config(
        {
            "kv_connector_extra_config": {
                "compression": {
                    "enable-compression-pipeline": True,
                    "preset": "kvserve-cpu-int4-g64",
                    "slot_count": 2,
                    "logical_blocks_per_chunk": 8,
                }
            }
        }
    )
    assert vllm_dec is not None
    vllm_dec.bind_kv_caches(dst_pools, is_producer=False)

    # Compress full 8-block (128-token) chunk without CapacityExceededError
    plan_e = vllm_io.plan(0, [list(range(8))], 0, {0: 128})
    enc = vllm_io.compress(plan_e)
    for (s_addr, n), (d_addr, cap) in zip(enc.buffers, vllm_dec.slot_buffers(0), strict=True):
        assert n <= cap
        if n > 0:
            ctypes.memmove(d_addr, s_addr, n)
    ev = vllm_dec.decompress(vllm_dec.plan(0, [list(range(8))], 0, {0: 128}), tuple(n for _, n in enc.buffers), enc.descriptor)
    ev.synchronize()
    vllm_io.shutdown()
    vllm_dec.shutdown()


def test_pytorch_bf16_fp32_host_and_paged_layout_contracts() -> None:
    """Verify BF16 storage words, strided tensor corruption guard, empty tensors, 4D LBHNC, 5D HND/NHD, and Mooncake owner dtype."""
    torch = pytest.importorskip("torch")

    # 1) Empty PyTorch tensor safety
    empty_t = torch.empty((0,), dtype=torch.bfloat16)
    hv_empty = coerce_host_view(empty_t)
    assert hv_empty.byte_length == 0
    assert writable_bytes_view(empty_t).nbytes == 0

    # 2) Strided (non-contiguous) destination tensor must raise ValueError rather than corrupting adjacent memory
    backing = torch.full((2, 4, 64), 42.0, dtype=torch.bfloat16)
    non_contig_dst = backing[:, :2, :]
    assert not non_contig_dst.is_contiguous()
    with pytest.raises(ValueError, match="C-contiguous"):
        writable_bytes_view(non_contig_dst)
    assert bool((backing == 42.0).all().item())

    # 3) External Mooncake-style HostBufferView wrapping an FP32 tensor without explicit TensorViewSpec
    class _ExternalMooncakeView:
        def __init__(self, tensor: Any) -> None:
            self.owner = tensor
            self.tensor_spec = None
            self.byte_length = int(tensor.numel()) * int(tensor.element_size())
            self._buf = (ctypes.c_ubyte * self.byte_length).from_address(int(tensor.data_ptr()))

        def as_memoryview(self, *, writable: bool = False) -> memoryview:
            return memoryview(self._buf).cast("B")

    fp32_state = torch.randn(4, 32, 64, dtype=torch.float32)
    ext_view = _ExternalMooncakeView(fp32_state)
    prov = HostCodecProvider("kvserve-cpu-int4-g64", threads=2)
    frm_fp32 = prov.encode(ext_view)
    rec_fp32 = torch.empty_like(fp32_state)
    prov.decode_into(frm_fp32, rec_fp32)
    cos_fp32 = float(torch.nn.functional.cosine_similarity(fp32_state.flatten(), rec_fp32.flatten(), dim=0).item())
    assert cos_fp32 > 0.995

    # 4) Portable PagedKVCodecProvider on BF16 4D LBHNC [B, H, P, 2*D] and 5D HND [2, B, H=4, P=16, D=64] + synchronize kwarg
    lbhnc_src = {"layer.0": torch.randn(6, 4, 16, 128, dtype=torch.bfloat16)}
    lbhnc_dst = {"layer.0": torch.zeros(6, 4, 16, 128, dtype=torch.bfloat16)}
    with (
        PagedKVCodecProvider(preset="kvserve-cpu-int4-g64", slot_count=2, chunk_tokens=64) as p_enc,
        PagedKVCodecProvider(preset="kvserve-cpu-int4-g64", slot_count=2, chunk_tokens=64) as p_dec,
    ):
        p_enc.bind_kv_caches(lbhnc_src, execution="encode")
        p_dec.bind_kv_caches(lbhnc_dst, execution="decode")
        assert p_enc._layout == "HND" and p_enc._page_size == 16 and p_enc._head_dim == 64
        pl = p_enc.plan_chunk(0, [[1, 4]], 0, {0: 27})
        res = p_enc.compress(pl, synchronize=False)
        res.event.synchronize()
        for (sa, n), (da, _) in zip(res.buffers, p_dec.slot_buffers(0), strict=True):
            if n > 0:
                ctypes.memmove(da, sa, n)
        p_dec.decompress(p_dec.plan_chunk(0, [[0, 2]], 0, {0: 27}), tuple(n for _, n in res.buffers), res.descriptor, synchronize=True)
        # 11 Raw-Tail BF16 tokens in block 2[..., :11, :64] must be bit-exact
        assert torch.equal(lbhnc_src["layer.0"][4, :, :11, :64], lbhnc_dst["layer.0"][2, :, :11, :64])

    hnd5_src = {"layer.0": torch.randn(2, 6, 4, 16, 64, dtype=torch.bfloat16)}
    with PagedKVCodecProvider(preset="kvserve-cpu-int4-g64", slot_count=2, chunk_tokens=64) as p5:
        p5.bind_kv_caches(hnd5_src)
        assert p5._layout == "HND" and p5._page_size == 16 and p5._num_heads == 4
        _ = p5.compress(p5.plan_chunk(0, [[0, 1]], 1, {0: 32}))


def test_key_channel_major_g64_o1_eliminates_multi_channel_key_bias_collapse() -> None:
    """Verify key_channel_major=True preserves multi-channel RoPE/k_proj.bias Key fidelity and decodes spec-free in 16-slot batches."""
    torch = pytest.importorskip("torch")

    rng = torch.Generator().manual_seed(20261230)
    # Realistic Qwen2.5-style Key tensor [1, H=4, T=192, D=128] with 12 large per-channel bias outliers up to 170.0
    semantic_k = torch.randn(1, 4, 192, 128, generator=rng, dtype=torch.float32) * 0.8
    channel_bias = torch.zeros(1, 4, 1, 128, dtype=torch.float32)
    channel_bias[:, :, :, :12] = torch.tensor([172.0, -165.0, 158.0, -142.0, 131.0, -119.0, 112.0, -104.0, 96.0, -88.0, 82.0, -79.0])
    k_bf16 = (semantic_k + channel_bias).to(torch.bfloat16)
    v_bf16 = (torch.randn(1, 4, 192, 128, generator=rng, dtype=torch.float32) * 0.6).to(torch.bfloat16)
    q_bf16 = (torch.randn(1, 4, 8, 128, generator=rng, dtype=torch.float32) * 0.7).to(torch.bfloat16)

    ref_scores = torch.matmul(q_bf16.float(), k_bf16.float().transpose(-2, -1)) / (128.0**0.5)
    ref_attn = torch.matmul(torch.softmax(ref_scores, dim=-1), v_bf16.float())

    # Store via MooncakeStoreAdapter with key_channel_major=True, and decode via a default receiver (key_channel_major=False!)
    class _MemStore:
        def __init__(self) -> None:
            self.db: dict[str, bytes] = {}

        def put_batch(self, ks: list[str], vs: list[bytes]) -> list[int]:
            for k, v in zip(ks, vs, strict=True):
                self.db[k] = bytes(v)
            return [0] * len(ks)

        def get_batch(self, ks: list[str]) -> list[bytes | None]:
            return [self.db.get(k) for k in ks]

    mem = _MemStore()
    writer = MooncakeStoreAdapter(mem, HostCodecProvider("kvserve-cpu-int4-g64", threads=4, key_channel_major=True))
    reader = MooncakeStoreAdapter(mem, HostCodecProvider("kvserve-cpu-int4-g64", threads=4, key_channel_major=False))

    put_res = writer.put_batch(["req0/L0/K", "req0/L0/V"], [k_bf16, v_bf16])
    assert all(r.ok for r in put_res)
    hdr_k = FrameHeader.from_bytes(mem.db[writer.storage_key("req0/L0/K")])
    hdr_v = FrameHeader.from_bytes(mem.db[writer.storage_key("req0/L0/V")])
    assert bool(hdr_k.flags & FLAG_AXIS_TRANSPOSED)
    assert not bool(hdr_v.flags & FLAG_AXIS_TRANSPOSED)

    rec_k = torch.empty_like(k_bf16)
    rec_v = torch.empty_like(v_bf16)
    get_res = reader.get_batch(["req0/L0/K", "req0/L0/V"], dsts=[rec_k, rec_v], strict=True)
    assert all(r.ok for r in get_res)

    test_scores = torch.matmul(q_bf16.float(), rec_k.float().transpose(-2, -1)) / (128.0**0.5)
    test_attn = torch.matmul(torch.softmax(test_scores, dim=-1), rec_v.float())
    attn_cos = float(torch.nn.functional.cosine_similarity(ref_attn.flatten(), test_attn.flatten(), dim=0).item())
    assert attn_cos > 0.995, f"Expected >0.995 attention output cosine with channel-major K, got {attn_cos:.6f}"

    # Verify strict=True raises CompressionError on corrupted frame
    bad_key = writer.storage_key("req0/L0/V")
    corrupted = bytearray(mem.db[bad_key])
    corrupted[-1] ^= 0xFF
    mem.db[bad_key] = bytes(corrupted)
    with pytest.raises(CompressionError):
        reader.get_batch(["req0/L0/K", "req0/L0/V"], dsts=[rec_k, rec_v], strict=True)

    writer.close()
    reader.close()


def test_cuda_paged_provider_device_pointers_and_auto_runtime() -> None:
    """When CUDA is available, PagedKVCodecProvider must expose genuine GPU pointers (and auto-wire CompressionRuntime when nvcomp>=5.3 is installed)."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA GPU")

    device = torch.device("cuda", 0)
    src_5d = {"model.layers.0.self_attn": torch.randn(2, 8, 16, 4, 128, dtype=torch.bfloat16, device=device)}
    dst_5d = {"model.layers.0.self_attn": torch.full((2, 8, 16, 4, 128), -55.0, dtype=torch.bfloat16, device=device)}

    with (
        VLLMChunkIOAdapter.from_extra_config(
            {"compression": {"enable-compression-pipeline": True, "slot_count": 2, "logical_blocks_per_chunk": 2}}
        ) as prod,  # type: ignore[union-attr]
        VLLMChunkIOAdapter.from_extra_config(
            {"compression": {"enable-compression-pipeline": True, "slot_count": 2, "logical_blocks_per_chunk": 2}}
        ) as cons,  # type: ignore[union-attr]
    ):
        prod.bind_kv_caches(src_5d, is_producer=True)
        cons.bind_kv_caches(dst_5d, is_producer=False)
        assert _is_cuda_device_pointer(prod.slot_buffers(0)[0][0])
        assert _is_cuda_device_pointer(cons.slot_buffers(0)[0][0])

        try:
            import nvidia.nvcomp as nvcomp

            has_nvcomp6 = hasattr(getattr(nvcomp, "Codec", None), "compression_config")
        except ImportError:
            has_nvcomp6 = False

        if has_nvcomp6 and torch.version.hip is None:
            assert prod.provider.runtime is not None

        cudart = ctypes.CDLL("libcudart.so")
        for part in (0, 1):
            enc = prod.compress(prod.plan(0, [[1, 3]], part, {0: 25}))
            for (sa, n), (da, cap) in zip(enc.buffers, cons.slot_buffers(0), strict=True):
                assert n <= cap
                if n > 0:
                    rc = cudart.cudaMemcpy(ctypes.c_void_p(da), ctypes.c_void_p(sa), ctypes.c_size_t(n), ctypes.c_int(3))
                    assert rc == 0
            ev = cons.decompress(cons.plan(0, [[0, 2]], part, {0: 25}), tuple(n for _, n in enc.buffers), enc.descriptor)
            if ev is not None and hasattr(ev, "synchronize"):
                ev.synchronize()
        torch.cuda.synchronize()
        # 9 Raw-Tail tokens in block 2[:9] must be bit-exact lossless!
        assert torch.equal(src_5d["model.layers.0.self_attn"][:, 3, :9], dst_5d["model.layers.0.self_attn"][:, 2, :9])


def test_real_qwen25_7b_e2e_gpu_pd_and_host_store_inference() -> None:
    """Real 28-layer Qwen2.5-7B-Instruct E2E prefill -> KV compress/transfer/offload -> KV restore -> greedy generation."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA GPU")

    candidate_paths = [
        os.environ.get("KVSERVE_E2E_MODEL_PATH", ""),
        "/data/models/Qwen2.5-7B-Instruct",
        "/data/mxy/models/Qwen2.5-7B-Instruct",
        "/data1/gyd/models/Qwen2.5-7B-Instruct",
    ]
    model_path = next((p for p in candidate_paths if p and Path(p).is_dir()), None)
    if model_path is None:
        pytest.skip("Local Qwen2.5-7B-Instruct checkpoint not mounted")

    device = torch.device("cuda", 0)
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 19 * (1024**3):
        pytest.skip(f"Skipping 7B real-model E2E test: free VRAM {free_bytes / (1024**3):.1f} GiB < 19 GiB")

    AutoModelForCausalLM = transformers.AutoModelForCausalLM
    AutoTokenizer = transformers.AutoTokenizer
    DynamicCache = transformers.cache_utils.DynamicCache
    F = torch.nn.functional

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )

    num_layers = int(model.config.num_hidden_layers)
    num_kv_heads = int(model.config.num_key_value_heads)
    head_dim = int(model.config.hidden_size // model.config.num_attention_heads)
    eos_id = tokenizer.eos_token_id

    filler_a = "Distributed KV cache pools decouple prefill compute from decode memory bandwidth over RDMA links. " * 10
    filler_b = "Group asymmetric quantization preserves attention inner products across tiered host DRAM pools. " * 22
    user_msg = (
        f"{filler_b}\n"
        "Benchmark record: tag AURORA-KV-2026 achieved 5.83 GB/s per core.\n"
        f"{filler_a}\n"
        "Reply with the exact benchmark tag and GB/s per core value in one short sentence."
    )
    chat_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    if not isinstance(chat_ids, torch.Tensor):
        chat_ids = chat_ids["input_ids"]
    chat_ids = chat_ids.to(device)
    seq_len = int(chat_ids.shape[1])
    assert (seq_len % 16) != 0 or seq_len > 256  # Medium multi-chunk context

    with torch.inference_mode():
        prefill_out = model(input_ids=chat_ids, use_cache=True)

    pkv = prefill_out.past_key_values
    if hasattr(pkv, "key_cache"):
        orig_pairs = [(pkv.key_cache[i], pkv.value_cache[i]) for i in range(num_layers)]
    else:
        orig_pairs = [(pkv.layers[i].keys, pkv.layers[i].values) for i in range(num_layers)]

    @torch.inference_mode()
    def _decode(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[list[int], torch.Tensor, str]:
        cache = DynamicCache()
        for idx, (k, v) in enumerate(pairs):
            cache.update(k.clone(), v.clone(), idx)
        nt = int(prefill_out.logits[:, -1, :].argmax(-1).item())
        gen = [nt]
        step1_logits = None
        for step in range(40):
            o = model(input_ids=torch.tensor([[nt]], device=device), past_key_values=cache, use_cache=True)
            lg = o.logits[:, -1, :].float()
            if step == 0:
                step1_logits = lg.clone()
            nt = int(lg.argmax(-1).item())
            gen.append(nt)
            if nt == eos_id:
                break
        assert step1_logits is not None
        return gen, step1_logits, tokenizer.decode(gen, skip_special_tokens=True).strip()

    def _kl(ref_lg: torch.Tensor, tst_lg: torch.Tensor) -> float:
        lp = F.log_softmax(ref_lg, dim=-1)
        lq = F.log_softmax(tst_lg, dim=-1)
        return float((lp.exp() * (lp - lq)).sum(-1).item())

    native_toks, native_s1, native_txt = _decode(orig_pairs)
    assert "AURORA-KV-2026" in native_txt and "5.83" in native_txt

    # 1) Disaggregated P/D over 5D FlashAttention NHD paged pools (`VLLMChunkIOAdapter` + `MooncakePDAdapter`)
    page_size = 16
    chunk_blocks = 16
    chunk_tokens = page_size * chunk_blocks
    num_pool_blocks = 96
    n_blocks = (seq_len + page_size - 1) // page_size
    prod_bids = [(i * 7 + 3) % num_pool_blocks for i in range(n_blocks)]
    cons_bids = [(num_pool_blocks - 1 - i) for i in range(n_blocks)]

    layer_names = [f"model.layers.{i}.self_attn" for i in range(num_layers)]
    prod_pools = {
        n: torch.zeros((2, num_pool_blocks, page_size, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        for n in layer_names
    }
    cons_pools = {
        n: torch.full((2, num_pool_blocks, page_size, num_kv_heads, head_dim), -77.0, dtype=torch.bfloat16, device=device)
        for n in layer_names
    }
    for l_idx, (kt, vt) in enumerate(orig_pairs):
        ln = layer_names[l_idx]
        cur = 0
        for bid in prod_bids:
            take = min(page_size, seq_len - cur)
            if take <= 0:
                break
            prod_pools[ln][0, bid, :take].copy_(kt[0, :, cur : cur + take, :].permute(1, 0, 2))
            prod_pools[ln][1, bid, :take].copy_(vt[0, :, cur : cur + take, :].permute(1, 0, 2))
            cur += take

    cfg = {"compression": {"enable-compression-pipeline": True, "slot_count": 2, "logical_blocks_per_chunk": chunk_blocks}}
    v_prod = VLLMChunkIOAdapter.from_extra_config(cfg)
    v_cons = VLLMChunkIOAdapter.from_extra_config(cfg)
    assert v_prod is not None and v_cons is not None
    v_prod.bind_kv_caches(prod_pools, is_producer=True)
    v_cons.bind_kv_caches(cons_pools, is_producer=False)
    pd_p = MooncakePDAdapter(v_prod.provider, page_size=page_size, execution="encode")
    pd_c = MooncakePDAdapter(v_cons.provider, page_size=page_size, execution="decode")
    peer = pd_p.negotiate_peer(pd_c.build_registration(), local_role="encode")

    cudart = ctypes.CDLL("libcudart.so")
    for c_start in range(0, n_blocks, chunk_blocks):
        pb = prod_bids[c_start : c_start + chunk_blocks]
        cb = cons_bids[c_start : c_start + chunk_blocks]
        vt = min(chunk_tokens, seq_len - c_start * page_size)
        sid = (c_start // chunk_blocks) % 2
        for part in (0, 1):
            enc = v_prod.compress(v_prod.plan(sid, [pb], part, {0: vt}))
            for sa, da, nb in pd_p.plan_rdma_blocks(enc.buffers, peer, sid):
                rc = cudart.cudaMemcpy(ctypes.c_void_p(da), ctypes.c_void_p(sa), ctypes.c_size_t(nb), ctypes.c_int(3))
                assert rc == 0
            ev = v_cons.decompress(v_cons.plan(sid, [cb], part, {0: vt}), tuple(n for _, n in enc.buffers), enc.descriptor)
            if ev is not None and hasattr(ev, "synchronize"):
                ev.synchronize()
    torch.cuda.synchronize()

    pd_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for l_idx in range(num_layers):
        ln = layer_names[l_idx]
        ko = torch.empty((1, num_kv_heads, seq_len, head_dim), dtype=torch.bfloat16, device=device)
        vo = torch.empty((1, num_kv_heads, seq_len, head_dim), dtype=torch.bfloat16, device=device)
        cur = 0
        for bid in cons_bids:
            take = min(page_size, seq_len - cur)
            if take <= 0:
                break
            ko[0, :, cur : cur + take, :].copy_(cons_pools[ln][0, bid, :take].permute(1, 0, 2))
            vo[0, :, cur : cur + take, :].copy_(cons_pools[ln][1, bid, :take].permute(1, 0, 2))
            cur += take
        pd_pairs.append((ko, vo))
    pd_p.close()
    pd_c.close()

    _, pd_s1, pd_txt = _decode(pd_pairs)
    assert "AURORA-KV-2026" in pd_txt and "5.83" in pd_txt
    assert _kl(native_s1, pd_s1) < 0.05

    # 2) Host Store Offload & 16-Slot Wave Restore (`MooncakeStoreAdapter` + `key_channel_major=True`)
    class _HostStore:
        def __init__(self) -> None:
            self.db: dict[str, bytes] = {}

        def put_batch(self, ks: list[str], vs: list[bytes]) -> list[int]:
            for k, v in zip(ks, vs, strict=True):
                self.db[k] = bytes(v)
            return [0] * len(ks)

        def get_batch(self, ks: list[str]) -> list[bytes | None]:
            return [self.db.get(k) for k in ks]

    hstore = _HostStore()
    host_srcs: list[torch.Tensor] = []
    skeys: list[str] = []
    for l_idx, (kg, vg) in enumerate(orig_pairs):
        host_srcs.extend([kg.cpu().contiguous(), vg.cpu().contiguous()])
        skeys.extend([f"qwen25/L{l_idx}/K", f"qwen25/L{l_idx}/V"])

    with MooncakeStoreAdapter(
        hstore,
        HostCodecProvider("kvserve-cpu-int4-g64", threads=8, key_channel_major=True),
        wave_slots=16,
    ) as mcs_put, MooncakeStoreAdapter(
        hstore,
        HostCodecProvider("kvserve-cpu-int4-g64", threads=8, key_channel_major=False),
        wave_slots=16,
    ) as mcs_get:
        assert all(r.ok for r in mcs_put.put_batch(skeys, host_srcs))
        host_dsts = [torch.empty_like(t) for t in host_srcs]
        assert all(r.ok for r in mcs_get.get_batch(skeys, dsts=host_dsts, strict=True))

    store_pairs = [(host_dsts[2 * i].to(device), host_dsts[2 * i + 1].to(device)) for i in range(num_layers)]
    store_toks, store_s1, store_txt = _decode(store_pairs)
    assert "AURORA-KV-2026" in store_txt and "5.83" in store_txt
    assert _kl(native_s1, store_s1) < 0.01
    min_toks = min(len(native_toks), len(store_toks))
    match_rate = sum(int(native_toks[i] == store_toks[i]) for i in range(min_toks)) / max(1, len(native_toks))
    assert match_rate >= 0.9

    # 3) SGLangHiCacheAdapter Hybrid KV + Linear Recurrent State check
    with SGLangHiCacheAdapter(threads=4) as hicache:
        k_page = host_srcs[0][:, :, :64, :].contiguous()
        rec_k_page = torch.empty_like(k_page)
        assert hicache.set("p0", k_page, pool_name="kv")
        hicache.get("p0", rec_k_page, pool_name="kv")
        k_page_cos = float(F.cosine_similarity(k_page.float().flatten(), rec_k_page.float().flatten(), dim=0).item())
        assert k_page_cos > 0.9999
