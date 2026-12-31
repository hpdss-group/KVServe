#!/usr/bin/env bash
# Turnkey Remote Verification & Compilerless Wheel Blind-Test Runner for KVServe v0.3 Hardening (T1–T6)
# Usage (from local Mac repo root):
#   bash scripts/verify_v03_hardening_6000p.sh
# Override VERIFY_HOST, CPU_CONTAINER and GPU_CONTAINER for equivalent environments.
# GPU_UUID optionally pins selection to one specific idle GPU.
#
# Enforces:
# 1. Zero local Mac heavy test runs; all tests & benchmarks execute on the selected remote host.
# 2. Automatic `nvidia-smi` check + `CUDA_VISIBLE_DEVICES` binding to the idle GPU.
# 3. Cleanup of this run’s private temporary directories on both the remote host/containers and local Mac upon exit.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
VERIFY_HOST=${VERIFY_HOST:-6000p}
CPU_CONTAINER=${CPU_CONTAINER:-lzd-docker}
GPU_CONTAINER=${GPU_CONTAINER:-gyd_KV_6}
GPU_UUID=${GPU_UUID:-}
for name in "$VERIFY_HOST" "$CPU_CONTAINER" "$GPU_CONTAINER"; do
  [[ "$name" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]] || exit 2
done
[[ -z "$GPU_UUID" || "$GPU_UUID" =~ ^GPU-[[:xdigit:]-]+$ ]] || exit 2
[[ "$CPU_CONTAINER" != "$GPU_CONTAINER" ]] || exit 2
echo "Acceptance host=$VERIFY_HOST cpu=$CPU_CONTAINER gpu=$GPU_CONTAINER"

BASE=3c68da8fe022fb967bbd12714ea9d8287601c007
git diff --exit-code "$BASE" -- kvserve_v1/compression/runtime/csrc kvserve/backends/dcu_hiplc_csrc
echo "=== [Local] Verifying 0 diff lines on protected GPU/DCU hot-path kernels ==="
if [ -n "$(git status --porcelain -- kvserve_v1/compression/runtime/csrc kvserve/backends/dcu_hiplc_csrc)" ]; then
  echo "FATAL: Protected hot-path kernel files were modified!" >&2
  git diff --stat kvserve_v1/compression/runtime/csrc kvserve/backends/dcu_hiplc_csrc >&2
  exit 1
fi
echo "Protected hot-path kernels check: 0 lines modified (PASS)"

LOCAL_DIR=$(mktemp -d)
trap 'rm -rf "$LOCAL_DIR"' EXIT
git archive --format=tar "$BASE" -o "$LOCAL_DIR/before.tar" kvserve kvserve_v1
echo "CPU baseline: $BASE"
cat << 'EOS' > "$LOCAL_DIR/run.sh"
#!/usr/bin/env bash
set -euo pipefail
failed=0
cd /tmp/kvserve_v03_root
df -h /tmp
nvidia-smi
select_gpu() {
  sleep 2  # allow the previous CUDA context to drain
  local busy
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
  IDLE_GPU=$(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, -v wanted="__GPU_UUID__" -v busy="$busy" '(!wanted || $1 == wanted) && $2+0 < 64 && $3+0 == 0 && !index(busy,$1) {print $1; exit}')
  [ -n "$IDLE_GPU" ] || { echo "No idle GPU" >&2; exit 1; }
  echo "CUDA_VISIBLE_DEVICES=$IDLE_GPU"
}
cpu() {
  docker exec -i -e CUDA_VISIBLE_DEVICES="" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e KVSERVE_CPU_SIMD_CACHE_DIR=/tmp/kvserve_v03_cache -e PIP_NO_INDEX=1 -e PIP_NO_CACHE_DIR=1 \
    -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$@"
}

echo "================ 2. T1/T2 BEFORE vs AFTER BENCHMARK (lzd-docker, 8-Core AVX-512) ================"
mkdir -p /tmp/kvserve_v03_before_dir
tar -xf before.tar -C /tmp/kvserve_v03_before_dir

docker cp /tmp/kvserve_v03_before_dir lzd-docker:/tmp/kvserve_v03_before_dir
docker cp /tmp/kvserve_v03_remote_verify lzd-docker:/tmp/kvserve_v03_remote_verify

# Match inputs, API, affinity, CRC and output allocation, then reverse the order.
for tree in before_dir remote_verify remote_verify before_dir; do
cpu -e PYTHONPATH="/tmp/kvserve_v03_$tree" lzd-docker taskset -c 48-55 /usr/bin/python3 - << 'PY'
import os, time
import numpy as np
from kvserve.core.spec import StateSpec
from kvserve.providers.host import HostCodecProvider
from kvserve.backends.cpu_simd import default_isa
assert default_isa() == "avx512"
candidate = os.environ["PYTHONPATH"].endswith("/remote_verify")
rng = np.random.default_rng(42)
for n, t, iters in [(16, 256, 40), (56, 409, 20)]:
    raw = [rng.integers(0x3C00, 0x4000, size=(t, 4, 128), dtype=np.uint16) for _ in range(n)]
    size = sum(x.nbytes for x in raw)
    for roles in (["v", "k", "kv"] if n == 16 else ["kv"]):
        specs = [StateSpec.for_kv(x.shape, dtype="bf16", component=roles[i % len(roles)], layout="NHD")
                 for i, x in enumerate(raw)]
        prov = HostCodecProvider("kvserve-cpu-int4-g64", threads=8, key_channel_major="k" in roles, validate_crc=True)
        dst = [bytearray(x.nbytes) for x in raw]
        frames = prov.encode_batch(raw, specs=specs)
        assert all(ok and nb == x.nbytes for (ok, nb, _), x in zip(
            prov.decode_into_batch(frames, dst, specs=specs), raw, strict=True))
        start = time.perf_counter()
        for _ in range(iters):
            frames = prov.encode_batch(raw, specs=specs)
        enc = size * iters / 1e9 / (time.perf_counter() - start)
        start = time.perf_counter()
        for _ in range(iters):
            results = prov.decode_into_batch(frames, dst, specs=specs)
        dec = size * iters / 1e9 / (time.perf_counter() - start)
        assert all(ok and nb == x.nbytes for (ok, nb, _), x in zip(results, raw, strict=True))
        extra = ""
        if candidate:
            bufs = [bytearray(prov.max_encoded_size(x.nbytes, sp)) for x, sp in zip(raw, specs)]
            lengths = prov.encode_layers_batch(raw, dsts=bufs, specs=specs)
            assert frames == [memoryview(b)[:l] for b, l in zip(bufs, lengths, strict=True)]
            start = time.perf_counter()
            for _ in range(iters):
                prov.encode_layers_batch(raw, dsts=bufs, specs=specs)
            extra = f" | Prealloc: {size * iters / 1e9 / (time.perf_counter() - start):.4f} GB/s"
        phase = "AFTER" if candidate else "BEFORE"
        print(f"[{phase}] n={n} T={t} {roles} bytes={size} iters={iters} | Enc: {enc:.4f} GB/s | Dec: {dec:.4f} GB/s{extra}")
PY
done

for tree in before_dir remote_verify; do
echo "Synthetic sweep $tree"
cpu -e PYTHONPATH="/tmp/kvserve_v03_$tree" lzd-docker /usr/bin/python3 - << 'PY'
import os
from pathlib import Path
import numpy as np
from kvserve.core.header import FLAG_AXIS_TRANSPOSED, FLAG_RAW_PASSTHROUGH, FrameHeader
from kvserve.core.spec import StateSpec
from kvserve.providers.host import HostCodecProvider
from kvserve.backends.cpu_simd import supported_isas
prov56 = HostCodecProvider('kvserve-cpu-int4-g64', threads=8, key_channel_major=True, validate_crc=True)
print("\n--- T1 Tail Sweep (Qwen2.5 High k_proj.bias 80..172, ISAs=" + ",".join(supported_isas()) + ") ---")
def fp32_to_bf16(x):
    u = x.astype(np.float32).view(np.uint32)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16))
def bf16_to_fp32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)
def cos(a, b):
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))
def smax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)

bias = np.zeros((4, 128), dtype=np.float32)
for d_i, val in zip([0, 3, 11, 19, 27, 45, 63, 64, 79, 95, 112, 127], np.linspace(80.0, 172.0, 12)):
    bias[:, d_i] = -val if d_i % 2 else val

for T in (1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 409, 1463):
    rg = np.random.default_rng(100 + T)
    kf = rg.standard_normal((T, 4, 128)).astype(np.float32) * 0.8 + bias[None, :, :]
    vf = rg.standard_normal((T, 4, 128)).astype(np.float32) * 0.6
    ku, vu = fp32_to_bf16(kf), fp32_to_bf16(vf)
    kr, vr = bf16_to_fp32(ku), bf16_to_fp32(vu)
    sk = StateSpec.for_kv((T, 4, 128), dtype='bf16', component='k', layout='NHD')
    sv = StateSpec.for_kv((T, 4, 128), dtype='bf16', component='v', layout='NHD')
    fk = prov56.encode(ku, spec=sk)
    fv = prov56.encode(vu, spec=sv)
    hdr = FrameHeader.from_bytes(fk)
    mode = "raw-pass" if (hdr.flags & FLAG_RAW_PASSTHROUGH) else (("strided-g64" if hdr.flags >> 6 else "legacy-g64") if (hdr.flags & FLAG_AXIS_TRANSPOSED) else "flat-g64")
    rk = bf16_to_fp32(np.frombuffer(prov56.decode(fk, spec=sk), dtype=np.uint16).reshape(T, 4, 128))
    rv = bf16_to_fp32(np.frombuffer(prov56.decode(fv, spec=sv), dtype=np.uint16).reshape(T, 4, 128))
    q = rg.standard_normal((4, 4, 128)).astype(np.float32) * 0.7
    kh_r, vh_r = np.swapaxes(kr, 0, 1), np.swapaxes(vr, 0, 1)
    kh_c, vh_c = np.swapaxes(rk, 0, 1), np.swapaxes(rv, 0, 1)
    ar = np.matmul(smax(np.matmul(q, np.swapaxes(kh_r, -1, -2)) / (128**0.5)), vh_r)
    ac = np.matmul(smax(np.matmul(q, np.swapaxes(kh_c, -1, -2)) / (128**0.5)), vh_c)
    cr_k = ku.nbytes / len(fk)
    cr_kv = (ku.nbytes + vu.nbytes) / (len(fk) + len(fv))
    stash = Path("/tmp/kvserve_v03_cache") / f"old-{T}"
    if "before_dir" in os.environ["PYTHONPATH"]:
        stash.write_bytes(fk + rk.tobytes())
    else:
        buf = stash.read_bytes()
        legacy = buf[:-rk.nbytes]
        expected = buf[-rk.nbytes:]
        single = prov56.decode(legacy, spec=sk)
        batch = bytearray(ku.nbytes)
        assert prov56.decode_into_batch([legacy], [batch], specs=[sk])[0][0]
        assert bf16_to_fp32(np.frombuffer(single, dtype=np.uint16)).tobytes() == expected
        assert single == batch
    print(f"T={T:4d} | mode={mode:<11} | K_CR={cr_k:5.2f}x | KV_CR={cr_kv:5.2f}x | K_cos={cos(kr, rk):.6f} | Attn_cos={cos(ar, ac):.6f}")
PY
done
echo "Legacy K decode: single and batch identical to baseline across all 12 lengths"

# Run separate interpreters so neither Python modules nor native handles leak across revisions.
for tree in remote_verify before_dir; do
cpu -e PYTHONPATH="/tmp/kvserve_v03_$tree" lzd-docker /usr/bin/python3 - << 'PY'
from pathlib import Path
import os
import numpy as np
from kvserve.core.errors import FormatMismatchError
from kvserve.core.spec import StateSpec
from kvserve.providers.host import HostCodecProvider

writing = "remote_verify" in os.environ["PYTHONPATH"]
cache = Path("/tmp/kvserve_v03_cache")
reader = HostCodecProvider(threads=1)
matched = rejected = 0
for t in (1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 409, 1463):
    for name, layout, paged, role, major in (
        ("nhd", "NHD", False, "k", True), ("hnd", "HND", False, "k", True),
        ("paged", "NHD", True, "k", False), ("value", "NHD", True, "v", False),
    ):
        shape = (t, 4, 128) if layout == "NHD" else (4, t, 128)
        sp = StateSpec.for_kv(shape, component=role, paged=paged, dtype="bf16", layout=layout)
        for version in (1, 2):
            path = cache / f"forward-{name}-{t}-{version}"
            extended = version == 2 and role == "k" and (paged or t > 9)
            if writing:
                writer = HostCodecProvider(threads=1, key_channel_major=major, wire_version=version)
                x = np.random.default_rng(t).integers(0x3c00, 0x4000, size=shape, dtype=np.uint16)
                frame = writer.encode(x, spec=sp)
                assert writer.encode_batch([x], specs=[sp]) == [frame]
                assert int.from_bytes(frame[8:10], "little") == (2 if extended else 1)
                path.write_bytes(frame + reader.decode(frame, spec=sp))
                continue
            buf = path.read_bytes()
            frame, expected = buf[:-sp.nbytes], buf[-sp.nbytes:]
            a, b = [bytearray(b"!" * sp.nbytes) for _ in range(2)]
            ok, size, error = reader.decode_into_batch([frame], [b], specs=[sp])[0]
            if extended:
                try:
                    reader.decode_into(frame, a, spec=sp)
                except FormatMismatchError as exc:
                    assert "Unsupported frame version: 2" in str(exc)
                else:
                    raise AssertionError(("old reader accepted v2", name, t))
                assert not ok and size == 0 and isinstance(error, FormatMismatchError)
                assert a == b == b"!" * sp.nbytes
                rejected += 1
            else:
                assert reader.decode_into(frame, a, spec=sp) == sp.nbytes
                assert ok and size == sp.nbytes and a == b == expected, (name, t, version)
                matched += 1
if not writing:
    assert (matched, rejected) == (64, 32)
    print(f"New -> frozen reader: {matched} identical, {rejected} explicit v2 refusals, zero silent mismatches")
PY
done

# Keep the original T2 distribution and measure the cost of the residual plane separately.
cpu -e PYTHONPATH="/tmp/kvserve_v03_remote_verify" lzd-docker taskset -c 48-55 /usr/bin/python3 - << 'PY'
import time
import numpy as np
from kvserve.core.spec import StateSpec
from kvserve.providers import HostCodecProvider

sp = StateSpec.for_kv((64, 4, 128), paged=True)
u = np.random.default_rng(314).standard_normal(sp.shape).astype(np.float32).view(np.uint32)
x = ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
def fp(buf):
    return (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
for version in (1, 2, 2, 1):
    p = HostCodecProvider(wire_version=version, threads=8)
    frame = p.encode(x, spec=sp)
    a, b = fp(x), fp(p.decode(frame, spec=sp))
    cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    if version == 2:
        assert cosine > 0.998 and len(frame) < x.nbytes
    src = [x.copy() for _ in range(16)]
    specs = [sp] * len(src)
    dst = [bytearray(x.nbytes) for _ in src]
    frames = p.encode_batch(src, specs=specs)
    assert all(f == frame for f in frames)
    assert all(ok for ok, _, _ in p.decode_into_batch(frames, dst, specs=specs))
    start = time.perf_counter()
    for _ in range(40):
        frames = p.encode_batch(src, specs=specs)
    mid = time.perf_counter()
    for _ in range(40):
        outcomes = p.decode_into_batch(frames, dst, specs=specs)
    end = time.perf_counter()
    assert all(ok for ok, _, _ in outcomes)
    volume = len(src) * 40 * x.nbytes / 1e9
    print(f"T2 paged K v{version} seed=314 cosine={cosine:.10f} bytes={len(frame)} CR={x.nbytes/len(frame):.3f} enc={volume/(mid-start):.3f} dec={volume/(end-mid):.3f} GB/s")
PY

echo "================ 3. FULL REPO TEST SUITE IN lzd-docker (upstream Mooncake if available) ================"
if [[ -f mooncake.tar ]]; then
  docker exec -i lzd-docker tar -xf - -C /tmp/kvserve_v03_root < mooncake.tar
  MOONCAKE_PATH=/tmp/kvserve_v03_python
else
  MOONCAKE_PATH=$(docker exec lzd-docker bash -lc 'for p in /tmp/mooncake_pr6767/python /workspace/mooncake/python /data/mooncake/python ""; do if [ -n "$p" ] && [ -d "$p/mooncake" ]; then echo "$p"; break; fi; done')
fi
cpu -e PYTHONPATH="/tmp/kvserve_v03_remote_verify${MOONCAKE_PATH:+:$MOONCAKE_PATH}" lzd-docker \
  /usr/bin/python3 -m pytest /tmp/kvserve_v03_remote_verify/tests -q -rfs --tb=short || failed=1

echo "================ 4. T6 PRECOMPILED WHEEL BUILD & /tmp COMPILERLESS CONTAINER BLIND TEST ================"
cpu lzd-docker bash -lc '
failed=0
set -euo pipefail
mkdir -p /tmp/kvserve_v03_wheel_out
/usr/bin/python3 -m pip wheel --no-build-isolation --no-deps -w /tmp/kvserve_v03_wheel_out /tmp/kvserve_v03_remote_verify
WHL=$(ls /tmp/kvserve_v03_wheel_out/kvserve-0.3.0-*.whl | head -n 1)
echo "Built Wheel: $WHL"

/usr/bin/python3 - "$WHL" << "PYW"
import sys, zipfile
whl = sys.argv[1]
with zipfile.ZipFile(whl) as zf:
    names = zf.namelist()
ext_files = [n for n in names if "_cpu_simd_ext" in n and n.endswith(".so")]
v1_files = [n for n in names if n.startswith("kvserve_v1/")]
cu_files = [n for n in names if n.startswith("kvserve_v1/compression/runtime/csrc/") and n.endswith((".cu", ".cpp", ".h", ".hpp"))]
hip_files = [n for n in names if n.startswith("kvserve/backends/dcu_hiplc_csrc/") and n.endswith(".hip")]
preset_json = [n for n in names if n == "kvserve/presets/verified_benchmarks.json"]
print(f"Wheel audit: precompiled_ext={ext_files}, kvserve_v1_files={len(v1_files)}, runtime_csrc={len(cu_files)}, hip_csrc={len(hip_files)}, bundled_presets={preset_json}")
assert len(ext_files) == 1, f"Expected 1 precompiled _cpu_simd_ext*.so in wheel, got {ext_files}"
assert len(v1_files) >= 20, "Missing kvserve_v1 files in wheel"
assert len(cu_files) >= 5, "Missing kvserve_v1 CUDA runtime csrc in wheel"
assert len(hip_files) >= 10, "Missing Hygon DCU hipLC csrc in wheel"
assert len(preset_json) == 1, "Missing bundled verified_benchmarks.json in wheel"
PYW

/usr/bin/python3 -m venv --system-site-packages /tmp/kvserve_v03_blind_venv
# Isolate pytest and all its subprocesses from the source package.
mkdir -p /tmp/kvserve_v03_blind_tests/tests
cp -r /tmp/kvserve_v03_remote_verify/examples /tmp/kvserve_v03_blind_tests/
cp /tmp/kvserve_v03_remote_verify/tests/{test_hardening_v03,test_industrial_contracts}.py /tmp/kvserve_v03_blind_tests/tests/
mkdir -p /tmp/kvserve_v03_nocompiler_bin
for exe in uname ld ldd as find head grep; do ln -s "/usr/bin/$exe" /tmp/kvserve_v03_nocompiler_bin/; done
cd /tmp
export PATH="/tmp/kvserve_v03_blind_venv/bin:/tmp/kvserve_v03_nocompiler_bin"
export KVSERVE_CPU_SIMD_CACHE_DIR="/tmp/kvserve_v03_empty_jit_cache"
unset PYTHONPATH

for c in g++ clang++ c++ gcc cc; do
  if command -v "$c" >/dev/null 2>&1; then
    echo "FATAL: compiler $c still visible in PATH!" >&2
    exit 1
  fi
done
echo "Confirmed: g++, clang++, c++, gcc, cc all absent from PATH!"

/tmp/kvserve_v03_blind_venv/bin/pip install --no-deps --force-reinstall "$WHL"

EXT_SO=$(find /tmp/kvserve_v03_blind_venv/lib -name "_cpu_simd_ext*.so" | head -n 1)
echo "Installed precompiled SO: $EXT_SO"
ldd "$EXT_SO"
if ldd "$EXT_SO" | grep -qi "gomp"; then
  echo "FATAL: libgomp detected!" >&2
  exit 1
fi
echo "libgomp check: 0 libgomp (PASS)"

/tmp/kvserve_v03_blind_venv/bin/python - << "PYB"
import os, time
t0 = time.perf_counter()
import kvserve
cold_ms = (time.perf_counter() - t0) * 1000.0
print(f"Cold import kvserve: {cold_ms:.2f} ms (cwd={os.getcwd()}, file={kvserve.__file__})")
assert "/tmp/kvserve_v03_blind_venv/" in kvserve.__file__
assert cold_ms < 10.0, f"Cold import {cold_ms:.2f} ms >= 10 ms!"

from kvserve.backends.cpu_simd import cpu_simd_library_info, is_precompiled_cpu_simd
info = cpu_simd_library_info()
print("SIMD library info:", info)
assert is_precompiled_cpu_simd() is True, "Expected precompiled wheel SIMD binary!"
assert info["active_isa"] == "avx512"

from importlib.metadata import entry_points
mc_eps = {ep.name: ep.value for ep in entry_points(group="mooncake.compression.providers")}
vllm_eps = {ep.name: ep.value for ep in entry_points(group="vllm.kv_connector.compression")}
sgl_eps = {ep.name: ep.value for ep in entry_points(group="sglang.disaggregation.compression")}
hic_eps = {ep.name: ep.value for ep in entry_points(group="sglang.hicache.compression")}
print("Entry points discovered:", {"mooncake": list(mc_eps), "vllm": list(vllm_eps), "sglang_disagg": list(sgl_eps), "sglang_hicache": list(hic_eps)})
assert "kvserve" in mc_eps and "kvserve-host" in mc_eps and "kvserve" in vllm_eps and "kvserve" in sgl_eps and "kvserve" in hic_eps

import kvserve_v1
from kvserve.presets import load_verified_benchmarks
vb = load_verified_benchmarks()
print("Dual-dir kvserve_v1 loaded from:", kvserve_v1.__file__, "| bundled benchmark keys:", len(vb))
assert "/tmp/kvserve_v03_blind_venv/" in kvserve_v1.__file__
PYB

kvserve doctor

kvserve init-plugin acme-int3-g32 --out-dir /tmp/kvserve_v03_plugin_test
/tmp/kvserve_v03_blind_venv/bin/pip install --no-build-isolation --no-deps /tmp/kvserve_v03_plugin_test/kvserve-plugin-acme-int3-g32
kvserve verify-codec acme-int3-g32
kvserve verify-codec all
/tmp/kvserve_v03_blind_venv/bin/python /tmp/kvserve_v03_remote_verify/examples/controller_demo.py

cd /tmp/kvserve_v03_blind_tests
/tmp/kvserve_v03_blind_venv/bin/python -m pytest tests -q --import-mode=importlib --tb=short || failed=1
test ! -d "$KVSERVE_CPU_SIMD_CACHE_DIR"
exit "$failed"
' || failed=1

echo "================ 5. CUDA GPU + REAL Qwen2.5-7B-Instruct E2E & TIER-THROUGH IN gyd_KV_6 ================"
select_gpu
docker cp /tmp/kvserve_v03_before_dir gyd_KV_6:/tmp/kvserve_v03_before_dir
docker cp /tmp/kvserve_v03_remote_verify gyd_KV_6:/tmp/kvserve_v03_remote_verify

docker exec -e CUDA_VISIBLE_DEVICES="${IDLE_GPU}" -e OMP_NUM_THREADS=4 -e HF_HUB_OFFLINE=1 -e MAX_JOBS=4 -e KVSERVE_CPU_SIMD_CACHE_DIR=/tmp/kvserve_v03_cache \
  -e PYTHONPATH="/tmp/kvserve_v03_remote_verify:/data/mooncake-contract-stack-20261125/nvcomp6" \
  -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  gyd_KV_6 /data/codex_rdma_20261012/.venv/bin/python -m pytest \
  /tmp/kvserve_v03_remote_verify/tests/runtime/test_gpu.py \
  /tmp/kvserve_v03_remote_verify/tests/test_e2e_inference.py \
  /tmp/kvserve_v03_remote_verify/tests/test_hardening_v03.py -q -rfs --tb=short || failed=1

select_gpu
docker exec -i -e CUDA_VISIBLE_DEVICES="${IDLE_GPU}" -e OMP_NUM_THREADS=4 -e HF_HUB_OFFLINE=1 -e MAX_JOBS=4 -e KVSERVE_CPU_SIMD_CACHE_DIR=/tmp/kvserve_v03_cache \
  -e PYTHONPATH="/tmp/kvserve_v03_remote_verify:/data/mooncake-contract-stack-20261125/nvcomp6" \
  gyd_KV_6 /data/codex_rdma_20261012/.venv/bin/python - << 'PYG' || failed=1
import torch
from kvserve.providers import HostCodecProvider, PagedKVCodecProvider, PinnedRingBufferPool
from kvserve.adapters.mooncake_store import MooncakeStoreAdapter
from kvserve.core.spec import StateSpec

pool = PinnedRingBufferPool(1024 * 1024, ring_size=4, prefer_cuda_pinned=True)
assert pool.is_pinned is True, "Expected CUDA page-locked pinned memory!"
dev_t = torch.randint(0, 255, (262144,), device="cuda:0", dtype=torch.uint8)
for _ in range(16):
    _ = pool.copy_device_to_bytes(dev_t, 262144)
assert pool.alloc_count == 4 and pool.reuse_count == 16
print("CUDA PinnedRingBufferPool verified:", pool.stats())

torch.manual_seed(2026)
src_kv = {f"layer.{l}": torch.randn(2, 16, 16, 4, 128, device="cuda:0", dtype=torch.bfloat16) * 0.4 for l in range(4)}
dst_kv = {l: torch.zeros_like(t) for l, t in src_kv.items()}
class _Mem:
    def __init__(self): self.db = {}
    def put_batch(self, ks, vs):
        for k, v in zip(ks, vs): self.db[k] = bytes(v)
        return [0]*len(ks)
    def get_batch(self, ks): return [self.db.get(k) for k in ks]
    def batch_is_exist(self, ks): return [1 if k in self.db else 0 for k in ks]

mem = _Mem()
store = MooncakeStoreAdapter(mem, HostCodecProvider("kvserve-cpu-int4-g64", threads=4))
with PagedKVCodecProvider(preset="kvserve-gpu-3stage", slot_count=2, chunk_tokens=256) as gp_src, \
     PagedKVCodecProvider(preset="kvserve-gpu-3stage", slot_count=2, chunk_tokens=256) as gp_dst:
    gp_src.bind_kv_caches(src_kv)
    gp_dst.bind_kv_caches(dst_kv)
    assert gp_src.runtime is not None and gp_dst.runtime is not None
    assert gp_src.wire_profile == gp_dst.wire_profile
    pk = gp_src.plan_chunk(0, [list(range(9))], 0, {0: 133})
    pv = gp_src.plan_chunk(1, [list(range(9))], 1, {0: 133})
    rk, rv = gp_src.encode_layers_batch([pk, pv], synchronize=True)
    fk, fv = gp_src.export_tier_frame(pk, rk), gp_src.export_tier_frame(pv, rv)
    store.put_preencoded(["gpu/c0/K", "gpu/c0/V"], [fk, fv])
    assert "__mc_codec__/kvserve-gpu-3stage/gpu/c0/K" in mem.db
    raw_fk, raw_fv = store.get_raw_batch(["gpu/c0/K", "gpu/c0/V"])
    assert (raw_fk, raw_fv) == (fk, fv)
    gp_dst.import_tier_frame(pk, raw_fk, synchronize=True)
    gp_dst.import_tier_frame(pv, raw_fv, synchronize=True)
    s0 = src_kv["layer.0"][0, :9].reshape(-1, 4, 128)[:133].float()
    d0 = dst_kv["layer.0"][0, :9].reshape(-1, 4, 128)[:133].float()
    cos_k = float(torch.nn.functional.cosine_similarity(s0.flatten(), d0.flatten(), dim=0).item())
    print(f"GPU 3-Stage -> MooncakeStore Tier-Through (133 unaligned tokens, 0 CPU re-encode): K_cos={cos_k:.6f}")
    # Compare all eight tensors to direct GPU decoding of the same slots.
    originals = {name: t.clone() for name, t in src_kv.items()}
    torch.cuda.synchronize()
    gp_src.decode_layers_batch([pk, pv], [tuple(n for _, n in r.buffers) for r in (rk, rv)],
                               [rk.descriptor, rv.descriptor], synchronize=True)
    for name, orig in originals.items():
        for part in (0, 1):
            full = orig[part].flatten(0, 1)
            restored = dst_kv[name][part].flatten(0, 1)
            assert torch.equal(full[128:133], restored[128:133])
            assert not restored[133:].count_nonzero()
            assert torch.equal(src_kv[name][part].flatten(0, 1)[:133], restored[:133])
            cosine = torch.nn.functional.cosine_similarity(full[:133].float().flatten(), restored[:133].float().flatten(), dim=0)
            print(f"Direct == tier, tail exact, {name}/{part} cosine={cosine.item():.8f}")
    assert cos_k > 0.990
from kvserve.bench.doctor import run_doctor, format_doctor_table
report = run_doctor()
print(format_doctor_table(report))
assert report.gpu_3stage_cr and report.elapsed_s < 15

PYG

for tree in before_dir remote_verify; do
echo "Real L0 sweep $tree"
select_gpu
docker exec -i -e CUDA_VISIBLE_DEVICES="$IDLE_GPU" -e OMP_NUM_THREADS=4 -e KVSERVE_CPU_SIMD_CACHE_DIR=/tmp/kvserve_v03_cache \
  -e PYTHONPATH="/tmp/kvserve_v03_$tree" gyd_KV_6 /data/codex_rdma_20261012/.venv/bin/python - << 'PYG' || failed=1
import os, json, torch
from kvserve.providers import HostCodecProvider
from kvserve.core.spec import StateSpec
model_dir = "/data/models/Qwen2.5-7B-Instruct"
if not os.path.isfile(os.path.join(model_dir, "config.json")):
    raise FileNotFoundError(model_dir)
else:
    from safetensors import safe_open
    idx_file = os.path.join(model_dir, "model.safetensors.index.json")
    wmap = json.load(open(idx_file))["weight_map"]
    sf_w = os.path.join(model_dir, wmap["model.layers.0.self_attn.k_proj.weight"])
    sf_b = os.path.join(model_dir, wmap["model.layers.0.self_attn.k_proj.bias"])
    with safe_open(sf_w, framework="pt", device="cuda:0") as f:
        kw = f.get_tensor("model.layers.0.self_attn.k_proj.weight").to(torch.bfloat16)
    with safe_open(sf_b, framework="pt", device="cuda:0") as f:
        kb = f.get_tensor("model.layers.0.self_attn.k_proj.bias").to(torch.bfloat16)
    print(f"Loaded REAL Qwen2.5-7B-Instruct L0 k_proj.bias: max_abs={float(kb.abs().max()):.2f}")
    prov_real = HostCodecProvider("kvserve-cpu-int4-g64", threads=8, key_channel_major=True)
    torch.manual_seed(2026)
    h_full = (torch.randn(1463, kw.shape[1], device="cuda:0", dtype=torch.bfloat16) * 0.05)
    k_full = (torch.nn.functional.linear(h_full, kw, kb)).view(1463, 4, 128).cpu().contiguous()
    errors = []
    for T in (1, 7, 15, 16, 31, 32, 33, 63, 64, 65, 409, 1463):
        kt = k_full[:T].contiguous()
        sp = StateSpec.for_kv((T, 4, 128), dtype="bf16", component="k", layout="NHD")
        frm = prov_real.encode(kt, spec=sp)
        rec = torch.empty_like(kt)
        prov_real.decode_into(frm, rec, spec=sp)
        c = float(torch.nn.functional.cosine_similarity(kt.double().flatten(), rec.double().flatten(), dim=0).item())
        print(f"real T={T:4d} | K_CR={kt.numel()*2/len(frm):5.2f}x | K_cos={c:.10f}")
        if os.environ["PYTHONPATH"].endswith("before_dir"):
            continue
        if not c > 0.9998:
            errors.append((T, c))
    assert not errors, errors
PYG
done
exit "$failed"
EOS

REMOTE_DIR=$(ssh "$VERIFY_HOST" 'mktemp -d /tmp/kvserve_v03_XXXXXXXX')
[[ "$REMOTE_DIR" =~ ^/tmp/kvserve_v03_[[:alnum:]]{8}$ ]]
cleanup() {
  rm -rf "$LOCAL_DIR"
  ssh "$VERIFY_HOST" "set -e; for c in $CPU_CONTAINER $GPU_CONTAINER; do docker exec \$c rm -rf '$REMOTE_DIR'; done; rm -rf '$REMOTE_DIR'"
  echo "Removed run directory $REMOTE_DIR from host and both containers"
}
trap cleanup EXIT
echo "Run directory: $REMOTE_DIR"
sed "s|lzd-docker|$CPU_CONTAINER|g; s|gyd_KV_6|$GPU_CONTAINER|g; s|__GPU_UUID__|$GPU_UUID|g; s|/tmp/kvserve_v03_|$REMOTE_DIR/|g; s|$REMOTE_DIR/root|$REMOTE_DIR|g" "$LOCAL_DIR/run.sh" > "$LOCAL_DIR/payload.sh"
ssh "$VERIFY_HOST" "set -e; for c in $CPU_CONTAINER $GPU_CONTAINER; do docker exec \$c mkdir '$REMOTE_DIR'; done"
git ls-files -z --cached --others --exclude-standard -- kvserve kvserve_v1 tests presets configs scripts examples assets docs benchmarks/artifacts/paper_repro README.md LICENSE MANIFEST.in pyproject.toml setup.py pytest.ini requirements.txt |
  rsync -az --from0 --files-from=- ./ "$VERIFY_HOST:$REMOTE_DIR/remote_verify/"
if [[ -n "${MOONCAKE_REPO:-}" ]]; then
  echo "Mooncake compatibility baseline: $(git -C "$MOONCAKE_REPO" rev-parse HEAD)"
  git -C "$MOONCAKE_REPO" archive HEAD python/mooncake/__init__.py python/mooncake/compression > "$LOCAL_DIR/mooncake.tar"
  rsync -az "$LOCAL_DIR/mooncake.tar" "$VERIFY_HOST:$REMOTE_DIR/"
fi
rsync -az "$LOCAL_DIR/before.tar" "$LOCAL_DIR/payload.sh" "$VERIFY_HOST:$REMOTE_DIR/"
ssh -o ServerAliveInterval=15 "$VERIFY_HOST" "bash '$REMOTE_DIR/payload.sh'"
trap - EXIT
cleanup
echo "ALL_REMOTE_VERIFICATION_AND_CLEANUP_OK"
