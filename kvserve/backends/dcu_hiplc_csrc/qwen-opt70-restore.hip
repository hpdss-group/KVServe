#include <type_traits>
// 针对 KVServe 固定链的 LC runtime：位流与原实现逐字节一致。
//
// 优化点：
//  1. 按编译期链特化 kernel，去掉 67 路 switch 带来的寄存器溢出和 scratch；
//  2. 原 __launch_bounds__(TPB, 2) 在 LDS 只够 1 block/CU 时反而压低寄存器预算造成溢出；
//     现 LDS 足够 2 block/CU，寄存器预算 128 也够用，不再溢出；
//  3. chunk 改为按 blockIdx 静态轮转分配，去掉全局原子计数器和 d_reset kernel，
//     跨调用不再残留任何设备端状态；grid 按实际 occupancy 取满驻留数；
//  4. 设备属性只查一次；carry 清零与输出长度回读都改为流上异步。
//  5. BIT_8 + RZE_2 融合（lc_fused_p0.h），TUPL8_1 合并进读写两端，g2s 不再借第二块 LDS：
//     LDS 从 48 KiB 降到约 26 KiB，每 CU 驻留 1 -> 2 个 block。
//  6. RE 第 2、3 级改在单个 wave 内完成；跨 chunk 偏移传播只等到最近的包含前缀；
//     编码预取下一块输入到寄存器。
//
// 其他链仍走 lc.h 里的通用 kernel。

#define USE_GPU

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <chrono>
#include "lc.h"

#ifdef LC_PROF
// 融合函数内部的分段计时（见 lc_fused_p0.h 中的 FX_HOOK）
static __device__ unsigned long long g_fx_prof[16];
#define FX_HOOK_DECL unsigned long long _fxt = clock64();
#define FX_HOOK(k) { __syncthreads(); if (threadIdx.x == 0) { const unsigned long long _n = clock64(); atomicAdd(&g_fx_prof[k], _n - _fxt); _fxt = _n; } }
#endif
#include "lc_fused_p0.h"

extern "C" long long lc_max_compressed_size(long long insize)
{
  const long long chunks = (insize + CS - 1) / CS;
  return 2 * (long long)sizeof(long long) + chunks * (long long)sizeof(unsigned short) + chunks * (long long)CS;
}

// ---------------------------------------------------------------- 分段计时（仅 -DLC_PROF）

#ifdef LC_PROF
static __device__ unsigned long long g_prof[16];
#define PROF_DECL unsigned long long _pt = clock64(); unsigned long long _acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#define PROF_MARK(k) if (tid == 0) { const unsigned long long _n = clock64(); _acc[k] += _n - _pt; _pt = _n; }
#define PROF_SYNC_MARK(k) __syncthreads(); PROF_MARK(k)
#define PROF_FLUSH() if (tid == 0) { for (int _i = 0; _i < 8; _i++) atomicAdd(&g_prof[_i], _acc[_i]); }
extern "C" int lc_prof_read(unsigned long long* host)
{
  // host 需 32 个元素：[0,16) 为 kernel 分段，[16,32) 为融合函数内部分段
  if (hipDeviceSynchronize() != hipSuccess) return -1;
  if (hipMemcpyFromSymbol(host, HIP_SYMBOL(g_prof), sizeof(g_prof)) != hipSuccess) return -2;
  if (hipMemcpyFromSymbol(host + 16, HIP_SYMBOL(g_fx_prof), sizeof(g_fx_prof)) != hipSuccess) return -2;
  unsigned long long zero[16] = {0};
  if (hipMemcpyToSymbol(HIP_SYMBOL(g_fx_prof), zero, sizeof(zero)) != hipSuccess) return -3;
  return hipMemcpyToSymbol(HIP_SYMBOL(g_prof), zero, sizeof(zero)) == hipSuccess ? 0 : -3;
}
#else
#define PROF_DECL
#define PROF_MARK(k)
#define PROF_SYNC_MARK(k)
#define PROF_FLUSH()
#endif

// ---------------------------------------------------------------- 固定链 kernel

template <int ID>
static __device__ inline bool fx_enc(int& csize, byte* in, byte* out, byte* temp)
{
  if constexpr (ID == BIT_8) return d_BIT_8(csize, in, out, temp);
  else if constexpr (ID == RZE_2) return d_RZE_2(csize, in, out, temp);
  else if constexpr (ID == TUPL8_1) return d_TUPL8_1(csize, in, out, temp);
  else { __trap(); return false; }
}

template <int ID>
static __device__ inline void fx_dec(int& csize, byte* in, byte* out, byte* temp)
{
  if constexpr (ID == BIT_8) d_iBIT_8(csize, in, out, temp);
  else if constexpr (ID == RZE_2) d_iRZE_2(csize, in, out, temp);
  else if constexpr (ID == TUPL8_1) d_iTUPL8_1(csize, in, out, temp);
  else __trap();
}

// ---- 满块的融合辅助（TUPL8_1 合并进读写两端；不再需要第二块 16 KiB LDS）

// 全局（任意字节对齐）-> LDS。按对齐字读入后移位拼接，不借用第二块 LDS 作中转；
// 只读到最后一个有效字节所在的对齐字为止，不会越过源缓冲。
static __device__ inline void fx_g2s(byte* const dst, const byte* const src, const int len)
{
  const int tid = threadIdx.x;
  const int mis = (int)((size_t)src & 3);
  const unsigned int* const g = (const unsigned int*)(src - mis);
  unsigned int* const d = (unsigned int*)dst;
  const int words = (len + 3) / 4;
  if (mis == 0) {
    for (int i = tid; i < words; i += TPB) d[i] = g[i];
  } else {
    const int lastw = (mis + len - 1) / 4;  // 最后一个含有效字节的对齐字
    const int shift = 8 * mis;
    for (int i = tid; i < words; i += TPB) {
      const unsigned int lo = g[i];
      d[i] = (i + 1 <= lastw) ? __funnelshift_r(lo, g[i + 1], shift) : (lo >> shift);
    }
  }
}

// 解码载入并做 iTUPL8_1：A[8q + r] = G[q + r*tuples]，尾部 extra 字节原样。
// 先用对齐字从全局整块读进 LDS，再在 LDS 内按字节重排（读进寄存器 -> 同步 -> 写回），
// 避免每个元组 8 次全局字节读。压缩块 csize < CS，所以 tuples <= 2047，每线程至多 4 个元组。
static __device__ inline void fx_g2s_itupl8(byte* const A, const byte* const src, const int csize)
{
  const int tid = threadIdx.x;
  const int tuples = csize / 8;
  fx_g2s(A, src, csize);
  __syncthreads();
  unsigned long long v[4];
#pragma unroll
  for (int m = 0; m < 4; m++) {
    const int q = tid + m * TPB;
    unsigned long long val = 0;
    if (q < tuples) {
#pragma unroll
      for (int r = 0; r < 8; r++) val |= (unsigned long long)A[q + r * tuples] << (8 * r);
    }
    v[m] = val;
  }
  __syncthreads();
  unsigned long long* const d = (unsigned long long*)A;
#pragma unroll
  for (int m = 0; m < 4; m++) {
    const int q = tid + m * TPB;
    if (q < tuples) d[q] = v[m];
  }
  // 尾部 extra 字节在两种排布中位置相同（8*tuples 起），无需搬动
}

// 编码写出并做 TUPL8_1：G[q + r*tuples] = A[8q + r]，尾部 extra 字节原样。
static __device__ inline void fx_tupl8_s2g(byte* const dst, const byte* const src, const int csize)
{
  const int tid = threadIdx.x;
  const int tuples = csize / 8;
  const int size = tuples * 8;
  const int extra = csize - size;
  const unsigned long long* const s = (const unsigned long long*)src;
  for (int q = tid; q < tuples; q += TPB) {
    const unsigned long long v = s[q];
#pragma unroll
    for (int r = 0; r < 8; r++) dst[q + r * tuples] = (byte)(v >> (8 * r));
  }
  if (tid < extra) dst[size + tid] = src[size + tid];
}

// 编码载入满块并做 TUPL8_1（tuples = 2048）：每线程 4 个元组，寄存器内 4x8 字节转置后按行写 LDS。
static __device__ __forceinline__ void fx_tupl8_load(const unsigned long long* const src, unsigned long long (&raw)[4])
{
  static_assert(CS / 8 == TPB * 4, "每线程恰好 4 个元组");
  const int l = threadIdx.x;
#pragma unroll
  for (int m = 0; m < 4; m++) raw[m] = src[4 * l + m];
}

static __device__ inline void fx_tupl8_store_full(byte* const dst, const unsigned long long (&raw)[4])
{
  const int l = threadIdx.x;
  unsigned int* const d = (unsigned int*)dst;
#pragma unroll
  for (int r = 0; r < 8; r++) {
    const int sh = 8 * r;
    d[r * (CS / 32) + l] = (unsigned int)((raw[0] >> sh) & 0xFF) | ((unsigned int)((raw[1] >> sh) & 0xFF) << 8) |
                           ((unsigned int)((raw[2] >> sh) & 0xFF) << 16) | ((unsigned int)((raw[3] >> sh) & 0xFF) << 24);
  }
}

// 解码写出满块并做 iTUPL8_1：按行读 8 个字，寄存器内转置回 4 个元组后写全局。
static __device__ inline void fx_itupl8_store_full(unsigned long long* const dst, const byte* const src)
{
  const int l = threadIdx.x;
  const unsigned int* const s = (const unsigned int*)src;
  unsigned int w[8];
#pragma unroll
  for (int r = 0; r < 8; r++) w[r] = s[r * (CS / 32) + l];
#pragma unroll
  for (int m = 0; m < 4; m++) {
    unsigned long long v = 0;
#pragma unroll
    for (int r = 0; r < 8; r++) v |= (unsigned long long)((w[r] >> (8 * m)) & 0xFF) << (8 * r);
    dst[4 * l + m] = v;
  }
}

// ---- 固定链 kernel
//
// LDS：一块 16 KiB 数据缓冲 A + FX_TEMP_BYTES 临时区（约 26 KiB），每 CU 可驻留 2 个 block。
// 满块走融合路径；非满块（只可能是最后一块）走原组件：编码的第二块缓冲借用全局 scratch，
// 解码借用本块自己的输出区。

// 跨 chunk 偏移传播（decoupled look-back）。结果与 lc.h 的 propagate_carry 完全相同，
// 区别只在等待条件：原实现要等窗口内 64 个前序 chunk 全部发布后才结束，即等最慢的那一个；
// 这里只要从最近的前序起，连续发布到某个已带包含前缀的 chunk 即可结束。
// 包含前缀是精确值，两种做法求得的偏移一致，位流不变。
static inline __device__ void fx_propagate_carry(const int value, const long long chunkID,
                                                 long long* const __restrict__ fullcarry,
                                                 long long* const __restrict__ s_fullc)
{
  if (threadIdx.x == TPB - 1) {  // last thread
    atomicWrite(&fullcarry[chunkID], (chunkID == 0) ? (long long)value : (long long)-value);
  }

  if (chunkID != 0) {
    if (threadIdx.x + WS >= TPB) {  // last warp
      const int lane = threadIdx.x % WS;
      const long long cidm1ml = chunkID - 1 - lane;
      long long val = -1;
      int pos;
      while (true) {
        if (cidm1ml >= 0) {
          val = atomicRead(&fullcarry[cidm1ml]);
        }
        const unsigned long long incl = __ballot(val > 0);
        if (incl != 0) {
          pos = __ffsll(incl) - 1;
          const unsigned long long upto = (pos == 63) ? ~0ULL : ((2ULL << pos) - 1);
          if ((__ballot(val == 0) & upto) == 0) break;  // lane 0..pos 都已发布
        }
      }
      long long partc = (lane < pos) ? -val : 0;
      partc += __shfl_xor(partc, 1);
      partc += __shfl_xor(partc, 2);
      partc += __shfl_xor(partc, 4);
      partc += __shfl_xor(partc, 8);
      partc += __shfl_xor(partc, 16);
      partc += __shfl_xor(partc, 32);
      if (lane == pos) {
        const long long fullc = partc + val;
        atomicWrite(&fullcarry[chunkID], fullc + value);
        *s_fullc = fullc;
      }
    }
  }
}

template <int C0, int C1, int C2>
struct FxChain {
  static constexpr bool kBitRze = (C0 == BIT_8) && (C1 == RZE_2) && (C2 == 0);
  static constexpr bool kBitRzeTupl = (C0 == BIT_8) && (C1 == RZE_2) && (C2 == TUPL8_1);
  static constexpr bool kTuplBitRze = (C0 == TUPL8_1) && (C1 == BIT_8) && (C2 == RZE_2);
  static_assert(kBitRze || kBitRzeTupl || kTuplBitRze, "仅支持三条 P0/P1 链");
};

template <int C0, int C1, int C2>
static __global__ __launch_bounds__(TPB, 2)
void d_encode_fx(const byte* const __restrict__ input, const long long insize,
                 byte* const __restrict__ output, long long* const __restrict__ outsize,
                 long long* const __restrict__ fullcarry, long long* const __restrict__ next_carry,
                 const long long carry_cap, byte* const __restrict__ gscratch)
{
  // 清零下一次调用要用的 carry 块（本次不读它）
  for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i < carry_cap; i += (long long)gridDim.x * TPB) {
    next_carry[i] = 0;
  }

  using Ch = FxChain<C0, C1, C2>;
  __shared__ long long abuf[CS / sizeof(long long)];
  __shared__ long long tbuf[FX_TEMP_BYTES / sizeof(long long)];
  byte* const A = (byte*)abuf;
  byte* const temp = (byte*)tbuf;

  const int tid = threadIdx.x;
  const long long chunks = (insize + CS - 1) / CS;
  long long* const head_out = (long long*)output;
  unsigned short* const size_out = (unsigned short*)&head_out[1];
  byte* const data_out = (byte*)&size_out[chunks];
  PROF_DECL

  // 预取：每线程把下一块要用的 4 个 64 位字提前读进寄存器，读延迟与本块的压缩重叠。
  unsigned long long pf[4] = {0, 0, 0, 0};
  auto prefetch = [&](const long long cid) {
    if ((cid + 1) * (long long)CS <= insize) {  // 只预取满块
      const unsigned long long* const s = (const unsigned long long*)&input[cid * CS];
      if constexpr (Ch::kTuplBitRze) {
        fx_tupl8_load(s, pf);
      } else {
        fx_bit8_load(s, pf);
      }
    }
  };
  prefetch(blockIdx.x);

  // 静态轮转分配：grid 恰为可同时驻留的 block 数，propagate_carry 等待前序 chunk 不会死锁。
  for (long long chunkID = blockIdx.x; chunkID * (long long)CS < insize; chunkID += gridDim.x) {
    __syncthreads();  // 上一轮写出读完 A、temp 后才可复用
    PROF_MARK(0)

    const long long base = chunkID * CS;
    const int osize = (int)min((long long)CS, insize - base);
    const long long* const input_l = (const long long*)&input[base];
    const bool full = (osize == CS);
    int csize = osize;
    bool good = true;
    const byte* res = A;  // 压缩结果所在缓冲

    if (full) {
      unsigned long long cur[4] = {pf[0], pf[1], pf[2], pf[3]};
      prefetch(chunkID + gridDim.x);
      if constexpr (Ch::kTuplBitRze) {
        fx_tupl8_store_full(A, cur);
        __syncthreads();
        PROF_MARK(1)
        good = fx_bit8_rze2_encode(csize, (const unsigned long long*)A, A, temp);  // 原地
      } else {
        // BIT_8 -> RZE_2 直接用寄存器里的数据；若链尾有 TUPL8_1，在写出时完成
        good = fx_bit8_rze2_encode_regs(csize, cur, A, temp);
      }
      PROF_SYNC_MARK(2)
    } else {
      // 非满块：原组件，A 与全局 scratch 两块缓冲来回
      byte* in = A;
      byte* out = gscratch;
      {
        long long* const out_l = (long long*)out;
        for (int i = tid; i < osize / 8; i += TPB) out_l[i] = input_l[i];
        const int extra = osize % 8;
        if (tid < extra) out[osize - extra + tid] = input[base + osize - extra + tid];
      }
      __syncthreads();
      { byte* t = in; in = out; out = t; }
      good = fx_enc<C0>(csize, in, out, temp);
      if (good) {
        __syncthreads();
        { byte* t = in; in = out; out = t; }
        good = fx_enc<C1>(csize, in, out, temp);
      }
      if constexpr (C2 != 0) {
        if (good) {
          __syncthreads();
          { byte* t = in; in = out; out = t; }
          good = fx_enc<C2>(csize, in, out, temp);
        }
      }
      res = out;
      PROF_SYNC_MARK(3)
    }
    __syncthreads();

    if (!good || (csize >= osize)) csize = osize;
    fx_propagate_carry(csize, chunkID, fullcarry, (long long*)temp);
    PROF_SYNC_MARK(5)

    if (tid == 0) size_out[chunkID] = csize;
    const bool raw = (csize == osize);
    if (raw) {
      long long* const a_l = (long long*)A;
      for (int i = tid; i < osize / 8; i += TPB) a_l[i] = input_l[i];
      const int extra = osize % 8;
      if (tid < extra) A[osize - extra + tid] = input[base + osize - extra + tid];
      res = A;
    }
    __syncthreads();
    PROF_MARK(6)

    const long long offs = (chunkID == 0) ? 0 : *((long long*)temp);
    if constexpr (Ch::kBitRzeTupl) {
      if (full && !raw) {
        fx_tupl8_s2g(&data_out[offs], A, csize);  // 写出时做 TUPL8_1
      } else {
        s2g(&data_out[offs], res, csize);
      }
    } else {
      s2g(&data_out[offs], res, csize);
    }
    PROF_SYNC_MARK(7)

    if ((tid == 0) && (base + CS >= insize)) {
      head_out[0] = insize;
      *outsize = &data_out[fullcarry[chunkID]] - output;  // 映射的主机内存
      __threadfence_system();
    }
  }
  PROF_FLUSH()
}

template <int C0, int C1, int C2>
static __global__ __launch_bounds__(TPB, 2)
void d_decode_fx(const byte* const __restrict__ input, byte* const __restrict__ output,
                 long long* const __restrict__ g_outsize)
{
  using Ch = FxChain<C0, C1, C2>;
  __shared__ long long abuf[CS / sizeof(long long)];
  __shared__ long long tbuf[FX_TEMP_BYTES / sizeof(long long)];
  byte* const A = (byte*)abuf;
  byte* const temp = (byte*)tbuf;

  long long* const head_in = (long long*)input;
  const long long outsize = head_in[0];
  const long long chunks = (outsize + CS - 1) / CS;
  unsigned short* const size_in = (unsigned short*)&head_in[1];
  byte* const data_in = (byte*)&size_in[chunks];

  const int tid = threadIdx.x;
  long long prevChunkID = 0;
  long long prevOffset = 0;
  PROF_DECL
  for (long long chunkID = blockIdx.x; chunkID * (long long)CS < outsize; chunkID += gridDim.x) {
    __syncthreads();  // 上一轮读完 A、temp 后才可复用
    PROF_MARK(0)

    const long long base = chunkID * CS;
    long long sum = 0;
    for (long long i = prevChunkID + tid; i < chunkID; i += TPB) sum += (long long)size_in[i];
    int csize = (int)size_in[chunkID];
    const long long offs = prevOffset + block_sum_reduction(sum, (long long*)(temp + FX_RED_OFF));
    prevChunkID = chunkID;
    prevOffset = offs;
    PROF_MARK(1)

    const byte* const src = &data_in[offs];
    const int osize = (int)min((long long)CS, outsize - base);
    unsigned long long* const out_g = (unsigned long long*)&output[base];
    bool stored = false;
    const byte* res = A;

    if (csize >= osize) {
      // 原样存储的块
      fx_g2s(A, src, csize);
      __syncthreads();
      PROF_MARK(2)
    } else if (osize == CS) {
      if constexpr (Ch::kBitRzeTupl) {
        fx_g2s_itupl8(A, src, csize);  // 载入时做 iTUPL8_1
        __syncthreads();
        PROF_MARK(2)
        fx_irze2_ibit8_decode<false>(csize, A, out_g, temp);
      } else if constexpr (Ch::kBitRze) {
        fx_g2s(A, src, csize);
        __syncthreads();
        PROF_MARK(2)
        fx_irze2_ibit8_decode<false>(csize, A, out_g, temp);
      } else {
        fx_g2s(A, src, csize);
        __syncthreads();
        PROF_MARK(2)
        fx_irze2_ibit8_decode<true>(csize, A, (unsigned long long*)A, temp);  // 原地
        __syncthreads();
        PROF_MARK(4)
        fx_itupl8_store_full(out_g, A);  // 写出时做 iTUPL8_1
      }
      stored = true;
      PROF_MARK(5)
    } else {
      // 非满块：原组件，A 与本块输出区两块缓冲来回。
      // 解码各中间结果都恰为 osize 字节（BIT_8 / TUPL8_1 保持长度，RZE_2 还原到 osize），
      // 所以本块在 output 中的 osize 字节可直接当第二块缓冲；不再共用全局 scratch，
      // 同一主机线程在不同流上并发解码也互不干扰。载入用 fx_g2s（不借临时区）。
      byte* in = A;
      byte* out = &output[base];
      fx_g2s(in, src, csize);
      { byte* t = in; in = out; out = t; }
      __syncthreads();
      if constexpr (C2 != 0) {
        { byte* t = in; in = out; out = t; }
        fx_dec<C2>(csize, in, out, temp);
        __syncthreads();
      }
      { byte* t = in; in = out; out = t; }
      fx_dec<C1>(csize, in, out, temp);
      __syncthreads();
      { byte* t = in; in = out; out = t; }
      fx_dec<C0>(csize, in, out, temp);
      __syncthreads();
      res = out;
      PROF_MARK(3)
    }

    if (csize != osize) { printf("ERROR: csize %d doesn't match osize %d in chunk %lld\n\n", csize, osize, chunkID); __trap(); }
    if (!stored) {
      long long* const output_l = (long long*)&output[base];
      const long long* const res_l = (const long long*)res;
      for (int i = tid; i < osize / 8; i += TPB) output_l[i] = res_l[i];
      const int extra = osize % 8;
      if (tid < extra) output[base + osize - extra + tid] = res[osize - extra + tid];
    }
    PROF_SYNC_MARK(6)
  }

  if ((blockIdx.x == 0) && (tid == 0)) *g_outsize = outsize;
  PROF_FLUSH()
}

// ---------------------------------------------------------------- 主机侧

struct LcDev {
  int blocks_generic = 0;
  int cus = 0;
  bool ready = false;
};

static LcDev g_dev[16];

static int lc_device_info(int& dev, LcDev*& info)
{
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return -1;
  info = &g_dev[dev];
  if (!info->ready) {
    hipDeviceProp_t prop;
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return -1;
    info->blocks_generic = prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / TPB);
    info->cus = prop.multiProcessorCount;
    info->ready = true;
  }
  return 0;
}

// 静态分配要求 grid 内所有 block 同时驻留，否则 propagate_carry 会死等。
template <typename K>
static int fx_grid(K kernel, int cus)
{
  int per_cu = 0;
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu, (const void*)kernel, TPB, 0) != hipSuccess) per_cu = 1;
  if (per_cu < 1) per_cu = 1;
  int grid = cus * per_cu;
  const char* ov = getenv("LC_OPT_BLOCKS");
  if (ov != nullptr) { const int v = atoi(ov); if (v > 0 && v <= grid) grid = v; }
  return grid;
}

struct LcScratch {
  int device = -1;
  long long* d_outsize = nullptr;      // 解码 / 通用路径用
  long long* h_outsize = nullptr;      // 编码压缩长度：映射到设备的锁页主机内存，kernel 直接写
  long long* d_outsize_mapped = nullptr;
  long long* d_carry[2] = {nullptr, nullptr};  // 固定链：两块交替，本次用一块、顺手清零另一块
  int parity = 0;
  long long* d_carry_generic = nullptr;        // 通用路径：沿用每次 memset
  long long carry_chunks = 0;
  byte* d_gscratch = nullptr;  // 编码非满块回退路径的第二块缓冲（16 KiB）；编码在返回前已同步
};

static thread_local LcScratch g_scratch;

// 非 P0 链回退到 lc.h 的通用 kernel，它依赖全局 g_chunk_counter，只能串行执行。
static std::mutex g_generic_mutex;

static void lc_free_scratch()
{
  if (g_scratch.d_outsize) hipFree(g_scratch.d_outsize);
  if (g_scratch.h_outsize) hipHostFree(g_scratch.h_outsize);
  for (long long* p : g_scratch.d_carry) if (p) hipFree(p);
  if (g_scratch.d_carry_generic) hipFree(g_scratch.d_carry_generic);
  if (g_scratch.d_gscratch) hipFree(g_scratch.d_gscratch);
  g_scratch = LcScratch{};
}

static int lc_ensure_scratch(int dev, long long chunks, hipStream_t stream)
{
  if (g_scratch.device != dev) {
    lc_free_scratch();
    g_scratch.device = dev;
    if (hipMalloc((void**)&g_scratch.d_outsize, sizeof(long long)) != hipSuccess) return -2;
    if (hipMalloc((void**)&g_scratch.d_gscratch, CS + 64) != hipSuccess) return -2;
    if (hipHostMalloc((void**)&g_scratch.h_outsize, sizeof(long long),
                      hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) return -2;
    if (hipHostGetDevicePointer((void**)&g_scratch.d_outsize_mapped, g_scratch.h_outsize, 0) != hipSuccess) return -2;
  }
  if (chunks > g_scratch.carry_chunks) {
    for (long long*& p : g_scratch.d_carry) { if (p) hipFree(p); p = nullptr; }
    if (g_scratch.d_carry_generic) hipFree(g_scratch.d_carry_generic);
    g_scratch.d_carry_generic = nullptr;
    const size_t bytes = chunks * sizeof(long long);
    for (long long*& p : g_scratch.d_carry) {
      if (hipMalloc((void**)&p, bytes) != hipSuccess) return -3;
      if (hipMemsetAsync(p, 0, bytes, stream) != hipSuccess) return -3;  // 只在扩容时清零
    }
    if (hipMalloc((void**)&g_scratch.d_carry_generic, bytes) != hipSuccess) return -3;
    g_scratch.carry_chunks = chunks;
    g_scratch.parity = 0;
  }
  return 0;
}

#define LC_CHAIN3(a, b, c) (((unsigned long long)(a)) | (((unsigned long long)(b)) << 8) | (((unsigned long long)(c)) << 16))
#define LC_CHAIN2(a, b) (((unsigned long long)(a)) | (((unsigned long long)(b)) << 8))

#define LC_ENC_CASE(a, b, c)                                                              \
  {                                                                                       \
    auto k = d_encode_fx<a, b, c>;                                                        \
    static int grid = 0;                                                                  \
    if (grid == 0) grid = fx_grid(k, cus);                                                \
    k<<<grid, TPB, 0, s>>>(in, insize, out, outsize, carry, next_carry, carry_cap, g_scratch.d_gscratch);                              \
  }

static bool lc_launch_encode_fixed(unsigned long long chain, int cus, hipStream_t s,
                                   const byte* in, long long insize, byte* out,
                                   long long* outsize, long long* carry, long long* next_carry,
                                   long long carry_cap)
{
  if (chain == LC_CHAIN3(BIT_8, RZE_2, TUPL8_1)) {
    LC_ENC_CASE(BIT_8, RZE_2, TUPL8_1)
  } else if (chain == LC_CHAIN3(TUPL8_1, BIT_8, RZE_2)) {
    LC_ENC_CASE(TUPL8_1, BIT_8, RZE_2)
  } else if (chain == LC_CHAIN2(BIT_8, RZE_2)) {
    LC_ENC_CASE(BIT_8, RZE_2, 0)
  } else {
    return false;
  }
  return true;
}

#define LC_DEC_CASE(a, b, c)                                                              \
  {                                                                                       \
    auto k = d_decode_fx<a, b, c>;                                                        \
    static int grid = 0;                                                                  \
    if (grid == 0) grid = fx_grid(k, cus);                                                \
    k<<<grid, TPB, 0, s>>>(in, out, outsize);                                             \
  }

static bool lc_launch_decode_fixed(unsigned long long chain, int cus, hipStream_t s,
                                   const byte* in, byte* out, long long* outsize)
{
  if (chain == LC_CHAIN3(BIT_8, RZE_2, TUPL8_1)) {
    LC_DEC_CASE(BIT_8, RZE_2, TUPL8_1)
  } else if (chain == LC_CHAIN3(TUPL8_1, BIT_8, RZE_2)) {
    LC_DEC_CASE(TUPL8_1, BIT_8, RZE_2)
  } else if (chain == LC_CHAIN2(BIT_8, RZE_2)) {
    LC_DEC_CASE(BIT_8, RZE_2, 0)
  } else {
    return false;
  }
  return true;
}

// 只下发编码，不等待；压缩长度在流上完成后由 lc_encode_result 读取。
static int lc_encode_launch(unsigned long long chain, const void* input, long long insize,
                            void* output, long long output_capacity, hipStream_t stream)
{
  if (input == nullptr || output == nullptr || insize <= 0) return -1;
  const long long chunks = (insize + CS - 1) / CS;
  if (output_capacity < lc_max_compressed_size(insize)) return -2;

  int dev; LcDev* info;
  if (lc_device_info(dev, info) != 0) return -3;
  if (lc_ensure_scratch(dev, chunks, stream) != 0) return -4;
  *(volatile long long*)g_scratch.h_outsize = -1;

  // 固定链：carry 两块交替。本次用的一块已在上次调用（或扩容时）清零，kernel 顺手清零另一块，
  // 省掉每次的 memset；压缩长度由 kernel 直接写进映射的锁页内存，省掉 D2H 拷贝。
  long long* const cur = g_scratch.d_carry[g_scratch.parity];
  long long* const nxt = g_scratch.d_carry[g_scratch.parity ^ 1];
  if (lc_launch_encode_fixed(chain, info->cus, stream, (const byte*)input, insize, (byte*)output,
                             g_scratch.d_outsize_mapped, cur, nxt, g_scratch.carry_chunks)) {
    g_scratch.parity ^= 1;
  } else {
    // 通用 kernel 共用全局 g_chunk_counter：加锁并在锁内等它跑完，避免不同流并发时互相踩。
    std::lock_guard<std::mutex> lock(g_generic_mutex);
    if (hipMemsetAsync(g_scratch.d_carry_generic, 0, chunks * sizeof(long long), stream) != hipSuccess) return -5;
    d_reset<<<1, 1, 0, stream>>>();
    d_encode<<<info->blocks_generic, TPB, 0, stream>>>(
        chain, (const byte*)input, insize, (byte*)output, g_scratch.d_outsize_mapped, g_scratch.d_carry_generic);
    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) return -6;
  }
  return hipGetLastError() == hipSuccess ? 0 : -6;
}

static int lc_encode_impl(unsigned long long chain, const void* input, long long insize,
                          void* output, long long output_capacity, long long* host_outsize,
                          hipStream_t stream)
{
  if (host_outsize == nullptr) return -1;
  const int rc = lc_encode_launch(chain, input, insize, output, output_capacity, stream);
  if (rc != 0) return rc;
  if (hipStreamSynchronize(stream) != hipSuccess) return -6;
  *host_outsize = *(volatile long long*)g_scratch.h_outsize;
  return 0;
}

static int lc_decode_impl(unsigned long long chain, const void* input, long long insize,
                          void* output, long long output_capacity, long long* host_outsize,
                          hipStream_t stream)
{
  if (input == nullptr || output == nullptr || host_outsize == nullptr || insize <= 0) return -1;
  if (output_capacity <= 0) return -3;

  int dev; LcDev* info;
  if (lc_device_info(dev, info) != 0) return -4;
  if (lc_ensure_scratch(dev, 1, stream) != 0) return -5;

  if (!lc_launch_decode_fixed(chain, info->cus, stream, (const byte*)input,
                              (byte*)output, g_scratch.d_outsize)) {
    // 通用 kernel 共用全局 g_chunk_counter：加锁并在锁内等它跑完（同编码）。
    std::lock_guard<std::mutex> lock(g_generic_mutex);
    d_reset<<<1, 1, 0, stream>>>();
    d_decode<<<info->blocks_generic, TPB, 0, stream>>>(
        chain, (const byte*)input, (byte*)output, g_scratch.d_outsize);
    if (hipGetLastError() != hipSuccess || hipStreamSynchronize(stream) != hipSuccess) return -6;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) return -6;
  *host_outsize = output_capacity;
  return 0;
}

// 旧 ABI（6 参数，空流）；KVServe 的 lc_legacy_codec.py 走这里。
extern "C" int lc_encode_device(unsigned long long chain, const void* input, long long insize,
                                void* output, long long output_capacity, long long* host_outsize)
{
  return lc_encode_impl(chain, input, insize, output, output_capacity, host_outsize, 0);
}

extern "C" int lc_decode_device(unsigned long long chain, const void* input, long long insize,
                                void* output, long long output_capacity, long long* host_outsize)
{
  return lc_decode_impl(chain, input, insize, output, output_capacity, host_outsize, 0);
}

// 带流入口，供后续接入真实运行时（不改变旧 ABI）。
extern "C" int lc_encode_device_stream(unsigned long long chain, const void* input, long long insize,
                                       void* output, long long output_capacity, long long* host_outsize,
                                       void* stream)
{
  return lc_encode_impl(chain, input, insize, output, output_capacity, host_outsize, (hipStream_t)stream);
}

extern "C" int lc_decode_device_stream(unsigned long long chain, const void* input, long long insize,
                                       void* output, long long output_capacity, long long* host_outsize,
                                       void* stream)
{
  return lc_decode_impl(chain, input, insize, output, output_capacity, host_outsize, (hipStream_t)stream);
}

// 异步编码入口：调用方先在同一流上记录事件并等待，再用 lc_encode_result 取压缩长度。
// 这样调用方等的那个事件就是唯一一次 GPU 往返。约束：须与 lc_encode_result 在同一主机线程调用，
// 且同一主机线程同时只能有一次异步编码未完成（压缩长度与 carry 缓冲按线程各一份）。
// LCRuntimeCodec.encode 在返回前已等待完成，满足该约束。
extern "C" int lc_encode_device_async(unsigned long long chain, const void* input, long long insize,
                                      void* output, long long output_capacity, void* stream)
{
  return lc_encode_launch(chain, input, insize, output, output_capacity, (hipStream_t)stream);
}

extern "C" long long lc_encode_result()
{
  return g_scratch.h_outsize ? *(volatile long long*)g_scratch.h_outsize : -1;
}


// Private prepared-plan ABI: one independent scratch/result per slot.
struct LcGraphPlan {
  int device,cus,enc_grid,dec_grid;
  unsigned long long chain;long long n,chunks;
  long long *carry0=nullptr,*carry1=nullptr,*d_size=nullptr,*h_size=nullptr,*mapped=nullptr;
  byte* scratch=nullptr;
};
static void lc_graphplan_release(LcGraphPlan* p){
  if(!p)return;
  if(p->carry0)hipFree(p->carry0);if(p->carry1)hipFree(p->carry1);
  if(p->d_size)hipFree(p->d_size);if(p->scratch)hipFree(p->scratch);
  if(p->h_size)hipHostFree(p->h_size);delete p;
}
extern "C" void* lc_graphplan_create(unsigned long long chain,long long n) {
  if(chain!=LC_CHAIN3(TUPL8_1,BIT_8,RZE_2)||n<=0)return nullptr;
  int dev;LcDev* info;if(lc_device_info(dev,info))return nullptr;
  auto* p=new LcGraphPlan{};p->device=dev;p->cus=info->cus;p->chain=chain;p->n=n;p->chunks=(n+CS-1)/CS;
  p->enc_grid=fx_grid(d_encode_fx<TUPL8_1,BIT_8,RZE_2>,p->cus);
  p->dec_grid=fx_grid(d_decode_fx<TUPL8_1,BIT_8,RZE_2>,p->cus);
  if(hipMalloc((void**)&p->carry0,p->chunks*8)!=hipSuccess||hipMalloc((void**)&p->carry1,p->chunks*8)!=hipSuccess||
     hipMalloc((void**)&p->d_size,8)!=hipSuccess||hipMalloc((void**)&p->scratch,CS+64)!=hipSuccess||
     hipHostMalloc((void**)&p->h_size,8,hipHostMallocMapped|hipHostMallocCoherent)!=hipSuccess||
     hipHostGetDevicePointer((void**)&p->mapped,p->h_size,0)!=hipSuccess){lc_graphplan_release(p);return nullptr;}
  *p->h_size=-1;return p;
}
extern "C" int lc_graphplan_encode(void* handle,const void* in,void* out,long long capacity,void* stream){
  auto* p=(LcGraphPlan*)handle;if(!p||!in||!out||capacity<lc_max_compressed_size(p->n))return -1;
  hipStream_t s=(hipStream_t)stream;
  if(hipMemsetAsync(p->carry0,0,p->chunks*8,s)!=hipSuccess)return -2;
  d_encode_fx<TUPL8_1,BIT_8,RZE_2><<<p->enc_grid,TPB,0,s>>>((const byte*)in,p->n,(byte*)out,p->mapped,p->carry0,p->carry1,p->chunks,p->scratch);
  return hipGetLastError()==hipSuccess?0:-3;
}
extern "C" int lc_graphplan_decode(void* handle,const void* in,void* out,void* stream){
  auto* p=(LcGraphPlan*)handle;if(!p||!in||!out)return -1;
  d_decode_fx<TUPL8_1,BIT_8,RZE_2><<<p->dec_grid,TPB,0,(hipStream_t)stream>>>((const byte*)in,(byte*)out,p->d_size);
  return hipGetLastError()==hipSuccess?0:-2;
}
extern "C" unsigned long long lc_graphplan_host_size_ptr(void* handle){return (unsigned long long)((LcGraphPlan*)handle)->h_size;}
extern "C" long long lc_graphplan_result(void* handle){auto* p=(LcGraphPlan*)handle;return p?*(volatile long long*)p->h_size:-1;}
extern "C" void lc_graphplan_destroy(void* handle){
  auto* p=(LcGraphPlan*)handle;if(!p)return;
  lc_graphplan_release(p);
}


// Optional low-latency submit/wait for RNG-free fixed-profile graph executables.
extern "C" int lc_graph_submit(void* executable,void* event,void* stream){
  if(!executable||!event)return -1;
  hipError_t e=hipGraphLaunch((hipGraphExec_t)executable,(hipStream_t)stream);
  if(e!=hipSuccess)return (int)e;
  return (int)hipEventRecord((hipEvent_t)event,(hipStream_t)stream);
}
extern "C" int lc_event_wait(void* event,int spin){
  if(!event)return -1;
  if(!spin)return (int)hipEventSynchronize((hipEvent_t)event);
  const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
  unsigned count=0;
  for(;;){
    hipError_t e=hipEventQuery((hipEvent_t)event);
    if(e==hipSuccess)return 0;
    if(e!=hipErrorNotReady)return (int)e;
    if((++count&4095)==0&&std::chrono::steady_clock::now()>deadline)return -99;
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
  }
}


// Coherent command/completion control: idx[0:4], encode/decode flags[4:6], generation[6].
struct LcControl { long long* host=nullptr;long long* mapped=nullptr; };
extern "C" void* lc_control_create(){
  auto* p=new LcControl{};
  if(hipHostMalloc((void**)&p->host,64,hipHostMallocMapped|hipHostMallocCoherent)!=hipSuccess){delete p;return nullptr;}
  if(hipHostGetDevicePointer((void**)&p->mapped,p->host,0)!=hipSuccess){hipHostFree(p->host);delete p;return nullptr;}
  for(int i=0;i<8;i++)p->host[i]=0;return p;
}
extern "C" unsigned long long lc_control_host(void* h){return (unsigned long long)((LcControl*)h)->host;}
extern "C" unsigned long long lc_control_mapped(void* h){return (unsigned long long)((LcControl*)h)->mapped;}
extern "C" void lc_control_commit(void* h){auto* p=(LcControl*)h;__atomic_add_fetch(p->host+6,1LL,__ATOMIC_RELEASE);}
extern "C" int lc_control_submit(void* executable,void* stream,void* control,int phase,void* kplan,void* vplan){
  auto* p=(LcControl*)control;if(!p||!executable||phase<0||phase>2)return -1;
  if(phase!=1){
    __atomic_store_n(p->host+4,0LL,__ATOMIC_RELEASE);
    ((LcGraphPlan*)kplan)->h_size[0]=-1;((LcGraphPlan*)vplan)->h_size[0]=-1;
    lc_control_commit(p);
  }
  if(phase!=0)__atomic_store_n(p->host+5,0LL,__ATOMIC_RELEASE);
  return (int)hipGraphLaunch((hipGraphExec_t)executable,(hipStream_t)stream);
}
extern "C" int lc_control_query(void* h,int phase){auto* p=(LcControl*)h;return __atomic_load_n(p->host+4+phase,__ATOMIC_ACQUIRE)==1;}
extern "C" int lc_control_wait(void* h,int phase){
  auto* p=(LcControl*)h;if(!p||phase<0||phase>1)return -1;
  const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);unsigned count=0;
  while(__atomic_load_n(p->host+4+phase,__ATOMIC_ACQUIRE)!=1){
    if((++count&4095)==0&&std::chrono::steady_clock::now()>deadline)return -99;
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
  }
  return 0;
}
extern "C" void lc_control_destroy(void* h){auto* p=(LcControl*)h;if(!p)return;hipHostFree(p->host);delete p;}

// Fixed 16-layer N256/H8/D128 graph path. Decode a 16 KiB symbol chunk
// directly into the target cache while the reconstructed symbols are in LDS.
namespace {
constexpr int P0RowsPerChunk = CS / 128;
constexpr int P0Chunks = (16 * 256 * 8 * 128) / CS;
static_assert(CS == 16384, "P0 frame geometry changed");

__device__ __forceinline__ uint16_t p0_bf_bits(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float p0_bf_float(uint16_t x) {
    return __uint_as_float(uint32_t(x) << 16);
}
__device__ __forceinline__ float p0_round(float x) { return p0_bf_float(p0_bf_bits(x)); }

__device__ __forceinline__ void p0_inverse(float (&v)[4], int lane) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = v[i];
        #pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            float b = __shfl_xor(a, step, 32);
            a = p0_round(lane & step ? b-a : a+b);
        }
        v[i] = a;
    }
    float a=p0_round(v[0]+v[1]), b=p0_round(v[0]-v[1]);
    float c=p0_round(v[2]+v[3]), d=p0_round(v[2]-v[3]);
    constexpr float norm=0.08838834764831845f;
    v[0]=p0_round(p0_round(a+c)*norm);
    v[1]=p0_round(p0_round(b+d)*norm);
    v[2]=p0_round(p0_round(a-c)*norm);
    v[3]=p0_round(p0_round(b-d)*norm);
}

template<bool Transposed>
__device__ __forceinline__ void p0_restore_rows(
        const byte* q, const int64_t* tables, const int64_t* stats,
        const int64_t* pages, int chunk) {
    const int layer = chunk / 16;
    const int start_row = (chunk % 16) * P0RowsPerChunk;
    const auto* t = tables + layer * 11;
    auto* cache = reinterpret_cast<uint16_t*>(t[0]);
    const auto* order = reinterpret_cast<const int64_t*>(t[2]);
    const int lane = threadIdx.x % 32, row_thread = threadIdx.x / 32;
    const int rows_per_iteration = TPB / 32;
    #pragma unroll 2
    for (int r = row_thread; r < P0RowsPerChunk; r += rows_per_iteration) {
        const int row = start_row + r, token = row / 8, head = row % 8;
        const auto* m = stats + (layer * 8 + head) * 3;
        const auto* minimum = reinterpret_cast<const uint16_t*>(m[0]);
        const auto* scale = reinterpret_cast<const uint16_t*>(m[1]);
        const auto* signs = reinterpret_cast<const uint16_t*>(t[1]) + head * 128;
        const int64_t offset = pages[token/t[10]]*t[5] + order[head]*t[6] + (token%t[10])*t[7];
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i*32, index = r*128+d, param = m[2] ? d : token;
            const int at = Transposed ? index/8 + (index%8)*(CS/8) : index;
            v[i] = p0_round(p0_round(float(q[at])*p0_bf_float(scale[param])) + p0_bf_float(minimum[param]));
        }
        p0_inverse(v,lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane+i*32;
            cache[offset+d] = p0_bf_bits(v[i] * p0_bf_float(signs[d]));
        }
    }
}

template<bool Transposed, bool Key, int TileMode>
__device__ __forceinline__ void p0_restore_hoisted(
        const byte* q, const int64_t* tables, const int64_t* stats,
        const int64_t* pages, int chunk) {
    const int layer = chunk / 16;
    const int start_row = (chunk % 16) * P0RowsPerChunk;
    const auto* t = tables + layer * 11;
    auto* cache = reinterpret_cast<uint16_t*>(t[0]);
    const auto* order = reinterpret_cast<const int64_t*>(t[2]);
    const int lane = threadIdx.x & 31, row_thread = threadIdx.x / 32;
    const int head = row_thread & 7;
    const auto* m = stats + (layer * 8 + head) * 3;
    const auto* minimum = reinterpret_cast<const uint16_t*>(m[0]);
    const auto* scale = reinterpret_cast<const uint16_t*>(m[1]);
    const auto* signs = reinterpret_cast<const uint16_t*>(t[1]) + head * 128;
    const int64_t head_offset = order[head]*t[6];
    const int rows_per_iteration = TPB / 32;
    static_assert((TPB / 32) % 8 == 0, "Fixed head mapping");
    float sign[4], lower[4], factor[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane+i*32;
        sign[i] = p0_bf_float(signs[d]);
        if constexpr (Key) {
            lower[i] = p0_bf_float(minimum[d]);
            factor[i] = p0_bf_float(scale[d]);
        }
    }
    int64_t first_offset=0;
    if constexpr(TileMode&1) {
        const int token=(start_row+row_thread)/8;
        first_offset=pages[(chunk%16)/4]*t[5]+head_offset+(token&63)*t[7];
    }
    #pragma unroll 2
    for (int r = row_thread; r < P0RowsPerChunk; r += rows_per_iteration) {
        const int token = (start_row+r) / 8;
        const int64_t offset = (TileMode&1) ? first_offset+(r-row_thread)/8*t[7]
            : pages[token>>6]*t[5]+head_offset+(token&63)*t[7];
        float v[4], lo = 0, step = 0;
        if constexpr (!Key) {
            lo = p0_bf_float(minimum[token]);
            step = p0_bf_float(scale[token]);
        }
        if constexpr(Transposed && (TileMode&2)) {
            const auto* row_plane=q+(lane%8)*(CS/8)+r*16;
            const auto words=*reinterpret_cast<const uint4*>(row_plane);
            const unsigned int stripes[4]={words.x,words.y,words.z,words.w};
            const int shift=(lane/8)*8;
            #pragma unroll
            for(int i=0;i<4;++i) {
                const float mn=Key?lower[i]:lo, sc=Key?factor[i]:step;
                const int code=(stripes[i]>>shift)&255;
                v[i]=p0_round(p0_round(float(code)*sc)+mn);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = lane + i*32, index = r*128+d;
                const int at = Transposed ? index/8 + (index%8)*(CS/8) : index;
                const float mn = Key ? lower[i] : lo, sc = Key ? factor[i] : step;
                v[i] = p0_round(p0_round(float(q[at])*sc)+mn);
            }
        }
        p0_inverse(v,lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            cache[offset+lane+i*32] = p0_bf_bits(v[i]*sign[i]);
    }
}

template<bool Transposed, bool Hoisted, int TileMode=0>
__device__ __forceinline__ void p0_restore_select(
        const byte* q, const int64_t* tables, const int64_t* stats,
        const int64_t* pages, int chunk, bool value) {
    if constexpr (Hoisted) {
        if (value) p0_restore_hoisted<Transposed,false,TileMode>(q,tables,stats,pages,chunk);
        else p0_restore_hoisted<Transposed,true,TileMode>(q,tables,stats,pages,chunk);
    } else p0_restore_rows<Transposed>(q,tables,stats,pages,chunk);
}


// Read offsets from the compressed frames on decode. Scratch is bound per
// graph, so this also works when the frame was produced by another process.
__global__ __launch_bounds__(TPB) void p0_offsets_block(
        const byte* k,const byte* v,int* offsets) {
    __shared__ int scratch[WS+1];
    const byte* frame=blockIdx.x ? v : k;
    const auto* sizes=reinterpret_cast<const unsigned short*>(frame+sizeof(long long));
    const int t=threadIdx.x;
    const int count=t<P0Chunks ? sizes[t] : 0;
    const int inclusive=block_prefix_sum(count,scratch);
    if (t<P0Chunks) offsets[blockIdx.x*P0Chunks+t]=inclusive-count;
}

__global__ __launch_bounds__(WS) void p0_offsets_wave(
        const byte* k,const byte* v,int* offsets) {
    static_assert(P0Chunks%WS==0);
    const byte* frame=blockIdx.x ? v : k;
    const auto* sizes=reinterpret_cast<const unsigned short*>(frame+sizeof(long long));
    const int lane=threadIdx.x;
    int before=0;
    #pragma unroll
    for(int band=0;band<P0Chunks/WS;++band) {
        const int chunk=band*WS+lane;
        const int count=sizes[chunk];
        const int inclusive=fx_wave_scan(count);
        offsets[blockIdx.x*P0Chunks+chunk]=before+inclusive-count;
        before+=__shfl(inclusive,WS-1,WS);
    }
}
template<bool StageRows, bool Hoisted = false, int OffsetMode=0, int TileMode=0>
static __global__ __launch_bounds__(TPB, 2) void p0_decode_scatter(
        const byte* k, const byte* v,
        const int64_t* kt, const int64_t* vt, const int64_t* km, const int64_t* vm,
        const int64_t* pages, const int* offsets=nullptr) {
    alignas(16) __shared__ long long abuf[CS/sizeof(long long)];
    __shared__ long long tbuf[(StageRows && FX_TEMP_BYTES < CS ? CS : FX_TEMP_BYTES)/sizeof(long long)];
    byte* const a = reinterpret_cast<byte*>(abuf);
    byte* const temp = reinterpret_cast<byte*>(tbuf);
    const bool value = blockIdx.x & 1;
    const int chunk = blockIdx.x / 2;
    const byte* input = value ? v : k;
    const int64_t* tables = value ? vt : kt;
    const int64_t* stats = value ? vm : km;
    if (*reinterpret_cast<const long long*>(input) != P0Chunks * CS) __trap();
    const auto* sizes = reinterpret_cast<const unsigned short*>(input + sizeof(long long));
    const byte* data = reinterpret_cast<const byte*>(sizes + P0Chunks);
    long long offset=0;
    if constexpr(OffsetMode==1) {
        offset=offsets[(value?P0Chunks:0)+chunk];
    } else if constexpr(OffsetMode==2) {
        __shared__ int chunk_offset;
        if (threadIdx.x<WS) {
            int total=0;
            #pragma unroll
            for(int i=threadIdx.x;i<P0Chunks;i+=WS)
                total+=i<chunk ? sizes[i] : 0;
            #pragma unroll
            for(int d=WS/2;d;d/=2) total+=__shfl_xor(total,d,WS);
            if (threadIdx.x==0) chunk_offset=total;
        }
        __syncthreads();
        offset=chunk_offset;
    } else {
        long long prefix=0;
        for (int i=threadIdx.x; i<chunk; i+=TPB) prefix+=sizes[i];
        offset=block_sum_reduction(prefix,reinterpret_cast<long long*>(temp+FX_RED_OFF));
    }
    int length = sizes[chunk];
    if (length <= 0 || length > CS) __trap();
    fx_g2s(a, data+offset, length);
    __syncthreads();
    if (length == CS) {
        p0_restore_select<false,Hoisted,TileMode>(a,tables,stats,pages,chunk,value);
    } else {
        fx_irze2_ibit8_decode<true>(length,a,reinterpret_cast<unsigned long long*>(a),temp);
        __syncthreads();
        if (length != CS) __trap();
        if constexpr (StageRows) {
            fx_itupl8_store_full(reinterpret_cast<unsigned long long*>(temp),a);
            __syncthreads();
            p0_restore_select<false,Hoisted,TileMode>(temp,tables,stats,pages,chunk,value);
        } else {
            p0_restore_select<true,Hoisted,TileMode>(a,tables,stats,pages,chunk,value);
        }
    }
}
// Preserve the BF16 rounding at every butterfly step. All lanes in a wave
// use the same path so the packed lane exchanges also see the fallback lanes.
__device__ __forceinline__ uint32_t p0_restore_rne_word(float x) {
    const uint32_t raw = __float_as_uint(x);
    return raw + 0x7fffu + ((raw >> 16) & 1u);
}

template<bool Finite>
__device__ __forceinline__ float p0_restore_round(float x) {
    if constexpr (Finite)
        return __uint_as_float(p0_restore_rne_word(x) & 0xffff0000u);
    return p0_round(x);
}

template<bool Finite>
__device__ __forceinline__ uint32_t p0_restore_pack(float a,float b) {
    if constexpr (Finite)
        return (p0_restore_rne_word(a) >> 16) | (p0_restore_rne_word(b) & 0xffff0000u);
    return uint32_t(p0_bf_bits(a)) | (uint32_t(p0_bf_bits(b)) << 16);
}

__device__ __forceinline__ float p0_restore_low(uint32_t x) {
    return __uint_as_float(x << 16);
}
__device__ __forceinline__ float p0_restore_high(uint32_t x) {
    return __uint_as_float(x & 0xffff0000u);
}

template<int Step, bool Finite, bool Quad>
__device__ __forceinline__ uint32_t p0_restore_pair_step(uint32_t p,int lane) {
    uint32_t other;
    if constexpr (Quad && Step <= 2) {
        constexpr int perm = Step == 1 ? 0xb1 : 0x4e;
        other = __builtin_amdgcn_mov_dpp(p,perm,0xf,0xf,false);
    } else {
        other = __hip_ds_swizzle(p,(Step << 10) | 31);
    }
    const float a = p0_restore_low(p), b = p0_restore_high(p);
    const float x = p0_restore_low(other), y = p0_restore_high(other);
    return (lane & Step) ? p0_restore_pack<Finite>(x-a,y-b)
                         : p0_restore_pack<Finite>(a+x,b+y);
}

template<bool Finite, bool Quad>
__device__ __forceinline__ uint32_t p0_restore_exchange(uint32_t x,int lane) {
    x = p0_restore_pair_step<1,Finite,Quad>(x,lane);
    x = p0_restore_pair_step<2,Finite,Quad>(x,lane);
    x = p0_restore_pair_step<4,Finite,Quad>(x,lane);
    x = p0_restore_pair_step<8,Finite,Quad>(x,lane);
    return p0_restore_pair_step<16,Finite,Quad>(x,lane);
}

template<bool Finite, bool Quad, bool Adjacent, bool Pairs>
__device__ __forceinline__ void p0_restore_inverse_impl(float (&v)[4],int lane) {
    if constexpr (Adjacent) {
        const uint32_t lo = p0_restore_exchange<Finite,Quad>(
            p0_restore_pack<Finite>(v[0]+v[1],v[0]-v[1]),lane);
        const uint32_t hi = p0_restore_exchange<Finite,Quad>(
            p0_restore_pack<Finite>(v[2]+v[3],v[2]-v[3]),lane);
        const float a = p0_restore_low(lo), b = p0_restore_high(lo);
        const float c = p0_restore_low(hi), d = p0_restore_high(hi);
        v[0] = p0_restore_round<Finite>(a+c);
        v[1] = p0_restore_round<Finite>(b+d);
        v[2] = p0_restore_round<Finite>(a-c);
        v[3] = p0_restore_round<Finite>(b-d);
    } else {
        if constexpr (Pairs) {
            const uint32_t lo = p0_restore_exchange<Finite,Quad>(
                p0_restore_pack<Finite>(v[0],v[1]),lane);
            const uint32_t hi = p0_restore_exchange<Finite,Quad>(
                p0_restore_pack<Finite>(v[2],v[3]),lane);
            v[0] = p0_restore_low(lo);
            v[1] = p0_restore_high(lo);
            v[2] = p0_restore_low(hi);
            v[3] = p0_restore_high(hi);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = v[i];
                #pragma unroll
                for (int step = 1; step < 32; step *= 2) {
                    const float b = __shfl_xor(a,step,32);
                    a = p0_restore_round<Finite>((lane & step) ? b-a : a+b);
                }
                v[i] = a;
            }
        }
        const float a = p0_restore_round<Finite>(v[0]+v[1]);
        const float b = p0_restore_round<Finite>(v[0]-v[1]);
        const float c = p0_restore_round<Finite>(v[2]+v[3]);
        const float d = p0_restore_round<Finite>(v[2]-v[3]);
        v[0] = p0_restore_round<Finite>(a+c);
        v[1] = p0_restore_round<Finite>(b+d);
        v[2] = p0_restore_round<Finite>(a-c);
        v[3] = p0_restore_round<Finite>(b-d);
    }
    constexpr float norm = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        v[i] = p0_restore_round<Finite>(v[i]*norm);
}

template<int Flags>
__device__ __forceinline__ void p0_restore_inverse_fast(float (&v)[4],int lane) {
    constexpr bool Adjacent = (Flags & 16) != 0;
    constexpr bool Pairs = (Flags & 1) != 0;
    constexpr bool Quad = (Flags & 4) != 0;
    if constexpr (Flags & 2) {
        bool safe = true;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            // Each input is rounded BF16; 2^113 leaves room for all seven sums.
            safe &= (__float_as_uint(v[i]) & 0x7f800000u) < 0x78000000u;
        }
        if (__all(safe)) {
            p0_restore_inverse_impl<true,Quad,Adjacent,Pairs>(v,lane);
            return;
        }
        if constexpr (!Adjacent) {
            p0_inverse(v,lane);
            return;
        }
    }
    if constexpr (Adjacent || Pairs)
        p0_restore_inverse_impl<false,Quad,Adjacent,Pairs>(v,lane);
    else
        p0_inverse(v,lane);
}

template<bool Flip>
__device__ __forceinline__ uint16_t p0_restore_apply_sign(float v,uint16_t sign) {
    if constexpr (Flip) {
        const uint16_t bits = __float_as_uint(v) >> 16;
        // The reference BF16 conversion always canonicalizes NaNs.
        return bits == 0x7fc0u ? bits : (bits ^ (sign & 0x8000u));
    }
    return p0_bf_bits(v*p0_bf_float(sign));
}

template<bool Adjacent>
__device__ __forceinline__ int p0_restore_column(int lane,int i) {
    if constexpr (Adjacent) return 2*lane+(i&1)+64*(i/2);
    return lane+i*32;
}


__device__ __forceinline__ bool p0_restore_params_bounded(float lo,float sc) {
    // The largest code is 255. Both the rounded product and the add
    // are bounded tightly enough for all seven inverse butterfly steps.
    return fabsf(lo) < 0x1p105f && fabsf(sc) < 0x1p97f;
}

template<bool Adjacent,bool Key,bool Finite>
__device__ __forceinline__ void p0_restore_dequant_row(
        const byte* q,int row,int lane,const float (&lower)[4],const float (&factor)[4],
        float lo,float step,float (&v)[4]) {
    if constexpr (Adjacent) {
        #pragma unroll
        for (int j=0;j<2;++j) {
            uint16_t codes;
            __builtin_memcpy(&codes,__builtin_assume_aligned(q+row*128+2*lane+64*j,2),2);
            const float mn0=Key?lower[2*j]:lo, mn1=Key?lower[2*j+1]:lo;
            const float sc0=Key?factor[2*j]:step, sc1=Key?factor[2*j+1]:step;
            v[2*j]=p0_restore_round<Finite>(p0_restore_round<Finite>(float(codes&255u)*sc0)+mn0);
            v[2*j+1]=p0_restore_round<Finite>(p0_restore_round<Finite>(float(codes>>8)*sc1)+mn1);
        }
    } else {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const float mn=Key?lower[i]:lo, sc=Key?factor[i]:step;
            v[i]=p0_restore_round<Finite>(p0_restore_round<Finite>(float(q[row*128+lane+32*i])*sc)+mn);
        }
    }
}

template<bool Key,int Flags>
__device__ __forceinline__ void p0_restore_candidate(
        const byte* q,const int64_t* tables,const int64_t* stats,
        const int64_t* pages,int chunk) {
    constexpr bool Adjacent = (Flags & 16) != 0;
    constexpr bool Flip = (Flags & 8) != 0;
    const int layer = chunk/16, start = (chunk%16)*P0RowsPerChunk;
    const auto* table = tables+layer*11;
    auto* cache = reinterpret_cast<uint16_t*>(table[0]);
    const auto* order = reinterpret_cast<const int64_t*>(table[2]);
    const int lane = threadIdx.x%32, row_thread = threadIdx.x/32, head = row_thread%8;
    const auto* meta = stats+(layer*8+head)*3;
    const auto* minimum = reinterpret_cast<const uint16_t*>(meta[0]);
    const auto* scale = reinterpret_cast<const uint16_t*>(meta[1]);
    const auto* signs = reinterpret_cast<const uint16_t*>(table[1])+head*128;
    const int64_t row_stride = table[7];
    const int64_t first = pages[(chunk%16)/4]*table[5]+order[head]*table[6]
                        + (((start+row_thread)/8)&63)*row_stride;
    constexpr int Rows = TPB/32;
    static_assert(Rows%8==0);
    uint16_t sign[4];
    float lower[4], factor[4];
    #pragma unroll
    for (int i=0;i<4;++i) {
        const int d=p0_restore_column<Adjacent>(lane,i);
        sign[i]=signs[d];
        if constexpr (Key) {
            lower[i]=p0_bf_float(minimum[d]);
            factor[i]=p0_bf_float(scale[d]);
        }
    }
    bool key_safe = true;
    if constexpr (Key) {
        #pragma unroll
        for (int i=0;i<4;++i)
            key_safe &= p0_restore_params_bounded(lower[i],factor[i]);
        key_safe = __all(key_safe);
    }
    #pragma unroll 2
    for (int row=row_thread;row<P0RowsPerChunk;row+=Rows) {
        const int token=(start+row)/8;
        auto* dst=cache+first+(row-row_thread)/8*row_stride;
        float lo=0,step=0,v[4];
        if constexpr (!Key) {
            lo=p0_bf_float(minimum[token]);
            step=p0_bf_float(scale[token]);
        }
        const bool safe = Key ? key_safe : __all(p0_restore_params_bounded(lo,step));
        constexpr bool Quad = (Flags & 4) != 0;
        constexpr bool Pairs = (Flags & 1) != 0;
        if (safe) {
            p0_restore_dequant_row<Adjacent,Key,(Flags & 64) != 0>(
                q,row,lane,lower,factor,lo,step,v);
            p0_restore_inverse_impl<true,Quad,Adjacent,Pairs>(v,lane);
        } else {
            p0_restore_dequant_row<Adjacent,Key,false>(q,row,lane,lower,factor,lo,step,v);
            if constexpr (Adjacent) p0_restore_inverse_impl<false,Quad,true,Pairs>(v,lane);
            else p0_inverse(v,lane);
        }

        if constexpr (Adjacent) {
            #pragma unroll
            for (int j=0;j<2;++j) {
                const uint32_t a=p0_restore_apply_sign<Flip>(v[2*j],sign[2*j]);
                const uint32_t b=p0_restore_apply_sign<Flip>(v[2*j+1],sign[2*j+1]);
                const uint32_t word=a|(b<<16);
                __builtin_memcpy(__builtin_assume_aligned(dst+2*lane+64*j,4),&word,4);
            }
        } else {
            #pragma unroll
            for (int i=0;i<4;++i)
                dst[lane+32*i]=p0_restore_apply_sign<Flip>(v[i],sign[i]);
        }
    }
}

template<int Flags>
static __global__ __launch_bounds__(TPB, 2) void p0_decode_inverse_candidate(
        const byte* k, const byte* v,
        const int64_t* kt, const int64_t* vt, const int64_t* km, const int64_t* vm,
        const int64_t* pages, const int* offsets=nullptr) {
    alignas(16) __shared__ long long abuf[CS/sizeof(long long)];
    __shared__ long long tbuf[(FX_TEMP_BYTES < CS ? CS : FX_TEMP_BYTES)/sizeof(long long)];
    byte* const a = reinterpret_cast<byte*>(abuf);
    byte* const temp = reinterpret_cast<byte*>(tbuf);
    const bool value = blockIdx.x & 1;
    const int chunk = blockIdx.x / 2;
    const byte* input = value ? v : k;
    const int64_t* tables = value ? vt : kt;
    const int64_t* stats = value ? vm : km;
    if (*reinterpret_cast<const long long*>(input) != P0Chunks * CS) __trap();
    const auto* sizes = reinterpret_cast<const unsigned short*>(input + sizeof(long long));
    const byte* data = reinterpret_cast<const byte*>(sizes + P0Chunks);
    const int offset = offsets[(value?P0Chunks:0)+chunk];
    int length = sizes[chunk];
    if (length <= 0 || length > CS) __trap();
    fx_g2s(a, data+offset, length);
    __syncthreads();
    const byte* symbols = a;
    if (length != CS) {
        fx_irze2_ibit8_decode<true>(length,a,reinterpret_cast<unsigned long long*>(a),temp);
        __syncthreads();
        if (length != CS) __trap();
        fx_itupl8_store_full(reinterpret_cast<unsigned long long*>(temp),a);
        __syncthreads();
        symbols = temp;
    }
    if (value) p0_restore_candidate<false,Flags>(symbols,tables,stats,pages,chunk);
    else p0_restore_candidate<true,Flags>(symbols,tables,stats,pages,chunk);
}

// Reorder only the LDS placement of decoded TUPL8 symbols. The frame format
// and the byte assigned to each logical (row, channel) are unchanged.
template<int Layout>
__device__ __forceinline__ int p0_handoff_word(int index) {
    constexpr int words_per_plane=CS/64;
    const int plane=index/words_per_plane;
    const int tile=index%words_per_plane;
    const int row=tile/2, half=tile&1;
    if constexpr (Layout==1)
        return plane*words_per_plane+2*(row^plane)+half;
    if constexpr (Layout==2)
        return (row*8+(plane^(row&7)))*2+half;
    return index;
}

template<int Layout>
__device__ __forceinline__ const byte* p0_handoff_plane(const byte* q,int row,int plane) {
    return q+8*p0_handoff_word<Layout>(plane*(CS/64)+2*row);
}

__device__ __forceinline__ void p0_handoff_perm(unsigned long long* dst,const byte* q) {
    const auto* src=reinterpret_cast<const uint32_t*>(q);
    const int lane=threadIdx.x;
    uint32_t words[8];
    #pragma unroll
    for (int i=0;i<8;++i) words[i]=src[i*(CS/32)+lane];
    uint32_t lohi[4][2];
    #pragma unroll
    for (int i=0;i<4;++i) {
        lohi[i][0]=__builtin_amdgcn_perm(words[2*i+1],words[2*i],0x05010400u);
        lohi[i][1]=__builtin_amdgcn_perm(words[2*i+1],words[2*i],0x07030602u);
    }
    #pragma unroll
    for (int i=0;i<4;++i) {
        const uint32_t mask=(i&1)?0x07060302u:0x05040100u;
        const uint32_t lo=__builtin_amdgcn_perm(lohi[1][i/2],lohi[0][i/2],mask);
        const uint32_t hi=__builtin_amdgcn_perm(lohi[3][i/2],lohi[2][i/2],mask);
        dst[4*lane+i]=uint64_t(lo)|(uint64_t(hi)<<32);
    }
}

template<int Layout,int Reader>
__device__ __forceinline__ uint32_t p0_handoff_codes(const byte* q,int row,int lane,
                                                       bool transposed) {
    uint32_t result=0;
    if constexpr (Reader<=1) {
        if constexpr (Reader==1) {
            const auto* words=reinterpret_cast<const uint32_t*>(q+row*128);
            const uint32_t local=words[lane];
            #pragma unroll
            for (int i=0;i<4;++i) {
                const uint32_t value=__shfl(local,(lane>>2)+8*i,32);
                result|=((value>>((lane&3)*8))&255u)<<(8*i);
            }
        } else {
            #pragma unroll
            for (int i=0;i<4;++i) result|=uint32_t(q[row*128+lane+32*i])<<(8*i);
        }
        return result;
    } else {
        if (!transposed) {
            #pragma unroll
            for (int i=0;i<4;++i) result|=uint32_t(q[row*128+lane+32*i])<<(8*i);
            return result;
        }
        const int plane=lane&7, part=lane>>3;
        const byte* src=p0_handoff_plane<Layout>(q,row,plane);
        if constexpr (Reader==2) {
            #pragma unroll
            for (int i=0;i<4;++i) result|=uint32_t(src[4*i+part])<<(8*i);
        } else if constexpr (Reader==3) {
            const uint4 tile=*reinterpret_cast<const uint4*>(src);
            const uint32_t words[4]={tile.x,tile.y,tile.z,tile.w};
            #pragma unroll
            for (int i=0;i<4;++i) result|=((words[i]>>(8*part))&255u)<<(8*i);
        } else {
            const uint32_t local=reinterpret_cast<const uint32_t*>(src)[part];
            #pragma unroll
            for (int i=0;i<4;++i) {
                const uint32_t word=__shfl(local,plane+8*i,32);
                result|=((word>>(8*part))&255u)<<(8*i);
            }
        }
        return result;
    }
}

template <bool INPLACE,int Layout>
static __device__ inline void p0_ze_ibit8_handoff(const byte* const in, const byte* const bitmap,
                                                 unsigned long long* const dst, int* const temp_w, int* const slot)
{
  const int tid = threadIdx.x;
  const int subwarp = tid / 32;
  const int sublane = tid % 32;
  const unsigned short* const data = (const unsigned short*)in;
  FX_HOOK_DECL

  const int bmp = ((const unsigned short*)bitmap)[tid];
  const int cnt = __popc(bmp);
  const int pos = block_prefix_sum(cnt, temp_w) - cnt;
  const int j = tid / 8;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int off = pos + __popc(bmp & ((1 << (4 * r)) - 1));
    slot[fx_slot(4 * (tid % 8) + r, j)] = (off << 4) | ((bmp >> (4 * r)) & 0xF);
  }
  __syncthreads();
  FX_HOOK(9)

  unsigned long long a[4];
#pragma unroll
  for (int it = 0; it < 2; it++) {
    const int k = subwarp + it * (TPB * 2 / 64);
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int e = slot[fx_slot(k, sublane + 32 * h)];
      int p = e >> 4;
      unsigned long long val = 0;
#pragma unroll
      for (int w = 0; w < 4; w++) {
        if ((e >> w) & 1) val |= (unsigned long long)data[p++] << (16 * w);
      }
      a[2 * it + h] = val;
    }
  }
  if constexpr (INPLACE) __syncthreads();
#pragma unroll
  for (int it = 0; it < 2; it++) {
    const int i = subwarp * 64 + sublane + it * TPB * 2;
    fx_bit8_net(a[2 * it], a[2 * it + 1], sublane);
    dst[p0_handoff_word<Layout>(i)] = a[2 * it];
    dst[p0_handoff_word<Layout>(i+32)] = a[2 * it + 1];
  }
  FX_HOOK(10)
}

// 解码：in 为 RZE_2 压缩块，结果（已做 iBIT_8）写 dst；等价于 d_iRZE_2 后接 d_iBIT_8。
template <bool INPLACE,int Layout>
static __device__ inline void p0_irze_ibit8_handoff(int& csize, byte* const in, unsigned long long* const dst,
                                                    byte* const temp)
{
  FX_HOOK_DECL
  const int tid = threadIdx.x;
  int rpos = csize;
  csize = (int)in[--rpos] << 8;  // second byte
  csize |= in[--rpos];  // bottom byte
  // 满块：csize == CS，ushort 无剩余字节

  if (rpos == 0) {
    // 全零块：iBIT_8(0) = 0，直接写 0 到目标
    // 原地时先同步：保证所有线程都已读完末尾 2 字节的长度字段
    if constexpr (INPLACE) __syncthreads();
    for (int i = tid; i < CS / 8; i += TPB) {
      dst[i] = 0;
    }
  } else {
    int* const temp_w = (int*)temp;
    byte* const bitmap = (byte*)&temp_w[WS];
    int* const shared_rpos = (int*)(temp + FX_RED_OFF);

    // 末级、第 3、2 级：单个 wave 解出第 1 级 bitmap（128 字节）并定位第 1 级数据
    if (tid < WS) {
      const int r = fx_re_tail_decode_wave(in, rpos, &bitmap[2048 / sizeof(unsigned short)]);
      if (tid == 0) *shared_rpos = r;
    }
    __syncthreads();
    rpos = *shared_rpos;

    // 第 1 级（1024 字节）：原实现
    d_REdecode<byte, 2048 / sizeof(unsigned short)>(2048 / sizeof(unsigned short), &in[rpos], &bitmap[2048 / sizeof(unsigned short)], &bitmap[0], temp_w);
    __syncthreads();

    FX_HOOK(8)
    // 融合出口：替代 d_ZEdecode + d_iBIT_8
    p0_ze_ibit8_handoff<INPLACE,Layout>(in, bitmap, dst, temp_w, (int*)(temp + FX_SLOT_OFF));
  }
}


template<bool Key,bool Finite>
__device__ __forceinline__ void p0_handoff_dequant(
        uint32_t codes,const float (&lower)[4],const float (&factor)[4],
        float lo,float step,float (&v)[4]) {
    #pragma unroll
    for (int i=0;i<4;++i) {
        const float mn=Key?lower[i]:lo, sc=Key?factor[i]:step;
        const float code=float((codes>>(8*i))&255u);
        v[i]=p0_restore_round<Finite>(p0_restore_round<Finite>(code*sc)+mn);
    }
}

template<bool Key,int Layout,int Reader>
__device__ __forceinline__ void p0_handoff_restore(
        const byte* q,const int64_t* tables,const int64_t* stats,
        const int64_t* pages,int chunk,bool transposed) {
    const int layer = chunk/16, start = (chunk%16)*P0RowsPerChunk;
    const auto* table = tables+layer*11;
    auto* cache = reinterpret_cast<uint16_t*>(table[0]);
    const auto* order = reinterpret_cast<const int64_t*>(table[2]);
    const int lane = threadIdx.x%32, row_thread = threadIdx.x/32, head = row_thread%8;
    const auto* meta = stats+(layer*8+head)*3;
    const auto* minimum = reinterpret_cast<const uint16_t*>(meta[0]);
    const auto* scale = reinterpret_cast<const uint16_t*>(meta[1]);
    const auto* signs = reinterpret_cast<const uint16_t*>(table[1])+head*128;
    const int64_t row_stride = table[7];
    const int64_t first = pages[(chunk%16)/4]*table[5]+order[head]*table[6]
                        + (((start+row_thread)/8)&63)*row_stride;
    constexpr int Rows = TPB/32;
    static_assert(Rows%8==0);
    uint16_t sign[4];
    float lower[4], factor[4];
    #pragma unroll
    for (int i=0;i<4;++i) {
        const int d=lane+32*i;
        sign[i]=signs[d];
        if constexpr (Key) {
            lower[i]=p0_bf_float(minimum[d]);
            factor[i]=p0_bf_float(scale[d]);
        }
    }
    bool key_safe = true;
    if constexpr (Key) {
        #pragma unroll
        for (int i=0;i<4;++i)
            key_safe &= p0_restore_params_bounded(lower[i],factor[i]);
        key_safe = __all(key_safe);
    }
    #pragma unroll 2
    for (int row=row_thread;row<P0RowsPerChunk;row+=Rows) {
        const int token=(start+row)/8;
        auto* dst=cache+first+(row-row_thread)/8*row_stride;
        float lo=0,step=0,v[4];
        if constexpr (!Key) {
            lo=p0_bf_float(minimum[token]);
            step=p0_bf_float(scale[token]);
        }
        const uint32_t codes=p0_handoff_codes<Layout,Reader>(q,row,lane,transposed);
        const bool safe=Key?key_safe:__all(p0_restore_params_bounded(lo,step));
        if (safe) {
            p0_handoff_dequant<Key,true>(codes,lower,factor,lo,step,v);
            p0_restore_inverse_impl<true,false,false,false>(v,lane);
        } else {
            p0_handoff_dequant<Key,false>(codes,lower,factor,lo,step,v);
            p0_inverse(v,lane);
        }
        #pragma unroll
        for (int i=0;i<4;++i)
            dst[lane+32*i]=p0_restore_apply_sign<false>(v[i],sign[i]);
    }
}

template<int Layout,int Reader,bool Perm>
static __global__ __launch_bounds__(TPB, 2) void p0_decode_handoff(
        const byte* k, const byte* v,
        const int64_t* kt, const int64_t* vt, const int64_t* km, const int64_t* vm,
        const int64_t* pages, const int* offsets=nullptr) {
    alignas(16) __shared__ long long abuf[CS/sizeof(long long)];
    constexpr bool Stage=Reader<=1;
    __shared__ long long tbuf[(Stage && FX_TEMP_BYTES < CS ? CS : FX_TEMP_BYTES)/sizeof(long long)];
    byte* const a = reinterpret_cast<byte*>(abuf);
    byte* const temp = reinterpret_cast<byte*>(tbuf);
    const bool value = blockIdx.x & 1;
    const int chunk = blockIdx.x / 2;
    const byte* input = value ? v : k;
    const int64_t* tables = value ? vt : kt;
    const int64_t* stats = value ? vm : km;
    if (*reinterpret_cast<const long long*>(input) != P0Chunks * CS) __trap();
    const auto* sizes = reinterpret_cast<const unsigned short*>(input + sizeof(long long));
    const byte* data = reinterpret_cast<const byte*>(sizes + P0Chunks);
    const int offset = offsets[(value?P0Chunks:0)+chunk];
    int length = sizes[chunk];
    if (length <= 0 || length > CS) __trap();
    fx_g2s(a, data+offset, length);
    __syncthreads();
    const bool compressed=length!=CS;
    const byte* symbols=a;
    if (compressed) {
        if constexpr (Layout!=0)
            p0_irze_ibit8_handoff<true,Layout>(length,a,reinterpret_cast<unsigned long long*>(a),temp);
        else
            fx_irze2_ibit8_decode<true>(length,a,reinterpret_cast<unsigned long long*>(a),temp);
        __syncthreads();
        if (length!=CS) __trap();
        if constexpr (Stage) {
            if constexpr (Perm) p0_handoff_perm(reinterpret_cast<unsigned long long*>(temp),a);
            else fx_itupl8_store_full(reinterpret_cast<unsigned long long*>(temp),a);
            __syncthreads();
            symbols=temp;
        }
    }
    if constexpr (Reader==0) {
        if (value) p0_restore_candidate<false,98>(symbols,tables,stats,pages,chunk);
        else p0_restore_candidate<true,98>(symbols,tables,stats,pages,chunk);
    } else {
        if (value) p0_handoff_restore<false,Layout,Reader>(symbols,tables,stats,pages,chunk,compressed);
        else p0_handoff_restore<true,Layout,Reader>(symbols,tables,stats,pages,chunk,compressed);
    }
}

}

extern "C" int p0_lc_decode_scatter(const void* k, const void* v,
        const int64_t* kt, const int64_t* vt, const int64_t* km, const int64_t* vm,
        const int64_t* pages, int staged, hipStream_t stream) {
    if (staged == 3) p0_decode_scatter<true,true><<<P0Chunks*2,TPB,0,stream>>>(
        (const byte*)k,(const byte*)v,kt,vt,km,vm,pages);
    else if (staged == 2) p0_decode_scatter<false,true><<<P0Chunks*2,TPB,0,stream>>>(
        (const byte*)k,(const byte*)v,kt,vt,km,vm,pages);
    else if (staged == 1) p0_decode_scatter<true><<<P0Chunks*2,TPB,0,stream>>>(
        (const byte*)k,(const byte*)v,kt,vt,km,vm,pages);
    else p0_decode_scatter<false><<<P0Chunks*2,TPB,0,stream>>>(
        (const byte*)k,(const byte*)v,kt,vt,km,vm,pages);
    return int(hipGetLastError());
}

extern "C" int p0_lc_decode_scan(const void* k, const void* v,
        const int64_t* kt,const int64_t* vt,const int64_t* km,const int64_t* vm,
        const int64_t* pages,int* offsets,int mode,hipStream_t stream) {

    if(mode==4) {
        p0_decode_scatter<true,true,0,1><<<P0Chunks*2,TPB,0,stream>>>(
            (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,nullptr);
        return int(hipGetLastError());
    }
    if(mode==5) {
        p0_decode_scatter<false,true,0,2><<<P0Chunks*2,TPB,0,stream>>>(
            (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,nullptr);
        return int(hipGetLastError());
    }
    if(mode==6) {
        p0_decode_scatter<false,true,0,3><<<P0Chunks*2,TPB,0,stream>>>(
            (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,nullptr);
        return int(hipGetLastError());
    }
    if(mode==7 || mode==8) {
        p0_offsets_block<<<2,TPB,0,stream>>>((const byte*)k,(const byte*)v,offsets);
        const auto rc=hipGetLastError();
        if(rc!=hipSuccess) return int(rc);
        if(mode==7)
            p0_decode_scatter<true,true,1,1><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
        else
            p0_decode_scatter<false,true,1,3><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
        return int(hipGetLastError());
    }
    if(mode<1 || mode>3) return -1;
    if(mode==3) {
        p0_decode_scatter<true,true,2><<<P0Chunks*2,TPB,0,stream>>>(
            (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,nullptr);
        return int(hipGetLastError());
    }
    if(mode==1)
        p0_offsets_block<<<2,TPB,0,stream>>>((const byte*)k,(const byte*)v,offsets);
    else
        p0_offsets_wave<<<2,WS,0,stream>>>((const byte*)k,(const byte*)v,offsets);
    const auto rc=hipGetLastError();
    if(rc!=hipSuccess) return int(rc);
    p0_decode_scatter<true,true,1><<<P0Chunks*2,TPB,0,stream>>>(
        (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
    return int(hipGetLastError());
}
extern "C" int p0_decode_inverse_launch(const void* k,const void* v,
    const int64_t* kt,const int64_t* vt,const int64_t* km,const int64_t* vm,
    const int64_t* pages,int* offsets,int flags,hipStream_t stream) {
    p0_offsets_block<<<2,TPB,0,stream>>>((const byte*)k,(const byte*)v,offsets);
    const auto rc=hipGetLastError();
    if (rc!=hipSuccess) return int(rc);
    switch (flags) {
        case 39:
            p0_decode_inverse_candidate<39><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        case 103:
            p0_decode_inverse_candidate<103><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        case 98:
            p0_decode_inverse_candidate<98><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        case 111:
            p0_decode_inverse_candidate<111><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        case 126:
            p0_decode_inverse_candidate<126><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        default: return -1;
    }
    return int(hipGetLastError());
}

extern "C" int p0_decode_handoff_launch(const void* k,const void* v,
    const int64_t* kt,const int64_t* vt,const int64_t* km,const int64_t* vm,
    const int64_t* pages,int* offsets,int mode,hipStream_t stream) {
    p0_offsets_block<<<2,TPB,0,stream>>>((const byte*)k,(const byte*)v,offsets);
    const auto rc=hipGetLastError();
    if (rc!=hipSuccess) return int(rc);
    switch (mode) {
        case 1:
            p0_decode_handoff<0,0,true><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        case 2:
            p0_decode_handoff<0,1,true><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        case 3:
            p0_decode_handoff<0,2,false><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        case 4:
            p0_decode_handoff<0,4,false><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        case 5:
            p0_decode_handoff<1,2,false><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        case 6:
            p0_decode_handoff<1,3,false><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        case 7:
            p0_decode_handoff<1,4,false><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        case 8:
            p0_decode_handoff<2,4,false><<<P0Chunks*2,TPB,0,stream>>>(
                (const byte*)k,(const byte*)v,kt,vt,km,vm,pages,offsets);
            break;
        default: return -1;
    }
    return int(hipGetLastError());
}

__device__ __forceinline__ void p0_recovery_perm16(unsigned long long* dst,const byte* q) {
    const auto* src=reinterpret_cast<const uint32_t*>(q);
    const int lane=threadIdx.x;
    uint32_t words[8];
    #pragma unroll
    for (int i=0;i<8;++i) words[i]=src[i*(CS/32)+lane];
    uint32_t lohi[4][2];
    #pragma unroll
    for (int i=0;i<4;++i) {
        lohi[i][0]=__builtin_amdgcn_perm(words[2*i+1],words[2*i],0x05010400u);
        lohi[i][1]=__builtin_amdgcn_perm(words[2*i+1],words[2*i],0x07030602u);
    }
    uint4 packs[2];
    #pragma unroll
    for (int i=0;i<4;++i) {
        const uint32_t mask=(i&1)?0x07060302u:0x05040100u;
        const uint32_t lo=__builtin_amdgcn_perm(lohi[1][i/2],lohi[0][i/2],mask);
        const uint32_t hi=__builtin_amdgcn_perm(lohi[3][i/2],lohi[2][i/2],mask);
        if (i & 1) { packs[i/2].z=lo; packs[i/2].w=hi; }
        else { packs[i/2].x=lo; packs[i/2].y=hi; }
    }
    auto* target = reinterpret_cast<uint4*>(dst);
    target[2*lane] = packs[0];
    target[2*lane+1] = packs[1];
}

// Each lane restores four adjacent channels of a 128-channel row. The two
// lowest butterfly stages stay in registers and all BF16 roundings keep their order.
template<bool Finite>
__device__ __forceinline__ void p0_four_local(float (&v)[4]) {
    const float a = p0_restore_round<Finite>(v[0]+v[1]);
    const float b = p0_restore_round<Finite>(v[0]-v[1]);
    const float c = p0_restore_round<Finite>(v[2]+v[3]);
    const float d = p0_restore_round<Finite>(v[2]-v[3]);
    v[0] = p0_restore_round<Finite>(a+c);
    v[1] = p0_restore_round<Finite>(b+d);
    v[2] = p0_restore_round<Finite>(a-c);
    v[3] = p0_restore_round<Finite>(b-d);
}

template<int Step,bool Dpp>
__device__ __forceinline__ float p0_four_scalar_step(float a,int lane) {
    float b;
    if constexpr (Dpp && Step <= 2) {
        constexpr int perm = Step == 1 ? 0xb1 : 0x4e;
        b = __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(a),perm,0xf,0xf,false));
    } else if constexpr (Dpp) {
        b = __uint_as_float(__hip_ds_swizzle(__float_as_uint(a),(Step<<10)|31));
    } else {
        b = __shfl_xor(a,Step,32);
    }
    return p0_restore_round<true>((lane & Step) ? b-a : a+b);
}

template<int Flags,bool Finite>
__device__ __forceinline__ void p0_four_inverse(float (&v)[4],int lane) {
    p0_four_local<Finite>(v);
    if constexpr (Finite && (Flags & 3)) {
        constexpr bool Dpp = (Flags & 2) != 0;
        const uint32_t a = p0_restore_exchange<true,Dpp>(p0_restore_pack<true>(v[0],v[1]),lane);
        const uint32_t b = p0_restore_exchange<true,Dpp>(p0_restore_pack<true>(v[2],v[3]),lane);
        v[0] = p0_restore_low(a);
        v[1] = p0_restore_high(a);
        v[2] = p0_restore_low(b);
        v[3] = p0_restore_high(b);
    } else if constexpr (Finite && (Flags & 64)) {
        #pragma unroll
        for (int j=0;j<4;++j) {
            float x = p0_four_scalar_step<1,true>(v[j],lane);
            x = p0_four_scalar_step<2,true>(x,lane);
            x = p0_four_scalar_step<4,true>(x,lane);
            x = p0_four_scalar_step<8,true>(x,lane);
            v[j] = p0_four_scalar_step<16,true>(x,lane);
        }
    } else {
        #pragma unroll
        for (int j=0;j<4;++j) {
            float x = v[j];
            #pragma unroll
            for (int step=1;step<32;step*=2) {
                const float other = __shfl_xor(x,step,32);
                x = p0_restore_round<Finite>((lane & step) ? other-x : x+other);
            }
            v[j] = x;
        }
    }
    constexpr float norm = 0.08838834764831845f;
    #pragma unroll
    for (int j=0;j<4;++j)
        v[j] = p0_restore_round<Finite>(v[j]*norm);
}

template<bool Vector>
__device__ __forceinline__ void p0_four_load(const uint16_t* src,uint16_t (&values)[4]) {
    if constexpr (Vector) {
        if ((reinterpret_cast<uintptr_t>(src) & 7u) == 0) {
            const uint2 words = *reinterpret_cast<const uint2*>(src);
            values[0] = static_cast<uint16_t>(words.x);
            values[1] = static_cast<uint16_t>(words.x >> 16);
            values[2] = static_cast<uint16_t>(words.y);
            values[3] = static_cast<uint16_t>(words.y >> 16);
            return;
        }
    }
    #pragma unroll
    for (int j=0;j<4;++j) values[j] = src[j];
}

template<int Flags>
__device__ __forceinline__ void p0_four_write(uint16_t* dst,const float (&v)[4],const uint16_t (&sign)[4]) {
    uint16_t result[4];
    #pragma unroll
    for (int j=0;j<4;++j)
        result[j] = p0_restore_apply_sign<false>(v[j],sign[j]);
    if constexpr (Flags & 4) {
        if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                uint32_t(result[0]) | (uint32_t(result[1]) << 16),
                uint32_t(result[2]) | (uint32_t(result[3]) << 16));
            return;
        }
    }
    #pragma unroll
    for (int j=0;j<4;++j) dst[j] = result[j];
}


template<bool Key,int Layout,int Reader,int Threads,int Tile>
__device__ __forceinline__ void p0_split_strided(
        const byte* q,const int64_t* tables,const int64_t* stats,
        const int64_t* pages,int chunk,bool transposed,int slice) {
    const int layer = chunk/16, start = (chunk%16)*P0RowsPerChunk+slice*Tile;
    const auto* table = tables+layer*11;
    auto* cache = reinterpret_cast<uint16_t*>(table[0]);
    const auto* order = reinterpret_cast<const int64_t*>(table[2]);
    const int lane = threadIdx.x%32, row_thread = threadIdx.x/32, head = row_thread%8;
    const auto* meta = stats+(layer*8+head)*3;
    const auto* minimum = reinterpret_cast<const uint16_t*>(meta[0]);
    const auto* scale = reinterpret_cast<const uint16_t*>(meta[1]);
    const auto* signs = reinterpret_cast<const uint16_t*>(table[1])+head*128;
    const int64_t row_stride = table[7];
    const int64_t first = pages[(chunk%16)/4]*table[5]+order[head]*table[6]
                        + (((start+row_thread)/8)&63)*row_stride;
    constexpr int Rows = Threads/32;
    static_assert(Rows%8==0);
    uint16_t sign[4];
    float lower[4], factor[4];
    #pragma unroll
    for (int i=0;i<4;++i) {
        const int d=lane+32*i;
        sign[i]=signs[d];
        if constexpr (Key) {
            lower[i]=p0_bf_float(minimum[d]);
            factor[i]=p0_bf_float(scale[d]);
        }
    }
    bool key_safe = true;
    if constexpr (Key) {
        #pragma unroll
        for (int i=0;i<4;++i)
            key_safe &= p0_restore_params_bounded(lower[i],factor[i]);
        key_safe = __all(key_safe);
    }
    #pragma unroll 2
    for (int row=row_thread;row<Tile;row+=Rows) {
        const int token=(start+row)/8;
        auto* dst=cache+first+(row-row_thread)/8*row_stride;
        float lo=0,step=0,v[4];
        if constexpr (!Key) {
            lo=p0_bf_float(minimum[token]);
            step=p0_bf_float(scale[token]);
        }
        const uint32_t codes=p0_handoff_codes<Layout,Reader>(q,row+slice*Tile,lane,transposed);
        const bool safe=Key?key_safe:__all(p0_restore_params_bounded(lo,step));
        if (safe) {
            p0_handoff_dequant<Key,true>(codes,lower,factor,lo,step,v);
            p0_restore_inverse_impl<true,false,false,false>(v,lane);
        } else {
            p0_handoff_dequant<Key,false>(codes,lower,factor,lo,step,v);
            p0_inverse(v,lane);
        }
        #pragma unroll
        for (int i=0;i<4;++i)
            dst[lane+32*i]=p0_restore_apply_sign<false>(v[i],sign[i]);
    }
}

template<bool Key,int Flags,int Threads,int Tile>
__device__ __forceinline__ void p0_split_four(
        const byte* q,const int64_t* tables,const int64_t* stats,const int64_t* pages,int chunk,int slice) {
    const int layer = chunk/16, start = (chunk%16)*P0RowsPerChunk+slice*Tile;
    const auto* table = tables+layer*11;
    auto* cache = reinterpret_cast<uint16_t*>(table[0]);
    const auto* order = reinterpret_cast<const int64_t*>(table[2]);
    const int lane = threadIdx.x%32, row_thread = threadIdx.x/32, head = row_thread%8;
    const auto* meta = stats+(layer*8+head)*3;
    const auto* minimum = reinterpret_cast<const uint16_t*>(meta[0]);
    const auto* scale = reinterpret_cast<const uint16_t*>(meta[1]);
    const auto* signs = reinterpret_cast<const uint16_t*>(table[1])+head*128;
    const int64_t row_stride = table[7];
    const int64_t first = pages[(chunk%16)/4]*table[5]+order[head]*table[6]
                        + (((start+row_thread)/8)&63)*row_stride;
    constexpr int Rows = Threads/32;
    static_assert(Rows%8==0);
    uint16_t sign[4];
    p0_four_load<(Flags & 8) != 0>(signs+4*lane,sign);
    float lower[4], factor[4];
    bool key_safe = true;
    if constexpr (Key) {
        uint16_t lo[4], sc[4];
        p0_four_load<(Flags & 8) != 0>(minimum+4*lane,lo);
        p0_four_load<(Flags & 8) != 0>(scale+4*lane,sc);
        #pragma unroll
        for (int j=0;j<4;++j) {
            lower[j]=p0_bf_float(lo[j]);
            factor[j]=p0_bf_float(sc[j]);
            key_safe &= p0_restore_params_bounded(lower[j],factor[j]);
        }
        key_safe=__all(key_safe);
    }
    #pragma unroll 2
    for (int row=row_thread;row<Tile;row+=Rows) {
        const int token=(start+row)/8;
        auto* dst=cache+first+(row-row_thread)/8*row_stride+4*lane;
        float lo=0, step=0, v[4];
        if constexpr (!Key) {
            lo=p0_bf_float(minimum[token]);
            step=p0_bf_float(scale[token]);
        }
        const uint32_t codes=reinterpret_cast<const uint32_t*>(q+(row+slice*Tile)*128)[lane];
        if (Key?key_safe:__all(p0_restore_params_bounded(lo,step))) {
            p0_handoff_dequant<Key,true>(codes,lower,factor,lo,step,v);
            p0_four_inverse<Flags,true>(v,lane);
        } else {
            p0_handoff_dequant<Key,false>(codes,lower,factor,lo,step,v);
            p0_four_inverse<Flags,false>(v,lane);
        }
        p0_four_write<Flags>(dst,v,sign);
    }
}

template<int Layout,int Reader,bool Perm,int Group,int Occupancy>
static __global__ __launch_bounds__(TPB, Occupancy) void p0_restore_ordered(
        const byte* k, const byte* v,
        const int64_t* kt, const int64_t* vt, const int64_t* km, const int64_t* vm,
        const int64_t* pages, const int* offsets=nullptr) {
    alignas(16) __shared__ long long abuf[CS/sizeof(long long)];
    constexpr bool Stage=Reader<=1;
    __shared__ long long tbuf[(Stage && FX_TEMP_BYTES < CS ? CS : FX_TEMP_BYTES)/sizeof(long long)];
    byte* const a = reinterpret_cast<byte*>(abuf);
    byte* const temp = reinterpret_cast<byte*>(tbuf);
    const bool value = (blockIdx.x / Group) & 1;
    const int chunk = (blockIdx.x / (2*Group))*Group + (blockIdx.x%Group);
    const byte* input = value ? v : k;
    const int64_t* tables = value ? vt : kt;
    const int64_t* stats = value ? vm : km;
    if (*reinterpret_cast<const long long*>(input) != P0Chunks * CS) __trap();
    const auto* sizes = reinterpret_cast<const unsigned short*>(input + sizeof(long long));
    const byte* data = reinterpret_cast<const byte*>(sizes + P0Chunks);
    const int offset = offsets[(value?P0Chunks:0)+chunk];
    int length = sizes[chunk];
    if (length <= 0 || length > CS) __trap();
    fx_g2s(a, data+offset, length);
    __syncthreads();
    const bool compressed=length!=CS;
    const byte* symbols=a;
    if (compressed) {
        if constexpr (Layout!=0)
            p0_irze_ibit8_handoff<true,Layout>(length,a,reinterpret_cast<unsigned long long*>(a),temp);
        else
            fx_irze2_ibit8_decode<true>(length,a,reinterpret_cast<unsigned long long*>(a),temp);
        __syncthreads();
        if (length!=CS) __trap();
        if constexpr (Stage) {
            if constexpr (Perm) p0_handoff_perm(reinterpret_cast<unsigned long long*>(temp),a);
            else fx_itupl8_store_full(reinterpret_cast<unsigned long long*>(temp),a);
            __syncthreads();
            symbols=temp;
        }
    }
    if constexpr (Reader==0) {
        if (value) p0_restore_candidate<false,98>(symbols,tables,stats,pages,chunk);
        else p0_restore_candidate<true,98>(symbols,tables,stats,pages,chunk);
    } else {
        if (value) p0_handoff_restore<false,Layout,Reader>(symbols,tables,stats,pages,chunk,compressed);
        else p0_handoff_restore<true,Layout,Reader>(symbols,tables,stats,pages,chunk,compressed);
    }
}

// A split restore uses a normal row-major uint8 plane in global scratch.
// The frame format, prefix scan, and BF16 operation order are unchanged.
template<bool VectorPerm>
__global__ __launch_bounds__(TPB,2) void p0_split_symbols(
        const byte* k,const byte* v,const int* offsets,byte* kout,byte* vout) {
    const bool value = blockIdx.x & 1;
    const int chunk = blockIdx.x / 2;
    const byte* input = value ? v : k;
    if (*reinterpret_cast<const long long*>(input) != P0Chunks*CS) __trap();
    const auto* sizes = reinterpret_cast<const unsigned short*>(input+sizeof(long long));
    const byte* data = reinterpret_cast<const byte*>(sizes+P0Chunks);
    const int offset = offsets[(value?P0Chunks:0)+chunk];
    int length = sizes[chunk];
    if (length <= 0 || length > CS) __trap();
    alignas(16) __shared__ long long abuf[CS/sizeof(long long)];
    alignas(16) __shared__ long long tbuf[FX_TEMP_BYTES/sizeof(long long)];
    byte* const a = reinterpret_cast<byte*>(abuf);
    byte* const temp = reinterpret_cast<byte*>(tbuf);
    byte* const out = (value?vout:kout)+chunk*CS;
    fx_g2s(a,data+offset,length);
    __syncthreads();
    if (length==CS) {
        auto* dst = reinterpret_cast<uint4*>(out);
        const auto* words = reinterpret_cast<const uint4*>(a);
        for (int i=threadIdx.x;i<CS/16;i+=TPB) dst[i]=words[i];
    } else {
        fx_irze2_ibit8_decode<true>(length,a,reinterpret_cast<unsigned long long*>(a),temp);
        __syncthreads();
        if (length!=CS) __trap();
        if constexpr (VectorPerm) p0_recovery_perm16(reinterpret_cast<unsigned long long*>(out),a);
        else p0_handoff_perm(reinterpret_cast<unsigned long long*>(out),a);
    }
}

template<int Threads,int Tile,bool Adjacent>
__global__ __launch_bounds__(Threads,2) void p0_split_inverse(
        const byte* k,const byte* v,const int64_t* kt,const int64_t* vt,
        const int64_t* km,const int64_t* vm,const int64_t* pages) {
    constexpr int Tiles=P0RowsPerChunk/Tile;
    const bool value=(blockIdx.x/Tiles)&1;
    const int chunk=blockIdx.x/(2*Tiles), slice=blockIdx.x%Tiles;
    const byte* q=(value?v:k)+chunk*CS;
    if constexpr (Adjacent) {
        if (value) p0_split_four<false,68,Threads,Tile>(q,vt,vm,pages,chunk,slice);
        else p0_split_four<true,68,Threads,Tile>(q,kt,km,pages,chunk,slice);
    } else {
        if (value) p0_split_strided<false,0,1,Threads,Tile>(q,vt,vm,pages,chunk,false,slice);
        else p0_split_strided<true,0,1,Threads,Tile>(q,kt,km,pages,chunk,false,slice);
    }
}

__global__ void p0_schedule_mark(uint64_t* stamps,int slot) {
    stamps[slot]=wall_clock64();
}

template<int Threads,int Tile,bool Adjacent,bool VectorPerm>
static int p0_restore_split(const byte* k,const byte* v,const int64_t* kt,const int64_t* vt,
        const int64_t* km,const int64_t* vm,const int64_t* pages,const int* offsets,
        byte* scratch_k,byte* scratch_v,uint64_t* stamps,hipStream_t stream) {
    p0_split_symbols<VectorPerm><<<2*P0Chunks,TPB,0,stream>>>(k,v,offsets,scratch_k,scratch_v);
    const auto rc=hipGetLastError();
    if (rc!=hipSuccess) return int(rc);
    if (stamps) p0_schedule_mark<<<1,1,0,stream>>>(stamps,2);
    p0_split_inverse<Threads,Tile,Adjacent><<<2*P0Chunks*(P0RowsPerChunk/Tile),Threads,0,stream>>>(
        scratch_k,scratch_v,kt,vt,km,vm,pages);
    return int(hipGetLastError());
}


extern "C" int p0_schedule_restore(const byte* k,const byte* v,const int64_t* kt,const int64_t* vt,
        const int64_t* km,const int64_t* vm,const int64_t* pages,int* offsets,
        byte* scratch_k,byte* scratch_v,uint64_t* stamps,int flags,hipStream_t stream) {
    if (stamps) p0_schedule_mark<<<1,1,0,stream>>>(stamps,0);
    p0_offsets_block<<<2,TPB,0,stream>>>(k,v,offsets);
    auto rc=hipGetLastError();
    if (rc!=hipSuccess) return int(rc);
    if (stamps) p0_schedule_mark<<<1,1,0,stream>>>(stamps,1);
    switch (flags) {
    case 0: p0_decode_handoff<0,1,true><<<2*P0Chunks,TPB,0,stream>>>(k,v,kt,vt,km,vm,pages,offsets); break;
    case 1: p0_restore_ordered<0,1,true,4,2><<<2*P0Chunks,TPB,0,stream>>>(k,v,kt,vt,km,vm,pages,offsets); break;
    case 2: p0_restore_ordered<0,1,true,16,2><<<2*P0Chunks,TPB,0,stream>>>(k,v,kt,vt,km,vm,pages,offsets); break;
    case 3: p0_restore_ordered<0,1,true,256,2><<<2*P0Chunks,TPB,0,stream>>>(k,v,kt,vt,km,vm,pages,offsets); break;
    case 4: p0_restore_ordered<0,1,true,1,1><<<2*P0Chunks,TPB,0,stream>>>(k,v,kt,vt,km,vm,pages,offsets); break;
    case 5: p0_restore_ordered<0,1,true,1,3><<<2*P0Chunks,TPB,0,stream>>>(k,v,kt,vt,km,vm,pages,offsets); break;
    case 6: p0_restore_ordered<0,1,true,4,1><<<2*P0Chunks,TPB,0,stream>>>(k,v,kt,vt,km,vm,pages,offsets); break;
    case 100: {
        const int err=p0_restore_split<512,128,false,true>(
            k,v,kt,vt,km,vm,pages,offsets,scratch_k,scratch_v,stamps,stream);
        if (err) return err;
        break;
    }
    case 101: {
        const int err=p0_restore_split<256,128,false,true>(
            k,v,kt,vt,km,vm,pages,offsets,scratch_k,scratch_v,stamps,stream);
        if (err) return err;
        break;
    }
    case 102: {
        const int err=p0_restore_split<256,64,false,true>(
            k,v,kt,vt,km,vm,pages,offsets,scratch_k,scratch_v,stamps,stream);
        if (err) return err;
        break;
    }
    case 103: {
        const int err=p0_restore_split<256,32,false,true>(
            k,v,kt,vt,km,vm,pages,offsets,scratch_k,scratch_v,stamps,stream);
        if (err) return err;
        break;
    }
    case 104: {
        const int err=p0_restore_split<256,64,true,true>(
            k,v,kt,vt,km,vm,pages,offsets,scratch_k,scratch_v,stamps,stream);
        if (err) return err;
        break;
    }
    case 105: {
        const int err=p0_restore_split<512,128,true,true>(
            k,v,kt,vt,km,vm,pages,offsets,scratch_k,scratch_v,stamps,stream);
        if (err) return err;
        break;
    }
    case 106: {
        const int err=p0_restore_split<256,64,false,false>(
            k,v,kt,vt,km,vm,pages,offsets,scratch_k,scratch_v,stamps,stream);
        if (err) return err;
        break;
    }

    default: return -1;
    }
    rc=hipGetLastError();
    if (rc!=hipSuccess) return int(rc);
    if (stamps) p0_schedule_mark<<<1,1,0,stream>>>(stamps,3);
    return int(hipGetLastError());
}

template<bool Perm>
__device__ __forceinline__ uint32_t p0_gather_word(uint32_t local,int lane) {
    const int at=lane>>2, pick=lane&3;
    if constexpr (Perm) {
        const uint32_t a=__shfl(local,at,32), b=__shfl(local,at+8,32);
        const uint32_t c=__shfl(local,at+16,32), d=__shfl(local,at+24,32);
        const uint32_t select=uint32_t(pick)*0x01010101u+0x04000400u;
        const uint32_t lo=__builtin_amdgcn_perm(b,a,select);
        const uint32_t hi=__builtin_amdgcn_perm(d,c,select);
        return __builtin_amdgcn_perm(hi,lo,0x05040100u);
    }
    uint32_t result=0;
    #pragma unroll
    for (int j=0;j<4;++j) {
        const uint32_t value=__shfl(local,at+8*j,32);
        result|=((value>>(8*pick))&255u)<<(8*j);
    }
    return result;
}

__device__ __forceinline__ uint32_t p0_restore_local_word(const byte* q,int row,int lane) {
    return reinterpret_cast<const uint32_t*>(q+row*128)[lane];
}

__global__ void p0_check_restore_sign(uint32_t* differences) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    uint16_t bits=static_cast<uint16_t>(i);
    if ((bits&0x7fffu)>0x7f80u) bits=0x7fc0u;
    const float v=p0_bf_float(bits);
    const uint16_t sign=i<65536?0x3f80u:0xbf80u;
    const auto ref=p0_restore_apply_sign<false>(v,sign);
    const auto alt=p0_restore_apply_sign<true>(v,sign);
    bool differs=ref!=alt;
    if ((bits&0x7fffu)<0x7f80u) {
        const float norm=0.08838834764831845f;
        const float scale=__uint_as_float(__float_as_uint(norm)^(uint32_t(sign&0x8000u)<<16));
        const float normalized=p0_restore_round<true>(v*norm);
        const auto before=p0_restore_apply_sign<false>(normalized,sign);
        const uint16_t after=static_cast<uint16_t>(p0_restore_rne_word(v*scale)>>16);
        differs |= before!=after;
    }
    if (differs) atomicAdd(differences,1u);
}

extern "C" int p0_launch_restore_sign_check(uint32_t* differences,hipStream_t stream) {
    p0_check_restore_sign<<<512,256,0,stream>>>(differences);
    return int(hipGetLastError());
}

template<bool Finite, bool Quad, bool Adjacent, bool Pairs>
__device__ __forceinline__ void p0_restore_before_normalize(float (&v)[4],int lane) {
    if constexpr (Adjacent) {
        const uint32_t lo = p0_restore_exchange<Finite,Quad>(
            p0_restore_pack<Finite>(v[0]+v[1],v[0]-v[1]),lane);
        const uint32_t hi = p0_restore_exchange<Finite,Quad>(
            p0_restore_pack<Finite>(v[2]+v[3],v[2]-v[3]),lane);
        const float a = p0_restore_low(lo), b = p0_restore_high(lo);
        const float c = p0_restore_low(hi), d = p0_restore_high(hi);
        v[0] = p0_restore_round<Finite>(a+c);
        v[1] = p0_restore_round<Finite>(b+d);
        v[2] = p0_restore_round<Finite>(a-c);
        v[3] = p0_restore_round<Finite>(b-d);
    } else {
        if constexpr (Pairs) {
            const uint32_t lo = p0_restore_exchange<Finite,Quad>(
                p0_restore_pack<Finite>(v[0],v[1]),lane);
            const uint32_t hi = p0_restore_exchange<Finite,Quad>(
                p0_restore_pack<Finite>(v[2],v[3]),lane);
            v[0] = p0_restore_low(lo);
            v[1] = p0_restore_high(lo);
            v[2] = p0_restore_low(hi);
            v[3] = p0_restore_high(hi);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = v[i];
                #pragma unroll
                for (int step = 1; step < 32; step *= 2) {
                    const float b = __shfl_xor(a,step,32);
                    a = p0_restore_round<Finite>((lane & step) ? b-a : a+b);
                }
                v[i] = a;
            }
        }
        const float a = p0_restore_round<Finite>(v[0]+v[1]);
        const float b = p0_restore_round<Finite>(v[0]-v[1]);
        const float c = p0_restore_round<Finite>(v[2]+v[3]);
        const float d = p0_restore_round<Finite>(v[2]-v[3]);
        v[0] = p0_restore_round<Finite>(a+c);
        v[1] = p0_restore_round<Finite>(b+d);
        v[2] = p0_restore_round<Finite>(a-c);
        v[3] = p0_restore_round<Finite>(b-d);
    }
}
template<bool Key,int Flags>
__device__ __forceinline__ void p0_restore_prefetch(
        const byte* q,const int64_t* tables,const int64_t* stats,
        const int64_t* pages,int chunk) {
    const int layer = chunk/16, start = (chunk%16)*P0RowsPerChunk;
    const auto* table = tables+layer*11;
    auto* cache = reinterpret_cast<uint16_t*>(table[0]);
    const auto* order = reinterpret_cast<const int64_t*>(table[2]);
    const int lane = threadIdx.x%32, row_thread = threadIdx.x/32, head = row_thread%8;
    const auto* meta = stats+(layer*8+head)*3;
    const auto* minimum = reinterpret_cast<const uint16_t*>(meta[0]);
    const auto* scale = reinterpret_cast<const uint16_t*>(meta[1]);
    const auto* signs = reinterpret_cast<const uint16_t*>(table[1])+head*128;
    const int64_t row_stride = table[7];
    const int64_t first = pages[(chunk%16)/4]*table[5]+order[head]*table[6]
                        + (((start+row_thread)/8)&63)*row_stride;
    constexpr int Rows = TPB/32;
    static_assert(Rows%8==0);
    uint16_t sign[4];
    float lower[4], factor[4];
    #pragma unroll
    for (int i=0;i<4;++i) {
        const int d=lane+32*i;
        sign[i]=signs[d];
        if constexpr (Key) {
            lower[i]=p0_bf_float(minimum[d]);
            factor[i]=p0_bf_float(scale[d]);
        }
    }
    bool key_safe = true;
    if constexpr (Key) {
        #pragma unroll
        for (int i=0;i<4;++i)
            key_safe &= p0_restore_params_bounded(lower[i],factor[i]);
        key_safe = __all(key_safe);
    }
    float signed_norm[4];
    if constexpr (Flags&128) {
        #pragma unroll
        for (int j=0;j<4;++j)
            signed_norm[j]=__uint_as_float(__float_as_uint(0.08838834764831845f)^
                                            (uint32_t(sign[j]&0x8000u)<<16));
    }
    constexpr bool PrefetchWord=(Flags&1)!=0;
    constexpr bool PrefetchMeta=!Key && (Flags&2)!=0;
    uint32_t word=0;
    float pre_lo=0,pre_scale=0;
    if constexpr (PrefetchWord) word=p0_restore_local_word(q,row_thread,lane);
    if constexpr (PrefetchMeta) {
        const int token=(start+row_thread)/8;
        pre_lo=p0_bf_float(minimum[token]);
        pre_scale=p0_bf_float(scale[token]);
    }
    #pragma unroll 2
    for (int row=row_thread;row<P0RowsPerChunk;row+=Rows) {
        const int token=(start+row)/8;
        auto* dst=cache+first+(row-row_thread)/8*row_stride;
        float lo=0,step=0,v[4];
        uint32_t next_word=0;
        float next_lo=0,next_scale=0;
        if constexpr (PrefetchWord) {
            if (row+Rows<P0RowsPerChunk) next_word=p0_restore_local_word(q,row+Rows,lane);
        } else {
            word=p0_restore_local_word(q,row,lane);
        }
        if constexpr (PrefetchMeta) {
            if (row+Rows<P0RowsPerChunk) {
                next_lo=p0_bf_float(minimum[token+Rows/8]);
                next_scale=p0_bf_float(scale[token+Rows/8]);
            }
            lo=pre_lo;
            step=pre_scale;
        } else if constexpr (!Key) {
            lo=p0_bf_float(minimum[token]);
            step=p0_bf_float(scale[token]);
        }
        const uint32_t codes=p0_gather_word<(Flags&32)!=0>(word,lane);
        const bool safe=Key?key_safe:__all(p0_restore_params_bounded(lo,step));
        if constexpr (Flags&384) {
            if (safe) {
                p0_handoff_dequant<Key,true>(codes,lower,factor,lo,step,v);
                if constexpr (Flags&128) {
                    p0_restore_before_normalize<true,false,false,false>(v,lane);
                    #pragma unroll
                    for (int j=0;j<4;++j)
                        dst[lane+32*j]=static_cast<uint16_t>(p0_restore_rne_word(v[j]*signed_norm[j])>>16);
                } else {
                    p0_restore_inverse_impl<true,false,false,false>(v,lane);
                    #pragma unroll
                    for (int j=0;j<4;++j)
                        dst[lane+32*j]=static_cast<uint16_t>(__float_as_uint(v[j])>>16)^(sign[j]&0x8000u);
                }
            } else {
                p0_handoff_dequant<Key,false>(codes,lower,factor,lo,step,v);
                p0_inverse(v,lane);
                #pragma unroll
                for (int j=0;j<4;++j) dst[lane+32*j]=p0_restore_apply_sign<false>(v[j],sign[j]);
            }
        } else {
            if (safe) {
                p0_handoff_dequant<Key,true>(codes,lower,factor,lo,step,v);
                p0_restore_inverse_impl<true,false,false,false>(v,lane);
            } else {
                p0_handoff_dequant<Key,false>(codes,lower,factor,lo,step,v);
                p0_inverse(v,lane);
            }
            #pragma unroll
            for (int i=0;i<4;++i)
                dst[lane+32*i]=p0_restore_apply_sign<(Flags&4)!=0>(v[i],sign[i]);
        }
        if constexpr (PrefetchWord) word=next_word;
        if constexpr (PrefetchMeta) {
            pre_lo=next_lo;
            pre_scale=next_scale;
        }
    }
}
template<int Layout,int Reader,bool Perm,int Group,int Occupancy,int Flags>
static __global__ __launch_bounds__(TPB, Occupancy) void p0_restore_prefetch_kernel(
        const byte* k, const byte* v,
        const int64_t* kt, const int64_t* vt, const int64_t* km, const int64_t* vm,
        const int64_t* pages, const int* offsets=nullptr) {
    alignas(16) __shared__ long long abuf[CS/sizeof(long long)];
    constexpr bool Stage=Reader<=1;
    __shared__ long long tbuf[(Stage && FX_TEMP_BYTES < CS ? CS : FX_TEMP_BYTES)/sizeof(long long)];
    byte* const a = reinterpret_cast<byte*>(abuf);
    byte* const temp = reinterpret_cast<byte*>(tbuf);
    const bool value = (blockIdx.x / Group) & 1;
    const int chunk = (blockIdx.x / (2*Group))*Group + (blockIdx.x%Group);
    const byte* input = value ? v : k;
    const int64_t* tables = value ? vt : kt;
    const int64_t* stats = value ? vm : km;
    if (*reinterpret_cast<const long long*>(input) != P0Chunks * CS) __trap();
    const auto* sizes = reinterpret_cast<const unsigned short*>(input + sizeof(long long));
    const byte* data = reinterpret_cast<const byte*>(sizes + P0Chunks);
    const int offset = offsets[(value?P0Chunks:0)+chunk];
    int length = sizes[chunk];
    if (length <= 0 || length > CS) __trap();
    fx_g2s(a, data+offset, length);
    __syncthreads();
    const bool compressed=length!=CS;
    const byte* symbols=a;
    if (compressed) {
        if constexpr (Layout!=0)
            p0_irze_ibit8_handoff<true,Layout>(length,a,reinterpret_cast<unsigned long long*>(a),temp);
        else
            fx_irze2_ibit8_decode<true>(length,a,reinterpret_cast<unsigned long long*>(a),temp);
        __syncthreads();
        if (length!=CS) __trap();
        if constexpr (Stage) {
            if constexpr (Perm) p0_handoff_perm(reinterpret_cast<unsigned long long*>(temp),a);
            else fx_itupl8_store_full(reinterpret_cast<unsigned long long*>(temp),a);
            __syncthreads();
            symbols=temp;
        }
    }
    if (value) {
        if constexpr (Flags&16) p0_handoff_restore<false,0,1>(symbols,tables,stats,pages,chunk,compressed);
        else p0_restore_prefetch<false,Flags>(symbols,tables,stats,pages,chunk);
    } else {
        if constexpr (Flags&8) p0_handoff_restore<true,0,1>(symbols,tables,stats,pages,chunk,compressed);
        else p0_restore_prefetch<true,Flags>(symbols,tables,stats,pages,chunk);
    }
}

// The existing LC bitstream stays unchanged. These readers operate on
// the decoded LDS words and preserve the reference BF16 rounding points.
template<int Step,bool Dpp>
__device__ __forceinline__ float p0_restore_signed_step(float x,int lane) {
    const uint32_t bits=__float_as_uint(x);
    uint32_t other;
    if constexpr (Dpp && Step<=2)
        other=__builtin_amdgcn_mov_dpp(bits,Step==1?0xb1:0x4e,0xf,0xf,false);
    else
        other=__hip_ds_swizzle(bits,(Step<<10)|31);
    const uint32_t sign=(lane&Step)?0x80000000u:0;
    return p0_restore_round<true>(__uint_as_float(bits^sign)+__uint_as_float(other));
}

template<bool Adjacent,bool Dpp>
__device__ __forceinline__ void p0_restore_signed_inverse(float (&v)[4],int lane) {
    if constexpr (Adjacent) p0_four_local<true>(v);
    #pragma unroll
    for (int j=0;j<4;++j) {
        float x=p0_restore_signed_step<1,Dpp>(v[j],lane);
        x=p0_restore_signed_step<2,Dpp>(x,lane);
        x=p0_restore_signed_step<4,Dpp>(x,lane);
        x=p0_restore_signed_step<8,Dpp>(x,lane);
        v[j]=p0_restore_signed_step<16,Dpp>(x,lane);
    }
    if constexpr (!Adjacent) p0_four_local<true>(v);
}

// A value row shares its minimum and scale over all 128 channels.
// A 32-lane group builds the two halves of the 64-code dequant table.
__device__ __forceinline__ void p0_restore_value_lut(
        uint32_t codes,float lo,float step,float (&v)[4],int lane) {
    if (__all((codes&0xc0c0c0c0u)==0)) {
        const float a=p0_restore_round<true>(float(lane)*step)+lo;
        const float b=p0_restore_round<true>(float(lane+32)*step)+lo;
        const uint32_t table=p0_restore_pack<true>(a,b);
        #pragma unroll
        for (int j=0;j<4;++j) {
            const uint32_t code=(codes>>(8*j))&63u;
            const uint32_t entry=__shfl(table,int(code&31u),32);
            v[j]=(code&32u)?p0_restore_high(entry):p0_restore_low(entry);
        }
    } else {
        #pragma unroll
        for (int j=0;j<4;++j) {
            const float code=float((codes>>(8*j))&255u);
            v[j]=p0_restore_round<true>(p0_restore_round<true>(code*step)+lo);
        }
    }
}

template<bool Finite>
__device__ __forceinline__ void p0_restore_local_eight(float (&v)[8]) {
    float lo[4]={v[0],v[1],v[2],v[3]};
    float hi[4]={v[4],v[5],v[6],v[7]};
    p0_four_local<Finite>(lo);
    p0_four_local<Finite>(hi);
    #pragma unroll
    for (int j=0;j<4;++j) {
        v[j]=p0_restore_round<Finite>(lo[j]+hi[j]);
        v[j+4]=p0_restore_round<Finite>(lo[j]-hi[j]);
    }
}

__device__ __forceinline__ void p0_restore_load_eight(const uint16_t* src,uint16_t (&v)[8]) {
    if ((reinterpret_cast<uintptr_t>(src)&15u)==0) {
        const uint4 packed=*reinterpret_cast<const uint4*>(src);
        const uint32_t words[4]={packed.x,packed.y,packed.z,packed.w};
        #pragma unroll
        for (int j=0;j<4;++j) {
            v[2*j]=static_cast<uint16_t>(words[j]);
            v[2*j+1]=static_cast<uint16_t>(words[j]>>16);
        }
    } else {
        #pragma unroll
        for (int j=0;j<8;++j) v[j]=src[j];
    }
}

template<bool Wide>
__device__ __forceinline__ void p0_restore_store_eight(uint16_t* dst,const uint16_t (&v)[8]) {
    if constexpr (Wide) {
        if ((reinterpret_cast<uintptr_t>(dst)&15u)==0) {
            *reinterpret_cast<uint4*>(dst)=make_uint4(
                uint32_t(v[0])|(uint32_t(v[1])<<16),uint32_t(v[2])|(uint32_t(v[3])<<16),
                uint32_t(v[4])|(uint32_t(v[5])<<16),uint32_t(v[6])|(uint32_t(v[7])<<16));
            return;
        }
    }
    #pragma unroll
    for (int j=0;j<8;++j) dst[j]=v[j];
}

template<int Step,bool Dpp>
__device__ __forceinline__ uint32_t p0_restore_pair16_step(uint32_t x,int lane) {
    uint32_t other;
    if constexpr (Dpp && Step<=2)
        other=__builtin_amdgcn_mov_dpp(x,Step==1?0xb1:0x4e,0xf,0xf,false);
    else
        other=__hip_ds_swizzle(x,(Step<<10)|31);
    const uint32_t own=x^((lane&Step)?0x80008000u:0u);
    return p0_restore_pack<true>(
        p0_restore_low(own)+p0_restore_low(other),
        p0_restore_high(own)+p0_restore_high(other));
}

template<bool Dpp>
__device__ __forceinline__ void p0_restore_pair16_inverse(float (&v)[8],int lane) {
    #pragma unroll
    for (int j=0;j<8;j+=2) {
        uint32_t packed=(__float_as_uint(v[j])>>16)|(__float_as_uint(v[j+1])&0xffff0000u);
        packed=p0_restore_pair16_step<1,Dpp>(packed,lane);
        packed=p0_restore_pair16_step<2,Dpp>(packed,lane);
        packed=p0_restore_pair16_step<4,Dpp>(packed,lane);
        packed=p0_restore_pair16_step<8,Dpp>(packed,lane);
        v[j]=p0_restore_low(packed);
        v[j+1]=p0_restore_high(packed);
    }
}

template<bool Finite,bool Dpp,bool Add,bool Pair>
__device__ __forceinline__ void p0_restore_inverse_eight(float (&v)[8],int lane) {
    p0_restore_local_eight<Finite>(v);
    if constexpr (Finite && Pair) {
        p0_restore_pair16_inverse<Dpp>(v,lane);
    } else {
        #pragma unroll
        for (int j=0;j<8;++j) {
            float x=v[j];
            if constexpr (Finite && Add) {
                x=p0_restore_signed_step<1,Dpp>(x,lane);
                x=p0_restore_signed_step<2,Dpp>(x,lane);
                x=p0_restore_signed_step<4,Dpp>(x,lane);
                x=p0_restore_signed_step<8,Dpp>(x,lane);
            } else {
                #pragma unroll
                for (int step=1;step<16;step*=2) {
                    const float other=__shfl_xor(x,step,16);
                    x=p0_restore_round<Finite>((lane&step)?other-x:x+other);
                }
            }
            v[j]=x;
        }
    }
}

template<bool Key,int Flags>
__device__ __forceinline__ void p0_restore_sixteen(
        const byte* q,const int64_t* tables,const int64_t* stats,
        const int64_t* pages,int chunk) {
    constexpr bool Dpp=(Flags&8)!=0, Add=(Flags&64)!=0, Wide=(Flags&1)!=0;
    const int layer=chunk/16,start=(chunk%16)*P0RowsPerChunk;
    const auto* table=tables+layer*11;
    auto* cache=reinterpret_cast<uint16_t*>(table[0]);
    const auto* order=reinterpret_cast<const int64_t*>(table[2]);
    const int lane=threadIdx.x%16, group=threadIdx.x/16;
    const int row_thread=(Flags&1024)?(group/4)+8*(group%4):group;
    const int head=row_thread%8;
    static_assert(TPB==512);
    const auto* meta=stats+(layer*8+head)*3;
    const auto* minimum=reinterpret_cast<const uint16_t*>(meta[0]);
    const auto* scale=reinterpret_cast<const uint16_t*>(meta[1]);
    const auto* signs=reinterpret_cast<const uint16_t*>(table[1])+head*128;
    const int64_t row_stride=table[7];
    const int64_t first=pages[(chunk%16)/4]*table[5]+order[head]*table[6]
                       +(((start+row_thread)/8)&63)*row_stride+8*lane;
    constexpr int Rows=TPB/16;
    static_assert(Rows%8==0);
    uint16_t sign[8];
    p0_restore_load_eight(signs+8*lane,sign);
    float lower[8]={},factor[8]={},signed_norm[8];
    bool key_safe=true;
    if constexpr (Key) {
        uint16_t lo[8],sc[8];
        p0_restore_load_eight(minimum+8*lane,lo);
        p0_restore_load_eight(scale+8*lane,sc);
        #pragma unroll
        for (int j=0;j<8;++j) {
            lower[j]=p0_bf_float(lo[j]);
            factor[j]=p0_bf_float(sc[j]);
            key_safe &= p0_restore_params_bounded(lower[j],factor[j]);
        }
        key_safe=__all(key_safe);
    }
    #pragma unroll
    for (int j=0;j<8;++j)
        signed_norm[j]=__uint_as_float(__float_as_uint(0.08838834764831845f)^
                                      (uint32_t(sign[j]&0x8000u)<<16));

    #pragma unroll 1
    for (int row=row_thread;row<P0RowsPerChunk;row+=Rows) {
        const int token=(start+row)/8;
        auto* dst=cache+first+(row-row_thread)/8*row_stride;
        const uint2 bytes=reinterpret_cast<const uint2*>(q+row*128)[lane];
        const uint32_t packed[2]={bytes.x,bytes.y};
        float lo=0,step=0,v[8];
        if constexpr (!Key) {
            lo=p0_bf_float(minimum[token]);
            step=p0_bf_float(scale[token]);
        }
        const bool safe=Key?key_safe:__all(p0_restore_params_bounded(lo,step));
        uint16_t bits[8];
        if (safe) {
            #pragma unroll
            for (int j=0;j<8;++j) {
                const float code=float((packed[j/4]>>(8*(j%4)))&255u);
                const float mn=Key?lower[j]:lo,sc=Key?factor[j]:step;
                v[j]=p0_restore_round<true>(p0_restore_round<true>(code*sc)+mn);
            }
            p0_restore_inverse_eight<true,Dpp,Add,(Flags&512)!=0>(v,lane);
            #pragma unroll
            for (int j=0;j<8;++j)
                bits[j]=static_cast<uint16_t>(p0_restore_rne_word(v[j]*signed_norm[j])>>16);
        } else {
            #pragma unroll
            for (int j=0;j<8;++j) {
                const float code=float((packed[j/4]>>(8*(j%4)))&255u);
                const float mn=Key?lower[j]:lo,sc=Key?factor[j]:step;
                v[j]=p0_restore_round<false>(p0_restore_round<false>(code*sc)+mn);
            }
            p0_restore_inverse_eight<false,false,false,false>(v,lane);
            #pragma unroll
            for (int j=0;j<8;++j)
                bits[j]=p0_restore_apply_sign<false>(p0_restore_round<false>(v[j]*0.08838834764831845f),sign[j]);
        }
        p0_restore_store_eight<Wide>(dst,bits);
    }
}

template<bool Wide,bool Adjacent>
__device__ __forceinline__ void p0_store_restored(
        uint16_t* dst,const uint16_t (&bits)[4],int lane) {
    if constexpr (Adjacent) {
        dst+=4*lane;
        if constexpr (Wide) {
            if ((reinterpret_cast<uintptr_t>(dst)&7u)==0) {
                *reinterpret_cast<uint2*>(dst)=make_uint2(
                    uint32_t(bits[0])|(uint32_t(bits[1])<<16),
                    uint32_t(bits[2])|(uint32_t(bits[3])<<16));
                return;
            }
        }
        #pragma unroll
        for (int j=0;j<4;++j) dst[j]=bits[j];
    } else {
        if constexpr (Wide) {
            if ((reinterpret_cast<uintptr_t>(dst)&3u)==0) {
                uint32_t words[4];
                #pragma unroll
                for (int j=0;j<4;++j)
                    words[j]=uint32_t(bits[j])|(__shfl_xor(uint32_t(bits[j]),1,32)<<16);
                if ((lane&1)==0) {
                    #pragma unroll
                    for (int j=0;j<4;++j)
                        *reinterpret_cast<uint32_t*>(dst+lane+32*j)=words[j];
                }
                return;
            }
        }
        #pragma unroll
        for (int j=0;j<4;++j) dst[lane+32*j]=bits[j];
    }
}

template<bool Key,int Layout,int Reader,int Flags>
__device__ __forceinline__ void p0_writeback_rows(
        const byte* q,const int64_t* tables,const int64_t* stats,
        const int64_t* pages,int chunk,bool compressed) {
    constexpr bool Adjacent=(Flags&4)!=0;
    constexpr bool Wide=(Flags&1)!=0;
    constexpr bool Pairs=(Flags&2)!=0;
    constexpr bool Dpp=(Flags&8)!=0;
    const int layer=chunk/16, start=(chunk%16)*P0RowsPerChunk;
    const auto* table=tables+layer*11;
    auto* cache=reinterpret_cast<uint16_t*>(table[0]);
    const auto* order=reinterpret_cast<const int64_t*>(table[2]);
    const int lane=threadIdx.x%32,row_thread=threadIdx.x/32,head=row_thread%8;
    const auto* meta=stats+(layer*8+head)*3;
    const auto* minimum=reinterpret_cast<const uint16_t*>(meta[0]);
    const auto* scale=reinterpret_cast<const uint16_t*>(meta[1]);
    const auto* signs=reinterpret_cast<const uint16_t*>(table[1])+head*128;
    const int64_t row_stride=table[7];
    const int64_t first=pages[(chunk%16)/4]*table[5]+order[head]*table[6]
                       +(((start+row_thread)/8)&63)*row_stride;
    constexpr int Rows=TPB/32;
    static_assert(Rows%8==0);
    uint16_t sign[4];
    float lower[4]={},factor[4]={},signed_norm[4];
    bool key_safe=true;
    if constexpr (Adjacent) {
        p0_four_load<true>(signs+4*lane,sign);
        if constexpr (Key) {
            uint16_t lo[4],sc[4];
            p0_four_load<true>(minimum+4*lane,lo);
            p0_four_load<true>(scale+4*lane,sc);
            #pragma unroll
            for (int j=0;j<4;++j) {
                lower[j]=p0_bf_float(lo[j]);
                factor[j]=p0_bf_float(sc[j]);
            }
        }
    } else {
        #pragma unroll
        for (int j=0;j<4;++j) {
            const int d=lane+32*j;
            sign[j]=signs[d];
            if constexpr (Key) {
                lower[j]=p0_bf_float(minimum[d]);
                factor[j]=p0_bf_float(scale[d]);
            }
        }
    }
    #pragma unroll
    for (int j=0;j<4;++j) {
        signed_norm[j]=__uint_as_float(__float_as_uint(0.08838834764831845f)^
                                      (uint32_t(sign[j]&0x8000u)<<16));
        if constexpr (Key) key_safe &= p0_restore_params_bounded(lower[j],factor[j]);
    }
    if constexpr (Key) key_safe=__all(key_safe);
    #pragma unroll 2
    for (int row=row_thread;row<P0RowsPerChunk;row+=Rows) {
        const int token=(start+row)/8;
        auto* dst=cache+first+(row-row_thread)/8*row_stride;
        float lo=0,step=0,v[4];
        if constexpr (!Key) {
            lo=p0_bf_float(minimum[token]);
            step=p0_bf_float(scale[token]);
        }
        uint32_t codes;
        if constexpr (Adjacent) {
            static_assert(Reader==1);
            codes=p0_restore_local_word(q,row,lane);
        } else if constexpr (Reader==1) {
            codes=p0_gather_word<(Flags&16)!=0>(p0_restore_local_word(q,row,lane),lane);
        } else {
            codes=p0_handoff_codes<Layout,Reader>(q,row,lane,compressed);
        }
        const bool safe=Key?key_safe:__all(p0_restore_params_bounded(lo,step));
        uint16_t bits[4];
        if (safe) {
            if constexpr (!Key && (Flags&128)) p0_restore_value_lut(codes,lo,step,v,lane);
            else p0_handoff_dequant<Key,true>(codes,lower,factor,lo,step,v);
            if constexpr (Flags&64) {
                p0_restore_signed_inverse<Adjacent,Dpp>(v,lane);
            } else if constexpr (Adjacent) {
                p0_four_local<true>(v);
                if constexpr (Pairs) {
                    const uint32_t a=p0_restore_exchange<true,Dpp>(p0_restore_pack<true>(v[0],v[1]),lane);
                    const uint32_t b=p0_restore_exchange<true,Dpp>(p0_restore_pack<true>(v[2],v[3]),lane);
                    v[0]=p0_restore_low(a);
                    v[1]=p0_restore_high(a);
                    v[2]=p0_restore_low(b);
                    v[3]=p0_restore_high(b);
                } else {
                    #pragma unroll
                    for (int j=0;j<4;++j) {
                        float x=p0_four_scalar_step<1,Dpp>(v[j],lane);
                        x=p0_four_scalar_step<2,Dpp>(x,lane);
                        x=p0_four_scalar_step<4,Dpp>(x,lane);
                        x=p0_four_scalar_step<8,Dpp>(x,lane);
                        v[j]=p0_four_scalar_step<16,Dpp>(x,lane);
                    }
                }
            } else {
                p0_restore_before_normalize<true,Dpp,false,Pairs>(v,lane);
            }
            #pragma unroll
            for (int j=0;j<4;++j) bits[j]=static_cast<uint16_t>(p0_restore_rne_word(v[j]*signed_norm[j])>>16);
        } else {
            p0_handoff_dequant<Key,false>(codes,lower,factor,lo,step,v);
            if constexpr (Adjacent) p0_four_inverse<0,false>(v,lane);
            else p0_inverse(v,lane);
            #pragma unroll
            for (int j=0;j<4;++j) bits[j]=p0_restore_apply_sign<false>(v[j],sign[j]);
        }
        p0_store_restored<Wide,Adjacent>(dst,bits,lane);
    }
}

template<bool Profile>
__device__ __forceinline__ void p0_restore_stamp(uint64_t* clock,int slot) {
    if constexpr (Profile) {
        if (threadIdx.x==0) clock[blockIdx.x*5+slot]=wall_clock64();
    }
}

template <bool INPLACE>
static __device__ inline void p0_ze_ibit8_short(const byte* const in, const byte* const bitmap,
                                                 unsigned long long* const dst, int* const temp_w, uint16_t* const slot)
{
  const int tid = threadIdx.x;
  const int subwarp = tid / 32;
  const int sublane = tid % 32;
  const unsigned short* const data = (const unsigned short*)in;
  FX_HOOK_DECL

  const int bmp = ((const unsigned short*)bitmap)[tid];
  const int cnt = __popc(bmp);
  const int pos = block_prefix_sum(cnt, temp_w) - cnt;
  const int j = tid / 8;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    const int off = pos + __popc(bmp & ((1 << (4 * r)) - 1));
    // A chunk with <=8192 input bytes contains at most 4095 data words.
    // The remaining four bits hold the local bitmap.
    if (off>4095) __trap();
    slot[fx_slot(4 * (tid % 8) + r, j)] =
        static_cast<uint16_t>((off << 4) | ((bmp >> (4 * r)) & 0xF));
  }
  __syncthreads();
  FX_HOOK(9)

  unsigned long long a[4];
#pragma unroll
  for (int it = 0; it < 2; it++) {
    const int k = subwarp + it * (TPB * 2 / 64);
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int e = slot[fx_slot(k, sublane + 32 * h)];
      int p = e >> 4;
      unsigned long long val = 0;
#pragma unroll
      for (int w = 0; w < 4; w++) {
        if ((e >> w) & 1) val |= (unsigned long long)data[p++] << (16 * w);
      }
      a[2 * it + h] = val;
    }
  }
  if constexpr (INPLACE) __syncthreads();
#pragma unroll
  for (int it = 0; it < 2; it++) {
    const int i = subwarp * 64 + sublane + it * TPB * 2;
    fx_bit8_net(a[2 * it], a[2 * it + 1], sublane);
    dst[i] = a[2 * it];
    dst[i + 32] = a[2 * it + 1];
  }
  FX_HOOK(10)
}

// 解码：in 为 RZE_2 压缩块，结果（已做 iBIT_8）写 dst；等价于 d_iRZE_2 后接 d_iBIT_8。
template <bool INPLACE>
static __device__ inline void p0_irze_ibit8_short(int& csize, byte* const in, unsigned long long* const dst,
                                                    byte* const temp)
{
  FX_HOOK_DECL
  const int tid = threadIdx.x;
  int rpos = csize;
  csize = (int)in[--rpos] << 8;  // second byte
  csize |= in[--rpos];  // bottom byte
  // 满块：csize == CS，ushort 无剩余字节

  if (rpos == 0) {
    // 全零块：iBIT_8(0) = 0，直接写 0 到目标
    // 原地时先同步：保证所有线程都已读完末尾 2 字节的长度字段
    if constexpr (INPLACE) __syncthreads();
    for (int i = tid; i < CS / 8; i += TPB) {
      dst[i] = 0;
    }
  } else {
    int* const temp_w = (int*)temp;
    byte* const bitmap = (byte*)&temp_w[WS];
    int* const shared_rpos = (int*)(temp + FX_RED_OFF);

    // 末级、第 3、2 级：单个 wave 解出第 1 级 bitmap（128 字节）并定位第 1 级数据
    if (tid < WS) {
      const int r = fx_re_tail_decode_wave(in, rpos, &bitmap[2048 / sizeof(unsigned short)]);
      if (tid == 0) *shared_rpos = r;
    }
    __syncthreads();
    rpos = *shared_rpos;

    // 第 1 级（1024 字节）：原实现
    d_REdecode<byte, 2048 / sizeof(unsigned short)>(2048 / sizeof(unsigned short), &in[rpos], &bitmap[2048 / sizeof(unsigned short)], &bitmap[0], temp_w);
    __syncthreads();

    FX_HOOK(8)
    // 融合出口：替代 d_ZEdecode + d_iBIT_8
    p0_ze_ibit8_short<INPLACE>(in, bitmap, dst, temp_w, reinterpret_cast<uint16_t*>(temp + FX_SLOT_OFF));
  }
}

// For the 1024-byte first-level bitmap, each lane owns two consecutive
// decoded bytes. Keep those bytes in registers for the zero-expand stage.
template<int Scan>
__device__ __forceinline__ int p0_bitmap_exclusive(int value,int* carry) {
    if constexpr (Scan==0) return block_prefix_sum(value,carry)-value;
    static_assert(TPB==512 && WS==64);
    const int lane=threadIdx.x%WS,wave=threadIdx.x/WS;
    const int inclusive=fx_wave_scan(value);
    if (lane==WS-1) carry[wave]=inclusive;
    __syncthreads();
    int before=0;
    #pragma unroll
    for (int i=0;i<TPB/WS-1;++i)
        before+=i<wave?carry[i]:0;
    return before+inclusive-value;
}

template<bool Branchless> __device__ __forceinline__ unsigned long long p0_bitmap_load_four(const unsigned short*,unsigned);
// One aligned 32-bit load returns two adjacent LC words. Two loads
// cover a four-word run when it begins on a 32-bit boundary.
template<int Mode>
__device__ __forceinline__ unsigned long long p0_restore_pair_load(
        const unsigned short* data,unsigned packed) {
    const unsigned mask=packed&15u,at=packed>>4;
    const unsigned count=__popc(mask);
    if (count==0) return 0;
    if (at>CS/sizeof(uint16_t)-6)
        return p0_bitmap_load_four<true>(data,packed);
    const auto* aligned=reinterpret_cast<const uint32_t*>(data)+(at>>1);
    const uint32_t a=aligned[0];
    const uint32_t b=(Mode&2) && count+(at&1u)<=2?0:aligned[1];
    const uint32_t c=count+(at&1u)>4?aligned[2]:0;
    const unsigned shift=(at&1u)*16;
    const uint32_t lo=__builtin_amdgcn_alignbit(b,a,shift);
    const uint32_t hi=__builtin_amdgcn_alignbit(c,b,shift);
    uint32_t selector[4];
    #pragma unroll
    for (unsigned i=0;i<4;++i) {
        const unsigned offset=__popc(mask&((1u<<i)-1u));
        selector[i]=(mask&(1u<<i))?0x0100u+0x0202u*offset:0x0c0cu;
    }
    if constexpr (Mode&1) {
        const uint32_t x=__builtin_amdgcn_perm(hi,lo,selector[0]|(selector[1]<<16));
        const uint32_t y=__builtin_amdgcn_perm(hi,lo,selector[2]|(selector[3]<<16));
        return uint64_t(x)|(uint64_t(y)<<32);
    } else {
        const uint64_t words=uint64_t(lo)|(uint64_t(hi)<<32);
        uint64_t out=0;
        #pragma unroll
        for (unsigned i=0;i<4;++i) {
            const unsigned offset=__popc(mask&((1u<<i)-1u));
            out|=((mask&(1u<<i))?((words>>(16*offset))&65535u):0u)<<(16*i);
        }
        return out;
    }
}

template<int Scan>
__device__ __forceinline__ int p0_bitmap_scan_dpp(int value,int* carry) {
    if constexpr (Scan<=1) return p0_bitmap_exclusive<Scan>(value,carry);
    constexpr int Waves=TPB/WS;
    const int lane=threadIdx.x%WS,wave=threadIdx.x/WS;
    int running=value;
    running+=__builtin_amdgcn_update_dpp(0,running,0x111,0xf,0xf,false);
    running+=__builtin_amdgcn_update_dpp(0,running,0x112,0xf,0xf,false);
    running+=__builtin_amdgcn_update_dpp(0,running,0x114,0xf,0xf,false);
    running+=__builtin_amdgcn_update_dpp(0,running,0x118,0xf,0xf,false);
    if constexpr (Scan==3 || Scan==4) {
        // Build a pair of adjacent DPP rows, then propagate the first pair.
        running+=__builtin_amdgcn_update_dpp(0,running,0x142,0xa,0xf,false);
        running+=__builtin_amdgcn_update_dpp(0,running,0x143,0xc,0xf,false);
    } else {
    const int q=lane>>4;
    const int p0=__shfl(running,15,WS),p1=__shfl(running,31,WS),p2=__shfl(running,47,WS);
    running+=(q>=1?p0:0)+(q>=2?p1:0)+(q>=3?p2:0);
    }
    if (lane==WS-1) carry[wave]=running;
    __syncthreads();
    if constexpr (Scan==4) {
        // Each 8-lane subgroup holds one copy of the eight wave totals.
        const int row=lane&7;
        int prefix=carry[row];
        prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x111,0xf,0xf,false)*(row>=1);
        prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x112,0xf,0xf,false)*(row>=2);
        prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x114,0xf,0xf,false)*(row>=4);
        return running-value+(wave?__shfl(prefix,wave-1,WS):0);
    }
    int before=0;
    #pragma unroll
    for (int i=0;i<Waves-1;++i)
        before+=i<wave?carry[i]:0;
    return running+before-value;
}

template<int Scan>
__device__ __forceinline__ int p0_bitmap_pair(
        const byte* data,const byte* upper,int* carry) {
    const int tid=threadIdx.x;
    const unsigned mask=(upper[tid/4]>>(2*(tid%4)))&3u;
    const int before=p0_bitmap_scan_dpp<Scan>(__popc(mask),carry);
    // A zero bit repeats the preceding value, or zero before the first value.
    const int a=before+int(mask&1u)-1;
    const int b=before+__popc(mask)-1;
    const unsigned lo=a<0?0:data[a];
    const unsigned hi=b==a?lo:(b<0?0:data[b]);
    return lo|(hi<<8);
}

template<bool Branchless>
__device__ __forceinline__ unsigned long long p0_bitmap_load_four(
        const unsigned short* data,unsigned packed) {
    const unsigned mask=packed&15u;
    const unsigned at=packed>>4;
    unsigned long long value=0;
    #pragma unroll
    for (int word=0;word<4;++word) {
        const unsigned index=at+__popc(mask&((1u<<word)-1u));
        const bool present=(mask&(1u<<word))!=0;
        if constexpr (Branchless) {
            const unsigned bits=data[present?index:0u];
            value|=static_cast<unsigned long long>(present?bits:0u)<<(16*word);
        } else if (present) {
            value|=static_cast<unsigned long long>(data[index])<<(16*word);
        }
    }
    return value;
}

// LC stores each group's nonzero uint16_t words next to each other.
// Read that short run, then restore zero positions in registers.
template<int Reader>
__device__ __forceinline__ unsigned long long p0_restore_load_run(
        const unsigned short* data,unsigned packed) {
    const unsigned mask=packed&15u,at=packed>>4;
    if (at>CS/sizeof(uint16_t)-8)
        return p0_bitmap_load_four<true>(data,packed);
    uint32_t lo,hi;
    if constexpr (Reader&2) {
        const auto* aligned=reinterpret_cast<const uint64_t*>(data)+(at>>2);
        const uint64_t a=aligned[0],b=aligned[1];
        const unsigned shift=(at&3u)*16;
        lo=__builtin_amdgcn_alignbit(uint32_t(a>>32),uint32_t(a),shift);
        hi=__builtin_amdgcn_alignbit(uint32_t(b),uint32_t(a>>32),shift);
        if (shift>=32) {
            lo=__builtin_amdgcn_alignbit(uint32_t(b),uint32_t(a>>32),shift-32);
            hi=__builtin_amdgcn_alignbit(uint32_t(b>>32),uint32_t(b),shift-32);
        }
    } else {
        const auto* aligned=reinterpret_cast<const uint32_t*>(data)+(at>>1);
        const uint32_t a=aligned[0],b=aligned[1];
        const uint32_t c=aligned[2];
        const unsigned shift=(at&1u)*16;
        lo=__builtin_amdgcn_alignbit(b,a,shift);
        hi=__builtin_amdgcn_alignbit(c,b,shift);
    }
    if constexpr (Reader&1) {
        uint32_t selector[4],present[4];
        #pragma unroll
        for (unsigned i=0;i<4;++i) {
            const unsigned offset=__popc(mask&((1u<<i)-1u));
            selector[i]=0x0100u+0x0202u*offset;
            present[i]=0u-((mask>>i)&1u);
        }
        const uint32_t a=__builtin_amdgcn_perm(hi,lo,selector[0]|(selector[1]<<16));
        const uint32_t b=__builtin_amdgcn_perm(hi,lo,selector[2]|(selector[3]<<16));
        return uint64_t(a&((present[0]&65535u)|(present[1]<<16)))|
            (uint64_t(b&((present[2]&65535u)|(present[3]<<16)))<<32);
    } else {
        const uint64_t words=uint64_t(lo)|(uint64_t(hi)<<32);
        uint64_t result=0;
        #pragma unroll
        for (unsigned i=0;i<4;++i) {
            const unsigned offset=__popc(mask&((1u<<i)-1u));
            const unsigned bits=unsigned(words>>(16*offset))&65535u;
            result|=uint64_t((mask&(1u<<i))?bits:0u)<<(16*i);
        }
        return result;
    }
}

// The next word after the nonzero stream is inside the compressed frame,
// since the frame ends with at least its two-byte original-size field.
// A missing position may read that word, and the bitmap masks it to zero.
template<int Mode>
__device__ __forceinline__ unsigned long long p0_restore_zero_expand(
        const unsigned short* data,unsigned packed) {
    const unsigned mask=packed&15u,at=packed>>4;
    uint32_t word[4];
    #pragma unroll
    for (unsigned i=0;i<4;++i) {
        const unsigned rank=__popc(mask&((1u<<i)-1u));
        const bool present=(mask&(1u<<i))!=0;
        word[i]=data[at+rank];
        if constexpr ((Mode&1)==0)
            word[i]&=0u-unsigned(present);
    }
    if constexpr (Mode&1) {
        // v_perm selects two little-endian bytes from each input or zero.
        const unsigned m0=(mask&1u)?0x0100u:0x0c0cu;
        const unsigned m1=(mask&2u)?0x0504u:0x0c0cu;
        const unsigned m2=(mask&4u)?0x0100u:0x0c0cu;
        const unsigned m3=(mask&8u)?0x0504u:0x0c0cu;
        const uint32_t lo=__builtin_amdgcn_perm(word[1],word[0],m0|(m1<<16));
        const uint32_t hi=__builtin_amdgcn_perm(word[3],word[2],m2|(m3<<16));
        return uint64_t(lo)|(uint64_t(hi)<<32);
    } else {
        const uint32_t lo=word[0]|(word[1]<<16),hi=word[2]|(word[3]<<16);
        return uint64_t(lo)|(uint64_t(hi)<<32);
    }
}

template<bool Dpp>
__device__ __forceinline__ int p0_ingress_decode_tail(const byte* in,int end,byte* bitmap) {
    if constexpr (!Dpp) return fx_re_tail_decode_wave(in,end,bitmap);
    const int lane=threadIdx.x%WS;
    int end3=end-2;
    const unsigned m3=unsigned(in[end3])|(unsigned(in[end3+1])<<8);
    const int start3=end3-__popc(m3);
    unsigned bitmap2=0;
    if (lane<16) {
        const int rank=__popc(m3&((2u<<lane)-1u));
        if (rank) bitmap2=in[start3+rank-1];
    }
    const int count=__popc(bitmap2);
    int scan=count;
    scan+=__builtin_amdgcn_update_dpp(0,scan,0x111,0xf,0xf,false);
    scan+=__builtin_amdgcn_update_dpp(0,scan,0x112,0xf,0xf,false);
    scan+=__builtin_amdgcn_update_dpp(0,scan,0x114,0xf,0xf,false);
    scan+=__builtin_amdgcn_update_dpp(0,scan,0x118,0xf,0xf,false);
    const int start2=start3-__shfl(scan,15,WS);
    const int owner=lane/4;
    const unsigned mask=__shfl(bitmap2,owner,WS);
    const int before=__shfl(scan-count,owner,WS);
    const int shift=2*(lane%4);
    const int rank0=before+__popc(mask&((2u<<shift)-1u));
    const int rank1=before+__popc(mask&((4u<<shift)-1u));
    const unsigned v0=rank0?in[start2+rank0-1]:0;
    const unsigned v1=rank1?in[start2+rank1-1]:0;
    reinterpret_cast<uint16_t*>(bitmap)[lane]=uint16_t(v0|(v1<<8));
    int total=__popc(v0)+__popc(v1);
    #pragma unroll
    for (int step=WS/2;step;step/=2) total+=__shfl_xor(total,step,WS);
    return start2-total;
}

template<int Scan,bool Fused,bool Branchless,bool Short,bool Compact=false,int Reader=0,int Tail=0,bool InPlace=true>
__device__ __forceinline__ void p0_bitmap_lc_decode(
        int& size,byte* in,unsigned long long* output,byte* temp) {
    const int tid=threadIdx.x;
    const int end=size-2;
    size=int(in[end])|(int(in[end+1])<<8);
    if (end==0) {
        if constexpr (InPlace) __syncthreads();
        for (int i=tid;i<CS/8;i+=TPB) output[i]=0;
        return;
    }
    auto* carry=reinterpret_cast<int*>(temp);
    auto* bitmap=temp+WS*sizeof(int);
    auto* shared_rpos=reinterpret_cast<int*>(temp+FX_RED_OFF);
    if (tid<WS) {
        const int r=p0_ingress_decode_tail<Tail!=0>(in,end,bitmap+1024);
        if (tid==0) *shared_rpos=r;
    }
    __syncthreads();
    const int rpos=*shared_rpos;
    int bmp;
    if constexpr (Fused) {
        bmp=p0_bitmap_pair<Scan>(in+rpos,bitmap+1024,carry);
    } else {
        d_REdecode<byte,1024>(1024,in+rpos,bitmap+1024,bitmap,carry);
        __syncthreads();
        bmp=reinterpret_cast<const unsigned short*>(bitmap)[tid];
    }
    // The second scan uses disjoint carry storage, so early lanes can enter
    // it while other waves finish reading the first scan's carry.
    auto* expand_carry=reinterpret_cast<int*>(temp+FX_RED_OFF)+4;
    const int pos=p0_bitmap_scan_dpp<Scan>(__popc(bmp),expand_carry);
    using Slot=typename std::conditional<Short,uint16_t,uint32_t>::type;
    auto* slot=reinterpret_cast<Slot*>(temp+FX_SLOT_OFF);
    if constexpr (Compact) {
        const int group=tid%8,column=tid/8;
        auto* compact=reinterpret_cast<uint32_t*>(slot);
        compact[group*64+(column^(group*4))]=(uint32_t(pos)<<16)|uint32_t(bmp);
    } else {
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int off=pos+__popc(bmp&((1<<(4*i))-1));
            slot[fx_slot(4*(tid%8)+i,tid/8)]=Slot((off<<4)|((bmp>>(4*i))&15));
        }
    }
    __syncthreads();

    unsigned long long expanded[4];
    const int sublane=tid%32,subwarp=tid/32;
    const auto* data=reinterpret_cast<const unsigned short*>(in);
    #pragma unroll
    for (int i=0;i<2;++i) {
        const int k=subwarp+i*(TPB/32);
        #pragma unroll
        for (int h=0;h<2;++h) {
            const int column=sublane+32*h;
            uint32_t entry;
            if constexpr (Compact) {
                const int group=k/4,shift=4*(k%4);
                const auto* compact=reinterpret_cast<const uint32_t*>(slot);
                const uint32_t meta=compact[group*64+(column^(group*4))];
                const unsigned bitmap=meta&65535u;
                const unsigned offset=(meta>>16)+__popc(bitmap&((1u<<shift)-1u));
                entry=(offset<<4)|((bitmap>>shift)&15u);
            } else {
                entry=slot[fx_slot(k,column)];
            }
            if constexpr (Reader>=9)
                expanded[2*i+h]=p0_restore_zero_expand<Reader-9>(data,entry);
            else if constexpr (Reader>=5)
                expanded[2*i+h]=p0_restore_pair_load<Reader-5>(data,entry);
            else if constexpr (Reader)
                expanded[2*i+h]=p0_restore_load_run<Reader-1>(data,entry);
            else
                expanded[2*i+h]=p0_bitmap_load_four<Branchless>(data,entry);
        }
    }
    if constexpr (InPlace) __syncthreads();
    #pragma unroll
    for (int i=0;i<2;++i) {
        const int at=subwarp*64+sublane+i*TPB*2;
        fx_bit8_net(expanded[2*i],expanded[2*i+1],sublane);
        output[at]=expanded[2*i];
        output[at+32]=expanded[2*i+1];
    }
}

template<int Layout>
__device__ __forceinline__ void opt70_expand_from_producer(
        int& size, byte* in, unsigned long long* output, byte* temp) {
    const int tid=threadIdx.x;
    const int end=size-2;
    size=int(in[end])|(int(in[end+1])<<8);
    if (end==0) {
        __syncthreads();
        for (int i=tid;i<CS/8;i+=TPB) output[i]=0;
        return;
    }
    auto* carry=reinterpret_cast<int*>(temp);
    auto* bitmap=temp+WS*sizeof(int);
    auto* rpos=reinterpret_cast<int*>(temp+FX_RED_OFF);
    if (tid<WS) {
        const int start=p0_ingress_decode_tail<true>(in,end,bitmap+1024);
        if (tid==0) *rpos=start;
    }
    __syncthreads();
    const unsigned bmp=p0_bitmap_pair<3>(in+*rpos,bitmap+1024,carry);
    const int pos=p0_bitmap_scan_dpp<3>(__popc(bmp),rpos+4);
    const auto* data=reinterpret_cast<const unsigned short*>(in);
    auto* stripe=reinterpret_cast<unsigned long long*>(temp);
    const int source_column=tid/8;
    const int source_row=4*(tid%8);
    __syncthreads();
    #pragma unroll
    for (unsigned row=0; row<4; ++row) {
        const unsigned mask=(bmp>>(4*row))&15u;
        const int offset=pos+__popc(bmp&((1u<<(4*row))-1u));
        const int r=source_row+row;
        const int address=Layout==0 ? r*64+source_column : fx_slot(r,source_column);
        stripe[address]=p0_restore_zero_expand<0>(data,(offset<<4)|mask);
    }
    __syncthreads();
    const int lane=tid%32, wave=tid/32;
    #pragma unroll
    for (int i=0; i<2; ++i) {
        const int row=wave+i*(TPB/32);
        const int address0=Layout==0 ? row*64+lane : fx_slot(row,lane);
        const int address1=Layout==0 ? row*64+lane+32 : fx_slot(row,lane+32);
        auto lo=stripe[address0], hi=stripe[address1];
        fx_bit8_net(lo,hi,lane);
        const int at=row*64+lane;
        output[at]=lo;
        output[at+32]=hi;
    }
}


template<int Mode>
__device__ __forceinline__ int p0_inline_frame_offset(const uint16_t* sizes,int chunk,int* shared) {
    const int tid=threadIdx.x,lane=tid%WS;
    int before=0;
    if (Mode==2 || tid<WS) {
        const auto* words=reinterpret_cast<const uint32_t*>(sizes);
        #pragma unroll
        for (int i=lane;i<P0Chunks/2;i+=WS) {
            const uint32_t lengths=words[i];
            if (2*i<chunk) before+=int(lengths&65535u);
            if (2*i+1<chunk) before+=int(lengths>>16);
        }
        #pragma unroll
        for (int step=WS/2;step;step/=2)
            before+=__shfl_xor(before,step,WS);
        if constexpr (Mode==1)
            if (lane==0) *shared=before;
    }
    if constexpr (Mode==1) {
        __syncthreads();
        before=*shared;
    }
    return before;
}

template<bool Dpp>
__global__ __launch_bounds__(256) void p0_frame_scan_small(
        const byte* k,const byte* v,int* offsets) {
    static_assert(P0Chunks==256 && WS==64);
    __shared__ int carry[4];
    const byte* frame=blockIdx.x?v:k;
    const auto* sizes=reinterpret_cast<const uint16_t*>(frame+8);
    const int tid=threadIdx.x;
    const int count=sizes[tid];
    int before;
    if constexpr (Dpp) {
        const int lane=tid%WS,wave=tid/WS;
        int inclusive=count;
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x111,0xf,0xf,false);
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x112,0xf,0xf,false);
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x114,0xf,0xf,false);
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x118,0xf,0xf,false);
        const int band=lane/16;
        const int a=__shfl(inclusive,15,WS),b=__shfl(inclusive,31,WS),c=__shfl(inclusive,47,WS);
        inclusive+=(band>=1?a:0)+(band>=2?b:0)+(band>=3?c:0);
        if (lane==WS-1) carry[wave]=inclusive;
        __syncthreads();
        before=inclusive-count;
        #pragma unroll
        for (int w=0;w<3;++w) before+=w<wave?carry[w]:0;
    } else {
        __shared__ int scratch[WS+1];
        // block_prefix_sum uses TPB=512, so use only the wave helper
        // followed by the carry for the four waves in this block.
        const int wave=tid/WS;
        const int sum=fx_wave_scan(count);
        if (tid%WS==WS-1) scratch[wave]=sum;
        __syncthreads();
        before=sum-count;
        #pragma unroll
        for (int w=0;w<3;++w) before+=w<wave?scratch[w]:0;
    }
    offsets[blockIdx.x*P0Chunks+tid]=before;
}
__device__ __forceinline__ void p0_recovery_load16(byte* dst, const byte* src, int length) {
    const int skew = reinterpret_cast<uintptr_t>(src) & 3;
    for (int at=16*threadIdx.x; at<length; at+=16*TPB) {
        if (skew == 0 && at + 16 <= length) {
            uint4 group;
            __builtin_memcpy(&group, __builtin_assume_aligned(src+at, 4), 16);
            *reinterpret_cast<uint4*>(dst+at) = group;
        } else if (skew && at >= skew && at + 20 - skew <= length) {
            const auto* p = reinterpret_cast<const uint32_t*>(src+at-skew);
            const uint32_t a = p[0], b = p[1], c = p[2], d = p[3], e = p[4];
            const int shift = 8*skew;
            *reinterpret_cast<uint4*>(dst+at) = make_uint4(__funnelshift_r(a,b,shift),
                __funnelshift_r(b,c,shift),__funnelshift_r(c,d,shift),__funnelshift_r(d,e,shift));
        } else {
            for (int i=0; i<16 && at+i<length; ++i)
                dst[at+i] = src[at+i];
        }
    }
}
template<int Word>
__device__ __forceinline__ uint4 p0_ingress_join(uint4 a,uint4 b,unsigned shift) {
    const uint32_t x[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
    uint4 packed;
    if (!shift)
        packed={x[Word],x[Word+1],x[Word+2],x[Word+3]};
    else
        packed={__funnelshift_r(x[Word],x[Word+1],shift),
                __funnelshift_r(x[Word+1],x[Word+2],shift),
                __funnelshift_r(x[Word+2],x[Word+3],shift),
                __funnelshift_r(x[Word+3],x[Word+4],shift)};
    return packed;
}

template<int Word,int Mode>
__device__ __forceinline__ void p0_ingress_vectors(
        uint4* out,const uint4* in,int length,int head) {
    const int tid=threadIdx.x;
    const int shift=8*(head&3);
    // A full vector pair is read only if it lies inside this frame chunk.
    // Exclude the first vector when the chunk starts at a nonzero offset
    // within that vector, and handle the bounded head and tail below.
    const int first=head?1:0;
    const int stop=(length+head)/16-1;
    for (int start=0;start<stop;start+=TPB) {
        const int i=start+tid;
        const bool active=i>=first && i<stop;
        const uint4 a=active?in[i]:uint4{};
        uint4 b{};
        if constexpr (Mode==2) {
            b.x=__shfl_down(a.x,1,WS);
            if constexpr (Word>=1) b.y=__shfl_down(a.y,1,WS);
            if constexpr (Word>=2) b.z=__shfl_down(a.z,1,WS);
            if constexpr (Word>=3) b.w=__shfl_down(a.w,1,WS);
            if (active && (tid%WS==WS-1 || i+1==stop)) b=in[i+1];
        } else if (active) {
            b=in[i+1];
        }
        if (active) out[i]=p0_ingress_join<Word>(a,b,shift);
    }
}

template<int Mode>
__device__ __forceinline__ void p0_ingress_load(byte* dst,const byte* src,int length) {
    const int head=reinterpret_cast<uintptr_t>(src)&15u;
    const int tid=threadIdx.x;
    auto* out=reinterpret_cast<uint4*>(dst);
    const auto* in=reinterpret_cast<const uint4*>(src-head);
    if (head==0) {
        for (int i=tid;i<length/16;i+=TPB) out[i]=in[i];
        const int tail=length&~15;
        if (tid<length-tail) dst[tail+tid]=src[tail+tid];
        return;
    }
    if (length<48) {
        fx_g2s(dst,src,length);
        return;
    }
    switch (head/4) {
    case 0: p0_ingress_vectors<0,Mode>(out,in,length,head); break;
    case 1: p0_ingress_vectors<1,Mode>(out,in,length,head); break;
    case 2: p0_ingress_vectors<2,Mode>(out,in,length,head); break;
    case 3: p0_ingress_vectors<3,Mode>(out,in,length,head); break;
    }
    const int end=16*((length+head)/16-1);
    if (tid<16) dst[tid]=src[tid];
    if (tid<length-end) dst[end+tid]=src[end+tid];
}


namespace qwen_frame {
constexpr int Threads = 256;
constexpr int PerThread = 16;
constexpr int MaxChunks = Threads * PerThread;

__device__ __forceinline__ void scan(
        const unsigned short* sizes, int* offsets, int chunks) {
    __shared__ unsigned short lengths[MaxChunks];
    __shared__ int wave_totals[4];
    const int tid = threadIdx.x;
    if (chunks <= Threads) {
        __shared__ int direct_wave_totals[4];
        const int lane=tid%64, wave=tid/64;
        const int count=tid<chunks ? sizes[tid] : 0;
        int prefix=count;
        prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x111,0xf,0xf,false);
        prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x112,0xf,0xf,false);
        prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x114,0xf,0xf,false);
        prefix+=__builtin_amdgcn_update_dpp(0,prefix,0x118,0xf,0xf,false);
        const int a=__shfl(prefix,15,64);
        const int b=__shfl(prefix,31,64);
        const int c=__shfl(prefix,47,64);
        prefix+=(lane>=16 ? a : 0)+(lane>=32 ? b : 0)+(lane>=48 ? c : 0);
        if (lane==63) direct_wave_totals[wave]=prefix;
        __syncthreads();
        prefix-=count;
        #pragma unroll
        for (int w=0;w<3;++w) prefix+=w<wave ? direct_wave_totals[w] : 0;
        if (tid<chunks) offsets[tid]=prefix;
        return;
    }
    for (int i = tid; i < chunks; i += Threads)
        lengths[i] = sizes[i];
    __syncthreads();

    const int first = tid * PerThread;
    const int end = min(first + PerThread, chunks);
    int count = 0;
    for (int i = first; i < end; ++i)
        count += lengths[i];
    const int lane = tid % 64, wave = tid / 64;
    int inclusive = count;
    inclusive += __builtin_amdgcn_update_dpp(0, inclusive, 0x111, 0xf, 0xf, false);
    inclusive += __builtin_amdgcn_update_dpp(0, inclusive, 0x112, 0xf, 0xf, false);
    inclusive += __builtin_amdgcn_update_dpp(0, inclusive, 0x114, 0xf, 0xf, false);
    inclusive += __builtin_amdgcn_update_dpp(0, inclusive, 0x118, 0xf, 0xf, false);
    const int a = __shfl(inclusive, 15, 64);
    const int b = __shfl(inclusive, 31, 64);
    const int c = __shfl(inclusive, 47, 64);
    inclusive += (lane >= 16 ? a : 0) + (lane >= 32 ? b : 0) + (lane >= 48 ? c : 0);
    if (lane == 63) wave_totals[wave] = inclusive;
    __syncthreads();
    int prefix = inclusive - count;
    #pragma unroll
    for (int w = 0; w < 3; ++w)
        prefix += w < wave ? wave_totals[w] : 0;
    for (int i = first; i < end; ++i) {
        offsets[i] = prefix;
        prefix += lengths[i];
    }
}
}
#include <stdint.h>
namespace qwen_writeback {
constexpr int Width = 256;
constexpr int Tokens = 256;
constexpr int Page = 64;
constexpr int Lanes = 32;
constexpr int Stripes = Width / Lanes;

__device__ __forceinline__ uint16_t bf_bits(float value) {
    uint32_t bits = __float_as_uint(value);
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float bf_value(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float bf_round(float value) {
    return bf_value(bf_bits(value));
}

template<bool ChannelMajor>
__device__ __forceinline__ int64_t physical(int64_t page, int token, int channel) {
    return page * (Page * Width) +
           (ChannelMajor ? channel * Page + token : token * Width + channel);
}

template<int Step>
__device__ __forceinline__ float dpp_step(float value,int lane) {
    constexpr int pattern=(Step<<10)|31;
    const float other=__uint_as_float(__hip_ds_swizzle(__float_as_uint(value),pattern));
    return bf_round((lane&Step)?other-value:value+other);
}
template<int Mode>
__device__ __forceinline__ void butterfly(float (&values)[Stripes], int lane) {
    #pragma unroll
    for (int stripe = 0; stripe < Stripes; ++stripe) {
        float value = values[stripe];
        if constexpr (Mode == 2 || Mode >= 4) {
            value=dpp_step<1>(value,lane);
            value=dpp_step<2>(value,lane);
            value=dpp_step<4>(value,lane);
            value=dpp_step<8>(value,lane);
            value=dpp_step<16>(value,lane);
        } else {
            #pragma unroll
            for (int step=1;step<Lanes;step*=2) {
                const float other=__shfl_xor(value,step,Lanes);
                value=bf_round(lane&step?other-value:value+other);
            }
        }
        values[stripe] = value;
    }
    #pragma unroll
    for (int step = 1; step < Stripes; step *= 2) {
        #pragma unroll
        for (int index = 0; index < Stripes; ++index) {
            if ((index & step) == 0) {
                float a = values[index], b = values[index + step];
                values[index] = bf_round(a + b);
                values[index + step] = bf_round(a - b);
            }
        }
    }
    #pragma unroll
    for (int stripe = 0; stripe < Stripes; ++stripe)
        if constexpr (Mode==0) values[stripe] = bf_round(values[stripe] * 0.0625f);
}

}

// Qwen TP4 D256: each complete LC chunk contains one logical 64-token page.
namespace qwen_writeback {
static_assert(CS == Width * Page, "Qwen LC chunk must match a logical page");

template<bool ChannelMajor, bool Key, int Mode>
__device__ __forceinline__ void restore_page(
        const byte* symbols, const int64_t* pointers, const int64_t* pages,
        const uint16_t* signs, const uint8_t* lookup, const uint16_t* minimum,
        const uint16_t* scale, int groups, int chunk) {
    const int record = chunk / (Tokens / Page);
    const int layer = record / groups;
    const int page_in_group = chunk % (Tokens / Page);
    const int64_t target_page = pages[(record % groups) * (Tokens / Page) + page_in_group];
    auto* cache = reinterpret_cast<uint16_t*>(pointers[layer]);
    const int lane = threadIdx.x % Lanes;
    float lower[Stripes], factor[Stripes], sign[Stripes];
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        const int col = lane + d * Lanes;
        if constexpr (Mode==0) {
            sign[d] = bf_value(signs[layer*Width+col]);
        } else {
            sign[d]=__uint_as_float(__float_as_uint(0.0625f)^
                  (uint32_t(signs[layer*Width+col]&0x8000u)<<16));
        }
        if constexpr (Key) {
            lower[d] = bf_value(minimum[record * Width + col]);
            factor[d] = bf_value(scale[record * Width + col]);
        }
    }

    for (int row = threadIdx.x / Lanes; row < Page; row += TPB / Lanes) {
        float values[Stripes], lo = 0, step = 0;
        if constexpr (!Key) {
            const int stat = record * Tokens + page_in_group * Page + row;
            lo = bf_value(minimum[stat]);
            step = bf_value(scale[stat]);
        }
        #pragma unroll
        for (int d = 0; d < Stripes; ++d) {
            const int col = lane + d * Lanes;
            const float a = Key ? lower[d] : lo;
            const float b = Key ? factor[d] : step;
            values[d] = bf_round(bf_round(float(symbols[row * Width + col]) * b) + a);
        }
        butterfly<Mode>(values, lane);
        #pragma unroll
        for (int d = 0; d < Stripes; ++d) {
            const int col = lane + d * Lanes;
            cache[physical<ChannelMajor>(target_page, row, col)] = bf_bits(values[d] * sign[d]);
        }
    }
}

template<bool ChannelMajor, bool Key, int Mode>
__device__ __forceinline__ void decode_restore(
        const byte* input, const int* used, const int64_t* pointers, const int64_t* pages,
        const uint16_t* signs, const uint8_t* lookup, const uint16_t* minimum,
        const uint16_t* scale, int groups, const int* offsets, int* error,
        int chunk,int chunks,byte* a,byte* temp) {
    static_assert(FX_TEMP_BYTES <= CS, "Insufficient LC shared scratch");
    const auto* sizes = reinterpret_cast<const unsigned short*>(input + sizeof(long long));
    const auto* data = reinterpret_cast<const byte*>(sizes + chunks);
    const long long payload = int64_t(*used) - (sizeof(long long) + chunks * sizeof(unsigned short));
    const int offset = offsets[chunk];
    int length = sizes[chunk];
    if (length < 2 || length > CS || offset + length > payload ||
            (chunk == chunks - 1 && offset + length != payload)) {
        if (threadIdx.x == 0) atomicExch(error, 1);
        return;
    }
    p0_ingress_load<1>(a, data + offset, length);
    __syncthreads();
    if (length == CS) {
        restore_page<ChannelMajor, Key, Mode>(a, pointers, pages, signs, lookup, minimum, scale, groups, chunk);
    } else {
        if constexpr (Mode >= 4) {
            opt70_expand_from_producer<Mode-4>(
                length, a, reinterpret_cast<unsigned long long*>(a), temp);
        } else {
            p0_bitmap_lc_decode<3, true, true, false, false, 9, 1>(
                length, a, reinterpret_cast<unsigned long long*>(a), temp);
        }
        __syncthreads();
        if (length != CS) {
            if (threadIdx.x == 0) atomicExch(error, 2);
            return;
        }
        p0_handoff_perm(reinterpret_cast<unsigned long long*>(temp), a);
        __syncthreads();
        restore_page<ChannelMajor, Key, Mode>(temp, pointers, pages, signs, lookup, minimum, scale, groups, chunk);
    }
}
}


namespace {
struct DecodePart {
    const byte* wire;
    const int* used;
    const int64_t* pointers;
    const uint16_t* minimum;
    const uint16_t* scale;
    int* offsets;
    int* error;
};

__global__ __launch_bounds__(qwen_frame::Threads) void scan_restore(DecodePart k,DecodePart v,int chunks) {
    DecodePart part=blockIdx.x ? v : k;
    const auto* sizes=reinterpret_cast<const unsigned short*>(part.wire+8);
    qwen_frame::scan(sizes,part.offsets,chunks);
}

template<int Mode,int Map>
__global__ __launch_bounds__(TPB,2) void decode_both(
    DecodePart k,DecodePart v,const int64_t* pages,const uint16_t* signs,int groups,int chunks) {
    const bool key=Map==0 ? !(blockIdx.x&1) : blockIdx.x<chunks;
    const int chunk=Map==0 ? blockIdx.x/2 : blockIdx.x%chunks;
    alignas(16) __shared__ long long input[CS/sizeof(long long)];
    __shared__ long long work[CS/sizeof(long long)];
    auto* a=reinterpret_cast<byte*>(input);
    auto* temp=reinterpret_cast<byte*>(work);
    if (key) qwen_writeback::decode_restore<false,true,Mode>(k.wire,k.used,k.pointers,pages,signs,nullptr,
                   k.minimum,k.scale,groups,k.offsets,k.error,chunk,chunks,a,temp);
    else qwen_writeback::decode_restore<false,false,Mode>(v.wire,v.used,v.pointers,pages,signs,nullptr,
                   v.minimum,v.scale,groups,v.offsets,v.error,chunk,chunks,a,temp);
}
}
extern "C" int qwen_joint_restore(DecodePart k,DecodePart v,const int64_t* pages,const uint16_t* signs,
                      int groups,int mode,hipStream_t stream) {
    if (groups<=0 || groups>80 || mode<0 || mode>5) return -1;
    const int chunks=8*groups*(qwen_writeback::Tokens/qwen_writeback::Page);
    scan_restore<<<2,qwen_frame::Threads,0,stream>>>(k,v,chunks);
    if (mode==0) decode_both<0,0><<<2*chunks,TPB,0,stream>>>(k,v,pages,signs,groups,chunks);
    else if (mode==1) decode_both<1,0><<<2*chunks,TPB,0,stream>>>(k,v,pages,signs,groups,chunks);
    else if (mode==2) decode_both<2,0><<<2*chunks,TPB,0,stream>>>(k,v,pages,signs,groups,chunks);
    else if (mode==3) decode_both<2,1><<<2*chunks,TPB,0,stream>>>(k,v,pages,signs,groups,chunks);
    else if (mode==4) decode_both<4,0><<<2*chunks,TPB,0,stream>>>(k,v,pages,signs,groups,chunks);
    else decode_both<5,0><<<2*chunks,TPB,0,stream>>>(k,v,pages,signs,groups,chunks);
    return int(hipGetLastError());
}
