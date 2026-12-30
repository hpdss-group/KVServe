// 针对 KVServe 固定链的 LC runtime：位流与原实现逐字节一致。
//
// 优化点：
//  1. 按编译期链特化 kernel，去掉 67 路 switch 带来的寄存器溢出和 scratch；
//  2. 原 __launch_bounds__(TPB, 2) 在 LDS 只够 1 block/CU 时反而压低寄存器预算造成溢出；
//     现 LDS 足够 2 block/CU，寄存器预算 128 也够用，不再溢出；
//  3. chunk 由每次提交独立的计数器分配；计数器随 carry 清零，不需要 d_reset kernel。
//     grid 按实际 occupancy 设定，多个流之间无需独占 GPU；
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
  for (long long i = (long long)blockIdx.x * TPB + threadIdx.x; i <= carry_cap; i += (long long)gridDim.x * TPB) {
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
  // Only resident blocks acquire chunk IDs. A reserved prefetch ID belongs to
  // a resident block whose current ID is smaller, so every carry dependency
  // can make progress even when streams share the device or the grid is oversized.
  // The ticket lives after the carry entries and is reset with them.
  if (blockIdx.x >= chunks) return;
  __shared__ unsigned long long ticket;
  auto claim_chunk = [&]() -> long long {
    if (tid == 0) {
      ticket = atomicAdd(reinterpret_cast<unsigned long long*>(fullcarry + carry_cap), 1ULL);
    }
    __syncthreads();
    const long long id = ticket;
    __syncthreads();
    return id;
  };
  long long chunkID = claim_chunk();
  prefetch(chunkID);
  while (chunkID < chunks) {
    __syncthreads();  // 上一轮写出读完 A、temp 后才可复用
    PROF_MARK(0)

    const long long base = chunkID * CS;
    const int osize = (int)min((long long)CS, insize - base);
    const long long* const input_l = (const long long*)&input[base];
    const bool full = (osize == CS);
    int csize = osize;
    bool good = true;
    const byte* res = A;  // 压缩结果所在缓冲
    long long following = chunks;

    if (full) {
      unsigned long long cur[4] = {pf[0], pf[1], pf[2], pf[3]};
      following = claim_chunk();
      prefetch(following);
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
    chunkID = following;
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

  if (g_outsize != nullptr && (blockIdx.x == 0) && (tid == 0)) *g_outsize = outsize;
  PROF_FLUSH()
}

// ---------------------------------------------------------------- 主机侧

struct LcDev {
  int blocks_generic = 0;
  int cus = 0;
  bool ready = false;
};

static constexpr int LC_MAX_DEVICES = 16;
static thread_local LcDev g_dev[LC_MAX_DEVICES];

static int lc_device_info(int& dev, LcDev*& info)
{
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= LC_MAX_DEVICES) return -1;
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

// Occupancy sets the preferred grid size; dynamic chunk assignment does not require full residency.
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
  hipEvent_t encode_done = nullptr;
  bool encode_pending = false;
  long long* d_outsize = nullptr;      // 解码 / 通用路径用
  long long* h_outsize = nullptr;      // 编码压缩长度：映射到设备的锁页主机内存，kernel 直接写
  long long* d_outsize_mapped = nullptr;
  long long* d_carry[2] = {nullptr, nullptr};  // 固定链：两块交替，本次用一块、顺手清零另一块
  int parity = 0;
  long long* d_carry_generic = nullptr;        // 通用路径：沿用每次 memset
  long long carry_chunks = 0;
  byte* d_gscratch = nullptr;  // 编码非满块回退路径的第二块缓冲（16 KiB）；编码在返回前已同步

  LcScratch() = default;
  LcScratch(const LcScratch&) = delete;
  LcScratch& operator=(const LcScratch&) = delete;

  void release_current_device()
  {
    // A thread may exit without collecting its async encode result.
    if (encode_pending && encode_done) hipEventSynchronize(encode_done);
    if (encode_done) hipEventDestroy(encode_done);
    if (d_outsize) hipFree(d_outsize);
    for (long long* p : d_carry) if (p) hipFree(p);
    if (d_carry_generic) hipFree(d_carry_generic);
    if (d_gscratch) hipFree(d_gscratch);
    if (h_outsize) hipHostFree(h_outsize);
    device = -1;
    encode_done = nullptr;
    encode_pending = false;
    d_outsize = h_outsize = d_outsize_mapped = nullptr;
    d_carry[0] = d_carry[1] = d_carry_generic = nullptr;
    parity = 0;
    carry_chunks = 0;
    d_gscratch = nullptr;
  }

  ~LcScratch()
  {
    if (device < 0) return;
    const int owner = device;
    int previous = -1;
    if (hipGetDevice(&previous) != hipSuccess) previous = -1;
    if (previous != owner && hipSetDevice(owner) != hipSuccess) return;
    release_current_device();
    if (previous >= 0 && previous != owner) hipSetDevice(previous);
  }
};

static thread_local LcScratch g_scratch;

// 非 P0 链回退到 lc.h 的通用 kernel，它依赖全局 g_chunk_counter，只能串行执行。
static std::mutex g_generic_mutex;

static int lc_ensure_scratch(int dev, long long chunks, hipStream_t stream)
{
  if (g_scratch.encode_pending) return -1;
  if (g_scratch.device != dev) {
    // Free resources with their owning device current, then restore the caller's device.
    if (g_scratch.device >= 0) {
      if (hipSetDevice(g_scratch.device) != hipSuccess) return -2;
      g_scratch.release_current_device();
      if (hipSetDevice(dev) != hipSuccess) return -2;
    }
    if (hipMalloc((void**)&g_scratch.d_outsize, sizeof(long long)) != hipSuccess ||
        hipMalloc((void**)&g_scratch.d_gscratch, CS + 64) != hipSuccess ||
        hipHostMalloc((void**)&g_scratch.h_outsize, sizeof(long long),
                      hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
        hipHostGetDevicePointer((void**)&g_scratch.d_outsize_mapped,
                                g_scratch.h_outsize, 0) != hipSuccess) {
      g_scratch.release_current_device();
      return -2;
    }
    g_scratch.device = dev;
  }
  if (chunks > g_scratch.carry_chunks) {
    for (long long*& p : g_scratch.d_carry) {
      if (p) hipFree(p);
      p = nullptr;
    }
    if (g_scratch.d_carry_generic) hipFree(g_scratch.d_carry_generic);
    g_scratch.d_carry_generic = nullptr;
    // The final word of each fixed-chain carry buffer is its submission ticket.
    const size_t bytes = (chunks + 1) * sizeof(long long);
    for (long long*& p : g_scratch.d_carry) {
      if (hipMalloc((void**)&p, bytes) != hipSuccess ||
          hipMemsetAsync(p, 0, bytes, stream) != hipSuccess) {
        g_scratch.release_current_device();
        return -3;
      }
    }
    if (hipMalloc((void**)&g_scratch.d_carry_generic, chunks * sizeof(long long)) != hipSuccess) {
      g_scratch.release_current_device();
      return -3;
    }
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
    static thread_local int grids[LC_MAX_DEVICES] = {};                                 \
    int& grid = grids[dev];                                                              \
    if (grid == 0) grid = fx_grid(k, cus);                                                \
    k<<<grid, TPB, 0, s>>>(in, insize, out, outsize, carry, next_carry, carry_cap, g_scratch.d_gscratch);                              \
  }

static bool lc_launch_encode_fixed(unsigned long long chain, int dev, int cus, hipStream_t s,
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
    static thread_local int grids[LC_MAX_DEVICES] = {};                                 \
    int& grid = grids[dev];                                                              \
    if (grid == 0) grid = fx_grid(k, cus);                                                \
    k<<<grid, TPB, 0, s>>>(in, out, outsize);                                             \
  }

static bool lc_launch_decode_fixed(unsigned long long chain, int dev, int cus, hipStream_t s,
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
  if (g_scratch.encode_pending) return -7;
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
  if (lc_launch_encode_fixed(chain, dev, info->cus, stream, (const byte*)input, insize, (byte*)output,
                             g_scratch.d_outsize_mapped, cur, nxt, g_scratch.carry_chunks)) {
    if (hipGetLastError() != hipSuccess) {
      // Initial carry zeroing may already be queued even if launch failed.
      hipStreamSynchronize(stream);
      g_scratch.carry_chunks = 0;
      return -6;
    }
    g_scratch.parity ^= 1;
  } else {
    // 通用 kernel 共用全局 g_chunk_counter：加锁并在锁内等它跑完，避免不同流并发时互相踩。
    std::lock_guard<std::mutex> lock(g_generic_mutex);
    if (hipMemsetAsync(g_scratch.d_carry_generic, 0, chunks * sizeof(long long), stream) != hipSuccess) return -5;
    d_reset<<<1, 1, 0, stream>>>();
    d_encode<<<info->blocks_generic, TPB, 0, stream>>>(
        chain, (const byte*)input, insize, (byte*)output, g_scratch.d_outsize_mapped, g_scratch.d_carry_generic);
    const hipError_t launch_status = hipGetLastError();
    const hipError_t completion_status = hipStreamSynchronize(stream);
    if (launch_status != hipSuccess || completion_status != hipSuccess) return -6;
  }
  return 0;
}

static int lc_encode_impl(unsigned long long chain, const void* input, long long insize,
                          void* output, long long output_capacity, long long* host_outsize,
                          hipStream_t stream)
{
  if (host_outsize == nullptr) return -1;
  const int rc = lc_encode_launch(chain, input, insize, output, output_capacity, stream);
  if (rc != 0) return rc;
  if (hipStreamSynchronize(stream) != hipSuccess) {
    g_scratch.carry_chunks = 0;
    return -6;
  }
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
  // The legacy decode ABI reports the supplied output size. Fixed decode
  // needs no shared scratch and can be submitted to independent streams.
  if (!lc_launch_decode_fixed(chain, dev, info->cus, stream, (const byte*)input,
                              (byte*)output, nullptr)) {
    if (lc_ensure_scratch(dev, 1, stream) != 0) return -5;
    // 通用 kernel 共用全局 g_chunk_counter：加锁并在锁内等它跑完（同编码）。
    std::lock_guard<std::mutex> lock(g_generic_mutex);
    d_reset<<<1, 1, 0, stream>>>();
    d_decode<<<info->blocks_generic, TPB, 0, stream>>>(
        chain, (const byte*)input, (byte*)output, g_scratch.d_outsize);
    const hipError_t launch_status = hipGetLastError();
    const hipError_t completion_status = hipStreamSynchronize(stream);
    if (launch_status != hipSuccess || completion_status != hipSuccess) return -6;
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
// Scratch is thread-local. A thread must collect the previous async result
// before encoding again or using a generic decoder that can replace its scratch.
// Keep fixed encode asynchronous while protecting carry and the mapped result
// even when the next call comes from the same thread on a different stream.
extern "C" int lc_encode_device_async(unsigned long long chain, const void* input, long long insize,
                                      void* output, long long output_capacity, void* stream)
{
  const auto s = (hipStream_t)stream;
  const int rc = lc_encode_launch(chain, input, insize, output, output_capacity, s);
  if (rc != 0) return rc;
  if ((g_scratch.encode_done == nullptr &&
       hipEventCreateWithFlags(&g_scratch.encode_done, hipEventDisableTiming) != hipSuccess) ||
      hipEventRecord(g_scratch.encode_done, s) != hipSuccess) {
    if (hipStreamSynchronize(s) != hipSuccess) g_scratch.carry_chunks = 0;
    return -6;
  }
  g_scratch.encode_pending = true;
  return 0;
}

extern "C" long long lc_encode_result()
{
  if (g_scratch.encode_pending) {
    const hipError_t status = hipEventQuery(g_scratch.encode_done);
    if (status == hipErrorNotReady) return -1;
    g_scratch.encode_pending = false;
    if (status != hipSuccess) {
      g_scratch.carry_chunks = 0;
      return -1;
    }
  }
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
  if(hipMalloc((void**)&p->carry0,(p->chunks+1)*8)!=hipSuccess||hipMalloc((void**)&p->carry1,(p->chunks+1)*8)!=hipSuccess||
     hipMalloc((void**)&p->d_size,8)!=hipSuccess||hipMalloc((void**)&p->scratch,CS+64)!=hipSuccess||
     hipHostMalloc((void**)&p->h_size,8,hipHostMallocMapped|hipHostMallocCoherent)!=hipSuccess||
     hipHostGetDevicePointer((void**)&p->mapped,p->h_size,0)!=hipSuccess){lc_graphplan_release(p);return nullptr;}
  *p->h_size=-1;return p;
}
extern "C" int lc_graphplan_encode(void* handle,const void* in,void* out,long long capacity,void* stream){
  auto* p=(LcGraphPlan*)handle;if(!p||!in||!out||capacity<lc_max_compressed_size(p->n))return -1;
  hipStream_t s=(hipStream_t)stream;
  // Direct reuse clears the old length before enqueueing the next encoding.
  // Graph replay resets its plans separately in lc_control_submit.
  *(volatile long long*)p->h_size=-1;
  if(hipMemsetAsync(p->carry0,0,(p->chunks+1)*8,s)!=hipSuccess)return -2;
  d_encode_fx<TUPL8_1,BIT_8,RZE_2><<<p->enc_grid,TPB,0,s>>>((const byte*)in,p->n,(byte*)out,p->mapped,p->carry0,p->carry1,p->chunks,p->scratch);
  return hipGetLastError()==hipSuccess?0:-3;
}
extern "C" int lc_graphplan_decode(void* handle,const void* in,void* out,void* stream){
  auto* p=(LcGraphPlan*)handle;if(!p||!in||!out)return -1;
  d_decode_fx<TUPL8_1,BIT_8,RZE_2><<<p->dec_grid,TPB,0,(hipStream_t)stream>>>((const byte*)in,(byte*)out,p->d_size);
  return hipGetLastError()==hipSuccess?0:-2;
}
extern "C" unsigned long long lc_graphplan_host_size_ptr(void* handle){
  auto* p=(LcGraphPlan*)handle;
  return p?(unsigned long long)p->h_size:0;
}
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
extern "C" unsigned long long lc_control_host(void* h){
  auto* p=(LcControl*)h;
  return p?(unsigned long long)p->host:0;
}
extern "C" unsigned long long lc_control_mapped(void* h){
  auto* p=(LcControl*)h;
  return p?(unsigned long long)p->mapped:0;
}
extern "C" void lc_control_commit(void* h){
  auto* p=(LcControl*)h;
  if(p)__atomic_add_fetch(p->host+6,1LL,__ATOMIC_RELEASE);
}
extern "C" int lc_control_submit(void* executable,void* stream,void* control,int phase,void* kplan,void* vplan){
  auto* p=(LcControl*)control;
  auto* kp=(LcGraphPlan*)kplan;
  auto* vp=(LcGraphPlan*)vplan;
  if(!p||!executable||phase<0||phase>2)return -1;
  // Encode and combined phases need both plans. Decode-only does not.
  if(phase!=1&&(!kp||!vp))return -1;
  if(phase!=1){
    __atomic_store_n(p->host+4,0LL,__ATOMIC_RELEASE);
    kp->h_size[0]=-1;vp->h_size[0]=-1;
    lc_control_commit(p);
  }
  if(phase!=0)__atomic_store_n(p->host+5,0LL,__ATOMIC_RELEASE);
  return (int)hipGraphLaunch((hipGraphExec_t)executable,(hipStream_t)stream);
}
extern "C" int lc_control_query(void* h,int phase){
  auto* p=(LcControl*)h;
  // Preserve the boolean completion contract for an invalid query.
  if(!p||phase<0||phase>1)return 0;
  return __atomic_load_n(p->host+4+phase,__ATOMIC_ACQUIRE)==1;
}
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
