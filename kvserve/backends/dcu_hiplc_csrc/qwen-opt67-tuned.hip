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


template<int Byte>
static __device__ __forceinline__ void p0_tupl_byte_pair(
        unsigned int* dst, unsigned int a, unsigned int b,
        unsigned int c, unsigned int d, int lane) {
  constexpr unsigned int select = Byte | ((Byte+4)<<8) | ((Byte+1)<<16) | ((Byte+5)<<24);
  const unsigned int ab = __builtin_amdgcn_perm(b,a,select);
  const unsigned int cd = __builtin_amdgcn_perm(d,c,select);
  dst[Byte*(CS/32)+lane] = __builtin_amdgcn_perm(cd,ab,0x05040100u);
  dst[(Byte+1)*(CS/32)+lane] = __builtin_amdgcn_perm(cd,ab,0x07060302u);
}
static __device__ __forceinline__ void p0_tupl_store_perm(byte* dst,
        const unsigned long long (&raw)[4]) {
  auto* out = reinterpret_cast<unsigned int*>(dst);
  int lane = threadIdx.x;
  p0_tupl_byte_pair<0>(out, raw[0], raw[1], raw[2], raw[3], lane);
  p0_tupl_byte_pair<2>(out, raw[0], raw[1], raw[2], raw[3], lane);
  out += 4*(CS/32);
  p0_tupl_byte_pair<0>(out, raw[0]>>32, raw[1]>>32, raw[2]>>32, raw[3]>>32, lane);
  p0_tupl_byte_pair<2>(out, raw[0]>>32, raw[1]>>32, raw[2]>>32, raw[3]>>32, lane);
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

template <int C0, int C1, int C2, int ReadMode=0>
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
        if constexpr (ReadMode & 2) {
          const auto* block = reinterpret_cast<const uint4*>(s) + 2*threadIdx.x;
          const uint4 a = block[0], b = block[1];
          pf[0] = a.x | (static_cast<unsigned long long>(a.y)<<32);
          pf[1] = a.z | (static_cast<unsigned long long>(a.w)<<32);
          pf[2] = b.x | (static_cast<unsigned long long>(b.y)<<32);
          pf[3] = b.z | (static_cast<unsigned long long>(b.w)<<32);
        } else {
          fx_tupl8_load(s, pf);
        }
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
        if constexpr (ReadMode & 1) p0_tupl_store_perm(A, cur);
        else fx_tupl8_store_full(A, cur);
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

extern "C" int p0_lc_variant_grid(int mode) {
  int device;
  LcDev* info;
  if (lc_device_info(device,info) != 0) return -1;
  switch (mode) {
    case 0: return fx_grid(d_encode_fx<TUPL8_1,BIT_8,RZE_2,0>,info->cus);
    case 1: return fx_grid(d_encode_fx<TUPL8_1,BIT_8,RZE_2,1>,info->cus);
    case 2: return fx_grid(d_encode_fx<TUPL8_1,BIT_8,RZE_2,2>,info->cus);
    case 3: return fx_grid(d_encode_fx<TUPL8_1,BIT_8,RZE_2,3>,info->cus);
    default: return -1;
  }
}

template<int Mode>
static int p0_lc_encode_mode(LcGraphPlan* p, const byte* input, byte* output,
                            int grid, hipStream_t stream) {
  d_encode_fx<TUPL8_1,BIT_8,RZE_2,Mode><<<grid,TPB,0,stream>>>(
      input,p->n,output,p->mapped,p->carry0,p->carry1,p->chunks,p->scratch);
  return int(hipGetLastError());
}

extern "C" int p0_lc_encode_variant(void* handle, const byte* input, byte* output,
        long long capacity, int mode, int grid, hipStream_t stream) {
  auto* p = static_cast<LcGraphPlan*>(handle);
  if (!p || p->n != 4194304 || !input || !output || capacity < lc_max_compressed_size(p->n)
      || mode < 0 || mode > 3 || grid <= 0 || (reinterpret_cast<uintptr_t>(input)&15)) return -1;
  if (hipMemsetAsync(p->carry0,0,p->chunks*8,stream)!=hipSuccess) return -2;
  switch (mode) {
    case 0: return p0_lc_encode_mode<0>(p,input,output,grid,stream);
    case 1: return p0_lc_encode_mode<1>(p,input,output,grid,stream);
    case 2: return p0_lc_encode_mode<2>(p,input,output,grid,stream);
    default: return p0_lc_encode_mode<3>(p,input,output,grid,stream);
  }
}

__device__ __forceinline__ uint16_t p0_bf_bits(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float p0_bf_float(uint16_t x) {
    return __uint_as_float(uint32_t(x) << 16);
}


namespace p0_value_lc {

struct BF {
    uint16_t bits;
    __device__ explicit BF(float x): bits(p0_bf_bits(x)) {}
    __device__ operator float() const { return p0_bf_float(bits); }
};
static_assert(sizeof(BF) == sizeof(uint16_t), "BF16 metadata layout");

constexpr int Tokens = 256;
constexpr int Heads = 8;
constexpr int Dim = 128;
constexpr int Width = Heads * Dim;

__device__ __forceinline__ float rounded(float x) { return float(BF(x)); }

__device__ __forceinline__ void load_transform(const int64_t* layer,
    const int64_t* pages, int token, int head, int lane, float (&values)[4]) {
    const auto* cache = reinterpret_cast<const BF*>(layer[0]);
    const auto* signs = reinterpret_cast<const BF*>(layer[1]) + head * Dim;
    const auto* order = reinterpret_cast<const int64_t*>(layer[2]);
    const int64_t offset = pages[token / 64] * layer[5] +
        order[head] * layer[6] + (token % 64) * layer[7];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + i * 32;
        float a = rounded(float(cache[offset + d]) * float(signs[d]));
        #pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            const float b = __shfl_xor(a, step, 32);
            a = rounded((lane & step) ? b - a : a + b);
        }
        values[i] = a;
    }
    const float a = rounded(values[0] + values[1]);
    const float b = rounded(values[0] - values[1]);
    const float c = rounded(values[2] + values[3]);
    const float d = rounded(values[2] - values[3]);
    constexpr float norm = 0.08838834764831845f;
    values[0] = rounded(rounded(a + c) * norm);
    values[1] = rounded(rounded(b + d) * norm);
    values[2] = rounded(rounded(a - c) * norm);
    values[3] = rounded(rounded(b - d) * norm);
}

__device__ __forceinline__ float write_stats(const int64_t* section,
    int index, float lo, float hi) {
    const BF scale(fmaxf(rounded(hi - lo), rounded(1e-5f)) / float(section[10] - 1));
    reinterpret_cast<BF*>(section[2])[index] = BF(lo);
    reinterpret_cast<BF*>(section[3])[index] = scale;
    reinterpret_cast<BF*>(section[4])[index] = BF(hi);
    reinterpret_cast<BF*>(section[5])[index] = scale;
    return float(scale);
}

// One lane owns a contiguous BF16 pair. The first butterfly is local,
// then each lane exchange carries both rounded BF16 values in one word.
__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
    return (__float_as_uint(rounded(a)) >> 16) |
        (__float_as_uint(rounded(b)) & 0xffff0000u);
}
__device__ __forceinline__ float low_bf16(uint32_t p) {
    return __uint_as_float(p << 16);
}
__device__ __forceinline__ float high_bf16(uint32_t p) {
    return __uint_as_float(p & 0xffff0000u);
}
template<int Step>
__device__ __forceinline__ uint32_t packed_step(uint32_t values, int lane) {
    constexpr int pattern = (Step << 10) | 31;
    const uint32_t other = __hip_ds_swizzle(values, pattern);
    const float a = low_bf16(values), b = high_bf16(values);
    const float x = low_bf16(other), y = high_bf16(other);
    return (lane & Step) ? pack_bf16(x - a, y - b) : pack_bf16(a + x, b + y);
}

__device__ __forceinline__ void load_transform_packed(const int64_t* layer,
    const int64_t* pages, int token, int head, int lane, float (&values)[4]) {
    const auto* cache = reinterpret_cast<const BF*>(layer[0]);
    const auto* signs = reinterpret_cast<const BF*>(layer[1]) + head * Dim;
    const auto* order = reinterpret_cast<const int64_t*>(layer[2]);
    const int64_t offset = pages[token / 64] * layer[5] +
        order[head] * layer[6] + (token % 64) * layer[7];
    uint32_t pairs[2];
    #pragma unroll
    for (int group = 0; group < 2; ++group) {
        const int d = lane * 2 + group * 64;
        uint32_t x, sign;
        __builtin_memcpy(&x, __builtin_assume_aligned(cache + offset + d, 4), 4);
        __builtin_memcpy(&sign, __builtin_assume_aligned(signs + d, 4), 4);
        const float a = rounded(low_bf16(x) * low_bf16(sign));
        const float b = rounded(high_bf16(x) * high_bf16(sign));
        uint32_t word = pack_bf16(a + b, a - b);
        word = packed_step<1>(word, lane);
        word = packed_step<2>(word, lane);
        word = packed_step<4>(word, lane);
        word = packed_step<8>(word, lane);
        pairs[group] = packed_step<16>(word, lane);
    }
    const float a = low_bf16(pairs[0]), b = high_bf16(pairs[0]);
    const float c = low_bf16(pairs[1]), d = high_bf16(pairs[1]);
    constexpr float norm = 0.08838834764831845f;
    values[0] = rounded(rounded(a + c) * norm);
    values[1] = rounded(rounded(b + d) * norm);
    values[2] = rounded(rounded(a - c) * norm);
    values[3] = rounded(rounded(b - d) * norm);
}

template<bool Reciprocal>
__device__ __forceinline__ float inverse_scale(float scale) {
    if constexpr (Reciprocal) {
        if (scale >= 0x1p-30f && scale <= 0x1p30f) return 1.0f / scale;
    }
    return 0.0f;
}

template<bool Reciprocal>
__device__ __forceinline__ uint8_t quantize(float val, float lo, float scale,
    float inverse, int levels) {
    const float diff = rounded(val - lo);
    float ratio;
    if constexpr (Reciprocal) {
        ratio = rounded(inverse > 0.0f ? diff * inverse : diff / scale);
    } else {
        ratio = rounded(diff / scale);
    }
    return uint8_t(min(levels, max(0, __float2int_rn(ratio))));
}




}

namespace p0_chunk_stage {
constexpr int Chunks = 256;
constexpr int Bytes = Chunks*CS;

// Each row is one token. Keep transformed BF16 values in registers until the
// two per-token section stats are ready. Two barriers cover the whole tile.
__device__ __forceinline__ void make_value_symbols(
        const int64_t* layer, const int64_t* sections, const int64_t* map,
        const int64_t* pages, byte* symbols, int base_token) {
    using namespace p0_value_lc;
    const int tid = threadIdx.x;
    const int row0 = tid / 256, head = (tid / 32) & 7, lane = tid & 31;
    constexpr int Rows = TPB/256;
    constexpr int Tile = CS/Width;
    constexpr int Repeats = Tile/Rows;
    static_assert(Tile==16 && Tile%Rows==0);
    __shared__ float lows[Tile][Heads], highs[Tile][Heads];
    __shared__ float minimum[Tile][2], scales[Tile][2], inverses[Tile][2];
    uint32_t pairs[Repeats][2];
    #pragma unroll
    for (int i=0; i<Repeats; ++i) {
        const int row = row0 + Rows*i;
        float vals[4];
        load_transform_packed(layer,pages,base_token+row,head,lane,vals);
        float lo=fminf(fminf(vals[0],vals[1]),fminf(vals[2],vals[3]));
        float hi=fmaxf(fmaxf(vals[0],vals[1]),fmaxf(vals[2],vals[3]));
        #pragma unroll
        for (int step=16; step; step/=2) {
            lo=fminf(lo,__shfl_xor(lo,step,32));
            hi=fmaxf(hi,__shfl_xor(hi,step,32));
        }
        if (lane==0) {
            lows[row][head]=lo;
            highs[row][head]=hi;
        }
        pairs[i][0]=pack_bf16(vals[0],vals[1]);
        pairs[i][1]=pack_bf16(vals[2],vals[3]);
    }
    __syncthreads();
    const int first=map[1];
    if (tid<Tile*2 && (first!=Heads || !(tid&1))) {
        const int row=tid/2, group=tid&1;
        float lo=INFINITY, hi=-INFINITY;
        #pragma unroll
        for (int h=0; h<Heads; ++h) {
            if ((h>=first)==bool(group)) {
                lo=fminf(lo,lows[row][h]);
                hi=fmaxf(hi,highs[row][h]);
            }
        }
        const auto* section=sections+(map[0]+group)*12;
        const float scale=write_stats(section,base_token+row,lo,hi);
        minimum[row][group]=lo;
        scales[row][group]=scale;
        inverses[row][group]=inverse_scale<true>(scale);
    }
    __syncthreads();
    const int group=head>=first;
    const int levels=sections[(map[0]+group)*12+10];
    #pragma unroll
    for (int i=0; i<Repeats; ++i) {
        const int row=row0+Rows*i;
        const float lo=minimum[row][group], scale=scales[row][group], inv=inverses[row][group];
        auto* dst=symbols+row*Width+head*Dim+2*lane;
        #pragma unroll
        for (int j=0; j<2; ++j) {
            const uint32_t word=pairs[i][j];
            const uint8_t a=quantize<true>(low_bf16(word),lo,scale,inv,levels);
            const uint8_t b=quantize<true>(high_bf16(word),lo,scale,inv,levels);
            const uint16_t codes=uint16_t(a)|(uint16_t(b)<<8);
            __builtin_memcpy(__builtin_assume_aligned(dst+64*j,2),&codes,2);
        }
    }
}

template<bool Fused, bool Both=false>
__global__ __launch_bounds__(TPB,2) void encode_chunks(
        const byte* symbols, byte* payload, unsigned short* sizes,
        const int64_t* tables, const int64_t* sections, const int64_t* maps,
        const int64_t* pages, const byte* v_symbols=nullptr, byte* v_payload=nullptr,
        unsigned short* v_sizes=nullptr) {
    __shared__ long long abuf[CS/8];
    __shared__ long long tbuf[(Fused ? CS : FX_TEMP_BYTES)/8];
    auto* a=reinterpret_cast<byte*>(abuf);
    auto* temp=reinterpret_cast<byte*>(tbuf);
    const int chunk=Both?blockIdx.x/2:blockIdx.x;
    if constexpr (Both) {
        if (blockIdx.x&1) {
            symbols=v_symbols;
            payload=v_payload;
            sizes=v_sizes;
        }
    }
    unsigned long long raw[4];
    if constexpr(Fused) {
        const int layer=chunk/16, base_token=(chunk%16)*16;
        make_value_symbols(tables+layer*11,sections,maps+layer*2,pages,temp,base_token);
        __syncthreads();
        fx_tupl8_load(reinterpret_cast<unsigned long long*>(temp),raw);
        __syncthreads();
    } else {
        const auto* from=reinterpret_cast<const uint4*>(symbols+chunk*CS)+2*threadIdx.x;
        const uint4 p=from[0], q=from[1];
        raw[0]=p.x|(static_cast<unsigned long long>(p.y)<<32);
        raw[1]=p.z|(static_cast<unsigned long long>(p.w)<<32);
        raw[2]=q.x|(static_cast<unsigned long long>(q.y)<<32);
        raw[3]=q.z|(static_cast<unsigned long long>(q.w)<<32);
    }
    p0_tupl_store_perm(a,raw);
    __syncthreads();
    int length=CS;
    const bool good=fx_bit8_rze2_encode(length,reinterpret_cast<const unsigned long long*>(a),a,temp);
    __syncthreads();
    if (!good || length>=CS) {
        length=CS;
        #pragma unroll
        for (int j=0;j<4;++j) abuf[4*threadIdx.x+j]=raw[j];
    }
    if (threadIdx.x==0) sizes[chunk]=length;
    __syncthreads();
    s2g(payload+chunk*CS,a,length);
}

__global__ __launch_bounds__(TPB) void compact_chunks(
        const byte* k,const byte* v,const unsigned short* ks,const unsigned short* vs,
        byte* ko,byte* vo,long long* kn,long long* vn,int part) {
    __shared__ long long sums[WS];
    const bool value=part==2 ? (blockIdx.x&1) : part==1;
    const int chunk=part==2 ? blockIdx.x/2 : blockIdx.x;
    const byte* input=value?v:k;
    const auto* sizes=value?vs:ks;
    byte* output=value?vo:ko;
    auto* outsize=value?vn:kn;
    const long long prefix=threadIdx.x<chunk ? sizes[threadIdx.x] : 0;
    const long long offset=block_sum_reduction(prefix,sums);
    const int length=sizes[chunk];
    auto* head=reinterpret_cast<long long*>(output);
    auto* chunk_sizes=reinterpret_cast<unsigned short*>(head+1);
    auto* data=reinterpret_cast<byte*>(chunk_sizes+Chunks);
    if (threadIdx.x==0) chunk_sizes[chunk]=length;
    s2g(data+offset,input+chunk*CS,length);
    if (threadIdx.x==0 && chunk==Chunks-1) {
        *head=Bytes;
        *outsize=(data-output)+offset+length;
        __threadfence_system();
    }
}
__global__ __launch_bounds__(TPB) void p0_compact_timed(
        const byte* k,const byte* v,const unsigned short* ks,const unsigned short* vs,
        byte* ko,byte* vo,long long* kn,long long* vn,int part,uint64_t* clocks) {
    const bool leader=threadIdx.x==0;
    const uint64_t begin=leader?wall_clock64():0;
    __shared__ long long sums[WS];
    const bool value=part==2 ? (blockIdx.x&1) : part==1;
    const int chunk=part==2 ? blockIdx.x/2 : blockIdx.x;
    const byte* input=value?v:k;
    const auto* sizes=value?vs:ks;
    byte* output=value?vo:ko;
    auto* outsize=value?vn:kn;
    const long long prefix=threadIdx.x<chunk ? sizes[threadIdx.x] : 0;
    const long long offset=block_sum_reduction(prefix,sums);
    const uint64_t ready=leader?wall_clock64():0;
    const int length=sizes[chunk];
    auto* head=reinterpret_cast<long long*>(output);
    auto* chunk_sizes=reinterpret_cast<unsigned short*>(head+1);
    auto* data=reinterpret_cast<byte*>(chunk_sizes+Chunks);
    if (threadIdx.x==0) chunk_sizes[chunk]=length;
    s2g(data+offset,input+chunk*CS,length);
    if (threadIdx.x==0 && chunk==Chunks-1) {
        *head=Bytes;
        *outsize=(data-output)+offset+length;
        __threadfence_system();
    }
    __syncthreads();
    if (leader) {
        auto* out=clocks+3*blockIdx.x;
        out[0]=begin;
        out[1]=ready;
        out[2]=wall_clock64();
    }
}
template<bool Fused, bool Both=false>
__global__ __launch_bounds__(TPB,2) void p0_encode_compact_aligned(
        const byte* symbols, byte* payload, unsigned short* sizes,
        const int64_t* tables, const int64_t* sections, const int64_t* maps,
        const int64_t* pages, const byte* v_symbols=nullptr, byte* v_payload=nullptr,
        unsigned short* v_sizes=nullptr) {
    alignas(16) __shared__ long long abuf[CS/8];
    __shared__ long long tbuf[(Fused ? CS : FX_TEMP_BYTES)/8];
    auto* a=reinterpret_cast<byte*>(abuf);
    auto* temp=reinterpret_cast<byte*>(tbuf);
    const int chunk=Both?blockIdx.x/2:blockIdx.x;
    if constexpr (Both) {
        if (blockIdx.x&1) {
            symbols=v_symbols;
            payload=v_payload;
            sizes=v_sizes;
        }
    }
    unsigned long long raw[4];
    if constexpr(Fused) {
        const int layer=chunk/16, base_token=(chunk%16)*16;
        make_value_symbols(tables+layer*11,sections,maps+layer*2,pages,temp,base_token);
        __syncthreads();
        fx_tupl8_load(reinterpret_cast<unsigned long long*>(temp),raw);
        __syncthreads();
    } else {
        const auto* from=reinterpret_cast<const uint4*>(symbols+chunk*CS)+2*threadIdx.x;
        const uint4 p=from[0], q=from[1];
        raw[0]=p.x|(static_cast<unsigned long long>(p.y)<<32);
        raw[1]=p.z|(static_cast<unsigned long long>(p.w)<<32);
        raw[2]=q.x|(static_cast<unsigned long long>(q.y)<<32);
        raw[3]=q.z|(static_cast<unsigned long long>(q.w)<<32);
    }
    p0_tupl_store_perm(a,raw);
    __syncthreads();
    int length=CS;
    const bool good=fx_bit8_rze2_encode(length,reinterpret_cast<const unsigned long long*>(a),a,temp);
    __syncthreads();
    if (!good || length>=CS) {
        length=CS;
        #pragma unroll
        for (int j=0;j<4;++j) abuf[4*threadIdx.x+j]=raw[j];
    }
    if (threadIdx.x==0) sizes[chunk]=length;
    __syncthreads();
    auto* dst=reinterpret_cast<uint4*>(payload+chunk*CS);
    const auto* src=reinterpret_cast<const uint4*>(a);
    for (int i=threadIdx.x;i<length/16;i+=TPB) dst[i]=src[i];
    const int tail=length&15;
    if (threadIdx.x<tail) {
        const int i=(length&~15)+threadIdx.x;
        payload[chunk*CS+i]=a[i];
    }
}


}

extern "C" int p0_stage_encode(const void* q,void* payload,void* sizes,
        const int64_t* tables,const int64_t* stats,const int64_t* maps,
        const int64_t* pages,int fuse,hipStream_t stream) {
    using namespace p0_chunk_stage;
    if (fuse)
        encode_chunks<true><<<Chunks,TPB,0,stream>>>(nullptr,(byte*)payload,
            (unsigned short*)sizes,tables,stats,maps,pages);
    else
        encode_chunks<false><<<Chunks,TPB,0,stream>>>((const byte*)q,(byte*)payload,
            (unsigned short*)sizes,tables,stats,maps,pages);
    return int(hipGetLastError());
}

extern "C" int p0_stage_compact(const void* k,const void* v,const void* ks,const void* vs,
        void* ko,void* vo,void* kh,void* vh,int part,hipStream_t stream) {
    using namespace p0_chunk_stage;
    const auto* kp=static_cast<LcGraphPlan*>(kh);
    const auto* vp=static_cast<LcGraphPlan*>(vh);
    if (part<0 || part>2 || kp->n!=Bytes || vp->n!=Bytes) return -1;
    compact_chunks<<<part==2?2*Chunks:Chunks,TPB,0,stream>>>((const byte*)k,(const byte*)v,
        (const unsigned short*)ks,(const unsigned short*)vs,(byte*)ko,(byte*)vo,
        kp->mapped,vp->mapped,part);
    return int(hipGetLastError());
}



namespace p0_chunk_stage {
constexpr int CompactThreads=256;
constexpr int ChunksPerBlock=CompactThreads/WS;

__device__ __forceinline__ void wave_copy(byte* out,const byte* in,int n,int lane) {
    const int head=min(n,int((4-(reinterpret_cast<uintptr_t>(out)&3))&3));
    if (lane<head) out[lane]=in[lane];
    const int words=(n-head)/4;
    const auto* src=reinterpret_cast<const uint32_t*>(in);
    auto* dst=reinterpret_cast<uint32_t*>(out+head);
    if (head==0) {
        for(int w=lane;w<words;w+=WS) dst[w]=src[w];
    } else {
        for(int w=lane;w<words;w+=WS)
            dst[w]=(src[w]>>(8*head)) | (src[w+1]<<(32-8*head));
    }
    const int tail=head+words*4;
    if (lane<n-tail) out[tail+lane]=in[tail+lane];
}

template<bool Scanned>
__global__ __launch_bounds__(CompactThreads) void compact_wave(
        const byte* k,const byte* v,const unsigned short* ks,const unsigned short* vs,
        byte* ko,byte* vo,long long* kn,long long* vn,const int* offsets) {
    const int lane=threadIdx.x%WS;
    const int item=blockIdx.x*ChunksPerBlock+threadIdx.x/WS;
    const bool value=item&1;
    const int chunk=item/2;
    const auto* sizes=value?vs:ks;
    const auto* input=value?v:k;
    auto* output=value?vo:ko;
    auto* outsize=value?vn:kn;
    auto* header=reinterpret_cast<long long*>(output);
    auto* chunk_sizes=reinterpret_cast<unsigned short*>(header+1);
    auto* data=reinterpret_cast<byte*>(chunk_sizes+Chunks);
    const int length=sizes[chunk];
    int offset=0;
    if constexpr(Scanned) {
        offset=offsets[(value?Chunks:0)+chunk];
    } else {
        #pragma unroll
        for(int i=lane;i<Chunks;i+=WS)
            offset += i<chunk ? sizes[i] : 0;
        #pragma unroll
        for(int d=WS/2;d;d/=2) offset+=__shfl_xor(offset,d);
        if (lane==0) {
            chunk_sizes[chunk]=length;
            if (chunk==Chunks-1) {
                *header=Bytes;
                *outsize=(data-output)+offset+length;
                __threadfence_system();
            }
        }
    }
    wave_copy(data+offset,input+chunk*CS,length,lane);
}

__global__ __launch_bounds__(TPB) void scan_chunks(
        const unsigned short* ks,const unsigned short* vs,
        byte* ko,byte* vo,long long* kn,long long* vn,int* offsets) {
    __shared__ int scratch[WS+1];
    const int tid=threadIdx.x;
    const bool value=blockIdx.x!=0;
    const auto* sizes=value?vs:ks;
    auto* output=value?vo:ko;
    auto* outsize=value?vn:kn;
    auto* header=reinterpret_cast<long long*>(output);
    auto* chunk_sizes=reinterpret_cast<unsigned short*>(header+1);
    auto* data=reinterpret_cast<byte*>(chunk_sizes+Chunks);
    const int length=tid<Chunks?sizes[tid]:0;
    const int inclusive=block_prefix_sum(length,scratch);
    if (tid<Chunks) {
        offsets[(value?Chunks:0)+tid]=inclusive-length;
        chunk_sizes[tid]=length;
    }
    if (tid==Chunks-1) {
        *header=Bytes;
        *outsize=(data-output)+inclusive;
        __threadfence_system();
    }
}
}

extern "C" int p0_stage_encode_both(const void* k,const void* v,void* kp,void* vp,
        void* ks,void* vs,hipStream_t stream) {
    using namespace p0_chunk_stage;
    encode_chunks<false,true><<<Chunks*2,TPB,0,stream>>>((const byte*)k,(byte*)kp,
        (unsigned short*)ks,nullptr,nullptr,nullptr,nullptr,(const byte*)v,(byte*)vp,
        (unsigned short*)vs);
    return int(hipGetLastError());
}

extern "C" int p0_stage_compact_both(const void* k,const void* v,const void* ks,const void* vs,
        void* ko,void* vo,void* kh,void* vh,void* offsets,int mode,hipStream_t stream) {
    using namespace p0_chunk_stage;
    const auto* kp=static_cast<LcGraphPlan*>(kh);
    const auto* vp=static_cast<LcGraphPlan*>(vh);
    if (kp->n!=Bytes || vp->n!=Bytes || mode<1 || mode>2) return -1;
    if (mode==2) {
        scan_chunks<<<2,TPB,0,stream>>>((const unsigned short*)ks,(const unsigned short*)vs,
            (byte*)ko,(byte*)vo,kp->mapped,vp->mapped,(int*)offsets);
        const auto rc=hipGetLastError();
        if (rc!=hipSuccess) return int(rc);
        compact_wave<true><<<2*Chunks/ChunksPerBlock,CompactThreads,0,stream>>>(
            (const byte*)k,(const byte*)v,(const unsigned short*)ks,(const unsigned short*)vs,
            (byte*)ko,(byte*)vo,kp->mapped,vp->mapped,(const int*)offsets);
    } else {
        compact_wave<false><<<2*Chunks/ChunksPerBlock,CompactThreads,0,stream>>>(
            (const byte*)k,(const byte*)v,(const unsigned short*)ks,(const unsigned short*)vs,
            (byte*)ko,(byte*)vo,kp->mapped,vp->mapped,nullptr);
    }
    return int(hipGetLastError());
}

namespace p0_chunk_stage {

template<int Vector,int Threads>
__device__ __forceinline__ void p0_compact_copy(byte* dst,const byte* src,int n) {
    static_assert(Vector==4||Vector==8||Vector==16);
    const int tid=threadIdx.x;
    const int lead=min(n,int((Vector-(reinterpret_cast<uintptr_t>(dst)&(Vector-1)))&(Vector-1)));
    if (tid<lead) dst[tid]=src[tid];
    const int count=(n-lead)/Vector;
    const auto* from=reinterpret_cast<const uint32_t*>(src)+lead/4;
    const int shift=8*(lead&3);
    if constexpr (Vector==4) {
        auto* to=reinterpret_cast<uint32_t*>(dst+lead);
        for (int i=tid;i<count;i+=Threads) {
            const uint32_t x=from[i];
            to[i]=shift?__funnelshift_r(x,from[i+1],shift):x;
        }
    } else if constexpr (Vector==8) {
        auto* to=reinterpret_cast<uint2*>(dst+lead);
        if (!lead) {
            const auto* aligned=reinterpret_cast<const uint2*>(src);
            for (int i=tid;i<count;i+=Threads) to[i]=aligned[i];
        } else {
            for (int i=tid;i<count;i+=Threads) {
                const auto* w=from+2*i;
                const uint32_t a=w[0],b=w[1];
                to[i]=shift?uint2{__funnelshift_r(a,b,shift),__funnelshift_r(b,w[2],shift)}
                           :uint2{a,b};
            }
        }
    } else {
        auto* to=reinterpret_cast<uint4*>(dst+lead);
        if (!lead) {
            const auto* aligned=reinterpret_cast<const uint4*>(src);
            for (int i=tid;i<count;i+=Threads) to[i]=aligned[i];
        } else {
            for (int i=tid;i<count;i+=Threads) {
                const auto* w=from+4*i;
                const uint32_t a=w[0],b=w[1],c=w[2],d=w[3];
                to[i]=shift?uint4{__funnelshift_r(a,b,shift),__funnelshift_r(b,c,shift),
                                 __funnelshift_r(c,d,shift),__funnelshift_r(d,w[4],shift)}
                           :uint4{a,b,c,d};
            }
        }
    }
    const int end=lead+count*Vector;
    if (tid<n-end) dst[end+tid]=src[end+tid];
}

template<int Threads,int Vector,bool Fence>
__global__ __launch_bounds__(Threads) void p0_compact_fast(
        const byte* k,const byte* v,const unsigned short* ks,const unsigned short* vs,
        byte* ko,byte* vo,long long* kn,long long* vn) {
    static_assert(Threads%WS==0);
    constexpr int Waves=Threads/WS;
    const int tid=threadIdx.x,lane=tid%WS;
    const bool value=blockIdx.x&1;
    const int chunk=blockIdx.x/2;
    const auto* sizes=value?vs:ks;
    const auto* input=value?v:k;
    auto* output=value?vo:ko;
    auto* outsize=value?vn:kn;
    const int length=sizes[chunk];
    int partial=0;
    #pragma unroll
    for (int i=tid;i<Chunks;i+=Threads)
        partial+=i<chunk?sizes[i]:0;
    #pragma unroll
    for (int step=WS/2;step;step/=2) partial+=__shfl_xor(partial,step,WS);
    int offset=partial;
    if constexpr (Waves>1) {
        __shared__ int wave_sums[Waves];
        if (lane==0) wave_sums[tid/WS]=partial;
        __syncthreads();
        offset=0;
        #pragma unroll
        for (int wave=0;wave<Waves;++wave) offset+=wave_sums[wave];
    }
    auto* head=reinterpret_cast<long long*>(output);
    auto* chunk_sizes=reinterpret_cast<unsigned short*>(head+1);
    auto* data=reinterpret_cast<byte*>(chunk_sizes+Chunks);
    if (tid==0) {
        chunk_sizes[chunk]=length;
        if (chunk==Chunks-1) {
            *head=Bytes;
            *outsize=(data-output)+offset+length;
            // Doorbell publication is on the same stream after all copies.
            if constexpr (Fence) __threadfence_system();
        }
    }
    p0_compact_copy<Vector,Threads>(data+offset,input+chunk*CS,length);
}

}

extern "C" int p0_encode_aligned_copy(const void* k,const void* v,void* kp,void* vp,
        void* ks,void* vs,hipStream_t stream) {
    using namespace p0_chunk_stage;
    p0_encode_compact_aligned<false,true><<<Chunks*2,TPB,0,stream>>>((const byte*)k,(byte*)kp,
        (unsigned short*)ks,nullptr,nullptr,nullptr,nullptr,(const byte*)v,(byte*)vp,
        (unsigned short*)vs);
    return int(hipGetLastError());
}

extern "C" int p0_compact_copy_launch(const void* k,const void* v,const void* ks,const void* vs,
        void* ko,void* vo,void* kh,void* vh,uint64_t* clocks,int mode,hipStream_t stream) {
    using namespace p0_chunk_stage;
    const auto* kp=static_cast<LcGraphPlan*>(kh);
    const auto* vp=static_cast<LcGraphPlan*>(vh);
    if (kp->n!=Bytes || vp->n!=Bytes) return -1;
    const auto* a=(const byte*)k;
    const auto* b=(const byte*)v;
    const auto* sa=(const unsigned short*)ks;
    const auto* sb=(const unsigned short*)vs;
    auto* oa=(byte*)ko;
    auto* ob=(byte*)vo;
    switch (mode) {
        case 0: p0_compact_timed<<<2*Chunks,TPB,0,stream>>>(
            a,b,sa,sb,oa,ob,kp->mapped,vp->mapped,2,clocks); break;
        case 8: compact_chunks<<<2*Chunks,TPB,0,stream>>>(
            a,b,sa,sb,oa,ob,kp->mapped,vp->mapped,2); break;
        case 1: p0_compact_fast<64,4,true><<<2*Chunks,64,0,stream>>>(
            a,b,sa,sb,oa,ob,kp->mapped,vp->mapped); break;
        case 2: p0_compact_fast<64,8,true><<<2*Chunks,64,0,stream>>>(
            a,b,sa,sb,oa,ob,kp->mapped,vp->mapped); break;
        case 3: p0_compact_fast<64,16,true><<<2*Chunks,64,0,stream>>>(
            a,b,sa,sb,oa,ob,kp->mapped,vp->mapped); break;
        case 4: p0_compact_fast<128,8,true><<<2*Chunks,128,0,stream>>>(
            a,b,sa,sb,oa,ob,kp->mapped,vp->mapped); break;
        case 5: p0_compact_fast<128,16,true><<<2*Chunks,128,0,stream>>>(
            a,b,sa,sb,oa,ob,kp->mapped,vp->mapped); break;
        case 6: p0_compact_fast<256,16,true><<<2*Chunks,256,0,stream>>>(
            a,b,sa,sb,oa,ob,kp->mapped,vp->mapped); break;
        case 7: p0_compact_fast<128,16,false><<<2*Chunks,128,0,stream>>>(
            a,b,sa,sb,oa,ob,kp->mapped,vp->mapped); break;
        case 9: p0_compact_fast<128,16,false><<<2*Chunks,128,0,stream>>>(
            a,b,sa,sb,oa,ob,kp->mapped,vp->mapped); break;
        case 10: p0_compact_fast<64,16,false><<<2*Chunks,64,0,stream>>>(
            a,b,sa,sb,oa,ob,kp->mapped,vp->mapped); break;
        default: return -1;
    }
    return int(hipGetLastError());
}
namespace p0_chunk_stage {

__global__ __launch_bounds__(TPB) void p0_reset_compact_status(
        const long long* control,int64_t* pages,int* status) {
    const int tid=threadIdx.x;
    if (tid<4) {
        const long long epoch=__hip_atomic_load(control+6,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM);
        if (epoch<1) __trap();
        pages[tid]=control[tid];
    }
    if (tid<2*Chunks) status[tid]=0;
}

// Each nonzero slot is either the encoded length (negative) or the inclusive
// prefix (positive). If a needed slot has not arrived, use fixed scratch.
// The scan never waits for another CTA, including on a shared device.
template<int Windows>
__device__ __forceinline__ int p0_compact_try_offset(int* status,int chunk) {
    const int lane=threadIdx.x%WS;
    int total=0;
    if (chunk==0) return total;
    #pragma unroll
    for (int w=0;w<Windows;++w) {
        const int index=chunk-1-w*WS-lane;
        const int x=index>=0?atomicRead(&status[index]):0;
        const uint64_t positive=__ballot(x>0);
        const int nearest=positive?__ffsll(static_cast<unsigned long long>(positive))-1:WS-1;
        const bool needed=index>=0 && lane<=nearest;
        if (__any(needed&&x==0)) return -1;
        int sum=needed ? (x>0?x:-x) : 0;
        #pragma unroll
        for (int d=WS/2;d;d/=2) sum+=__shfl_xor(sum,d,WS);
        total+=sum;
        if (positive || chunk<=(w+1)*WS) return total;
    }
    return -1;
}

template<int Windows>
__global__ __launch_bounds__(TPB,2) void p0_encode_try_direct(
        const byte* k,const byte* v,byte* kp,byte* vp,unsigned short* ks,unsigned short* vs,
        byte* ko,byte* vo,int* states) {
    alignas(16) __shared__ long long abuf[CS/8];
    __shared__ long long tbuf[FX_TEMP_BYTES/8];
    __shared__ int direct_offset;
    auto* a=reinterpret_cast<byte*>(abuf);
    auto* temp=reinterpret_cast<byte*>(tbuf);
    const bool value=blockIdx.x&1;
    const int chunk=blockIdx.x/2,tid=threadIdx.x;
    const auto* symbols=value?v:k;
    auto* payload=value?vp:kp;
    auto* sizes=value?vs:ks;
    auto* output=value?vo:ko;
    int* status=states+(value?Chunks:0);

    const auto* from=reinterpret_cast<const uint4*>(symbols+chunk*CS)+2*tid;
    const uint4 x=from[0], y=from[1];
    unsigned long long raw[4]={
        x.x|(static_cast<unsigned long long>(x.y)<<32),
        x.z|(static_cast<unsigned long long>(x.w)<<32),
        y.x|(static_cast<unsigned long long>(y.y)<<32),
        y.z|(static_cast<unsigned long long>(y.w)<<32),
    };
    p0_tupl_store_perm(a,raw);
    __syncthreads();
    int length=CS;
    const bool good=fx_bit8_rze2_encode(length,reinterpret_cast<const unsigned long long*>(a),a,temp);
    __syncthreads();
    if (!good || length>=CS) {
        length=CS;
        #pragma unroll
        for (int j=0;j<4;++j) abuf[4*tid+j]=raw[j];
    }
    if (tid==0) {
        sizes[chunk]=length;
        atomicWrite(&status[chunk],-length);
    }
    __syncthreads();
    if (tid<WS) {
        const int off=p0_compact_try_offset<Windows>(status,chunk);
        if (tid==0) {
            direct_offset=off;
            if (off>=0) atomicWrite(&status[chunk],off+length);
        }
    }
    __syncthreads();
    if (direct_offset>=0) {
        constexpr int HeaderBytes=sizeof(long long)+Chunks*sizeof(unsigned short);
        p0_compact_copy<16,TPB>(output+HeaderBytes+direct_offset,a,length);
    } else {
        auto* dst=reinterpret_cast<uint4*>(payload+chunk*CS);
        const auto* src=reinterpret_cast<const uint4*>(a);
        for (int i=tid;i<length/16;i+=TPB) dst[i]=src[i];
        if (tid<(length&15)) {
            const int i=(length&~15)+tid;
            payload[chunk*CS+i]=a[i];
        }
    }
}

template<int Threads>
__global__ __launch_bounds__(Threads) void p0_compact_pending(
        const byte* k,const byte* v,const unsigned short* ks,const unsigned short* vs,
        byte* ko,byte* vo,long long* kn,long long* vn,const int* states) {
    static_assert(Threads%WS==0);
    constexpr int Waves=Threads/WS;
    const int tid=threadIdx.x,lane=tid%WS;
    const bool value=blockIdx.x&1;
    const int chunk=blockIdx.x/2;
    const auto* sizes=value?vs:ks;
    const auto* input=value?v:k;
    auto* output=value?vo:ko;
    auto* outsize=value?vn:kn;
    const int length=sizes[chunk], state=states[(value?Chunks:0)+chunk];
    int offset=state-length;
    if (state<=0) {
        int partial=0;
        #pragma unroll
        for (int i=tid;i<Chunks;i+=Threads) partial+=i<chunk?sizes[i]:0;
        #pragma unroll
        for (int d=WS/2;d;d/=2) partial+=__shfl_xor(partial,d,WS);
        offset=partial;
        if constexpr (Waves>1) {
            __shared__ int wave_sums[Waves];
            if (lane==0) wave_sums[tid/WS]=partial;
            __syncthreads();
            offset=0;
            #pragma unroll
            for (int w=0;w<Waves;++w) offset+=wave_sums[w];
        }
    }
    auto* header=reinterpret_cast<long long*>(output);
    auto* length_out=reinterpret_cast<unsigned short*>(header+1);
    auto* data=reinterpret_cast<byte*>(length_out+Chunks);
    if (tid==0) {
        length_out[chunk]=length;
        if (chunk==Chunks-1) {
            *header=Bytes;
            *outsize=(data-output)+offset+length;
        }
    }
    if (state<=0) p0_compact_copy<16,Threads>(data+offset,input+chunk*CS,length);
}

}

extern "C" int p0_reset_status_launch(const long long* ctl,int64_t* pages,int* status,hipStream_t stream) {
    p0_chunk_stage::p0_reset_compact_status<<<1,TPB,0,stream>>>(ctl,pages,status);
    return int(hipGetLastError());
}
extern "C" int p0_encode_direct_launch(const void* k,const void* v,void* kp,void* vp,void* ks,void* vs,
    void* ko,void* vo,int* status,int windows,hipStream_t stream) {
    using namespace p0_chunk_stage;
    switch (windows) {
        case 1: p0_encode_try_direct<1><<<2*Chunks,TPB,0,stream>>>(
            (const byte*)k,(const byte*)v,(byte*)kp,(byte*)vp,(unsigned short*)ks,
            (unsigned short*)vs,(byte*)ko,(byte*)vo,status); break;
        case 2: p0_encode_try_direct<2><<<2*Chunks,TPB,0,stream>>>(
            (const byte*)k,(const byte*)v,(byte*)kp,(byte*)vp,(unsigned short*)ks,
            (unsigned short*)vs,(byte*)ko,(byte*)vo,status); break;
        case 4: p0_encode_try_direct<4><<<2*Chunks,TPB,0,stream>>>(
            (const byte*)k,(const byte*)v,(byte*)kp,(byte*)vp,(unsigned short*)ks,
            (unsigned short*)vs,(byte*)ko,(byte*)vo,status); break;
        default: return -1;
    }
    return int(hipGetLastError());
}
extern "C" int p0_compact_direct_launch(const void* k,const void* v,const void* ks,const void* vs,
    void* ko,void* vo,void* kh,void* vh,const int* status,int threads,hipStream_t stream) {
    using namespace p0_chunk_stage;
    const auto* kp=static_cast<LcGraphPlan*>(kh);
    const auto* vp=static_cast<LcGraphPlan*>(vh);
    if (kp->n!=Bytes || vp->n!=Bytes) return -1;
    const auto* a=(const byte*)k;
    const auto* b=(const byte*)v;
    const auto* sa=(const unsigned short*)ks;
    const auto* sb=(const unsigned short*)vs;
    auto* oa=(byte*)ko;
    auto* ob=(byte*)vo;
    if (!status) {
        p0_compact_fast<256,16,false><<<2*Chunks,256,0,stream>>>(a,b,sa,sb,oa,ob,kp->mapped,vp->mapped);
    } else if (threads==128) {
        p0_compact_pending<128><<<2*Chunks,128,0,stream>>>(a,b,sa,sb,oa,ob,kp->mapped,vp->mapped,status);
    } else if (threads==256) {
        p0_compact_pending<256><<<2*Chunks,256,0,stream>>>(a,b,sa,sb,oa,ob,kp->mapped,vp->mapped,status);
    } else return -1;
    return int(hipGetLastError());
}

namespace p0_chunk_stage {


template<bool Mbcnt>
__device__ __forceinline__ int p0_lc_count_before(uint64_t mask,int lane) {
    if constexpr (Mbcnt) {
        const unsigned lo=__builtin_amdgcn_mbcnt_lo(uint32_t(mask),0);
        return __builtin_amdgcn_mbcnt_hi(uint32_t(mask>>32),lo);
    }
    return __popcll(mask&((uint64_t{1}<<lane)-1));
}
template<bool Ballot,bool Mbcnt>
__device__ __forceinline__ bool p0_re_first(const byte* bitmap,byte* out,int& cap,byte* next,int* work) {
    const int tid=threadIdx.x, lane=tid%WS, wave=tid/WS;
    constexpr int Waves=TPB/WS;
    const int i=2*tid;
    const int a=bitmap[i], b=bitmap[i+1];
    const int prev=tid ? bitmap[i-1] : 0;
    const bool c0=a!=prev, c1=b!=a;
    const int count=int(c0)+int(c1);
    int exclusive, total;
    if constexpr (Ballot) {
        const uint64_t m0=__ballot(c0), m1=__ballot(c1);
        exclusive=p0_lc_count_before<Mbcnt>(m0,lane)+p0_lc_count_before<Mbcnt>(m1,lane);
        if (lane==0) work[wave]=__popcll(m0)+__popcll(m1);
        __syncthreads();
        total=0;
        #pragma unroll
        for (int w=0;w<Waves;++w) {
            const int n=work[w];
            if (w<wave) exclusive+=n;
            total+=n;
        }
    } else {
        const int incl=block_prefix_sum(count,work);
        if (tid==TPB-1) work[WS]=incl;
        __syncthreads();
        exclusive=incl-count;
        total=work[WS];
    }
    if (total>cap) return false;
    if (c0) out[exclusive]=static_cast<byte>(a);
    if (c1) out[exclusive+int(c0)]=static_cast<byte>(b);
    int packed=(int(c0)|(int(c1)<<1))<<(2*(lane&3));
    packed|=__shfl_xor(packed,1,WS);
    packed|=__shfl_xor(packed,2,WS);
    if ((tid&3)==0) next[tid/4]=static_cast<byte>(packed);
    cap=total;
    return true;
}

}

namespace p0_chunk_stage {
template<bool Mbcnt>
static __device__ inline int p0_re_tail_ballot(const byte* const bm2, byte* const out, int wpos, const int avail)
{
  const int lane = threadIdx.x % WS;

  // 第 2 级：每 lane 2 个元素
  const int e0 = 2 * lane;
  const int b0 = bm2[e0];
  const int b1 = bm2[e0 + 1];
  const int p0 = (lane == 0) ? 0 : bm2[e0 - 1];
  const int nr0 = (b0 != p0);
  const int nr1 = (b1 != b0);
  const uint64_t m0=__ballot(nr0), m1=__ballot(nr1);
  const int total2=__popcll(m0)+__popcll(m1);
  if (total2 > avail - wpos) return -1;
  int loc=wpos+p0_lc_count_before<Mbcnt>(m0,lane)+p0_lc_count_before<Mbcnt>(m1,lane);
  if (nr0) out[loc++] = (byte)b0;
  if (nr1) out[loc] = (byte)b1;
  wpos += total2;
  // 第 2 级的 bitmap：字节 b 覆盖元素 8b..8b+7，即 lane 4b..4b+3
  int v = (nr0 | (nr1 << 1)) << (2 * (lane & 3));
  v |= __shfl_xor(v, 1);
  v |= __shfl_xor(v, 2);

  // 第 3 级：输入为上面的 16 个 bitmap 字节，元素 l 在 lane 4l
  const int x = __shfl(v, 4 * (lane & 15)) & 0xFF;
  const int px = (lane == 0) ? 0 : (__shfl(v, 4 * ((lane - 1) & 15)) & 0xFF);
  const bool nr = (lane < 16) && (x != px);
  const int m3 = (int)(__ballot(nr) & 0xFFFFULL);
  const int total3 = __popc(m3);
  if (total3 > avail - wpos) return -1;
  if (nr) out[wpos + __popc(m3 & ((1 << lane) - 1))] = (byte)x;
  wpos += total3;

  // 末级 bitmap（2 字节）
  if (wpos >= avail - 2) return -1;
  if (lane < 2) out[wpos + lane] = (byte)(m3 >> (8 * lane));
  wpos += 2;
  return wpos;
}


template<int K>
__device__ __forceinline__ void p0_lc_perm_stage(unsigned int (&x)[4],int lane) {
    static_assert(K==8||K==16);
    constexpr uint32_t Lower=K==16 ? 0x03020706u : 0x03070105u;
    constexpr uint32_t Upper=K==16 ? 0x05040100u : 0x06020400u;
    const uint32_t select=(lane&K)?Upper:Lower;
    #pragma unroll
    for (int j=0;j<4;++j) x[j]=__builtin_amdgcn_perm(fx_xor_lane<K>(x[j]),x[j],select);
}
__device__ __forceinline__ void p0_lc_net_perm(unsigned long long& a0,unsigned long long& a1,int lane) {
    unsigned int x[4]={uint32_t(a1>>32),uint32_t(a0>>32),uint32_t(a1),uint32_t(a0)};
    p0_lc_perm_stage<16>(x,lane);
    p0_lc_perm_stage<8>(x,lane);
    fx_net_stage<4>(x,lane);
    fx_net_stage<2>(x,lane);
    fx_net_stage<1>(x,lane);
    a0=x[0]|(static_cast<unsigned long long>(x[1])<<32);
    a1=x[2]|(static_cast<unsigned long long>(x[3])<<32);
}

template<bool Dpp>
__device__ __forceinline__ int p0_lc_ze_exclusive(int count,int* work,int& total) {
    constexpr int Waves=TPB/WS;
    const int lane=threadIdx.x%WS,wave=threadIdx.x/WS;
    int inclusive=count;
    if constexpr (Dpp) {
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x111,0xf,0xf,false);
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x112,0xf,0xf,false);
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x114,0xf,0xf,false);
        inclusive+=__builtin_amdgcn_update_dpp(0,inclusive,0x118,0xf,0xf,false);
        const int group=lane/16;
        const int a=__shfl(inclusive,15,WS),b=__shfl(inclusive,31,WS),c=__shfl(inclusive,47,WS);
        inclusive+=(group>=1?a:0)+(group>=2?b:0)+(group>=3?c:0);
    } else {
        inclusive=fx_wave_scan(count);
    }
    if (lane==WS-1) work[wave]=inclusive;
    __syncthreads();
    int before=0;
    total=0;
    #pragma unroll
    for (int w=0;w<Waves;++w) {
        const int n=work[w];
        before+=w<wave?n:0;
        total+=n;
    }
    return inclusive+before-count;
}
template<int Flags>
static __device__ inline bool p0_lc_rze(int& csize, const unsigned long long (&raw)[4],
                                                        byte* const out, byte* const temp)
{
  const int tid = threadIdx.x;
  const int subwarp = tid / 32;
  const int sublane = tid % 32;
  const int extra = 0;
  const int avail = CS - 2 - extra;
  int* const temp_w = (int*)temp;
  byte* const bitmap = (byte*)&temp_w[WS + 1];
  int* const slot = (int*)((Flags&8) ? out : temp + FX_SLOT_OFF);
  unsigned short* const dataout = (unsigned short*)out;
  FX_HOOK_DECL

  // 1) 转置，每线程持有 4 个输出 64 位字
  unsigned long long v[4];
  int s[4];
#pragma unroll
  for (int it = 0; it < 2; it++) {
    const int i = subwarp * 64 + sublane + it * TPB * 2;
    unsigned long long a0 = raw[2 * it];
    unsigned long long a1 = raw[2 * it + 1];
    if constexpr (Flags&32) p0_lc_net_perm(a0,a1,sublane);
    else fx_bit8_net(a0,a1,sublane);
    const int k = i / 64;
    v[2 * it] = a0;
    s[2 * it] = fx_slot(k, sublane);
    v[2 * it + 1] = a1;
    s[2 * it + 1] = fx_slot(k, sublane + 32);
  }
  if constexpr (Flags&8) __syncthreads();
#pragma unroll
  for (int r = 0; r < 4; r++) slot[s[r]] = fx_nz4(v[r]);
  __syncthreads();
  FX_HOOK(0)

  // 2) 线程 t 负责 bitmap 字 t（words 16t..16t+15 = 64 位字 4t..4t+3），同 d_ZEencodebyteshort
  const int j = tid / 8;
  int sidx[4];
  int bmp = 0;
#pragma unroll
  for (int r = 0; r < 4; r++) {
    sidx[r] = fx_slot(4 * (tid % 8) + r, j);
    bmp |= slot[sidx[r]] << (4 * r);
  }
  ((unsigned short*)bitmap)[tid] = (unsigned short)bmp;
  const int cnt = __popc(bmp);
  int pos, zero_total=0;
  if constexpr (Flags&512) {
    pos=p0_lc_ze_exclusive<(Flags&1024)!=0>(cnt,temp_w,zero_total);
  } else {
    pos=block_prefix_sum(cnt,temp_w);
    if (tid==TPB-1) temp_w[WS]=pos;
    pos-=cnt;
  }
#pragma unroll
  for (int r = 0; r < 4; r++) slot[sidx[r]] = pos + __popc(bmp & ((1 << (4 * r)) - 1));
  __syncthreads();
  FX_HOOK(1)

  // With aliased scratch, finish every slot load before any output store.
  int offsets[4];
#pragma unroll
  for (int r=0;r<4;++r) offsets[r]=slot[s[r]];
  if constexpr (Flags&8) __syncthreads();
#pragma unroll
  for (int r = 0; r < 4; r++) {
    int p = offsets[r];
    if constexpr (Flags&256) {
      if (fx_nz4(v[r])==15) {
        if (!(p&3)) {
          *reinterpret_cast<unsigned long long*>(dataout+p)=v[r];
        } else if (!(p&1)) {
          auto* dst=reinterpret_cast<uint32_t*>(dataout+p);
          dst[0]=uint32_t(v[r]);
          dst[1]=uint32_t(v[r]>>32);
        } else {
          dataout[p]=static_cast<unsigned short>(v[r]);
          *reinterpret_cast<uint32_t*>(dataout+p+1)=uint32_t(v[r]>>16);
          dataout[p+3]=static_cast<unsigned short>(v[r]>>48);
        }
        continue;
      }
    }
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const unsigned short val = (unsigned short)(v[r] >> (16 * w));
      if (val != 0) dataout[p++] = val;
    }
  }
  FX_HOOK(2)
  int wpos = (Flags&512)?zero_total:temp_w[WS];

  // 4) 位图重复消除与长度字段（d_RZE<unsigned short> 中零消除之后的步骤）
  wpos *= sizeof(unsigned short);
  if (wpos >= avail) return false;
  if constexpr (!(Flags&2)) __syncthreads();
  FX_HOOK(3)

  // check if not all zeros
  if (wpos != 0) {
    // 第 1 级（1024 字节）：原实现
    int cnt = avail - wpos;
    if constexpr (Flags&2) {
      auto* re_work=reinterpret_cast<int*>(temp+FX_RED_OFF);
      if (!p0_re_first<(Flags&16)!=0,(Flags&64)!=0>(bitmap,out+wpos,cnt,bitmap+1024,re_work)) return false;
    } else {
      if (!d_REencode<byte, 2048 / sizeof(unsigned short), true>(&bitmap[0], 2048 / sizeof(unsigned short), &out[wpos], cnt, &bitmap[2048 / sizeof(unsigned short)], temp_w)) return false;
    }
    wpos += cnt;
    __syncthreads();
    FX_HOOK(4)

    // 第 2、3 级与末级 bitmap：单个 wave 完成，结果经 LDS 广播（省掉约 5 次全块同步）
    if (tid < WS) {
      int r;
      if constexpr (Flags&4)
        r=p0_re_tail_ballot<(Flags&64)!=0>(bitmap+1024,out,wpos,avail);
      else
        r=fx_re_tail_encode_wave(bitmap+1024,out,wpos,avail);
      if (tid == 0) temp_w[WS] = r;
    }
    __syncthreads();
    wpos = temp_w[WS];
    if (wpos < 0) return false;
    FX_HOOK(5)
  }
  FX_HOOK(6)

  // output old csize and update csize
  const int new_size = wpos + 2 + extra;
  if (tid == 0) {
    out[new_size - 2] = csize;  // bottom byte
    out[new_size - 1] = csize >> 8;  // second byte
  }
  csize = new_size;
  return true;
}

}
namespace p0_chunk_stage {

template<int Flags=1663, int PageSide=-1>
__global__ __launch_bounds__(TPB, 3) void qwen_encode_chunk(
        const byte* symbols, byte* payload, unsigned short* sizes) {
    alignas(16) __shared__ long long abuf[CS/8];
    __shared__ long long tbuf[((Flags&8)?FX_SLOT_OFF:FX_TEMP_BYTES)/8];
    auto* a=reinterpret_cast<byte*>(abuf);
    auto* temp=reinterpret_cast<byte*>(tbuf);
    static_assert(PageSide >= -1 && PageSide <= 1, "Invalid page side");
    // Keep the original LC arithmetic; select disjoint K/V chunks per page.
    const int chunk = PageSide < 0 ? int(blockIdx.x)
        : int(blockIdx.x) / 12 * 24 + PageSide * 12 + int(blockIdx.x) % 12;
    const int tid = threadIdx.x;
    const auto* from=reinterpret_cast<const uint4*>(symbols+chunk*CS)+2*tid;
    const uint4 p=from[0], q=from[1];
    const unsigned long long raw[4]={
        p.x|(static_cast<unsigned long long>(p.y)<<32),p.z|(static_cast<unsigned long long>(p.w)<<32),
        q.x|(static_cast<unsigned long long>(q.y)<<32),q.z|(static_cast<unsigned long long>(q.w)<<32),
    };
    p0_tupl_store_perm(a,raw);
    __syncthreads();
    int length=CS;
    bool good;
    if constexpr (Flags&126) {
        unsigned long long transformed[4];
        fx_bit8_load(reinterpret_cast<const unsigned long long*>(a),transformed);
        good=p0_lc_rze<Flags>(length,transformed,a,temp);
    } else {
        good=fx_bit8_rze2_encode(length,reinterpret_cast<const unsigned long long*>(a),a,temp);
    }
    __syncthreads();
    auto* dst=reinterpret_cast<uint4*>(payload+chunk*CS);
    if constexpr (Flags&1) {
        if (!good || length>=CS) {
            length=CS;
            dst[2*tid]=p;
            dst[2*tid+1]=q;
        }
    } else {
        if (!good || length>=CS) {
            length=CS;
            #pragma unroll
            for (int j=0;j<4;++j) abuf[4*tid+j]=raw[j];
        }
        __syncthreads();
    }
    if (tid==0) sizes[chunk]=length;
    if (!(Flags&1) || (good && length<CS)) {
        const auto* src=reinterpret_cast<const uint4*>(a);
        const int words=length/16;
        if constexpr (Flags&128) {
            if (tid<words) dst[tid]=src[tid];
            if (tid+TPB<words) dst[tid+TPB]=src[tid+TPB];
        } else {
            for (int i=tid;i<words;i+=TPB) dst[i]=src[i];
        }
        if (tid<(length&15)) {
            const int i=(length&~15)+tid;
            payload[chunk*CS+i]=a[i];
        }
    }
}

}
namespace qwen_frame {
constexpr int Threads = 256;
constexpr int PerThread = 16;
constexpr int MaxChunks = Threads * PerThread;

__global__ __launch_bounds__(Threads) void scan(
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
namespace qwen_frame {
__global__ __launch_bounds__(Threads) void compact(
        const byte* slots, const unsigned short* sizes, const int* offsets,
        byte* frame, int* used) {
    const int chunk = blockIdx.x;
    const int chunks = gridDim.x;
    const int header = 8 + 2 * chunks;
    const int length = sizes[chunk];
    const int offset = offsets[chunk];
    if (threadIdx.x == 0) {
        if (chunk == 0) *reinterpret_cast<int64_t*>(frame) = int64_t(chunks) * CS;
        reinterpret_cast<unsigned short*>(frame + 8)[chunk] = length;
        if (chunk == chunks - 1) *used = header + offset + length;
    }
    p0_chunk_stage::p0_compact_copy<16, Threads>(frame + header + offset, slots + chunk * CS, length);
}
}

extern "C" int qwen_lc_encode(
        const byte* symbols, int chunks, byte* frame, byte* slots,
        unsigned short* sizes, int* offsets, int* used, hipStream_t stream) {
    if (chunks <= 0 || chunks > qwen_frame::MaxChunks) return -1;
    p0_chunk_stage::qwen_encode_chunk<><<<chunks, TPB, 0, stream>>>(symbols, slots, sizes);
    qwen_frame::scan<<<1, qwen_frame::Threads, 0, stream>>>(sizes, offsets, chunks);
    qwen_frame::compact<<<chunks, qwen_frame::Threads, 0, stream>>>(slots, sizes, offsets, frame, used);
    return int(hipGetLastError());
}

namespace opt67 {
template<int N, bool Broadcast>
__global__ __launch_bounds__(N) void compact_inline(
 const byte* slots,const unsigned short* sizes,byte* frame,int* used,int chunks) {
 const int tid=threadIdx.x,lane=tid%64,chunk=blockIdx.x;
 __shared__ int prefix_shared;
 int prefix=0;
 if(!Broadcast || tid<64) {
  const auto* pairs=reinterpret_cast<const uint32_t*>(sizes);
  for(int i=lane;i<chunks/2;i+=64) {
   const uint32_t pair=pairs[i];
   prefix+=(2*i<chunk ? int(pair&65535u):0)+(2*i+1<chunk ? int(pair>>16):0);
  }
  if((chunks&1) && lane==0 && chunks-1<chunk)prefix+=sizes[chunks-1];
  #pragma unroll
  for(int step=32;step;step/=2)prefix+=__shfl_xor(prefix,step,64);
  if constexpr(Broadcast) if(tid==0)prefix_shared=prefix;
 }
 if constexpr(Broadcast){__syncthreads();prefix=prefix_shared;}
 const int header=8+2*chunks,length=sizes[chunk];
 if(tid==0) {
  if(chunk==0)*reinterpret_cast<int64_t*>(frame)=int64_t(chunks)*CS;
  reinterpret_cast<unsigned short*>(frame+8)[chunk]=length;
  if(chunk==chunks-1)*used=header+prefix+length;
 }
 p0_chunk_stage::p0_compact_copy<16,N>(frame+header+prefix,slots+chunk*CS,length);
}
}
extern "C" int qwen_lc_inline(
 const byte* symbols,int chunks,byte* frame,byte* slots,unsigned short* sizes,
 int* offsets,int* used,hipStream_t stream,int mode){
 if(chunks<=0 || chunks>4096)return -1;
 p0_chunk_stage::qwen_encode_chunk<><<<chunks,TPB,0,stream>>>(symbols,slots,sizes);
 if(mode==0)opt67::compact_inline<256,false><<<chunks,256,0,stream>>>(slots,sizes,frame,used,chunks);
 else if(mode==1)opt67::compact_inline<128,false><<<chunks,128,0,stream>>>(slots,sizes,frame,used,chunks);
 else if(mode==2)opt67::compact_inline<256,true><<<chunks,256,0,stream>>>(slots,sizes,frame,used,chunks);
 else return -2;
 return int(hipGetLastError());
}

extern "C" int qwen_lc_tuned(
 const byte* symbols,int chunks,byte* frame,byte* slots,unsigned short* sizes,
 int* offsets,int* used,hipStream_t stream,int flags){
 if(chunks<=0 || chunks>4096)return -1;
 if(flags==1791)p0_chunk_stage::qwen_encode_chunk<1791><<<chunks,TPB,0,stream>>>(symbols,slots,sizes);
 else if(flags==1919)p0_chunk_stage::qwen_encode_chunk<1919><<<chunks,TPB,0,stream>>>(symbols,slots,sizes);
 else if(flags==2047)p0_chunk_stage::qwen_encode_chunk<2047><<<chunks,TPB,0,stream>>>(symbols,slots,sizes);
 else if(flags==1663)p0_chunk_stage::qwen_encode_chunk<1663><<<chunks,TPB,0,stream>>>(symbols,slots,sizes);
 else return -2;
 opt67::compact_inline<128,false><<<chunks,128,0,stream>>>(slots,sizes,frame,used,chunks);
 return int(hipGetLastError());
}
