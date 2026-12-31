#include "cpu_simd_codec.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#include <unistd.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define KVS_X86_SIMD 1
#include <immintrin.h>
#define KVS_TARGET_AVX2 __attribute__((target("avx2,f16c")))
#define KVS_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,f16c")))
#else
#define KVS_X86_SIMD 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define KVS_ARM_NEON 1
#include <arm_neon.h>
#else
#define KVS_ARM_NEON 0
#endif

namespace {

constexpr uint32_t kGroupSize = 64;
constexpr uint64_t kMetaBytes = 13;  // scale(fp32), q_min(fp32), outlier(fp32), idx(u8)
constexpr uint64_t kMinParallelGroups = 128;
constexpr uint32_t kFrameHeaderBytes = 64;

constexpr uint8_t kFlagCrc32Present = 0x01;
constexpr uint8_t kFlagRawPassthrough = 0x02;
constexpr uint8_t kFlagAsymOutlier = 0x08;
constexpr uint8_t kFlagAxisTransposed = 0x20;
constexpr uint8_t kFlagKResidual = 0x40;  // Only when not transposed.
constexpr uint16_t kExtendedVersion = 2;

enum IsaCode : int {
    kIsaScalar = 0,
    kIsaNeon = 1,
    kIsaAvx2 = 2,
    kIsaAvx512 = 5,
};

inline uint64_t GroupCount(uint64_t n) {
    return n == 0 ? 0 : (n - 1) / kGroupSize + 1;
}

inline uint64_t PackedBytes(uint64_t n) {
    return n == 0 ? 0 : (n - 1) / 2 + 1;
}

inline uint64_t PayloadBytes(uint64_t n) {
    return PackedBytes(n) + GroupCount(n) * kMetaBytes;
}

inline uint64_t StridedPayloadBytes(uint64_t total_channels, uint64_t seq_len) {
    return (total_channels == 0 || seq_len == 0) ? 0 : total_channels * PayloadBytes(seq_len);
}

inline size_t ElemBytes(int dtype_code) {
    return dtype_code == 2 ? 4 : 2;
}

inline void StoreLe16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
}

inline void StoreLe32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xffu);
}

inline void StoreLe64(uint8_t* p, uint64_t v) {
    StoreLe32(p, static_cast<uint32_t>(v & 0xffffffffull));
    StoreLe32(p + 4, static_cast<uint32_t>(v >> 32));
}

inline uint16_t LoadLe16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t LoadLe32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t LoadLe64(const uint8_t* p) {
    return static_cast<uint64_t>(LoadLe32(p)) | (static_cast<uint64_t>(LoadLe32(p + 4)) << 32);
}

inline float Fp16ToFp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t f_bits = 0;
    if (exp == 0) {
        if (mant != 0) {
            exp = 113u;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            f_bits = sign | (exp << 23) | ((mant & 0x03ffu) << 13);
        } else {
            f_bits = sign;
        }
    } else if (exp == 31) {
        f_bits = sign | (mant == 0 ? 0x7f800000u : (0x7fc00000u | (mant << 13)));
    } else {
        f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, 4);
    return out;
}

inline uint16_t Fp32ToFp16(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp == 255u) {
        return mant == 0 ? static_cast<uint16_t>(sign | 0x7c00u)
                         : static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13));
    }
    if (exp > 142u) return static_cast<uint16_t>(sign | 0x7c00u);
    if (exp < 102u) return sign;
    if (exp < 113u) {
        const uint32_t sig = 0x800000u | mant;
        const int rshift = static_cast<int>(126u - exp);
        const uint32_t round_bit = 1u << (rshift - 1);
        const uint32_t rem = sig & ((1u << rshift) - 1u);
        uint32_t q = sig >> rshift;
        if (rem > round_bit || (rem == round_bit && (q & 1u) != 0)) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    uint32_t biased = ((exp - 112u) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (biased & 1u) != 0)) ++biased;
    return biased >= 0x7c00u ? static_cast<uint16_t>(sign | 0x7c00u)
                             : static_cast<uint16_t>(sign | biased);
}

inline float ReadElem(const uint8_t* p, uint64_t idx, int dtype) {
    float v = 0.0f;
    if (dtype == 1) {  // bf16
        uint16_t h = 0;
        std::memcpy(&h, p + 2 * idx, 2);
        uint32_t bits = static_cast<uint32_t>(h) << 16;
        std::memcpy(&v, &bits, 4);
    } else if (dtype == 3) {  // fp16
        uint16_t h = 0;
        std::memcpy(&h, p + 2 * idx, 2);
        v = Fp16ToFp32(h);
    } else {  // fp32
        std::memcpy(&v, p + 4 * idx, 4);
    }
    return v;
}

inline void WriteElem(uint8_t* p, uint64_t idx, int dtype, float v) {
    if (dtype == 1) {  // bf16 round-to-nearest-even
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        uint16_t h = (bits & 0x7f800000u) == 0x7f800000u
                         ? static_cast<uint16_t>(bits >> 16)
                         : static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        std::memcpy(p + 2 * idx, &h, 2);
    } else if (dtype == 3) {
        uint16_t h = Fp32ToFp16(v);
        std::memcpy(p + 2 * idx, &h, 2);
    } else {
        std::memcpy(p + 4 * idx, &v, 4);
    }
}

inline void WriteMeta(uint8_t* meta, float scale, float q_min, float out_val, int out_idx) {
    std::memcpy(meta, &scale, 4);
    std::memcpy(meta + 4, &q_min, 4);
    std::memcpy(meta + 8, &out_val, 4);
    meta[12] = static_cast<uint8_t>(out_idx);
}

inline int ClampUInt4(float x, float q_min, float inv_scale, bool use_double, double d_inv) {
    float s = use_double
                  ? static_cast<float>((static_cast<double>(x) - static_cast<double>(q_min)) * d_inv)
                  : (x - q_min) * inv_scale;
    s = std::min(15.0f, std::max(0.0f, s));
    return static_cast<int>(std::nearbyint(s));
}

void EncodeSingleGroupScalar(const uint8_t* group_src, uint8_t* out, uint8_t* meta, int n, int dtype) {
    float vals[kGroupSize]{};
    for (int i = 0; i < n; ++i) {
        vals[i] = ReadElem(group_src, static_cast<uint64_t>(i), dtype);
        if (!std::isfinite(vals[i])) {
            std::memset(meta, 0, kMetaBytes);
            std::memset(out, 0, static_cast<size_t>((n + 1) / 2));
            return;
        }
    }
    if (n == 1) {
        float q0 = vals[0] == 0.0f ? 0.0f : vals[0];
        WriteMeta(meta, 0.0f, q0, vals[0], 0);
        out[0] = 0;
        return;
    }
    float lo = vals[0], hi = vals[0];
    for (int i = 1; i < n; ++i) {
        lo = std::min(lo, vals[i]);
        hi = std::max(hi, vals[i]);
    }
    int cnt_lo = 0, cnt_hi = 0, first_lo = -1, first_hi = -1;
    float lo2 = std::numeric_limits<float>::infinity();
    float hi2 = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i) {
        const float v = vals[i];
        if (v == lo) {
            if (first_lo < 0) first_lo = i;
            ++cnt_lo;
        } else {
            lo2 = std::min(lo2, v);
        }
        if (v == hi) {
            if (first_hi < 0) first_hi = i;
            ++cnt_hi;
        } else {
            hi2 = std::max(hi2, v);
        }
    }
    const float cand_lo = cnt_lo == 1 ? lo2 : lo;
    const float cand_hi = cnt_hi == 1 ? hi2 : hi;
    const bool drop_lo = (static_cast<double>(hi) - cand_lo) < (static_cast<double>(cand_hi) - lo);
    const int out_idx = drop_lo ? first_lo : first_hi;
    float q_min = drop_lo ? cand_lo : lo;
    const float q_max = drop_lo ? hi : cand_hi;
    if (q_min == 0.0f) q_min = 0.0f;

    const double dspan = static_cast<double>(q_max) - static_cast<double>(q_min);
    const float scale = dspan > 0.0 ? static_cast<float>(dspan / 15.0) : 0.0f;
    const double d_inv = dspan > 0.0 ? (15.0 / dspan) : 0.0;
    const float inv_scale = static_cast<float>(d_inv);
    if (!std::isfinite(scale) || !std::isfinite(inv_scale)) {
        std::memset(meta, 0, kMetaBytes);
        std::memset(out, 0, static_cast<size_t>((n + 1) / 2));
        return;
    }
    WriteMeta(meta, scale, q_min, vals[out_idx], out_idx);
    if (inv_scale == 0.0f) {
        std::memset(out, 0, static_cast<size_t>((n + 1) / 2));
        return;
    }
    const bool use_double = !std::isfinite(q_max - q_min);
    const int pairs = n / 2;
    for (int k = 0; k < pairs; ++k) {
        const int a = ClampUInt4(vals[2 * k], q_min, inv_scale, use_double, d_inv);
        const int b = ClampUInt4(vals[2 * k + 1], q_min, inv_scale, use_double, d_inv);
        out[k] = static_cast<uint8_t>((a & 15) | ((b & 15) << 4));
    }
    if (n & 1) {
        const int a = ClampUInt4(vals[n - 1], q_min, inv_scale, use_double, d_inv);
        out[pairs] = static_cast<uint8_t>(a & 15);
    }
}

bool DecodeSingleGroupScalar(const uint8_t* in, const uint8_t* meta, uint8_t* group_dst, int n, int dtype) {
    float scale = 0.0f, q_min = 0.0f, out_val = 0.0f;
    std::memcpy(&scale, meta, 4);
    std::memcpy(&q_min, meta + 4, 4);
    std::memcpy(&out_val, meta + 8, 4);
    const int out_idx = meta[12];
    if (!std::isfinite(scale) || scale < 0.0f || !std::isfinite(q_min) || !std::isfinite(out_val) || out_idx >= n) {
        return false;
    }
    const int pairs = n / 2;
    for (int k = 0; k < pairs; ++k) {
        const uint8_t bv = in[k];
        WriteElem(group_dst, static_cast<uint64_t>(2 * k), dtype, static_cast<float>(bv & 15) * scale + q_min);
        WriteElem(group_dst, static_cast<uint64_t>(2 * k + 1), dtype, static_cast<float>(bv >> 4) * scale + q_min);
    }
    if (n & 1) {
        WriteElem(group_dst, static_cast<uint64_t>(n - 1), dtype, static_cast<float>(in[pairs] & 15) * scale + q_min);
    }
    WriteElem(group_dst, static_cast<uint64_t>(out_idx), dtype, out_val);
    return true;
}

#if KVS_ARM_NEON
inline float32x4_t Load4Neon(const uint8_t* p, uint64_t idx, int dtype) {
    if (dtype == 1) {
        uint16x4_t h = vld1_u16(reinterpret_cast<const uint16_t*>(p + 2 * idx));
        uint32x4_t u = vshll_n_u16(h, 16);
        return vreinterpretq_f32_u32(u);
    }
    if (dtype == 3) {
        float16x4_t h = vld1_f16(reinterpret_cast<const __fp16*>(p + 2 * idx));
        return vcvt_f32_f16(h);
    }
    return vld1q_f32(reinterpret_cast<const float*>(p + 4 * idx));
}

inline void Store4Neon(uint8_t* p, uint64_t idx, int dtype, float32x4_t v) {
    if (dtype == 2) {
        vst1q_f32(reinterpret_cast<float*>(p + 4 * idx), v);
        return;
    }
    if (dtype == 3) {
        float16x4_t h = vcvt_f16_f32(v);
        vst1_f16(reinterpret_cast<__fp16*>(p + 2 * idx), h);
        return;
    }
    uint32x4_t b = vreinterpretq_u32_f32(v);
    uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    uint32x4_t is_spec = vceqq_u32(vandq_u32(b, exp_mask), exp_mask);
    uint32x4_t lsb = vandq_u32(vshrq_n_u32(b, 16), vdupq_n_u32(1u));
    uint32x4_t rounded = vaddq_u32(b, vaddq_u32(vdupq_n_u32(0x7fffu), lsb));
    uint32x4_t chosen = vbslq_u32(is_spec, b, rounded);
    uint16x4_t out = vshrn_n_u32(chosen, 16);
    vst1_u16(reinterpret_cast<uint16_t*>(p + 2 * idx), out);
}

bool EncodeSingleGroupNeon(const uint8_t* group_src, uint8_t* out, uint8_t* meta, int dtype) {
    float32x4_t x[16];
    uint32x4_t abs_mask = vdupq_n_u32(0x7fffffffu);
    uint32x4_t abs_max = vdupq_n_u32(0);
    for (int i = 0; i < 16; ++i) {
        x[i] = Load4Neon(group_src, static_cast<uint64_t>(4 * i), dtype);
        abs_max = vmaxq_u32(abs_max, vandq_u32(vreinterpretq_u32_f32(x[i]), abs_mask));
    }
    if (vmaxvq_u32(abs_max) >= 0x7f800000u) {
        std::memset(meta, 0, kMetaBytes);
        std::memset(out, 0, 32);
        return true;
    }

    float vals[64];
    float32x4_t min_v = x[0], max_v = x[0];
    vst1q_f32(vals, x[0]);
    for (int i = 1; i < 16; ++i) {
        min_v = vminq_f32(min_v, x[i]);
        max_v = vmaxq_f32(max_v, x[i]);
        vst1q_f32(vals + 4 * i, x[i]);
    }
    const float lo = vminvq_f32(min_v);
    const float hi = vmaxvq_f32(max_v);

    int cnt_lo = 0, cnt_hi = 0, first_lo = -1, first_hi = -1;
    float lo2 = std::numeric_limits<float>::infinity();
    float hi2 = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < 64; ++i) {
        const float v = vals[i];
        if (v == lo) {
            if (first_lo < 0) first_lo = i;
            ++cnt_lo;
        } else {
            lo2 = std::min(lo2, v);
        }
        if (v == hi) {
            if (first_hi < 0) first_hi = i;
            ++cnt_hi;
        } else {
            hi2 = std::max(hi2, v);
        }
    }
    const float cand_lo = cnt_lo == 1 ? lo2 : lo;
    const float cand_hi = cnt_hi == 1 ? hi2 : hi;
    const bool drop_lo = (static_cast<double>(hi) - cand_lo) < (static_cast<double>(cand_hi) - lo);
    const int out_idx = drop_lo ? first_lo : first_hi;
    float q_min = drop_lo ? cand_lo : lo;
    const float q_max = drop_lo ? hi : cand_hi;
    if (q_min == 0.0f) q_min = 0.0f;

    const double dspan = static_cast<double>(q_max) - static_cast<double>(q_min);
    if (dspan > 0.0 && !std::isfinite(q_max - q_min)) return false;

    const float scale = dspan > 0.0 ? static_cast<float>(dspan / 15.0) : 0.0f;
    const float inv_scale = dspan > 0.0 ? static_cast<float>(15.0 / dspan) : 0.0f;
    if (!std::isfinite(scale) || !std::isfinite(inv_scale)) {
        std::memset(meta, 0, kMetaBytes);
        std::memset(out, 0, 32);
        return true;
    }
    WriteMeta(meta, scale, q_min, vals[out_idx], out_idx);
    if (inv_scale == 0.0f) {
        std::memset(out, 0, 32);
        return true;
    }

    const float32x4_t vmin = vdupq_n_f32(q_min);
    const float32x4_t vinv = vdupq_n_f32(inv_scale);
    const float32x4_t v0 = vdupq_n_f32(0.0f), v15 = vdupq_n_f32(15.0f);
    for (int i = 0; i < 16; i += 2) {
        float32x4_t s0 = vmulq_f32(vsubq_f32(x[i], vmin), vinv);
        float32x4_t s1 = vmulq_f32(vsubq_f32(x[i + 1], vmin), vinv);
        s0 = vminq_f32(vmaxq_f32(s0, v0), v15);
        s1 = vminq_f32(vmaxq_f32(s1, v0), v15);
        uint32x4_t q0 = vcvtnq_u32_f32(s0);
        uint32x4_t q1 = vcvtnq_u32_f32(s1);
        uint16x8_t q16 = vcombine_u16(vmovn_u32(q0), vmovn_u32(q1));
        uint8x8_t q8 = vmovn_u16(q16);
        uint8_t nibbles[8];
        vst1_u8(nibbles, q8);
        for (int k = 0; k < 4; ++k) {
            out[i * 2 + k] = static_cast<uint8_t>((nibbles[2 * k] & 15) | ((nibbles[2 * k + 1] & 15) << 4));
        }
    }
    return true;
}

bool DecodeSingleGroupNeon(const uint8_t* in, const uint8_t* meta, uint8_t* group_dst, int dtype) {
    float scale = 0.0f, q_min = 0.0f, out_val = 0.0f;
    std::memcpy(&scale, meta, 4);
    std::memcpy(&q_min, meta + 4, 4);
    std::memcpy(&out_val, meta + 8, 4);
    const int out_idx = meta[12];
    if (!std::isfinite(scale) || scale < 0.0f || !std::isfinite(q_min) || !std::isfinite(out_val) || out_idx >= 64) {
        return false;
    }

    const float32x4_t vscale = vdupq_n_f32(scale);
    const float32x4_t vmin = vdupq_n_f32(q_min);
    const uint8x16_t mask = vdupq_n_u8(0x0f);
    for (int half = 0; half < 2; ++half) {
        uint8x16_t raw = vld1q_u8(in + half * 16);
        uint8x16_t lo = vandq_u8(raw, mask);
        uint8x16_t hi = vshrq_n_u8(raw, 4);
        uint8x16x2_t zipped = vzipq_u8(lo, hi);
        for (int part = 0; part < 2; ++part) {
            uint8x16_t vec16 = zipped.val[part];
            uint16x8_t u16_lo = vmovl_u8(vget_low_u8(vec16));
            uint16x8_t u16_hi = vmovl_u8(vget_high_u8(vec16));
            float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo)));
            float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_lo)));
            float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi)));
            float32x4_t f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_hi)));
            uint64_t off = static_cast<uint64_t>(half * 32 + part * 16);
            Store4Neon(group_dst, off + 0, dtype, vaddq_f32(vmulq_f32(f0, vscale), vmin));
            Store4Neon(group_dst, off + 4, dtype, vaddq_f32(vmulq_f32(f1, vscale), vmin));
            Store4Neon(group_dst, off + 8, dtype, vaddq_f32(vmulq_f32(f2, vscale), vmin));
            Store4Neon(group_dst, off + 12, dtype, vaddq_f32(vmulq_f32(f3, vscale), vmin));
        }
    }
    WriteElem(group_dst, static_cast<uint64_t>(out_idx), dtype, out_val);
    return true;
}
#endif  // KVS_ARM_NEON

#if KVS_X86_SIMD
KVS_TARGET_AVX2 inline __m256 Load8Avx2(const uint8_t* p, uint64_t idx, int dtype) {
    if (dtype == 1) {
        return _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 * idx))), 16));
    }
    if (dtype == 3) {
        return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 * idx)));
    }
    return _mm256_loadu_ps(reinterpret_cast<const float*>(p + 4 * idx));
}

KVS_TARGET_AVX2 inline void Store8Avx2(uint8_t* p, uint64_t idx, int dtype, __m256 v) {
    if (dtype == 2) {
        _mm256_storeu_ps(reinterpret_cast<float*>(p + 4 * idx), v);
        return;
    }
    if (dtype == 3) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 2 * idx),
                         _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        return;
    }
    const __m256i b = _mm256_castps_si256(v);
    const __m256i special = _mm256_cmpeq_epi32(
        _mm256_and_si256(b, _mm256_set1_epi32(0x7f800000)), _mm256_set1_epi32(0x7f800000));
    __m256i r = _mm256_add_epi32(
        b, _mm256_add_epi32(_mm256_set1_epi32(0x7fff),
                            _mm256_and_si256(_mm256_srli_epi32(b, 16), _mm256_set1_epi32(1))));
    r = _mm256_srli_epi32(_mm256_blendv_epi8(r, b, special), 16);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p + 2 * idx),
                     _mm_packus_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1)));
}

KVS_TARGET_AVX2 bool EncodeSingleGroupAvx2(const uint8_t* group_src, uint8_t* out, uint8_t* meta, int dtype) {
    __m256 x[8];
    const __m256i abs_mask = _mm256_set1_epi32(0x7fffffff);
    const __m256i inf_bits = _mm256_set1_epi32(0x7f800000);
    __m256i non_finite = _mm256_setzero_si256();
    for (int i = 0; i < 8; ++i) {
        x[i] = Load8Avx2(group_src, static_cast<uint64_t>(8 * i), dtype);
        __m256i ab = _mm256_and_si256(_mm256_castps_si256(x[i]), abs_mask);
        non_finite = _mm256_or_si256(non_finite, _mm256_cmpgt_epi32(ab, _mm256_sub_epi32(inf_bits, _mm256_set1_epi32(1))));
    }
    if (!_mm256_testz_si256(non_finite, non_finite)) {
        std::memset(meta, 0, kMetaBytes);
        std::memset(out, 0, 32);
        return true;
    }

    alignas(32) float vals[64];
    __m256 min_v = x[0], max_v = x[0];
    _mm256_store_ps(vals, x[0]);
    for (int i = 1; i < 8; ++i) {
        min_v = _mm256_min_ps(min_v, x[i]);
        max_v = _mm256_max_ps(max_v, x[i]);
        _mm256_store_ps(vals + 8 * i, x[i]);
    }
    alignas(32) float min_arr[8], max_arr[8];
    _mm256_store_ps(min_arr, min_v);
    _mm256_store_ps(max_arr, max_v);
    float lo = min_arr[0], hi = max_arr[0];
    for (int k = 1; k < 8; ++k) {
        lo = std::min(lo, min_arr[k]);
        hi = std::max(hi, max_arr[k]);
    }

    int cnt_lo = 0, cnt_hi = 0, first_lo = -1, first_hi = -1;
    float lo2 = std::numeric_limits<float>::infinity();
    float hi2 = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < 64; ++i) {
        const float v = vals[i];
        if (v == lo) {
            if (first_lo < 0) first_lo = i;
            ++cnt_lo;
        } else {
            lo2 = std::min(lo2, v);
        }
        if (v == hi) {
            if (first_hi < 0) first_hi = i;
            ++cnt_hi;
        } else {
            hi2 = std::max(hi2, v);
        }
    }
    const float cand_lo = cnt_lo == 1 ? lo2 : lo;
    const float cand_hi = cnt_hi == 1 ? hi2 : hi;
    const bool drop_lo = (static_cast<double>(hi) - cand_lo) < (static_cast<double>(cand_hi) - lo);
    const int out_idx = drop_lo ? first_lo : first_hi;
    float q_min = drop_lo ? cand_lo : lo;
    const float q_max = drop_lo ? hi : cand_hi;
    if (q_min == 0.0f) q_min = 0.0f;

    const double dspan = static_cast<double>(q_max) - static_cast<double>(q_min);
    if (dspan > 0.0 && !std::isfinite(q_max - q_min)) return false;

    const float scale = dspan > 0.0 ? static_cast<float>(dspan / 15.0) : 0.0f;
    const float inv_scale = dspan > 0.0 ? static_cast<float>(15.0 / dspan) : 0.0f;
    if (!std::isfinite(scale) || !std::isfinite(inv_scale)) {
        std::memset(meta, 0, kMetaBytes);
        std::memset(out, 0, 32);
        return true;
    }
    WriteMeta(meta, scale, q_min, vals[out_idx], out_idx);
    if (inv_scale == 0.0f) {
        std::memset(out, 0, 32);
        return true;
    }

    const __m256 vmin = _mm256_set1_ps(q_min);
    const __m256 vinv = _mm256_set1_ps(inv_scale);
    const __m256 v0 = _mm256_setzero_ps(), v15 = _mm256_set1_ps(15.0f);
    for (int i = 0; i < 8; ++i) {
        __m256 s = _mm256_mul_ps(_mm256_sub_ps(x[i], vmin), vinv);
        s = _mm256_min_ps(_mm256_max_ps(s, v0), v15);
        s = _mm256_round_ps(s, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256i qi = _mm256_cvtps_epi32(s);
        alignas(32) int32_t qbuf[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(qbuf), qi);
        for (int k = 0; k < 4; ++k) {
            out[i * 4 + k] = static_cast<uint8_t>((qbuf[2 * k] & 15) | ((qbuf[2 * k + 1] & 15) << 4));
        }
    }
    return true;
}

template <bool Refine = false>
KVS_TARGET_AVX512 bool EncodeSingleGroupAvx512(const uint8_t* group_src, uint8_t* out,
                                                uint8_t* meta, int dtype, uint8_t* plane = nullptr) {
    if constexpr (Refine) std::memset(plane, 0, 8);
    __m512 x[4];
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512i max_fin = _mm512_set1_epi32(0x7f7fffff);
    __mmask16 bad_mask = 0;
    for (int i = 0; i < 4; ++i) {
        if (dtype == 1) {
            __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(group_src + 2 * (16 * i)));
            x[i] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
        } else if (dtype == 3) {
            __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(group_src + 2 * (16 * i)));
            x[i] = _mm512_cvtph_ps(h);
        } else {
            x[i] = _mm512_loadu_ps(reinterpret_cast<const float*>(group_src + 4 * (16 * i)));
        }
        __m512i ab = _mm512_and_si512(_mm512_castps_si512(x[i]), abs_mask);
        bad_mask |= _mm512_cmpgt_epi32_mask(ab, max_fin);
    }
    if (bad_mask != 0) {
        std::memset(meta, 0, kMetaBytes);
        std::memset(out, 0, 32);
        return true;
    }

    alignas(64) float vals[64];
    __m512 min_v = x[0], max_v = x[0];
    _mm512_store_ps(vals, x[0]);
    for (int i = 1; i < 4; ++i) {
        min_v = _mm512_min_ps(min_v, x[i]);
        max_v = _mm512_max_ps(max_v, x[i]);
        _mm512_store_ps(vals + 16 * i, x[i]);
    }
    const float lo = _mm512_reduce_min_ps(min_v);
    const float hi = _mm512_reduce_max_ps(max_v);

    int cnt_lo = 0, cnt_hi = 0, first_lo = -1, first_hi = -1;
    float lo2 = std::numeric_limits<float>::infinity();
    float hi2 = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < 64; ++i) {
        const float v = vals[i];
        if (v == lo) {
            if (first_lo < 0) first_lo = i;
            ++cnt_lo;
        } else {
            lo2 = std::min(lo2, v);
        }
        if (v == hi) {
            if (first_hi < 0) first_hi = i;
            ++cnt_hi;
        } else {
            hi2 = std::max(hi2, v);
        }
    }
    const float cand_lo = cnt_lo == 1 ? lo2 : lo;
    const float cand_hi = cnt_hi == 1 ? hi2 : hi;
    const bool drop_lo = (static_cast<double>(hi) - cand_lo) < (static_cast<double>(cand_hi) - lo);
    const int out_idx = drop_lo ? first_lo : first_hi;
    float q_min = drop_lo ? cand_lo : lo;
    const float q_max = drop_lo ? hi : cand_hi;
    if (q_min == 0.0f) q_min = 0.0f;

    const double dspan = static_cast<double>(q_max) - static_cast<double>(q_min);
    if (dspan > 0.0 && !std::isfinite(q_max - q_min)) return false;

    const float scale = dspan > 0.0 ? static_cast<float>(dspan / 15.0) : 0.0f;
    const float inv_scale = dspan > 0.0 ? static_cast<float>(15.0 / dspan) : 0.0f;
    if (!std::isfinite(scale) || !std::isfinite(inv_scale)) {
        std::memset(meta, 0, kMetaBytes);
        std::memset(out, 0, 32);
        return true;
    }
    WriteMeta(meta, scale, q_min, vals[out_idx], out_idx);
    if (inv_scale == 0.0f) {
        std::memset(out, 0, 32);
        return true;
    }

    // Reuse the original BF16 values and the quantized lanes before packing.
    alignas(64) float errors[64];
    unsigned active = 0;
    const __m512 vmin = _mm512_set1_ps(q_min);
    const __m512 vinv = _mm512_set1_ps(inv_scale);
    const __m512 v0 = _mm512_setzero_ps(), v15 = _mm512_set1_ps(15.0f);
    for (int i = 0; i < 4; ++i) {
        __m512 s = _mm512_mul_ps(_mm512_sub_ps(x[i], vmin), vinv);
        s = _mm512_min_ps(_mm512_max_ps(s, v0), v15);
        s = _mm512_roundscale_ps(s, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        if constexpr (Refine) {
            const __m512 center = _mm512_add_ps(_mm512_mul_ps(s, _mm512_set1_ps(scale)), vmin);
            const __mmask16 interior = _mm512_cmp_ps_mask(s, v0, _CMP_GT_OQ) &
                                       _mm512_cmp_ps_mask(s, v15, _CMP_LT_OQ);
            const __mmask16 lanes = interior & ~((uint64_t{1} << out_idx) >> (16 * i));
            const uint16_t signs = lanes & _mm512_cmp_ps_mask(x[i], center, _CMP_GT_OQ);
            std::memcpy(plane + 2 * i, &signs, 2);
            active += __builtin_popcount(lanes);
            _mm512_store_ps(errors + 16 * i, _mm512_abs_ps(_mm512_maskz_sub_ps(lanes, x[i], center)));
        }
        __m512i qi = _mm512_cvtps_epi32(s);
        __m128i q8 = _mm512_cvtepi32_epi8(qi);
        alignas(16) uint8_t nibbles[16];
        _mm_store_si128(reinterpret_cast<__m128i*>(nibbles), q8);
        for (int k = 0; k < 8; ++k) {
            out[i * 8 + k] = static_cast<uint8_t>((nibbles[2 * k] & 15) | ((nibbles[2 * k + 1] & 15) << 4));
        }
    }
    if constexpr (Refine) {
        // Same order and precision as the scalar tail and non-AVX-512 ISAs.
        double error_sum = 0;
        for (float e : errors) error_sum += e;
        if (error_sum > active * 0.125 * scale) plane[out_idx / 8] |= 1u << (out_idx % 8);
    }
    return true;
}

KVS_TARGET_AVX2 bool DecodeSingleGroupAvx2(const uint8_t* in, const uint8_t* meta, uint8_t* group_dst, int dtype) {
    float scale = 0.0f, q_min = 0.0f, out_val = 0.0f;
    std::memcpy(&scale, meta, 4);
    std::memcpy(&q_min, meta + 4, 4);
    std::memcpy(&out_val, meta + 8, 4);
    const int out_idx = meta[12];
    if (!std::isfinite(scale) || scale < 0.0f || !std::isfinite(q_min) || !std::isfinite(out_val) || out_idx >= 64) {
        return false;
    }
    const __m256 vscale = _mm256_set1_ps(scale), vmin = _mm256_set1_ps(q_min);
    const __m256i mask = _mm256_set1_epi16(15);
    for (int k = 0; k < 64; k += 32) {
        __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in + k / 2)));
        b = _mm256_or_si256(_mm256_and_si256(b, mask),
                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(b, 4), mask), 8));
        const __m128i l = _mm256_castsi256_si128(b);
        const __m128i h = _mm256_extracti128_si256(b, 1);
        Store8Avx2(group_dst, static_cast<uint64_t>(k), dtype, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(l)), vscale), vmin));
        Store8Avx2(group_dst, static_cast<uint64_t>(k + 8), dtype, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(l, 8))), vscale), vmin));
        Store8Avx2(group_dst, static_cast<uint64_t>(k + 16), dtype, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(h)), vscale), vmin));
        Store8Avx2(group_dst, static_cast<uint64_t>(k + 24), dtype, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(h, 8))), vscale), vmin));
    }
    WriteElem(group_dst, static_cast<uint64_t>(out_idx), dtype, out_val);
    return true;
}

template <bool Refine = false>
KVS_TARGET_AVX512 bool DecodeSingleGroupAvx512(const uint8_t* in, const uint8_t* meta,
                                                uint8_t* group_dst, int dtype, uint64_t plane = 0) {
    float scale = 0.0f, q_min = 0.0f, out_val = 0.0f;
    std::memcpy(&scale, meta, 4);
    std::memcpy(&q_min, meta + 4, 4);
    std::memcpy(&out_val, meta + 8, 4);
    const int out_idx = meta[12];
    if (!std::isfinite(scale) || scale < 0.0f || !std::isfinite(q_min) || !std::isfinite(out_val) || out_idx >= 64) {
        return false;
    }
    const __m512 vscale = _mm512_set1_ps(scale), vmin = _mm512_set1_ps(q_min);
    const __m256i mask = _mm256_set1_epi16(15);
    for (int k = 0; k < 64; k += 32) {
        __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in + k / 2)));
        b = _mm256_or_si256(_mm256_and_si256(b, mask),
                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(b, 4), mask), 8));
        const __m512 a = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(b)));
        const __m512 c = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(b, 1)));
        const __m512 out0 = _mm512_add_ps(_mm512_mul_ps(a, vscale), vmin);
        const __m512 out1 = _mm512_add_ps(_mm512_mul_ps(c, vscale), vmin);
        if (dtype == 2) {
            _mm512_storeu_ps(group_dst + 4 * k, out0);
            _mm512_storeu_ps(group_dst + 4 * (k + 16), out1);
        } else if (dtype == 3) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(group_dst + 2 * k),
                                _mm512_cvtps_ph(out0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(group_dst + 2 * (k + 16)),
                                _mm512_cvtps_ph(out1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        } else {
            for (int sub = 0; sub < 2; ++sub) {
                __m512 v = sub == 0 ? out0 : out1;
                if constexpr (Refine) {
                    const __m512 q = sub == 0 ? a : c;
                    const __mmask16 lanes = _mm512_cmp_ps_mask(q, _mm512_setzero_ps(), _CMP_GT_OQ) &
                                            _mm512_cmp_ps_mask(q, _mm512_set1_ps(15), _CMP_LT_OQ);
                    const __mmask16 signs = static_cast<__mmask16>(plane >> (k + 16 * sub));
                    const __m512 shift = _mm512_mask_blend_ps(signs, _mm512_set1_ps(-0.25f * scale),
                                                              _mm512_set1_ps(0.25f * scale));
                    v = _mm512_mask_add_ps(v, lanes, v, shift);
                }
                const __m512i bi = _mm512_castps_si512(v);
                const __mmask16 spec = _mm512_cmpeq_epi32_mask(
                    _mm512_and_si512(bi, _mm512_set1_epi32(0x7f800000)), _mm512_set1_epi32(0x7f800000));
                __m512i r = _mm512_add_epi32(
                    bi, _mm512_add_epi32(_mm512_set1_epi32(0x7fff),
                                         _mm512_and_si512(_mm512_srli_epi32(bi, 16), _mm512_set1_epi32(1))));
                r = _mm512_mask_mov_epi32(r, spec, bi);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(group_dst + 2 * (k + 16 * sub)),
                                    _mm512_cvtepi32_epi16(_mm512_srli_epi32(r, 16)));
            }
        }
    }
    WriteElem(group_dst, static_cast<uint64_t>(out_idx), dtype, out_val);
    return true;
}
#endif  // KVS_X86_SIMD

inline void EncodeSingleGroupDispatch(
    const uint8_t* group_src,
    uint8_t* out,
    uint8_t* meta,
    int n,
    int dtype,
    int isa) {
    if (n == static_cast<int>(kGroupSize)) {
#if KVS_ARM_NEON
        if (isa == kIsaNeon && EncodeSingleGroupNeon(group_src, out, meta, dtype)) return;
#endif
#if KVS_X86_SIMD
        if (isa == kIsaAvx512 && EncodeSingleGroupAvx512(group_src, out, meta, dtype)) return;
        if (isa == kIsaAvx2 && EncodeSingleGroupAvx2(group_src, out, meta, dtype)) return;
#endif
    }
    EncodeSingleGroupScalar(group_src, out, meta, n, dtype);
}

inline bool DecodeSingleGroupDispatch(
    const uint8_t* in,
    const uint8_t* meta,
    uint8_t* group_dst,
    int n,
    int dtype,
    int isa) {
    if (n == static_cast<int>(kGroupSize)) {
#if KVS_ARM_NEON
        if (isa == kIsaNeon) return DecodeSingleGroupNeon(in, meta, group_dst, dtype);
#endif
#if KVS_X86_SIMD
        if (isa == kIsaAvx512) return DecodeSingleGroupAvx512(in, meta, group_dst, dtype);
        if (isa == kIsaAvx2) return DecodeSingleGroupAvx2(in, meta, group_dst, dtype);
#endif
    }
    return DecodeSingleGroupScalar(in, meta, group_dst, n, dtype);
}

inline void EncodeFlatGroup(const uint8_t* src, uint8_t* packed, uint64_t elem_count, int dtype, uint64_t g, int isa) {
    const uint64_t base = g * kGroupSize;
    const int n = static_cast<int>(std::min<uint64_t>(kGroupSize, elem_count - base));
    const size_t eb = ElemBytes(dtype);
    EncodeSingleGroupDispatch(
        src + base * eb,
        packed + base / 2,
        packed + PackedBytes(elem_count) + g * kMetaBytes,
        n,
        dtype,
        isa);
}

inline bool DecodeFlatGroup(const uint8_t* packed, uint8_t* dst, uint64_t elem_count, int dtype, uint64_t g, int isa) {
    const uint64_t base = g * kGroupSize;
    const int n = static_cast<int>(std::min<uint64_t>(kGroupSize, elem_count - base));
    const size_t eb = ElemBytes(dtype);
    return DecodeSingleGroupDispatch(
        packed + base / 2,
        packed + PackedBytes(elem_count) + g * kMetaBytes,
        dst + base * eb,
        n,
        dtype,
        isa);
}

// Native L1 cache-set-conflict-free 16-channel strip encoder over (outer_count, seq_len, inner_stride)
void EncodeStridedStrip(
    const uint8_t* src,
    uint8_t* dst_payload,
    uint64_t outer_count,
    uint64_t seq_len,
    uint64_t inner_stride,
    int dtype,
    int isa,
    uint64_t o,
    uint64_t ic0,
    int bc) {
    (void)outer_count;
    const uint64_t total_channels = outer_count * inner_stride;
    const uint64_t per_ch_packed = PackedBytes(seq_len);
    const uint64_t per_ch_groups = GroupCount(seq_len);
    const uint64_t total_packed = total_channels * per_ch_packed;
    const uint64_t full_groups = seq_len / kGroupSize;
    const int rem = static_cast<int>(seq_len % kGroupSize);
    const size_t eb = ElemBytes(dtype);

    if (inner_stride == 1) {
        const uint64_t ch = o;
        const uint8_t* ch_src = src + ch * seq_len * eb;
        uint8_t* ch_out = dst_payload + ch * per_ch_packed;
        uint8_t* ch_meta = dst_payload + total_packed + (ch * per_ch_groups) * kMetaBytes;
        for (uint64_t g = 0; g < full_groups; ++g) {
            EncodeSingleGroupDispatch(
                ch_src + g * kGroupSize * eb,
                ch_out + g * 32,
                ch_meta + g * kMetaBytes,
                64,
                dtype,
                isa);
        }
        if (rem > 0) {
            EncodeSingleGroupScalar(
                ch_src + full_groups * kGroupSize * eb,
                ch_out + full_groups * 32,
                ch_meta + full_groups * kMetaBytes,
                rem,
                dtype);
        }
        return;
    }

    if (eb == 2) {
        // 96 * 2 = 192 B (3 cache lines, 64B aligned & coprime to 64 L1d sets -> 0 set conflicts)
        alignas(64) uint16_t tile16[16][96];
        const auto* src16 = reinterpret_cast<const uint16_t*>(src);
        for (uint64_t g = 0; g < full_groups; ++g) {
            const uint64_t t0 = g * kGroupSize;
            const uint16_t* row_base = src16 + (o * seq_len + t0) * inner_stride + ic0;
            for (int dt = 0; dt < 64; ++dt) {
                const uint16_t* row = row_base + static_cast<uint64_t>(dt) * inner_stride;
                for (int dc = 0; dc < bc; ++dc) {
                    tile16[dc][dt] = row[dc];
                }
            }
            for (int dc = 0; dc < bc; ++dc) {
                const uint64_t ch = o * inner_stride + ic0 + static_cast<uint64_t>(dc);
                EncodeSingleGroupDispatch(
                    reinterpret_cast<const uint8_t*>(tile16[dc]),
                    dst_payload + ch * per_ch_packed + g * 32,
                    dst_payload + total_packed + (ch * per_ch_groups + g) * kMetaBytes,
                    64,
                    dtype,
                    isa);
            }
        }
        if (rem > 0) {
            const uint64_t t0 = full_groups * kGroupSize;
            const uint16_t* row_base = src16 + (o * seq_len + t0) * inner_stride + ic0;
            for (int dt = 0; dt < rem; ++dt) {
                const uint16_t* row = row_base + static_cast<uint64_t>(dt) * inner_stride;
                for (int dc = 0; dc < bc; ++dc) {
                    tile16[dc][dt] = row[dc];
                }
            }
            for (int dc = 0; dc < bc; ++dc) {
                const uint64_t ch = o * inner_stride + ic0 + static_cast<uint64_t>(dc);
                EncodeSingleGroupScalar(
                    reinterpret_cast<const uint8_t*>(tile16[dc]),
                    dst_payload + ch * per_ch_packed + full_groups * 32,
                    dst_payload + total_packed + (ch * per_ch_groups + full_groups) * kMetaBytes,
                    rem,
                    dtype);
            }
        }
    } else {
        // 80 * 4 = 320 B (5 cache lines, 64B aligned & coprime to 64 L1d sets)
        alignas(64) uint32_t tile32[16][80];
        const auto* src32 = reinterpret_cast<const uint32_t*>(src);
        for (uint64_t g = 0; g < full_groups; ++g) {
            const uint64_t t0 = g * kGroupSize;
            const uint32_t* row_base = src32 + (o * seq_len + t0) * inner_stride + ic0;
            for (int dt = 0; dt < 64; ++dt) {
                const uint32_t* row = row_base + static_cast<uint64_t>(dt) * inner_stride;
                for (int dc = 0; dc < bc; ++dc) {
                    tile32[dc][dt] = row[dc];
                }
            }
            for (int dc = 0; dc < bc; ++dc) {
                const uint64_t ch = o * inner_stride + ic0 + static_cast<uint64_t>(dc);
                EncodeSingleGroupDispatch(
                    reinterpret_cast<const uint8_t*>(tile32[dc]),
                    dst_payload + ch * per_ch_packed + g * 32,
                    dst_payload + total_packed + (ch * per_ch_groups + g) * kMetaBytes,
                    64,
                    dtype,
                    isa);
            }
        }
        if (rem > 0) {
            const uint64_t t0 = full_groups * kGroupSize;
            const uint32_t* row_base = src32 + (o * seq_len + t0) * inner_stride + ic0;
            for (int dt = 0; dt < rem; ++dt) {
                const uint32_t* row = row_base + static_cast<uint64_t>(dt) * inner_stride;
                for (int dc = 0; dc < bc; ++dc) {
                    tile32[dc][dt] = row[dc];
                }
            }
            for (int dc = 0; dc < bc; ++dc) {
                const uint64_t ch = o * inner_stride + ic0 + static_cast<uint64_t>(dc);
                EncodeSingleGroupScalar(
                    reinterpret_cast<const uint8_t*>(tile32[dc]),
                    dst_payload + ch * per_ch_packed + full_groups * 32,
                    dst_payload + total_packed + (ch * per_ch_groups + full_groups) * kMetaBytes,
                    rem,
                    dtype);
            }
        }
    }
}

bool DecodeStridedStrip(
    const uint8_t* src_payload,
    uint8_t* dst,
    uint64_t outer_count,
    uint64_t seq_len,
    uint64_t inner_stride,
    int dtype,
    int isa,
    uint64_t o,
    uint64_t ic0,
    int bc) {
    const uint64_t total_channels = outer_count * inner_stride;
    const uint64_t per_ch_packed = PackedBytes(seq_len);
    const uint64_t per_ch_groups = GroupCount(seq_len);
    const uint64_t total_packed = total_channels * per_ch_packed;
    const uint64_t full_groups = seq_len / kGroupSize;
    const int rem = static_cast<int>(seq_len % kGroupSize);
    const size_t eb = ElemBytes(dtype);

    if (inner_stride == 1) {
        const uint64_t ch = o;
        uint8_t* ch_dst = dst + ch * seq_len * eb;
        const uint8_t* ch_in = src_payload + ch * per_ch_packed;
        const uint8_t* ch_meta = src_payload + total_packed + (ch * per_ch_groups) * kMetaBytes;
        for (uint64_t g = 0; g < full_groups; ++g) {
            if (!DecodeSingleGroupDispatch(
                    ch_in + g * 32,
                    ch_meta + g * kMetaBytes,
                    ch_dst + g * kGroupSize * eb,
                    64,
                    dtype,
                    isa)) {
                return false;
            }
        }
        if (rem > 0) {
            if (!DecodeSingleGroupScalar(
                    ch_in + full_groups * 32,
                    ch_meta + full_groups * kMetaBytes,
                    ch_dst + full_groups * kGroupSize * eb,
                    rem,
                    dtype)) {
                return false;
            }
        }
        return true;
    }

    if (eb == 2) {
        alignas(64) uint16_t tile16[16][96];
        auto* dst16 = reinterpret_cast<uint16_t*>(dst);
        for (uint64_t g = 0; g < full_groups; ++g) {
            for (int dc = 0; dc < bc; ++dc) {
                const uint64_t ch = o * inner_stride + ic0 + static_cast<uint64_t>(dc);
                if (!DecodeSingleGroupDispatch(
                        src_payload + ch * per_ch_packed + g * 32,
                        src_payload + total_packed + (ch * per_ch_groups + g) * kMetaBytes,
                        reinterpret_cast<uint8_t*>(tile16[dc]),
                        64,
                        dtype,
                        isa)) {
                    return false;
                }
            }
            const uint64_t t0 = g * kGroupSize;
            uint16_t* row_base = dst16 + (o * seq_len + t0) * inner_stride + ic0;
            for (int dt = 0; dt < 64; ++dt) {
                uint16_t* row = row_base + static_cast<uint64_t>(dt) * inner_stride;
                for (int dc = 0; dc < bc; ++dc) {
                    row[dc] = tile16[dc][dt];
                }
            }
        }
        if (rem > 0) {
            for (int dc = 0; dc < bc; ++dc) {
                const uint64_t ch = o * inner_stride + ic0 + static_cast<uint64_t>(dc);
                if (!DecodeSingleGroupScalar(
                        src_payload + ch * per_ch_packed + full_groups * 32,
                        src_payload + total_packed + (ch * per_ch_groups + full_groups) * kMetaBytes,
                        reinterpret_cast<uint8_t*>(tile16[dc]),
                        rem,
                        dtype)) {
                    return false;
                }
            }
            const uint64_t t0 = full_groups * kGroupSize;
            uint16_t* row_base = dst16 + (o * seq_len + t0) * inner_stride + ic0;
            for (int dt = 0; dt < rem; ++dt) {
                uint16_t* row = row_base + static_cast<uint64_t>(dt) * inner_stride;
                for (int dc = 0; dc < bc; ++dc) {
                    row[dc] = tile16[dc][dt];
                }
            }
        }
    } else {
        alignas(64) uint32_t tile32[16][80];
        auto* dst32 = reinterpret_cast<uint32_t*>(dst);
        for (uint64_t g = 0; g < full_groups; ++g) {
            for (int dc = 0; dc < bc; ++dc) {
                const uint64_t ch = o * inner_stride + ic0 + static_cast<uint64_t>(dc);
                if (!DecodeSingleGroupDispatch(
                        src_payload + ch * per_ch_packed + g * 32,
                        src_payload + total_packed + (ch * per_ch_groups + g) * kMetaBytes,
                        reinterpret_cast<uint8_t*>(tile32[dc]),
                        64,
                        dtype,
                        isa)) {
                    return false;
                }
            }
            const uint64_t t0 = g * kGroupSize;
            uint32_t* row_base = dst32 + (o * seq_len + t0) * inner_stride + ic0;
            for (int dt = 0; dt < 64; ++dt) {
                uint32_t* row = row_base + static_cast<uint64_t>(dt) * inner_stride;
                for (int dc = 0; dc < bc; ++dc) {
                    row[dc] = tile32[dc][dt];
                }
            }
        }
        if (rem > 0) {
            for (int dc = 0; dc < bc; ++dc) {
                const uint64_t ch = o * inner_stride + ic0 + static_cast<uint64_t>(dc);
                if (!DecodeSingleGroupScalar(
                        src_payload + ch * per_ch_packed + full_groups * 32,
                        src_payload + total_packed + (ch * per_ch_groups + full_groups) * kMetaBytes,
                        reinterpret_cast<uint8_t*>(tile32[dc]),
                        rem,
                        dtype)) {
                    return false;
                }
            }
            const uint64_t t0 = full_groups * kGroupSize;
            uint32_t* row_base = dst32 + (o * seq_len + t0) * inner_stride + ic0;
            for (int dt = 0; dt < rem; ++dt) {
                uint32_t* row = row_base + static_cast<uint64_t>(dt) * inner_stride;
                for (int dc = 0; dc < bc; ++dc) {
                    row[dc] = tile32[dc][dt];
                }
            }
        }
    }
    return true;
}

// Reusable std::thread pool with ZERO libgomp spin-wait storms & ZERO hot-path heap allocations
class ZeroSpinWorkerPool {
public:
    using TaskFn = void (*)(void*, uint64_t, uint64_t);

    static ZeroSpinWorkerPool& Instance() {
        static ZeroSpinWorkerPool* const pool = Create();
        return *pool;
    }

    void Warmup(int threads) {
        const uint64_t nt = static_cast<uint64_t>(std::min(64, std::max(1, threads)));
        if (nt <= 1) return;
        State* s = EnsureState();
        std::lock_guard<std::mutex> d_lk(s->dispatch_mu);
        std::unique_lock<std::mutex> lk(s->mu);
        EnsureWorkersLocked(s, nt);
    }

    template <typename Fn>
    void Run(int threads, Fn&& fn) {
        if (threads <= 1) {
            fn(uint64_t{0}, uint64_t{1});
            return;
        }
        struct Wrap {
            static void Call(void* ctx, uint64_t tid, uint64_t nt) {
                (*static_cast<Fn*>(ctx))(tid, nt);
            }
        };
        Dispatch(threads, &Wrap::Call, &fn);
    }

private:
    struct State {
        explicit State(uint64_t pid) : owner_pid(pid) { workers.reserve(64); }
        uint64_t owner_pid;
        std::mutex dispatch_mu, mu;
        std::condition_variable cv_work, cv_done;
        std::vector<std::thread> workers;
        uint64_t generation = 0;
        uint64_t remaining = 0;
        uint64_t active_threads = 1;
        bool stop = false;
        TaskFn fn = nullptr;
        void* ctx = nullptr;
    };

    static inline std::atomic<ZeroSpinWorkerPool*> g_inst_{nullptr};
    std::atomic<State*> state_{nullptr};

    static void ResetAfterFork() {
        if (auto* p = g_inst_.load(std::memory_order_acquire)) {
            p->state_.store(nullptr, std::memory_order_release);
        }
    }

    static ZeroSpinWorkerPool* Create() {
        auto* p = new ZeroSpinWorkerPool();
        g_inst_.store(p, std::memory_order_release);
#if defined(__unix__) || defined(__APPLE__)
        static std::once_flag once;
        std::call_once(once, []() { ::pthread_atfork(nullptr, nullptr, &ZeroSpinWorkerPool::ResetAfterFork); });
#endif
        return p;
    }

    State* EnsureState() {
#if defined(__unix__) || defined(__APPLE__)
        const uint64_t pid = static_cast<uint64_t>(::getpid());
#else
        const uint64_t pid = 1;
#endif
        State* cur = state_.load(std::memory_order_acquire);
        if (cur && cur->owner_pid == pid) return cur;
        State* fresh = new State(pid);
        if (state_.compare_exchange_strong(cur, fresh, std::memory_order_acq_rel)) return fresh;
        delete fresh;
        return cur;
    }

    static void EnsureWorkersLocked(State* s, uint64_t nt) {
        while (s->workers.size() < nt - 1) {
            const uint64_t wid = s->workers.size() + 1;
            const uint64_t init_gen = s->generation;
            s->workers.emplace_back([s, wid, init_gen]() {
                uint64_t seen = init_gen;
                std::unique_lock<std::mutex> wlk(s->mu);
                for (;;) {
                    s->cv_work.wait(wlk, [&]() { return s->stop || s->generation != seen; });
                    if (s->stop) return;
                    seen = s->generation;
                    const uint64_t cur_nt = s->active_threads;
                    TaskFn cur_fn = s->fn;
                    void* cur_ctx = s->ctx;
                    wlk.unlock();
                    if (wid < cur_nt && cur_fn) cur_fn(cur_ctx, wid, cur_nt);
                    wlk.lock();
                    if (--s->remaining == 0) s->cv_done.notify_one();
                }
            });
        }
    }

    void Dispatch(int threads, TaskFn fn, void* ctx) {
        const uint64_t nt = static_cast<uint64_t>(std::min(64, std::max(1, threads)));
        State* s = EnsureState();
        std::lock_guard<std::mutex> d_lk(s->dispatch_mu);
        {
            std::unique_lock<std::mutex> lk(s->mu);
            EnsureWorkersLocked(s, nt);
            s->fn = fn;
            s->ctx = ctx;
            s->active_threads = nt;
            s->remaining = s->workers.size();
            ++s->generation;
            s->cv_work.notify_all();
        }
        fn(ctx, 0, nt);
        {
            std::unique_lock<std::mutex> lk(s->mu);
            s->cv_done.wait(lk, [&]() { return s->remaining == 0; });
        }
    }
};

// Slicing-by-8 IEEE 802.3 CRC32 lookup table (8 KiB compile-time .rodata)
struct CrcTableSlicing8 {
    uint32_t table[8][256]{};
    constexpr CrcTableSlicing8() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            }
            table[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = table[0][i];
            for (int s = 1; s < 8; ++s) {
                c = table[0][c & 0xffu] ^ (c >> 8);
                table[s][i] = c;
            }
        }
    }
};
constexpr CrcTableSlicing8 kCrcTable{};

uint32_t ComputeCrc32Fast(const uint8_t* p, size_t size) {
    uint32_t crc = 0xffffffffu;
    size_t i = 0;
    while (i + 8 <= size) {
        const uint32_t lo = LoadLe32(p + i) ^ crc;
        const uint32_t hi = LoadLe32(p + i + 4);
        crc = kCrcTable.table[7][lo & 0xffu] ^
              kCrcTable.table[6][(lo >> 8) & 0xffu] ^
              kCrcTable.table[5][(lo >> 16) & 0xffu] ^
              kCrcTable.table[4][(lo >> 24) & 0xffu] ^
              kCrcTable.table[3][hi & 0xffu] ^
              kCrcTable.table[2][(hi >> 8) & 0xffu] ^
              kCrcTable.table[1][(hi >> 16) & 0xffu] ^
              kCrcTable.table[0][(hi >> 24) & 0xffu];
        i += 8;
    }
    for (; i < size; ++i) {
        crc = kCrcTable.table[0][(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
    }
    return ~crc;
}

// Flat paged BF16 keys keep the G64-O1 base stream. A bit per value selects
// the nearer half-bin centre (+/- scale/4). Preserve endpoints and the outlier.
// Its unused bit enables the plane only if it reduces squared error before BF16 rounding.
inline uint64_t RefinedBytes(uint64_t count) {
    return PayloadBytes(count) + (count + 7) / 8;
}

template <bool Encode>
bool RefinePagedKeys(const uint8_t* src, uint8_t* dst, uint64_t count, int threads, int isa) {
    const uint64_t groups = GroupCount(count);
    std::atomic<bool> valid{true};
    ZeroSpinWorkerPool::Instance().Run(groups >= kMinParallelGroups ? threads : 1,
        [&](uint64_t tid, uint64_t nt) {
        for (uint64_t g = groups * tid / nt; g < groups * (tid + 1) / nt; ++g) {
            const uint64_t base = g * kGroupSize;
            const int n = static_cast<int>(std::min<uint64_t>(kGroupSize, count - base));
            const auto* packed = Encode ? dst : src;
            const auto* meta = packed + PackedBytes(count) + g * kMetaBytes;
            const uint64_t offset = PayloadBytes(count) + base / 8;
#if KVS_X86_SIMD
            if (isa == kIsaAvx512 && n == 64) {
                if constexpr (Encode) {
                    if (EncodeSingleGroupAvx512<true>(src + 2 * base, dst + base / 2,
                            dst + PackedBytes(count) + g * kMetaBytes, 1, dst + offset)) continue;
                } else {
                    uint64_t plane;
                    std::memcpy(&plane, src + offset, 8);
                    if (meta[12] < 64 && ((plane >> meta[12]) & 1u)) {
                        if (!DecodeSingleGroupAvx512<true>(src + base / 2, meta, dst + 2 * base, 1, plane))
                            valid.store(false, std::memory_order_relaxed);
                        continue;
                    }
                }
            }
#endif
            const int bytes = (n + 7) / 8;
            if constexpr (Encode) {
                EncodeFlatGroup(src, dst, count, 1, g, isa);
                std::memset(dst + offset, 0, bytes);
            } else if (!DecodeFlatGroup(src, dst, count, 1, g, isa)) {
                valid.store(false, std::memory_order_relaxed);
                return;
            }
            const int outlier = meta[12];
            if (outlier >= n) {
                valid.store(false, std::memory_order_relaxed);
                return;
            }
            const auto* bits = packed + offset;
            if (!Encode && !(bits[outlier / 8] & (1u << (outlier % 8)))) continue;
            float scale, lo;
            std::memcpy(&scale, meta, 4);
            std::memcpy(&lo, meta + 4, 4);
            if (scale == 0) continue;
            double error_sum = 0;
            unsigned active = 0;
            for (int i = 0; i < n; ++i) {
                const int q = (packed[base / 2 + i / 2] >> (4 * (i % 2))) & 15;
                if (i == outlier || q == 0 || q == 15) continue;
                const float center = lo + q * scale;
                const uint8_t mask = static_cast<uint8_t>(1u << (i % 8));
                if constexpr (Encode) {
                    const float x = ReadElem(src, base + i, 1);
                    if (x > center) dst[offset + i / 8] |= mask;
                    error_sum += std::abs(x - center);
                    ++active;
                } else {
                    const float shift = (bits[i / 8] & mask) ? 0.25f : -0.25f;
                    WriteElem(dst, base + i, 1, center + shift * scale);
                }
            }
            if constexpr (Encode) {
                if (error_sum > active * 0.125 * scale) dst[offset + outlier / 8] |= 1u << (outlier % 8);
            }
        }
    });
    return valid.load(std::memory_order_relaxed);
}

// Stamp exact 64-byte little-endian MCKVHDR1 header matching `FrameHeader.to_bytes()` bit-for-bit
inline void StampMckvhdr1Header(
    uint8_t* dst,
    uint8_t dtype_code,
    uint8_t flags,
    uint32_t codec_id_tag,
    uint64_t element_count,
    uint64_t payload_bytes,
    uint32_t payload_crc32,
    uint16_t group_size,
    uint8_t state_kind_code,
    uint8_t component_code,
    const uint32_t dims[4]) {
    std::memcpy(dst, "MCKVHDR1", 8);
    StoreLe16(dst + 8, (flags >> 6) ? kExtendedVersion : 1u);
    dst[10] = dtype_code;
    dst[11] = flags;
    StoreLe32(dst + 12, codec_id_tag);
    StoreLe64(dst + 16, element_count);
    StoreLe64(dst + 24, payload_bytes);
    StoreLe32(dst + 32, kFrameHeaderBytes);
    StoreLe32(dst + 36, payload_crc32);
    StoreLe16(dst + 40, group_size == 0 ? uint16_t{64} : group_size);
    dst[42] = state_kind_code;
    dst[43] = component_code;
    StoreLe32(dst + 44, dims[0]);
    StoreLe32(dst + 48, dims[1]);
    StoreLe32(dst + 52, dims[2]);
    StoreLe32(dst + 56, dims[3]);
    const uint32_t h_crc = ComputeCrc32Fast(dst, 60);
    StoreLe32(dst + 60, h_crc);
}

void ExecuteSingleEncodeFrameJob(KvsG64EncodeJob& job, int inner_threads, int isa) {
    if (job.dtype_code < 1 || job.dtype_code > 3) {
        job.out_status = -1;
        return;
    }
    if (job.element_count > 0 && (!job.src_raw || !job.dst_frame)) {
        job.out_status = -1;
        return;
    }
    if (!job.dst_frame) {
        job.out_status = -1;
        return;
    }

    const bool refine = job.refine_k != 0;
    if (job.element_count > UINT64_MAX / 4 ||
        (refine && (job.strided_channel_major || job.dtype_code != 1 ||
                    job.state_kind_code != 0 || job.component_code != 0))) {
        job.out_status = -1;
        return;
    }
    const uint64_t raw_bytes = job.element_count * ElemBytes(job.dtype_code);
    const bool want_strided = (job.strided_channel_major != 0) &&
                              (job.outer_count > 0) &&
                              (job.seq_len > 0) &&
                              (job.inner_stride > 0) &&
                              (job.outer_count * job.seq_len * job.inner_stride == job.element_count);
    const uint64_t comp_bytes = want_strided
                                    ? StridedPayloadBytes(job.outer_count * job.inner_stride, job.seq_len)
                                    : (refine ? RefinedBytes(job.element_count) : PayloadBytes(job.element_count));

    // T1 rule: auto-downgrade to raw-passthrough when short sequence or encoded >= raw_bytes
    const bool use_raw = (job.force_passthrough != 0) ||
                         (job.element_count == 0) ||
                         (comp_bytes >= raw_bytes);

    auto* dst = static_cast<uint8_t*>(job.dst_frame);
    if (use_raw) {
        const uint64_t total = kFrameHeaderBytes + raw_bytes;
        if (job.dst_capacity < total) {
            job.out_status = -3;
            return;
        }
        if (raw_bytes > 0) {
            std::memcpy(dst + kFrameHeaderBytes, job.src_raw, static_cast<size_t>(raw_bytes));
        }
        const uint32_t pcrc = (job.validate_crc != 0)
                                  ? ComputeCrc32Fast(dst + kFrameHeaderBytes, static_cast<size_t>(raw_bytes))
                                  : 0u;
        const uint8_t flags = static_cast<uint8_t>(
            kFlagRawPassthrough | (job.validate_crc != 0 ? kFlagCrc32Present : 0u));
        StampMckvhdr1Header(
            dst,
            job.dtype_code,
            flags,
            job.codec_id_tag,
            job.element_count,
            raw_bytes,
            pcrc,
            job.group_size,
            job.state_kind_code,
            job.component_code,
            job.dims);
        job.out_written_bytes = total;
        job.out_status = 0;
        return;
    }

    const uint64_t total = kFrameHeaderBytes + comp_bytes;
    if (job.dst_capacity < total) {
        job.out_status = -3;
        return;
    }
    uint8_t* payload = dst + kFrameHeaderBytes;
    int rc = 0;
    uint8_t flags = kFlagAsymOutlier | (job.validate_crc != 0 ? kFlagCrc32Present : 0u);
    if (want_strided) {
        rc = kvs_int4_g64_encode_strided_raw(
            job.src_raw,
            job.outer_count,
            job.seq_len,
            job.inner_stride,
            job.dtype_code,
            payload,
            comp_bytes,
            inner_threads,
            isa);
        flags = static_cast<uint8_t>(
            flags | kFlagAxisTransposed | ((job.token_axis_enc & 0x3u) << 6));
    } else if (refine) {
        flags |= kFlagKResidual;
        if (!RefinePagedKeys<true>(static_cast<const uint8_t*>(job.src_raw), payload,
                                   job.element_count, inner_threads, isa)) rc = -4;
    } else {
        rc = kvs_int4_g64_encode_raw(
            job.src_raw,
            job.element_count,
            job.dtype_code,
            payload,
            comp_bytes,
            inner_threads,
            isa);
    }
    if (rc != 0) {
        job.out_status = rc;
        return;
    }
    const uint32_t pcrc = (job.validate_crc != 0)
                              ? ComputeCrc32Fast(payload, static_cast<size_t>(comp_bytes))
                              : 0u;
    StampMckvhdr1Header(
        dst,
        job.dtype_code,
        flags,
        job.codec_id_tag,
        job.element_count,
        comp_bytes,
        pcrc,
        job.group_size,
        job.state_kind_code,
        job.component_code,
        job.dims);
    job.out_written_bytes = total;
    job.out_status = 0;
}

void ExecuteSingleDecodeFrameJob(KvsG64DecodeJob& job, int inner_threads, int isa) {
    if (!job.src_frame || job.src_frame_bytes < kFrameHeaderBytes) {
        job.out_status = -4;
        return;
    }
    const auto* frm = static_cast<const uint8_t*>(job.src_frame);
    if (std::memcmp(frm, "MCKVHDR1", 8) != 0) {
        job.out_status = -4;
        return;
    }
    const uint16_t version = LoadLe16(frm + 8);
    if (version != 1u && version != kExtendedVersion) {
        job.out_status = -4;
        return;
    }
    const uint32_t hdr_crc = LoadLe32(frm + 60);
    if (ComputeCrc32Fast(frm, 60) != hdr_crc) {
        job.out_status = -4;
        return;
    }
    const uint8_t dtype_code = frm[10];
    const uint8_t flags = frm[11];
    const uint32_t c_tag = LoadLe32(frm + 12);
    const uint64_t elem_count = LoadLe64(frm + 16);
    const uint64_t payload_bytes = LoadLe64(frm + 24);
    const uint32_t payload_offset = LoadLe32(frm + 32);
    const uint32_t payload_crc = LoadLe32(frm + 36);
    const uint8_t sk_code = frm[42];
    const uint8_t comp_code = frm[43];

    const bool refined = version == kExtendedVersion && !(flags & kFlagAxisTransposed);
    const uint8_t base_flags = flags & ~(kFlagCrc32Present | 0xc0u);
    if (version == kExtendedVersion) {
        if (comp_code != 0 || LoadLe16(frm + 40) != 64 || !(flags >> 6) ||
            (refined ? (base_flags != kFlagAsymOutlier || (flags >> 6) != 1 ||
                        dtype_code != 1 || sk_code != 0)
                     : (base_flags != (kFlagAsymOutlier | kFlagAxisTransposed)))) {
            job.out_status = -4;
            return;
        }
    } else if ((flags >> 6) && !(flags & kFlagAxisTransposed)) {
        job.out_status = -4;
        return;
    }
    if (sk_code > 2 || comp_code > 3) {
        job.out_status = -4;
        return;
    }
    if (payload_offset < kFrameHeaderBytes ||
        payload_offset > job.src_frame_bytes ||
        payload_bytes != job.src_frame_bytes - payload_offset) {
        job.out_status = -4;
        return;
    }
    const bool tag_ok = (c_tag == job.primary_codec_tag) ||
                        (job.alt_codec_tag_0 != 0 && c_tag == job.alt_codec_tag_0) ||
                        (job.alt_codec_tag_1 != 0 && c_tag == job.alt_codec_tag_1);
    if (!tag_ok) {
        job.out_status = -5;  // Let Python check extended alternatives or raise FormatMismatchError
        return;
    }
    if (dtype_code < 1 || dtype_code > 3) {
        job.out_status = -5;  // Non-G64 dtype (e.g. fp8_e4m3), let Python general decoder handle
        return;
    }
    if (job.expected_dtype_code != 0 && dtype_code != job.expected_dtype_code) {
        job.out_status = -4;
        return;
    }
    if (job.expected_element_count != 0 && elem_count != job.expected_element_count) {
        job.out_status = -4;
        return;
    }

    uint32_t dims[4] = {0, 0, 0, 0};
    int ndim = 0;
    uint64_t dim_prod = 1;
    for (int k = 0; k < 4; ++k) {
        const uint32_t d = LoadLe32(frm + 44 + 4 * k);
        if (d > 0) {
            if (dim_prod > elem_count / d) {
                job.out_status = -4;
                return;
            }
            dims[ndim++] = d;
            dim_prod *= static_cast<uint64_t>(d);
        }
    }
    if (ndim > 0 && dim_prod != elem_count) {
        job.out_status = -4;
        return;
    }

    if (elem_count > job.dst_capacity / ElemBytes(dtype_code)) {
        job.out_status = -3;
        return;
    }
    const uint64_t out_bytes = elem_count * ElemBytes(dtype_code);
    if (out_bytes > 0 && !job.dst_raw) {
        job.out_status = -1;
        return;
    }

    const uint8_t* payload = frm + payload_offset;
    if (job.validate_crc != 0 && (flags & kFlagCrc32Present) != 0) {
        if (ComputeCrc32Fast(payload, static_cast<size_t>(payload_bytes)) != payload_crc) {
            job.out_status = -4;
            return;
        }
    }

    if ((flags & kFlagRawPassthrough) != 0) {
        if (payload_bytes != out_bytes) {
            job.out_status = -4;
            return;
        }
        if (out_bytes > 0) {
            std::memcpy(job.dst_raw, payload, static_cast<size_t>(out_bytes));
        }
        job.out_decoded_bytes = out_bytes;
        job.out_status = 0;
        return;
    }

    if ((flags & kFlagAsymOutlier) == 0) {
        job.out_status = -5;  // Delegate non-G64-O1 frame to Python general pipeline
        return;
    }

    if ((flags & kFlagAxisTransposed) != 0) {
        if (ndim < 2) {
            job.out_status = -4;
            return;
        }
        const uint8_t enc_ax = (flags >> 6) & 0x3u;
        if (enc_ax == 0) {
            job.out_status = -5;  // Delegate the previous flat/padded wire layout.
            return;
        }
        const int ax = static_cast<int>(enc_ax - 1u);
        if (ax >= ndim - 1) {
            job.out_status = -4;
            return;
        }
        uint64_t outer = 1;
        for (int k = 0; k < ax; ++k) outer *= static_cast<uint64_t>(dims[k]);
        const uint64_t seq_len = static_cast<uint64_t>(dims[ax]);
        uint64_t inner = 1;
        for (int k = ax + 1; k < ndim; ++k) inner *= static_cast<uint64_t>(dims[k]);
        const int rc = kvs_int4_g64_decode_strided_raw(
            payload,
            payload_bytes,
            outer,
            seq_len,
            inner,
            dtype_code,
            job.dst_raw,
            job.dst_capacity,
            inner_threads,
            isa);
        job.out_status = (rc == 0) ? 0 : -4;
        if (rc == 0) job.out_decoded_bytes = out_bytes;
        return;
    }

    if (refined) {
        if (payload_bytes != RefinedBytes(elem_count) ||
            !RefinePagedKeys<false>(payload, static_cast<uint8_t*>(job.dst_raw),
                                     elem_count, inner_threads, isa)) {
            job.out_status = -4;
            return;
        }
        job.out_status = 0;
        job.out_decoded_bytes = out_bytes;
        return;
    }

    const int rc = kvs_int4_g64_decode_raw(
        payload,
        payload_bytes,
        elem_count,
        dtype_code,
        job.dst_raw,
        job.dst_capacity,
        inner_threads,
        isa);
    job.out_status = (rc == 0) ? 0 : -4;
    if (rc == 0) job.out_decoded_bytes = out_bytes;
}

}  // namespace

extern "C" {

int kvs_cpu_frame_version(void) { return kExtendedVersion; }

int kvs_cpu_is_isa_supported(int isa) {
    if (isa == kIsaScalar) return 1;
#if KVS_ARM_NEON
    if (isa == kIsaNeon) return 1;
#endif
#if KVS_X86_SIMD
    if (isa == kIsaAvx2) return __builtin_cpu_supports("avx2") ? 1 : 0;
    if (isa == kIsaAvx512) {
        return (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl"))
                   ? 1
                   : 0;
    }
#endif
    return 0;
}

int kvs_cpu_default_isa(void) {
    if (kvs_cpu_is_isa_supported(kIsaAvx512)) return kIsaAvx512;
    if (kvs_cpu_is_isa_supported(kIsaAvx2)) return kIsaAvx2;
    if (kvs_cpu_is_isa_supported(kIsaNeon)) return kIsaNeon;
    return kIsaScalar;
}

const char* kvs_cpu_isa_name(int isa) {
    switch (isa) {
        case kIsaAvx512: return "avx512";
        case kIsaAvx2: return "avx2";
        case kIsaNeon: return "neon";
        case kIsaScalar: return "scalar";
        default: return "unknown";
    }
}

int kvs_cpu_pool_warmup(int threads) {
    if (threads < 1) return -1;
    ZeroSpinWorkerPool::Instance().Warmup(threads);
    return 0;
}

uint64_t kvs_int4_g64_payload_bytes(uint64_t element_count) {
    return PayloadBytes(element_count);
}

uint64_t kvs_int4_g64_strided_payload_bytes(uint64_t total_channels, uint64_t seq_len) {
    return StridedPayloadBytes(total_channels, seq_len);
}

int kvs_int4_g64_encode_raw(
    const void* src_raw,
    uint64_t element_count,
    int dtype_code,
    void* dst_payload,
    uint64_t dst_capacity,
    int threads,
    int isa) {
    if (dtype_code < 1 || dtype_code > 3) return -1;
    if (isa < 0) isa = kvs_cpu_default_isa();
    if (!kvs_cpu_is_isa_supported(isa)) return -2;
    const uint64_t needed = PayloadBytes(element_count);
    if (dst_capacity < needed) return -3;
    if (element_count == 0) return 0;
    if (!src_raw || !dst_payload) return -1;

    const uint64_t groups = GroupCount(element_count);
    const int use_t = (threads > 1 && groups >= kMinParallelGroups)
                          ? static_cast<int>(std::min<uint64_t>(threads, groups))
                          : 1;
    const auto* src = static_cast<const uint8_t*>(src_raw);
    auto* dst = static_cast<uint8_t*>(dst_payload);

    ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t tid, uint64_t nt) {
        const uint64_t per = groups / nt, extra = groups % nt;
        const uint64_t start = tid * per + std::min(tid, extra);
        const uint64_t end = start + per + (tid < extra ? 1u : 0u);
        for (uint64_t g = start; g < end; ++g) {
            EncodeFlatGroup(src, dst, element_count, dtype_code, g, isa);
        }
    });
    return 0;
}

int kvs_int4_g64_encode_strided_raw(
    const void* src_raw,
    uint64_t outer_count,
    uint64_t seq_len,
    uint64_t inner_stride,
    int dtype_code,
    void* dst_payload,
    uint64_t dst_capacity,
    int threads,
    int isa) {
    if (dtype_code < 1 || dtype_code > 3) return -1;
    if (isa < 0) isa = kvs_cpu_default_isa();
    if (!kvs_cpu_is_isa_supported(isa)) return -2;
    const uint64_t total_channels = outer_count * inner_stride;
    const uint64_t needed = StridedPayloadBytes(total_channels, seq_len);
    if (dst_capacity < needed) return -3;
    if (total_channels == 0 || seq_len == 0) return 0;
    if (!src_raw || !dst_payload) return -1;

    const uint64_t ic_strips = inner_stride == 1 ? 1u : (inner_stride + 15u) / 16u;
    const uint64_t total_strips = outer_count * ic_strips;
    const uint64_t total_groups = total_channels * GroupCount(seq_len);
    const int use_t = (threads > 1 && total_groups >= kMinParallelGroups && total_strips > 1)
                          ? static_cast<int>(std::min<uint64_t>(threads, total_strips))
                          : 1;
    const auto* src = static_cast<const uint8_t*>(src_raw);
    auto* dst = static_cast<uint8_t*>(dst_payload);

    ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t tid, uint64_t nt) {
        const uint64_t per = total_strips / nt, extra = total_strips % nt;
        const uint64_t start = tid * per + std::min(tid, extra);
        const uint64_t end = start + per + (tid < extra ? 1u : 0u);
        for (uint64_t s = start; s < end; ++s) {
            const uint64_t o = s / ic_strips;
            const uint64_t ic0 = inner_stride == 1 ? 0u : (s % ic_strips) * 16u;
            const int bc = inner_stride == 1
                               ? 1
                               : static_cast<int>(std::min<uint64_t>(16u, inner_stride - ic0));
            EncodeStridedStrip(src, dst, outer_count, seq_len, inner_stride, dtype_code, isa, o, ic0, bc);
        }
    });
    return 0;
}

int kvs_int4_g64_encode_batch_raw(
    int count,
    const void* const* src_raws,
    const uint64_t* element_counts,
    const int* dtype_codes,
    void* const* dst_payloads,
    const uint64_t* dst_capacities,
    int* out_statuses,
    int threads,
    int isa) {
    if (count < 0) return -1;
    if (count == 0) return 0;
    if (isa < 0) isa = kvs_cpu_default_isa();
    if (!kvs_cpu_is_isa_supported(isa)) return -2;

    int stack_valid[512];
    std::vector<int> heap_valid;
    int* valid_ptr = stack_valid;
    if (count > 512) {
        heap_valid.resize(static_cast<size_t>(count));
        valid_ptr = heap_valid.data();
    }
    int valid_n = 0;
    uint64_t total_groups = 0;

    for (int i = 0; i < count; ++i) {
        const int dt = dtype_codes[i];
        const uint64_t ec = element_counts[i];
        if (dt < 1 || dt > 3) {
            out_statuses[i] = -1;
            continue;
        }
        const uint64_t needed = PayloadBytes(ec);
        if (dst_capacities[i] < needed) {
            out_statuses[i] = -3;
            continue;
        }
        if (ec > 0 && (!src_raws[i] || !dst_payloads[i])) {
            out_statuses[i] = -1;
            continue;
        }
        out_statuses[i] = 0;
        if (ec > 0) {
            valid_ptr[valid_n++] = i;
            total_groups += GroupCount(ec);
        }
    }
    if (valid_n == 0) return 0;

    const int use_t = (threads > 1 && total_groups >= kMinParallelGroups)
                          ? static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(threads), total_groups))
                          : 1;
    if (use_t > 1 && valid_n >= use_t) {
        std::atomic<int> cursor{0};
        ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t, uint64_t) {
            for (;;) {
                const int k = cursor.fetch_add(1, std::memory_order_relaxed);
                if (k >= valid_n) break;
                const int idx = valid_ptr[k];
                const uint64_t ec = element_counts[idx];
                const uint64_t groups = GroupCount(ec);
                const auto* s = static_cast<const uint8_t*>(src_raws[idx]);
                auto* d = static_cast<uint8_t*>(dst_payloads[idx]);
                for (uint64_t g = 0; g < groups; ++g) {
                    EncodeFlatGroup(s, d, ec, dtype_codes[idx], g, isa);
                }
            }
        });
    } else {
        for (int k = 0; k < valid_n; ++k) {
            const int idx = valid_ptr[k];
            out_statuses[idx] = kvs_int4_g64_encode_raw(
                src_raws[idx], element_counts[idx], dtype_codes[idx],
                dst_payloads[idx], dst_capacities[idx], use_t, isa);
        }
    }
    return 0;
}

int kvs_int4_g64_decode_raw(
    const void* src_payload,
    uint64_t src_bytes,
    uint64_t element_count,
    int dtype_code,
    void* dst_raw,
    uint64_t dst_capacity,
    int threads,
    int isa) {
    if (dtype_code < 1 || dtype_code > 3) return -1;
    if (isa < 0) isa = kvs_cpu_default_isa();
    if (!kvs_cpu_is_isa_supported(isa)) return -2;
    const uint64_t expected_src = PayloadBytes(element_count);
    if (src_bytes != expected_src) return -4;
    const uint64_t out_bytes = element_count * ElemBytes(dtype_code);
    if (dst_capacity < out_bytes) return -3;
    if (element_count == 0) return 0;
    if (!src_payload || !dst_raw) return -1;

    const uint64_t groups = GroupCount(element_count);
    const int use_t = (threads > 1 && groups >= kMinParallelGroups)
                          ? static_cast<int>(std::min<uint64_t>(threads, groups))
                          : 1;
    const auto* src = static_cast<const uint8_t*>(src_payload);
    auto* dst = static_cast<uint8_t*>(dst_raw);
    std::atomic<int> bad_meta{0};

    ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t tid, uint64_t nt) {
        const uint64_t per = groups / nt, extra = groups % nt;
        const uint64_t start = tid * per + std::min(tid, extra);
        const uint64_t end = start + per + (tid < extra ? 1u : 0u);
        for (uint64_t g = start; g < end; ++g) {
            if (!DecodeFlatGroup(src, dst, element_count, dtype_code, g, isa)) {
                bad_meta.store(1, std::memory_order_relaxed);
                return;
            }
        }
    });
    return bad_meta.load(std::memory_order_relaxed) ? -5 : 0;
}

int kvs_int4_g64_decode_strided_raw(
    const void* src_payload,
    uint64_t src_bytes,
    uint64_t outer_count,
    uint64_t seq_len,
    uint64_t inner_stride,
    int dtype_code,
    void* dst_raw,
    uint64_t dst_capacity,
    int threads,
    int isa) {
    if (dtype_code < 1 || dtype_code > 3) return -1;
    if (isa < 0) isa = kvs_cpu_default_isa();
    if (!kvs_cpu_is_isa_supported(isa)) return -2;
    const uint64_t total_channels = outer_count * inner_stride;
    const uint64_t expected_src = StridedPayloadBytes(total_channels, seq_len);
    if (src_bytes != expected_src) return -4;
    const uint64_t elem_count = total_channels * seq_len;
    const uint64_t out_bytes = elem_count * ElemBytes(dtype_code);
    if (dst_capacity < out_bytes) return -3;
    if (elem_count == 0) return 0;
    if (!src_payload || !dst_raw) return -1;

    const uint64_t ic_strips = inner_stride == 1 ? 1u : (inner_stride + 15u) / 16u;
    const uint64_t total_strips = outer_count * ic_strips;
    const uint64_t total_groups = total_channels * GroupCount(seq_len);
    const int use_t = (threads > 1 && total_groups >= kMinParallelGroups && total_strips > 1)
                          ? static_cast<int>(std::min<uint64_t>(threads, total_strips))
                          : 1;
    const auto* src = static_cast<const uint8_t*>(src_payload);
    auto* dst = static_cast<uint8_t*>(dst_raw);
    std::atomic<int> bad_meta{0};

    ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t tid, uint64_t nt) {
        const uint64_t per = total_strips / nt, extra = total_strips % nt;
        const uint64_t start = tid * per + std::min(tid, extra);
        const uint64_t end = start + per + (tid < extra ? 1u : 0u);
        for (uint64_t s = start; s < end; ++s) {
            if (bad_meta.load(std::memory_order_relaxed)) return;
            const uint64_t o = s / ic_strips;
            const uint64_t ic0 = inner_stride == 1 ? 0u : (s % ic_strips) * 16u;
            const int bc = inner_stride == 1
                               ? 1
                               : static_cast<int>(std::min<uint64_t>(16u, inner_stride - ic0));
            if (!DecodeStridedStrip(src, dst, outer_count, seq_len, inner_stride, dtype_code, isa, o, ic0, bc)) {
                bad_meta.store(1, std::memory_order_relaxed);
                return;
            }
        }
    });
    return bad_meta.load(std::memory_order_relaxed) ? -5 : 0;
}

int kvs_int4_g64_decode_batch_raw(
    int count,
    const void* const* src_payloads,
    const uint64_t* src_bytes_arr,
    const uint64_t* element_counts,
    const int* dtype_codes,
    void* const* dst_raws,
    const uint64_t* dst_capacities,
    int* out_statuses,
    int threads,
    int isa) {
    if (count < 0) return -1;
    if (count == 0) return 0;
    if (isa < 0) isa = kvs_cpu_default_isa();
    if (!kvs_cpu_is_isa_supported(isa)) return -2;

    int stack_valid[512];
    std::vector<int> heap_valid;
    int* valid_ptr = stack_valid;
    if (count > 512) {
        heap_valid.resize(static_cast<size_t>(count));
        valid_ptr = heap_valid.data();
    }
    int valid_n = 0;
    uint64_t total_groups = 0;

    for (int i = 0; i < count; ++i) {
        const int dt = dtype_codes[i];
        const uint64_t ec = element_counts[i];
        if (dt < 1 || dt > 3) {
            out_statuses[i] = -1;
            continue;
        }
        if (src_bytes_arr[i] != PayloadBytes(ec)) {
            out_statuses[i] = -4;
            continue;
        }
        if (dst_capacities[i] < ec * ElemBytes(dt)) {
            out_statuses[i] = -3;
            continue;
        }
        if (ec > 0 && (!src_payloads[i] || !dst_raws[i])) {
            out_statuses[i] = -1;
            continue;
        }
        out_statuses[i] = 0;
        if (ec > 0) {
            valid_ptr[valid_n++] = i;
            total_groups += GroupCount(ec);
        }
    }
    if (valid_n == 0) return 0;

    const int use_t = (threads > 1 && total_groups >= kMinParallelGroups)
                          ? static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(threads), total_groups))
                          : 1;
    if (use_t > 1 && valid_n >= use_t) {
        std::atomic<int> cursor{0};
        ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t, uint64_t) {
            for (;;) {
                const int k = cursor.fetch_add(1, std::memory_order_relaxed);
                if (k >= valid_n) break;
                const int idx = valid_ptr[k];
                const uint64_t ec = element_counts[idx];
                const uint64_t groups = GroupCount(ec);
                const auto* s = static_cast<const uint8_t*>(src_payloads[idx]);
                auto* d = static_cast<uint8_t*>(dst_raws[idx]);
                for (uint64_t g = 0; g < groups; ++g) {
                    if (!DecodeFlatGroup(s, d, ec, dtype_codes[idx], g, isa)) {
                        out_statuses[idx] = -5;
                        break;
                    }
                }
            }
        });
    } else {
        for (int k = 0; k < valid_n; ++k) {
            const int idx = valid_ptr[k];
            out_statuses[idx] = kvs_int4_g64_decode_raw(
                src_payloads[idx], src_bytes_arr[idx], element_counts[idx],
                dtype_codes[idx], dst_raws[idx], dst_capacities[idx], use_t, isa);
        }
    }
    return 0;
}

int kvs_int4_g64_encode_frames_batch(
    int count,
    KvsG64EncodeJob* jobs,
    int threads,
    int isa) {
    if (count < 0) return -1;
    if (count == 0) return 0;
    if (!jobs) return -1;
    if (isa < 0) isa = kvs_cpu_default_isa();
    if (!kvs_cpu_is_isa_supported(isa)) return -2;

    uint64_t total_elems = 0;
    for (int i = 0; i < count; ++i) {
        total_elems += jobs[i].element_count;
    }
    const int use_t = (threads > 1 && total_elems >= kMinParallelGroups * kGroupSize)
                          ? std::min(64, threads)
                          : 1;
    if (use_t > 1 && count >= use_t) {
        std::atomic<int> cursor{0};
        ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t, uint64_t) {
            for (;;) {
                const int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                if (idx >= count) break;
                ExecuteSingleEncodeFrameJob(jobs[idx], 1, isa);
            }
        });
    } else {
        for (int i = 0; i < count; ++i) {
            ExecuteSingleEncodeFrameJob(jobs[i], use_t, isa);
        }
    }
    return 0;
}

int kvs_int4_g64_decode_frames_batch(
    int count,
    KvsG64DecodeJob* jobs,
    int threads,
    int isa) {
    if (count < 0) return -1;
    if (count == 0) return 0;
    if (!jobs) return -1;
    if (isa < 0) isa = kvs_cpu_default_isa();
    if (!kvs_cpu_is_isa_supported(isa)) return -2;

    const int use_t = (threads > 1) ? std::min(64, threads) : 1;
    if (use_t > 1 && count >= use_t) {
        std::atomic<int> cursor{0};
        ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t, uint64_t) {
            for (;;) {
                const int idx = cursor.fetch_add(1, std::memory_order_relaxed);
                if (idx >= count) break;
                ExecuteSingleDecodeFrameJob(jobs[idx], 1, isa);
            }
        });
    } else {
        for (int i = 0; i < count; ++i) {
            ExecuteSingleDecodeFrameJob(jobs[i], use_t, isa);
        }
    }
    return 0;
}

uint32_t kvs_crc32(const void* data, size_t size) {
    if (!data || size == 0) return 0u;
    return ComputeCrc32Fast(static_cast<const uint8_t*>(data), size);
}

int kvs_fwht_f32(
    float* data,
    uint64_t rows,
    uint64_t dim,
    const float* signs,
    int inverse,
    int threads) {
    if (!data || dim == 0) return -1;
    if (rows == 0 || dim == 1 || (dim & (dim - 1u)) != 0u) return 0;
    const float norm = 1.0f / std::sqrt(static_cast<float>(dim));
    const int use_t = (threads > 1 && rows * dim >= 8192u)
                          ? static_cast<int>(std::min<uint64_t>(threads, rows))
                          : 1;
    ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t tid, uint64_t nt) {
        const uint64_t per = rows / nt, extra = rows % nt;
        const uint64_t start = tid * per + std::min(tid, extra);
        const uint64_t end = start + per + (tid < extra ? 1u : 0u);
        for (uint64_t r = start; r < end; ++r) {
            float* row = data + r * dim;
            if (!inverse && signs) {
                for (uint64_t j = 0; j < dim; ++j) row[j] *= signs[j];
            }
            for (uint64_t h = 1; h < dim; h <<= 1) {
                for (uint64_t base = 0; base < dim; base += (h << 1)) {
                    for (uint64_t j = base; j < base + h; ++j) {
                        const float a = row[j];
                        const float b = row[j + h];
                        row[j] = a + b;
                        row[j + h] = a - b;
                    }
                }
            }
            if (inverse && signs) {
                for (uint64_t j = 0; j < dim; ++j) row[j] *= (norm * signs[j]);
            } else {
                for (uint64_t j = 0; j < dim; ++j) row[j] *= norm;
            }
        }
    });
    return 0;
}

int kvs_asym_int4_pack_f32(
    const float* src,
    uint64_t element_count,
    uint32_t group_size,
    uint8_t* dst_payload,
    uint64_t dst_capacity,
    int threads) {
    if (group_size == 0 || (group_size & 1u) != 0u) return -1;
    if (element_count == 0) return 0;
    if (!src || !dst_payload) return -1;
    const uint64_t groups = (element_count + group_size - 1u) / group_size;
    const uint64_t packed_bytes = (element_count + 1u) / 2u;
    const uint64_t needed = packed_bytes + groups * 8u;
    if (dst_capacity < needed) return -3;

    auto* meta = reinterpret_cast<float*>(dst_payload + packed_bytes);
    const int use_t = (threads > 1 && groups >= 128u)
                          ? static_cast<int>(std::min<uint64_t>(threads, groups))
                          : 1;
    ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t tid, uint64_t nt) {
        const uint64_t per = groups / nt, extra = groups % nt;
        const uint64_t start = tid * per + std::min(tid, extra);
        const uint64_t end = start + per + (tid < extra ? 1u : 0u);
        for (uint64_t g = start; g < end; ++g) {
            const uint64_t base = g * group_size;
            const uint64_t n = std::min<uint64_t>(group_size, element_count - base);
            float lo = src[base], hi = src[base];
            for (uint64_t i = 1; i < n; ++i) {
                const float v = src[base + i];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            const float span = hi - lo;
            const float scale = span > 1e-12f ? (span / 15.0f) : 0.0f;
            const float inv = span > 1e-12f ? (15.0f / span) : 0.0f;
            meta[2 * g] = scale;
            meta[2 * g + 1] = lo;
            uint8_t* out = dst_payload + base / 2u;
            const uint64_t pairs = n / 2u;
            for (uint64_t k = 0; k < pairs; ++k) {
                int a = static_cast<int>(std::nearbyint(std::min(15.0f, std::max(0.0f, (src[base + 2 * k] - lo) * inv))));
                int b = static_cast<int>(std::nearbyint(std::min(15.0f, std::max(0.0f, (src[base + 2 * k + 1] - lo) * inv))));
                out[k] = static_cast<uint8_t>((a & 15) | ((b & 15) << 4));
            }
            if (n & 1u) {
                int a = static_cast<int>(std::nearbyint(std::min(15.0f, std::max(0.0f, (src[base + n - 1] - lo) * inv))));
                out[pairs] = static_cast<uint8_t>(a & 15);
            }
        }
    });
    return 0;
}

int kvs_asym_int4_unpack_f32(
    const uint8_t* src_payload,
    uint64_t src_bytes,
    uint64_t element_count,
    uint32_t group_size,
    float* dst,
    int threads) {
    if (group_size == 0 || (group_size & 1u) != 0u) return -1;
    if (element_count == 0) return 0;
    if (!src_payload || !dst) return -1;
    const uint64_t groups = (element_count + group_size - 1u) / group_size;
    const uint64_t packed_bytes = (element_count + 1u) / 2u;
    if (src_bytes != packed_bytes + groups * 8u) return -4;

    const auto* meta = reinterpret_cast<const float*>(src_payload + packed_bytes);
    const int use_t = (threads > 1 && groups >= 128u)
                          ? static_cast<int>(std::min<uint64_t>(threads, groups))
                          : 1;
    ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t tid, uint64_t nt) {
        const uint64_t per = groups / nt, extra = groups % nt;
        const uint64_t start = tid * per + std::min(tid, extra);
        const uint64_t end = start + per + (tid < extra ? 1u : 0u);
        for (uint64_t g = start; g < end; ++g) {
            const uint64_t base = g * group_size;
            const uint64_t n = std::min<uint64_t>(group_size, element_count - base);
            const float scale = meta[2 * g];
            const float lo = meta[2 * g + 1];
            const uint8_t* in = src_payload + base / 2u;
            const uint64_t pairs = n / 2u;
            for (uint64_t k = 0; k < pairs; ++k) {
                const uint8_t bv = in[k];
                dst[base + 2 * k] = static_cast<float>(bv & 15) * scale + lo;
                dst[base + 2 * k + 1] = static_cast<float>(bv >> 4) * scale + lo;
            }
            if (n & 1u) {
                dst[base + n - 1] = static_cast<float>(in[pairs] & 15) * scale + lo;
            }
        }
    });
    return 0;
}

int kvs_fp8_e4m3_encode_f32(
    const float* src,
    uint64_t element_count,
    float inv_scale,
    uint8_t* dst_u8,
    int threads) {
    if (element_count == 0) return 0;
    if (!src || !dst_u8) return -1;
    const int use_t = (threads > 1 && element_count >= 16384u)
                          ? static_cast<int>(std::min<uint64_t>(threads, element_count / 4096u))
                          : 1;
    ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t tid, uint64_t nt) {
        const uint64_t per = element_count / nt, extra = element_count % nt;
        const uint64_t start = tid * per + std::min(tid, extra);
        const uint64_t end = start + per + (tid < extra ? 1u : 0u);
        for (uint64_t i = start; i < end; ++i) {
            const float x = src[i] * inv_scale;
            uint32_t bits = 0;
            std::memcpy(&bits, &x, 4);
            const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
            float ax = std::abs(x);
            if (!std::isfinite(ax)) ax = 448.0f;
            if (ax > 448.0f) ax = 448.0f;
            if (ax < 0.015625f) {
                int sub = static_cast<int>(std::nearbyint(ax * 512.0f));
                if (sub < 0) sub = 0;
                if (sub > 7) sub = 7;
                dst_u8[i] = static_cast<uint8_t>(sign | static_cast<uint8_t>(sub));
            } else {
                int exp_u = 0;
                float frac = std::frexp(ax, &exp_u);
                frac *= 2.0f;
                --exp_u;
                int exp_b = exp_u + 7;
                int mant = static_cast<int>(std::nearbyint((frac - 1.0f) * 8.0f));
                if (mant >= 8) {
                    mant = 0;
                    ++exp_b;
                }
                if (exp_b <= 0) {
                    dst_u8[i] = sign;
                } else if (exp_b > 15 || (exp_b == 15 && mant > 6)) {
                    dst_u8[i] = static_cast<uint8_t>(sign | 0x7eu);
                } else {
                    dst_u8[i] = static_cast<uint8_t>(sign | (static_cast<uint8_t>(exp_b) << 3) | static_cast<uint8_t>(mant));
                }
            }
        }
    });
    return 0;
}

int kvs_fp8_e4m3_decode_f32(
    const uint8_t* src_u8,
    uint64_t element_count,
    float scale,
    float* dst_f32,
    int threads) {
    if (element_count == 0) return 0;
    if (!src_u8 || !dst_f32) return -1;
    alignas(64) float lut[256];
    for (int b = 0; b < 256; ++b) {
        const float s = (b & 0x80) ? -scale : scale;
        const int exp = (b >> 3) & 0x0f;
        const int mant = b & 0x07;
        if (exp == 0) {
            lut[b] = s * (static_cast<float>(mant) * (1.0f / 512.0f));
        } else {
            lut[b] = s * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
        }
    }
    const int use_t = (threads > 1 && element_count >= 16384u)
                          ? static_cast<int>(std::min<uint64_t>(threads, element_count / 4096u))
                          : 1;
    ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t tid, uint64_t nt) {
        const uint64_t per = element_count / nt, extra = element_count % nt;
        const uint64_t start = tid * per + std::min(tid, extra);
        const uint64_t end = start + per + (tid < extra ? 1u : 0u);
        for (uint64_t i = start; i < end; ++i) {
            dst_f32[i] = lut[src_u8[i]];
        }
    });
    return 0;
}

}  // extern "C"
