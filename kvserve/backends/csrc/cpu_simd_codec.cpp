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

inline size_t ElemBytes(int dtype_code) {
    return dtype_code == 2 ? 4 : 2;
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

void EncodeGroupScalar(const uint8_t* src, uint8_t* packed, uint64_t elem_count, int dtype, uint64_t g) {
    const uint64_t base = g * kGroupSize;
    const int n = static_cast<int>(std::min<uint64_t>(kGroupSize, elem_count - base));
    uint8_t* out = packed + base / 2;
    uint8_t* meta = packed + PackedBytes(elem_count) + g * kMetaBytes;

    float vals[kGroupSize]{};
    for (int i = 0; i < n; ++i) {
        vals[i] = ReadElem(src, base + i, dtype);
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

bool DecodeGroupScalar(const uint8_t* packed, uint8_t* dst, uint64_t elem_count, int dtype, uint64_t g) {
    const uint64_t base = g * kGroupSize;
    const int n = static_cast<int>(std::min<uint64_t>(kGroupSize, elem_count - base));
    const uint8_t* in = packed + base / 2;
    const uint8_t* meta = packed + PackedBytes(elem_count) + g * kMetaBytes;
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
        WriteElem(dst, base + 2 * k, dtype, static_cast<float>(bv & 15) * scale + q_min);
        WriteElem(dst, base + 2 * k + 1, dtype, static_cast<float>(bv >> 4) * scale + q_min);
    }
    if (n & 1) {
        WriteElem(dst, base + n - 1, dtype, static_cast<float>(in[pairs] & 15) * scale + q_min);
    }
    WriteElem(dst, base + out_idx, dtype, out_val);
    return true;
}

#if KVS_ARM_NEON
inline float32x4_t Load4Neon(const uint8_t* p, uint64_t idx, int dtype) {
    if (dtype == 1) {  // bf16 -> fp32 via u16 shift left 16
        uint16x4_t h = vld1_u16(reinterpret_cast<const uint16_t*>(p + 2 * idx));
        uint32x4_t u = vshll_n_u16(h, 16);
        return vreinterpretq_f32_u32(u);
    }
    if (dtype == 3) {  // fp16 -> fp32 hardware vcvt_f32_f16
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
    // bf16 round-to-nearest-even matching Scalar/AVX2/AVX-512 bit-for-bit
    uint32x4_t b = vreinterpretq_u32_f32(v);
    uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
    uint32x4_t is_spec = vceqq_u32(vandq_u32(b, exp_mask), exp_mask);
    uint32x4_t lsb = vandq_u32(vshrq_n_u32(b, 16), vdupq_n_u32(1u));
    uint32x4_t rounded = vaddq_u32(b, vaddq_u32(vdupq_n_u32(0x7fffu), lsb));
    uint32x4_t chosen = vbslq_u32(is_spec, b, rounded);
    uint16x4_t out = vshrn_n_u32(chosen, 16);
    vst1_u16(reinterpret_cast<uint16_t*>(p + 2 * idx), out);
}

bool EncodeGroupNeon(const uint8_t* src, uint8_t* packed, uint64_t elem_count, int dtype, uint64_t g) {
    const uint64_t base = g * kGroupSize;
    uint8_t* out = packed + base / 2;
    uint8_t* meta = packed + PackedBytes(elem_count) + g * kMetaBytes;

    float32x4_t x[16];
    uint32x4_t abs_mask = vdupq_n_u32(0x7fffffffu);
    uint32x4_t abs_max = vdupq_n_u32(0);
    for (int i = 0; i < 16; ++i) {
        x[i] = Load4Neon(src, base + 4 * i, dtype);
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

bool DecodeGroupNeon(const uint8_t* packed, uint8_t* dst, uint64_t elem_count, int dtype, uint64_t g) {
    const uint64_t base = g * kGroupSize;
    const uint8_t* in = packed + base / 2;
    const uint8_t* meta = packed + PackedBytes(elem_count) + g * kMetaBytes;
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
        uint8x16x2_t zipped = vzipq_u8(lo, hi);  // 32 unpacked nibbles in order
        for (int part = 0; part < 2; ++part) {
            uint8x16_t vec16 = zipped.val[part];
            uint16x8_t u16_lo = vmovl_u8(vget_low_u8(vec16));
            uint16x8_t u16_hi = vmovl_u8(vget_high_u8(vec16));
            float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_lo)));
            float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_lo)));
            float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_hi)));
            float32x4_t f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_hi)));
            uint64_t off = base + half * 32 + part * 16;
            Store4Neon(dst, off + 0, dtype, vaddq_f32(vmulq_f32(f0, vscale), vmin));
            Store4Neon(dst, off + 4, dtype, vaddq_f32(vmulq_f32(f1, vscale), vmin));
            Store4Neon(dst, off + 8, dtype, vaddq_f32(vmulq_f32(f2, vscale), vmin));
            Store4Neon(dst, off + 12, dtype, vaddq_f32(vmulq_f32(f3, vscale), vmin));
        }
    }
    WriteElem(dst, base + out_idx, dtype, out_val);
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

KVS_TARGET_AVX2 bool EncodeGroupAvx2(const uint8_t* src, uint8_t* packed, uint64_t elem_count, int dtype, uint64_t g) {
    const uint64_t base = g * kGroupSize;
    uint8_t* out = packed + base / 2;
    uint8_t* meta = packed + PackedBytes(elem_count) + g * kMetaBytes;

    __m256 x[8];
    const __m256i abs_mask = _mm256_set1_epi32(0x7fffffff);
    const __m256i inf_bits = _mm256_set1_epi32(0x7f800000);
    __m256i non_finite = _mm256_setzero_si256();
    for (int i = 0; i < 8; ++i) {
        x[i] = Load8Avx2(src, base + 8 * i, dtype);
        __m256i ab = _mm256_and_si256(_mm256_castps_si256(x[i]), abs_mask);
        // ab >= 0x7f800000 <=> ab > 0x7f7fffff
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

KVS_TARGET_AVX512 bool EncodeGroupAvx512(const uint8_t* src, uint8_t* packed, uint64_t elem_count, int dtype, uint64_t g) {
    const uint64_t base = g * kGroupSize;
    uint8_t* out = packed + base / 2;
    uint8_t* meta = packed + PackedBytes(elem_count) + g * kMetaBytes;

    __m512 x[4];
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    const __m512i max_fin = _mm512_set1_epi32(0x7f7fffff);
    __mmask16 bad_mask = 0;
    for (int i = 0; i < 4; ++i) {
        if (dtype == 1) {
            __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2 * (base + 16 * i)));
            x[i] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
        } else if (dtype == 3) {
            __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2 * (base + 16 * i)));
            x[i] = _mm512_cvtph_ps(h);
        } else {
            x[i] = _mm512_loadu_ps(reinterpret_cast<const float*>(src + 4 * (base + 16 * i)));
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

    const __m512 vmin = _mm512_set1_ps(q_min);
    const __m512 vinv = _mm512_set1_ps(inv_scale);
    const __m512 v0 = _mm512_setzero_ps(), v15 = _mm512_set1_ps(15.0f);
    for (int i = 0; i < 4; ++i) {
        __m512 s = _mm512_mul_ps(_mm512_sub_ps(x[i], vmin), vinv);
        s = _mm512_min_ps(_mm512_max_ps(s, v0), v15);
        s = _mm512_roundscale_ps(s, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512i qi = _mm512_cvtps_epi32(s);
        __m128i q8 = _mm512_cvtepi32_epi8(qi);
        alignas(16) uint8_t nibbles[16];
        _mm_store_si128(reinterpret_cast<__m128i*>(nibbles), q8);
        for (int k = 0; k < 8; ++k) {
            out[i * 8 + k] = static_cast<uint8_t>((nibbles[2 * k] & 15) | ((nibbles[2 * k + 1] & 15) << 4));
        }
    }
    return true;
}

KVS_TARGET_AVX2 bool DecodeGroupAvx2(const uint8_t* packed, uint8_t* dst, uint64_t elem_count, int dtype, uint64_t g) {
    const uint64_t base = g * kGroupSize;
    const uint8_t* in = packed + base / 2;
    const uint8_t* meta = packed + PackedBytes(elem_count) + g * kMetaBytes;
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
        Store8Avx2(dst, base + k, dtype, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(l)), vscale), vmin));
        Store8Avx2(dst, base + k + 8, dtype, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(l, 8))), vscale), vmin));
        Store8Avx2(dst, base + k + 16, dtype, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(h)), vscale), vmin));
        Store8Avx2(dst, base + k + 24, dtype, _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(h, 8))), vscale), vmin));
    }
    WriteElem(dst, base + out_idx, dtype, out_val);
    return true;
}

KVS_TARGET_AVX512 bool DecodeGroupAvx512(const uint8_t* packed, uint8_t* dst, uint64_t elem_count, int dtype, uint64_t g) {
    const uint64_t base = g * kGroupSize;
    const uint8_t* in = packed + base / 2;
    const uint8_t* meta = packed + PackedBytes(elem_count) + g * kMetaBytes;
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
            _mm512_storeu_ps(dst + 4 * (base + k), out0);
            _mm512_storeu_ps(dst + 4 * (base + k + 16), out1);
        } else if (dtype == 3) {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * (base + k)),
                                _mm512_cvtps_ph(out0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * (base + k + 16)),
                                _mm512_cvtps_ph(out1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        } else {
            for (int sub = 0; sub < 2; ++sub) {
                const __m512 v = sub == 0 ? out0 : out1;
                const __m512i bi = _mm512_castps_si512(v);
                const __mmask16 spec = _mm512_cmpeq_epi32_mask(
                    _mm512_and_si512(bi, _mm512_set1_epi32(0x7f800000)), _mm512_set1_epi32(0x7f800000));
                __m512i r = _mm512_add_epi32(
                    bi, _mm512_add_epi32(_mm512_set1_epi32(0x7fff),
                                         _mm512_and_si512(_mm512_srli_epi32(bi, 16), _mm512_set1_epi32(1))));
                r = _mm512_mask_mov_epi32(r, spec, bi);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 2 * (base + k + 16 * sub)),
                                    _mm512_cvtepi32_epi16(_mm512_srli_epi32(r, 16)));
            }
        }
    }
    WriteElem(dst, base + out_idx, dtype, out_val);
    return true;
}
#endif  // KVS_X86_SIMD

inline void EncodeGroupDispatch(const uint8_t* src, uint8_t* packed, uint64_t elem_count, int dtype, uint64_t g, int isa) {
    const uint64_t rem = std::min<uint64_t>(kGroupSize, elem_count - g * kGroupSize);
    if (rem == kGroupSize) {
#if KVS_ARM_NEON
        if (isa == kIsaNeon && EncodeGroupNeon(src, packed, elem_count, dtype, g)) return;
#endif
#if KVS_X86_SIMD
        if (isa == kIsaAvx512 && EncodeGroupAvx512(src, packed, elem_count, dtype, g)) return;
        if (isa == kIsaAvx2 && EncodeGroupAvx2(src, packed, elem_count, dtype, g)) return;
#endif
    }
    EncodeGroupScalar(src, packed, elem_count, dtype, g);
}

inline bool DecodeGroupDispatch(const uint8_t* packed, uint8_t* dst, uint64_t elem_count, int dtype, uint64_t g, int isa) {
    const uint64_t rem = std::min<uint64_t>(kGroupSize, elem_count - g * kGroupSize);
    if (rem == kGroupSize) {
#if KVS_ARM_NEON
        if (isa == kIsaNeon) {
            return DecodeGroupNeon(packed, dst, elem_count, dtype, g);
        }
#endif
#if KVS_X86_SIMD
        if (isa == kIsaAvx512) {
            return DecodeGroupAvx512(packed, dst, elem_count, dtype, g);
        }
        if (isa == kIsaAvx2) {
            return DecodeGroupAvx2(packed, dst, elem_count, dtype, g);
        }
#endif
    }
    return DecodeGroupScalar(packed, dst, elem_count, dtype, g);
}

// Reusable std::thread pool with ZERO libgomp spin-wait storms (condition_variable parked workers, PID fork-safe)
class ZeroSpinWorkerPool {
public:
    using TaskFn = void (*)(void*, uint64_t, uint64_t);

    static ZeroSpinWorkerPool& Instance() {
        static ZeroSpinWorkerPool* const pool = Create();
        return *pool;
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
        explicit State(uint64_t pid) : owner_pid(pid) {}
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

    void Dispatch(int threads, TaskFn fn, void* ctx) {
        const uint64_t nt = static_cast<uint64_t>(std::min(64, std::max(1, threads)));
        State* s = EnsureState();
        std::lock_guard<std::mutex> d_lk(s->dispatch_mu);
        {
            std::unique_lock<std::mutex> lk(s->mu);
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

// Precomputed 256-entry IEEE 802.3 CRC32 table
struct CrcTable {
    uint32_t table[256]{};
    constexpr CrcTable() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
    }
};
constexpr CrcTable kCrcTable{};

}  // namespace

extern "C" {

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

uint64_t kvs_int4_g64_payload_bytes(uint64_t element_count) {
    return PayloadBytes(element_count);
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
            EncodeGroupDispatch(src, dst, element_count, dtype_code, g, isa);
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

    std::vector<int> valid_items;
    valid_items.reserve(static_cast<size_t>(count));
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
            valid_items.push_back(i);
            total_groups += GroupCount(ec);
        }
    }
    if (valid_items.empty()) return 0;

    const int use_t = (threads > 1 && total_groups >= kMinParallelGroups)
                          ? static_cast<int>(std::min<size_t>(static_cast<size_t>(threads),
                                                              static_cast<size_t>(total_groups)))
                          : 1;
    if (use_t > 1 && valid_items.size() >= static_cast<size_t>(use_t)) {
        ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t tid, uint64_t nt) {
            for (size_t k = tid; k < valid_items.size(); k += nt) {
                const int idx = valid_items[k];
                const uint64_t ec = element_counts[idx];
                const uint64_t groups = GroupCount(ec);
                const auto* s = static_cast<const uint8_t*>(src_raws[idx]);
                auto* d = static_cast<uint8_t*>(dst_payloads[idx]);
                for (uint64_t g = 0; g < groups; ++g) {
                    EncodeGroupDispatch(s, d, ec, dtype_codes[idx], g, isa);
                }
            }
        });
    } else {
        for (int idx : valid_items) {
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
            if (!DecodeGroupDispatch(src, dst, element_count, dtype_code, g, isa)) {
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

    std::vector<int> valid_items;
    valid_items.reserve(static_cast<size_t>(count));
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
            valid_items.push_back(i);
            total_groups += GroupCount(ec);
        }
    }
    if (valid_items.empty()) return 0;

    const int use_t = (threads > 1 && total_groups >= kMinParallelGroups)
                          ? static_cast<int>(std::min<size_t>(static_cast<size_t>(threads),
                                                              static_cast<size_t>(total_groups)))
                          : 1;
    if (use_t > 1 && valid_items.size() >= static_cast<size_t>(use_t)) {
        ZeroSpinWorkerPool::Instance().Run(use_t, [&](uint64_t tid, uint64_t nt) {
            for (size_t k = tid; k < valid_items.size(); k += nt) {
                const int idx = valid_items[k];
                const uint64_t ec = element_counts[idx];
                const uint64_t groups = GroupCount(ec);
                const auto* s = static_cast<const uint8_t*>(src_payloads[idx]);
                auto* d = static_cast<uint8_t*>(dst_raws[idx]);
                for (uint64_t g = 0; g < groups; ++g) {
                    if (!DecodeGroupDispatch(s, d, ec, dtype_codes[idx], g, isa)) {
                        out_statuses[idx] = -5;
                        break;
                    }
                }
            }
        });
    } else {
        for (int idx : valid_items) {
            out_statuses[idx] = kvs_int4_g64_decode_raw(
                src_payloads[idx], src_bytes_arr[idx], element_counts[idx],
                dtype_codes[idx], dst_raws[idx], dst_capacities[idx], use_t, isa);
        }
    }
    return 0;
}

uint32_t kvs_crc32(const void* data, size_t size) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < size; ++i) {
        crc = kCrcTable.table[(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
    }
    return ~crc;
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
            if (ax < 0.015625f) {  // 2^-6
                int sub = static_cast<int>(std::nearbyint(ax * 512.0f));
                if (sub < 0) sub = 0;
                if (sub > 7) sub = 7;
                dst_u8[i] = static_cast<uint8_t>(sign | static_cast<uint8_t>(sub));
            } else {
                int exp_u = 0;
                float frac = std::frexp(ax, &exp_u);  // ax = frac * 2^exp_u, frac in [0.5, 1)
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
                    dst_u8[i] = static_cast<uint8_t>(sign | 0x7eu);  // 448.0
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
