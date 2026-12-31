#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {

// Supported ISA codes: 0 = scalar, 1 = neon, 2 = avx2, 5 = avx512
int kvs_cpu_frame_version(void);
int kvs_cpu_default_isa(void);
int kvs_cpu_is_isa_supported(int isa);
const char* kvs_cpu_isa_name(int isa);

// Pre-warm persistent C++17 worker threads (zero-spin condition_variable pool, 0 libgomp)
int kvs_cpu_pool_warmup(int threads);

// Compute exact payload bytes for flat 1D Group64 asymmetric INT4 + 1-outlier (G64-O1)
uint64_t kvs_int4_g64_payload_bytes(uint64_t element_count);

// Compute exact payload bytes for 2D strided Channel-Major G64-O1 (no fake 64-padding)
uint64_t kvs_int4_g64_strided_payload_bytes(uint64_t total_channels, uint64_t seq_len);

// Encode flat 1D raw payload (no header):
// dtype_code: 1 = bf16, 2 = fp32, 3 = fp16
// Returns 0 on success, <0 on invalid argument / unsupported ISA / insufficient capacity.
int kvs_int4_g64_encode_raw(
    const void* src_raw,
    uint64_t element_count,
    int dtype_code,
    void* dst_payload,
    uint64_t dst_capacity,
    int threads,
    int isa);

// Encode 2D strided Channel-Major raw payload directly without Python transpose or fake padding:
// Tensor layout viewed as (outer_count, seq_len, inner_stride), total_channels = outer_count * inner_stride.
// Each channel independently quantizes along seq_len in groups of 64 plus an exact tail group (rem = seq_len % 64).
int kvs_int4_g64_encode_strided_raw(
    const void* src_raw,
    uint64_t outer_count,
    uint64_t seq_len,
    uint64_t inner_stride,
    int dtype_code,
    void* dst_payload,
    uint64_t dst_capacity,
    int threads,
    int isa);

// Batch flat 1D encode into pre-allocated destination payload buffers (0 dynamic heap alloc on hot path):
int kvs_int4_g64_encode_batch_raw(
    int count,
    const void* const* src_raws,
    const uint64_t* element_counts,
    const int* dtype_codes,
    void* const* dst_payloads,
    const uint64_t* dst_capacities,
    int* out_statuses,
    int threads,
    int isa);

// Decode flat 1D raw payload into pre-allocated destination buffer:
int kvs_int4_g64_decode_raw(
    const void* src_payload,
    uint64_t src_bytes,
    uint64_t element_count,
    int dtype_code,
    void* dst_raw,
    uint64_t dst_capacity,
    int threads,
    int isa);

// Decode 2D strided Channel-Major raw payload directly into (outer_count, seq_len, inner_stride):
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
    int isa);

// Batch flat 1D decode into pre-allocated destination buffers (0 dynamic heap alloc on hot path):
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
    int isa);

// Fused multi-layer MCKVHDR1 frame encode job descriptor (supports mixed K strided + V flat + auto raw-passthrough)
struct KvsG64EncodeJob {
    const void* src_raw;
    void* dst_frame;
    uint64_t dst_capacity;
    uint64_t element_count;
    uint64_t outer_count;
    uint64_t seq_len;
    uint64_t inner_stride;
    uint32_t codec_id_tag;
    uint32_t dims[4];
    uint16_t group_size;
    uint8_t dtype_code;
    uint8_t state_kind_code;
    uint8_t component_code;
    uint8_t strided_channel_major;
    uint8_t token_axis_enc;     // ((token_axis + 1) & 3) when strided_channel_major != 0
    uint8_t force_passthrough;  // 1 = L_PD short-request passthrough
    uint8_t validate_crc;       // 1 = compute payload CRC32 & set FLAG_CRC32_PRESENT
    uint8_t refine_k;           // Flat BF16 paged K, one residual bit per element
    uint64_t out_written_bytes;
    int32_t out_status;
    int32_t reserved1;
};

int kvs_int4_g64_encode_frames_batch(
    int count,
    KvsG64EncodeJob* jobs,
    int threads,
    int isa);

// Fused multi-layer MCKVHDR1 frame decode job descriptor (supports G64-O1 flat, strided, and raw-passthrough)
struct KvsG64DecodeJob {
    const void* src_frame;
    uint64_t src_frame_bytes;
    void* dst_raw;
    uint64_t dst_capacity;
    uint32_t primary_codec_tag;
    uint32_t alt_codec_tag_0;
    uint32_t alt_codec_tag_1;
    uint8_t expected_dtype_code;     // 0 = accept any valid header dtype
    uint8_t validate_crc;            // 1 = verify payload_crc32 if FLAG_CRC32_PRESENT
    uint16_t reserved0;
    uint64_t expected_element_count; // 0 = accept any valid header element_count
    uint64_t out_decoded_bytes;
    int32_t out_status;              // 0=ok, -3=capacity, -4=corrupt/mismatch, -5=fallback_needed
    int32_t reserved1;
};

int kvs_int4_g64_decode_frames_batch(
    int count,
    KvsG64DecodeJob* jobs,
    int threads,
    int isa);

// Fast C++17 in-place Rademacher-signed Fast Walsh-Hadamard Transform over (rows, dim) FP32 matrix
int kvs_fwht_f32(
    float* data,
    uint64_t rows,
    uint64_t dim,
    const float* signs,
    int inverse,
    int threads);

// Fast C++17 general Asymmetric Group-INT4 pack / unpack ([packed_nibbles || fp32(scale, min) * groups])
int kvs_asym_int4_pack_f32(
    const float* src,
    uint64_t element_count,
    uint32_t group_size,
    uint8_t* dst_payload,
    uint64_t dst_capacity,
    int threads);

int kvs_asym_int4_unpack_f32(
    const uint8_t* src_payload,
    uint64_t src_bytes,
    uint64_t element_count,
    uint32_t group_size,
    float* dst,
    int threads);

// Fast C++17 IEEE FP32 <-> FP8 E4M3FN tensor-scaled pack / unpack
int kvs_fp8_e4m3_encode_f32(
    const float* src,
    uint64_t element_count,
    float inv_scale,
    uint8_t* dst_u8,
    int threads);

int kvs_fp8_e4m3_decode_f32(
    const uint8_t* src_u8,
    uint64_t element_count,
    float scale,
    float* dst_f32,
    int threads);

// Fast slicing-by-8 IEEE 802.3 CRC32
uint32_t kvs_crc32(const void* data, size_t size);

}  // extern "C"
