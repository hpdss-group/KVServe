#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {

// Supported ISA codes: 0 = scalar, 1 = neon, 2 = avx2, 5 = avx512
int kvs_cpu_default_isa(void);
int kvs_cpu_is_isa_supported(int isa);
const char* kvs_cpu_isa_name(int isa);

// Compute exact payload bytes for Group64 asymmetric INT4 + 1-outlier (G64-O1)
uint64_t kvs_int4_g64_payload_bytes(uint64_t element_count);

// Encode raw payload (no header, caller handles 64B MCKVHDR1 or MCINT4 header):
// dtype_code: 1 = bf16, 2 = fp32, 3 = fp16
// Returns 0 on success, <0 on invalid argument / unsupported ISA.
int kvs_int4_g64_encode_raw(
    const void* src_raw,
    uint64_t element_count,
    int dtype_code,
    void* dst_payload,
    uint64_t dst_capacity,
    int threads,
    int isa);

// Batch 16-slot encode into pre-allocated destination payload buffers using std::thread pool (0 libgomp):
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

// Decode raw payload into pre-allocated destination buffer:
int kvs_int4_g64_decode_raw(
    const void* src_payload,
    uint64_t src_bytes,
    uint64_t element_count,
    int dtype_code,
    void* dst_raw,
    uint64_t dst_capacity,
    int threads,
    int isa);

// Batch 16-slot decode into pre-allocated destination buffers using std::thread pool (0 libgomp):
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

// Fast IEEE CRC32
uint32_t kvs_crc32(const void* data, size_t size);

}  // extern "C"
