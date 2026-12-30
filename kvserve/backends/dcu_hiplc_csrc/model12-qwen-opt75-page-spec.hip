#include <type_traits>
#include "qwen-d256-packed.h"
// Qwen TP4: one local FP8 head of width 256, four 64-token pages per group.
#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {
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

__device__ __forceinline__ int column(int lane, int stripe) {
    return 2 * lane + (stripe / 2) * 64 + (stripe % 2);
}

__device__ __forceinline__ void outer_butterfly(float (&values)[Stripes]) {
    #pragma unroll
    for (int step = 2; step < Stripes; step *= 2) {
        #pragma unroll
        for (int i = 0; i < Stripes; ++i) {
            if (!(i & step)) {
                const float a = values[i], b = values[i + step];
                values[i] = bf_round(a + b);
                values[i + step] = bf_round(a - b);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < Stripes; ++i) values[i] = bf_round(values[i] * 0.0625f);
}

__device__ __forceinline__ void local_and_wave(float& a, float& b, int lane) {
    const float x = bf_round(a+b), y = bf_round(a-b);
    a=x;
    b=y;
    qwen_packed::butterfly_stripes<Lanes>(a,b,lane,
        [] __device__ (float f) { return bf_bits(f); },
        [] __device__ (uint16_t bits) { return bf_value(bits); });
}


template<bool ChannelMajor>
__device__ __forceinline__ void forward(const uint16_t* cache, const int64_t* pages,
        const uint16_t* signs, const uint16_t*, int token, int lane,
        float (&values)[Stripes]) {
    static_assert(!ChannelMajor, "Paired BF16 loads require token-major pages");
    const int64_t page = pages[token / Page];
    #pragma unroll
    for (int i=0;i<Stripes;i+=2) {
        const int d=column(lane,i);
        uint32_t x,sgn;
        __builtin_memcpy(&x,cache+physical<false>(page,token % Page,d),sizeof(x));
        __builtin_memcpy(&sgn,signs+d,sizeof(sgn));
        x ^= sgn & 0x80008000u;
        float a=bf_value(uint16_t(x)), b=bf_value(uint16_t(x>>16));
        local_and_wave(a,b,lane);
        values[i]=a;
        values[i+1]=b;
    }
    outer_butterfly(values);
}


__device__ __forceinline__ void forward_row(
        const uint16_t* source, const uint16_t* signs, int lane, float (&values)[Stripes]) {
    #pragma unroll
    for (int i=0;i<Stripes;i+=2) {
        const int d=column(lane,i);
        uint32_t x,sgn;
        __builtin_memcpy(&x,source+d,sizeof(x));
        __builtin_memcpy(&sgn,signs+d,sizeof(sgn));
        x ^= sgn & 0x80008000u;
        float a=bf_value(uint16_t(x)), b=bf_value(uint16_t(x>>16));
        local_and_wave(a,b,lane);
        values[i]=a;
        values[i+1]=b;
    }
    outer_butterfly(values);
}


template<bool IsKey>
__device__ __forceinline__ float normalized_span(float lo, float hi, int levels) {
    const float span=bf_round(fmaxf(bf_round(hi - lo), bf_round(1e-5f)));
    if constexpr (IsKey) {
        if (levels==12) return bf_round(span*(1.0f/11.0f));
        if (levels==6) return bf_round(span*(1.0f/5.0f));
    } else {
        if (levels==8) return bf_round(span*(1.0f/7.0f));
        if (levels==4) return bf_round(span*(1.0f/3.0f));
    }
    return bf_round(span/float(levels-1));
}

__device__ __forceinline__ float store_scale(
        uint16_t* minimum, uint16_t* scales, int index, float lo, float hi, int levels) {
    const float scale = normalized_span<true>(lo,hi,levels);
    minimum[index] = bf_bits(lo);
    scales[index] = bf_bits(scale);
    return scale;
}


__device__ __forceinline__ float inverse_scale(float scale) {
    return 1.0f/scale;
}
__device__ __forceinline__ uint8_t code(float value,float lo,float scale,float inv,int levels) {
    const float diff=bf_round(value-lo);
    const float ratio=bf_round(diff*inv);
    return static_cast<uint8_t>(min(levels,max(0,__float2int_rn(ratio))));
}

template<int Threads, bool Packed>
__device__ __forceinline__ void key_tile(
        const int64_t* pointers, const int64_t* pages, const uint16_t* signs,
        const int* precision, const uint16_t* fp8_bf16,
        uint8_t* codes, uint16_t* minimum, uint16_t* scales, int groups, int block) {
    constexpr int Rows = Threads / Lanes;
    constexpr int Repeats = Tokens / Rows;
    int layer = block / groups;
    int group = block % groups;
    const auto* cache = reinterpret_cast<const uint16_t*>(pointers[layer]);
    pages += group * (Tokens / Page);
    signs += layer * Width;
    const int levels = precision[layer];
    int lane = threadIdx.x % Lanes, row = threadIdx.x / Lanes;
    using Extrema = typename std::conditional<Packed,uint32_t,float>::type;
    __shared__ Extrema lows[Rows][Width];
    __shared__ float highs[Packed ? 1 : Rows][Width];
    __shared__ float final_lo[Width], final_scale[Width], final_inv[Width];
    uint32_t values_packed[Repeats][Stripes / 2];
    float lo[Stripes], hi[Stripes];
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        lo[d] = INFINITY;
        hi[d] = -INFINITY;
    }
    #pragma unroll
    for (int i = 0; i < Repeats; ++i) {
        float values[Stripes];
        forward<false>(cache, pages, signs, fp8_bf16, row + i * Rows, lane, values);
        #pragma unroll
        for (int d = 0; d < Stripes; ++d) {
            lo[d] = fminf(lo[d], values[d]);
            hi[d] = fmaxf(hi[d], values[d]);
        }
        #pragma unroll
        for (int d = 0; d < Stripes / 2; ++d)
            values_packed[i][d] = uint32_t(bf_bits(values[2*d])) |
                                  (uint32_t(bf_bits(values[2*d + 1])) << 16);
    }
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        int col = column(lane,d);
        if constexpr (Packed) {
            lows[row][col] = uint32_t(bf_bits(lo[d])) | (uint32_t(bf_bits(hi[d])) << 16);
        } else {
            lows[row][col] = lo[d];
            highs[row][col] = hi[d];
        }
    }
    __syncthreads();
    if (threadIdx.x < Width) {
        int d = threadIdx.x;
        float a = INFINITY, b = -INFINITY;
        #pragma unroll
        for (int i = 0; i < Rows; ++i) {
            if constexpr (Packed) {
                const uint32_t pair = lows[i][d];
                a = fminf(a, bf_value(uint16_t(pair)));
                b = fmaxf(b, bf_value(uint16_t(pair >> 16)));
            } else {
                a = fminf(a, lows[i][d]);
                b = fmaxf(b, highs[i][d]);
            }
        }
        final_lo[d] = a;
        final_scale[d] = store_scale(minimum, scales, block * Width + d, a, b, levels);
        final_inv[d]=inverse_scale(final_scale[d]);
    }
    __syncthreads();
    codes += block * Tokens * Width;
    #pragma unroll
    for (int i = 0; i < Repeats; ++i) {
        int token = row + i * Rows;
        #pragma unroll
        for (int d = 0; d < Stripes; d+=2) {
            const int col=column(lane,d);
            const uint32_t values=values_packed[i][d/2];
            const uint8_t lo=code(bf_value(uint16_t(values)),final_lo[col],final_scale[col],final_inv[col],levels);
            const uint8_t hi=code(bf_value(uint16_t(values>>16)),final_lo[col+1],final_scale[col+1],final_inv[col+1],levels);
            const uint16_t bits=uint16_t(lo)|(uint16_t(hi)<<8);
            __builtin_memcpy(codes+token*Width+col,&bits,sizeof(bits));
        }
    }
}

template<int Threads,int FixedGroups=0>
__device__ __forceinline__ void value_tile(
        const int64_t* pointers, const int64_t* pages, const uint16_t* signs,
        const int* precision, const uint16_t* fp8_bf16,
        uint8_t* codes, uint16_t* minimum, uint16_t* scales, int groups, int block) {
    constexpr int Rows=Threads/Lanes;
    static_assert(Tokens%Rows==0 && Page%Rows==0);
    const int local_row=threadIdx.x/Lanes;
    const int record=block*Rows+local_row;
    // Each block covers up to 16 complete tokens within the same page.
    const int count=FixedGroups>0 ? FixedGroups : groups;
    const int lg=block/(Tokens/Rows), layer=lg/count, group=lg%count;
    const int first_token=(block%(Tokens/Rows))*Rows;
    const int64_t page=pages[group*(Tokens/Page)+first_token/Page];
    const auto* base=reinterpret_cast<const uint16_t*>(pointers[layer])+page*(Page*Width);
    const auto* source=base+((first_token%Page)+local_row)*Width;
    const int lane=threadIdx.x%Lanes;
    float values[Stripes], lo=INFINITY, hi=-INFINITY;
    forward_row(source,signs+layer*Width,lane,values);
    #pragma unroll
    for (int d = 0; d < Stripes; ++d) {
        lo = fminf(lo, values[d]);
        hi = fmaxf(hi, values[d]);
    }
    #pragma unroll
    for (int step = 1; step < Lanes; step *= 2) {
        lo = fminf(lo, __shfl_xor(lo, step, Lanes));
        hi = fmaxf(hi, __shfl_xor(hi, step, Lanes));
    }
    const int levels = precision[layer];
    uint32_t stats = 0;
    float inverse=0.0f;
    if (lane == 0) {
        const float scale = normalized_span<false>(lo,hi,levels);
        const uint16_t low = bf_bits(lo), step = bf_bits(scale);
        minimum[record] = low;
        scales[record] = step;
        stats = uint32_t(low) | (uint32_t(step) << 16);
        inverse=inverse_scale(scale);
    }
    stats = __shfl(stats, 0, Lanes);
    inverse=__shfl(inverse,0,Lanes);
    lo = bf_value(static_cast<uint16_t>(stats));
    const float scale = bf_value(static_cast<uint16_t>(stats >> 16));
    #pragma unroll
    for (int d = 0; d < Stripes; d+=2) {
        const uint16_t bits=uint16_t(code(values[d],lo,scale,inverse,levels)) |
                           (uint16_t(code(values[d+1],lo,scale,inverse,levels))<<8);
        __builtin_memcpy(codes+record*Width+column(lane,d),&bits,sizeof(bits));
    }
}


struct QuantPart {
    const int64_t* pointers;
    const int* precision;
    uint8_t* codes;
    uint16_t* minimum;
    uint16_t* scales;
};
template<int Threads, bool Packed>
__global__ __launch_bounds__(Threads) void joint_front(
        QuantPart k, QuantPart v, const int64_t* pages, const uint16_t* signs, int groups) {
    const int key_tiles = 12 * groups;
    const int block = blockIdx.x;
    if (block < key_tiles) {
        key_tile<Threads,Packed>(k.pointers,pages,signs,k.precision,nullptr,
                                 k.codes,k.minimum,k.scales,groups,block);
    } else {
        value_tile<Threads>(v.pointers,pages,signs,v.precision,nullptr,
                            v.codes,v.minimum,v.scales,groups,block-key_tiles);
    }
}
template<int Threads, bool Packed>
void dispatch(QuantPart k, QuantPart v, const int64_t* pages,
              const uint16_t* signs, int groups, hipStream_t stream) {
    const int layers_groups = 12 * groups;
    const int blocks = layers_groups * (1 + Tokens / (Threads / Lanes));
    joint_front<Threads,Packed><<<blocks,Threads,0,stream>>>(k,v,pages,signs,groups);
}
}
extern "C" int qwen_joint_front(QuantPart k, QuantPart v, const int64_t* pages,
             const uint16_t* signs, int groups, int mode, hipStream_t stream) {
    if (groups<=0) return -1;
    if (mode==0) dispatch<512,false>(k,v,pages,signs,groups,stream);
    else if (mode==1) dispatch<512,true>(k,v,pages,signs,groups,stream);
    else if (mode==2) dispatch<1024,true>(k,v,pages,signs,groups,stream);
    else return -2;
    return int(hipGetLastError());
}
namespace {
template<int Threads>
__global__ __launch_bounds__(Threads) void compact_key(
        QuantPart k, const int64_t* pages, const uint16_t* signs, int groups) {
    key_tile<Threads,true>(k.pointers,pages,signs,k.precision,nullptr,
                          k.codes,k.minimum,k.scales,groups,blockIdx.x);
}
}
extern "C" int qwen_key_packed(QuantPart k, const int64_t* pages,
            const uint16_t* signs, int groups, int threads, hipStream_t stream) {
    if (groups<=0) return -1;
    if (threads==256) compact_key<256><<<12*groups,256,0,stream>>>(k,pages,signs,groups);
    else if (threads==512) compact_key<512><<<12*groups,512,0,stream>>>(k,pages,signs,groups);
    else if (threads==1024) compact_key<1024><<<12*groups,1024,0,stream>>>(k,pages,signs,groups);
    else return -2;
    return int(hipGetLastError());
}

namespace {
template<int Threads,int FixedGroups=0>
__global__ __launch_bounds__(Threads) void wide_value(
        QuantPart v, const int64_t* pages, const uint16_t* signs, int groups) {
    value_tile<Threads,FixedGroups>(v.pointers,pages,signs,v.precision,nullptr,
                         v.codes,v.minimum,v.scales,groups,blockIdx.x);
}
}
extern "C" int qwen_value_wide(QuantPart v, const int64_t* pages,
            const uint16_t* signs, int groups, int threads, hipStream_t stream) {
    if (groups<=0) return -1;
    const int tokens=12*groups*256;
    if (threads==128) wide_value<128><<<tokens/4,128,0,stream>>>(v,pages,signs,groups);
    else if (threads==256) wide_value<256><<<tokens/8,256,0,stream>>>(v,pages,signs,groups);
    else if (threads==512 && groups==8) wide_value<512,8><<<tokens/16,512,0,stream>>>(v,pages,signs,groups);
    else if (threads==512) wide_value<512><<<tokens/16,512,0,stream>>>(v,pages,signs,groups);
    else return -2;
    return int(hipGetLastError());
}
namespace {
template<int Threads>
__global__ __launch_bounds__(Threads) void transform_key(
        QuantPart k, const int64_t* pages, const uint16_t* signs,
        uint16_t* temp, int groups) {
    constexpr int Rows = Threads/Lanes;
    const int lg = blockIdx.x / (Tokens/Rows);
    const int layer=lg/groups, group=lg%groups;
    const int token=(blockIdx.x % (Tokens/Rows))*Rows+threadIdx.x/Lanes;
    const int lane=threadIdx.x%Lanes;
    const auto* input=reinterpret_cast<const uint16_t*>(k.pointers[layer]);
    float values[Stripes];
    forward<false>(input,pages+group*(Tokens/Page),signs+layer*Width,
                   nullptr,token,lane,values);
    auto* row=temp+(lg*Tokens+token)*Width;
    #pragma unroll
    for (int i=0;i<Stripes;i+=2) {
        const int col=column(lane,i);
        const uint32_t bits=uint32_t(bf_bits(values[i])) | (uint32_t(bf_bits(values[i+1]))<<16);
        __builtin_memcpy(row+col,&bits,sizeof(bits));
    }
}

template<int Threads>
__global__ __launch_bounds__(Threads) void quantize_key(
        QuantPart k, const uint16_t* temp, int groups) {
    constexpr int Cols=32;
    constexpr int Rows=Threads/Cols, Repeats=Tokens/Rows;
    const int lg=blockIdx.x/(Width/Cols);
    const int channel_block=blockIdx.x%(Width/Cols);
    const int lane=threadIdx.x%Cols, rank=threadIdx.x/Cols;
    const int col=channel_block*Cols+lane;
    const int levels=k.precision[lg/groups];
    __shared__ uint32_t extremes[Rows][Cols];
    __shared__ uint32_t statistics[Cols];
    __shared__ float inverse_scale_buf[Cols];
    float lo=INFINITY,hi=-INFINITY;
    uint16_t bits[Repeats];
    #pragma unroll
    for (int i=0;i<Repeats;++i) {
        const int token=rank+i*Rows;
        bits[i]=temp[(lg*Tokens+token)*Width+col];
        const float x=bf_value(bits[i]);
        lo=fminf(lo,x);
        hi=fmaxf(hi,x);
    }
    extremes[rank][lane]=uint32_t(bf_bits(lo)) | (uint32_t(bf_bits(hi))<<16);
    __syncthreads();
    if (rank==0) {
        lo=INFINITY;
        hi=-INFINITY;
        #pragma unroll
        for (int i=0;i<Rows;++i) {
            const uint32_t pair=extremes[i][lane];
            lo=fminf(lo,bf_value(uint16_t(pair)));
            hi=fmaxf(hi,bf_value(uint16_t(pair>>16)));
        }
        const float scale=store_scale(k.minimum,k.scales,lg*Width+col,lo,hi,levels);
        statistics[lane]=uint32_t(bf_bits(lo))|(uint32_t(bf_bits(scale))<<16);
        inverse_scale_buf[lane]=inverse_scale(scale);
    }
    __syncthreads();
    const uint32_t stats=statistics[lane];
    lo=bf_value(uint16_t(stats));
    const float scale=bf_value(uint16_t(stats>>16));
    #pragma unroll
    for (int i=0;i<Repeats;++i) {
        const int token=rank+i*Rows;
        k.codes[(lg*Tokens+token)*Width+col]=code(bf_value(bits[i]),lo,scale,inverse_scale_buf[lane],levels);
    }
}
}
extern "C" int qwen_split_key(QuantPart k,const int64_t* pages,const uint16_t* signs,
          uint16_t* temp,int groups,int threads,hipStream_t stream) {
    if (groups<=0 || !temp) return -1;
    const int lg=12*groups;
    transform_key<256><<<lg*32,256,0,stream>>>(k,pages,signs,temp,groups);
    if (threads==256) quantize_key<256><<<lg*8,256,0,stream>>>(k,temp,groups);
    else if (threads==512) quantize_key<512><<<lg*8,512,0,stream>>>(k,temp,groups);
    else return -2;
    return int(hipGetLastError());
}

