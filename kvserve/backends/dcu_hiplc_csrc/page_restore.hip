#include "qwen-opt70-restore.hip"
// Same LC70 Mode4 inverse path, adapted to independent native-L3 page packets.
namespace page67 {
constexpr int Frame=64576,Capacity=457856;
constexpr uint64_t Magic=0x31434c383357514bULL;
template<bool Key>
__device__ void write_page(const byte* symbols,const byte* packet,const int64_t* bases,
 const uint16_t* signs,const byte* lookup,int64_t target,int layer){
 int lane=threadIdx.x%32;
 auto* dst=reinterpret_cast<byte*>(bases[layer*2+(Key?0:1)]);
 const uint16_t* km=reinterpret_cast<const uint16_t*>(packet+64);
 const uint16_t* ks=km+3072;const uint16_t* vm=ks+3072;const uint16_t* vs=vm+768;
 float lower[8],factor[8],sign[8];
 for(int d=0;d<8;d++){int col=lane+d*32;
  sign[d]=__uint_as_float(__float_as_uint(0.0625f)^(uint32_t(signs[layer*256+col]&0x8000u)<<16));
  if constexpr(Key){lower[d]=qwen_writeback::bf_value(km[layer*256+col]);factor[d]=qwen_writeback::bf_value(ks[layer*256+col]);}}
 for(int row=threadIdx.x/32;row<64;row+=TPB/32){
  float v[8],lo=0,step=0;
  if constexpr(!Key){lo=qwen_writeback::bf_value(vm[layer*64+row]);step=qwen_writeback::bf_value(vs[layer*64+row]);}
  for(int d=0;d<8;d++){int col=lane+d*32;
   v[d]=qwen_writeback::bf_round(qwen_writeback::bf_round(float(symbols[row*256+col])*(Key?factor[d]:step))+(Key?lower[d]:lo));}
  qwen_writeback::butterfly<4>(v,lane);
  for(int d=0;d<8;d++){int col=lane+d*32;int at=Key?row*256+col:col*64+row;dst[target*16384+at]=lookup[qwen_writeback::bf_bits(v[d]*sign[d])];}
 }
}
template<bool Resident=false,bool FusedQSA=false>
__global__ __launch_bounds__(TPB,2) void restore(const byte* wire,const int64_t* pairs,
 const int64_t* bases,const uint16_t* signs,const byte* lookup,int* error,int count,const int64_t* limits=nullptr,int layer_base=0,const int64_t* qsa=nullptr){
 // Interleave K/V work for the same layer without changing serialized chunk order.
 int entry=blockIdx.y,layer=layer_base+blockIdx.x/2;bool key=(blockIdx.x%2)==0;
 int chunk=layer+(key?0:12);
 const byte* packet=wire+pairs[entry*2];int64_t row=pairs[entry*2+1];
 const int* h=reinterpret_cast<const int*>(packet);
 if(reinterpret_cast<const uint64_t*>(packet)[0]!=Magic||h[2]!=1||h[3]!=Frame+h[4]||h[3]>Capacity||h[4]<56){if(threadIdx.x==0)atomicExch(error,10);return;}
 if constexpr(Resident){if(h[3]!=limits[entry]){if(threadIdx.x==0)atomicExch(error,13);return;}}
 const byte* frame=packet+Frame;const auto* sizes=reinterpret_cast<const unsigned short*>(frame+8);
 int offset=0;for(int j=0;j<chunk;j++)offset+=sizes[j];
 int length=sizes[chunk];
 if(*reinterpret_cast<const int64_t*>(frame)!=24*CS||length<2||length>CS||56+offset+length>h[4]||(chunk==23&&56+offset+length!=h[4])){if(threadIdx.x==0)atomicExch(error,11);return;}
 alignas(16) __shared__ long long input[CS/8];__shared__ long long work[CS/8];
 byte* a=reinterpret_cast<byte*>(input);byte* temp=reinterpret_cast<byte*>(work);
 p0_ingress_load<1>(a,frame+56+offset,length);__syncthreads();
 byte* codes=a;
 if(length!=CS){
  opt70_expand_from_producer<0>(length,a,reinterpret_cast<unsigned long long*>(a),temp);__syncthreads();
  if(length!=CS){if(threadIdx.x==0)atomicExch(error,12);return;}
  p0_handoff_perm(reinterpret_cast<unsigned long long*>(temp),a);__syncthreads();codes=temp;
 }
 if(key)write_page<true>(codes,packet,bases,signs,lookup,row,layer);else write_page<false>(codes,packet,bases,signs,lookup,row,layer);
 if constexpr(FusedQSA){
  if(key){
   auto* dst=reinterpret_cast<uint16_t*>(qsa[layer]);
   const auto* src=reinterpret_cast<const uint16_t*>(packet+15424)+layer*2048;
   for(int i=threadIdx.x;i<2048;i+=blockDim.x)dst[row*2048+i]=src[i];
  }
 }
}
template<bool Resident=false>
__global__ void copy_qsa(const byte* wire,const int64_t* pairs,const int64_t* qsa,int count,const int64_t* limits=nullptr,int layer_base=0,int elements=24576){
 int at=blockIdx.x*256+threadIdx.x,entry=blockIdx.y;if(at>=elements)return;
 if constexpr(Resident){
  const byte* packet=wire+pairs[entry*2];const int* h=reinterpret_cast<const int*>(packet);
  if(reinterpret_cast<const uint64_t*>(packet)[0]!=Magic||h[2]!=1||h[3]!=Frame+h[4]||h[3]>Capacity||h[4]<56||h[3]!=limits[entry])return;
 }
 int layer=layer_base+at/2048;auto* dst=reinterpret_cast<uint16_t*>(qsa[layer]);
 const auto* source=reinterpret_cast<const uint16_t*>(wire+pairs[entry*2]+15424);
 dst[pairs[entry*2+1]*2048+at%2048]=source[layer_base*2048+at];
}
}
extern "C" int lc67_restore(const byte* wire,const int64_t* pairs,const int64_t* bases,
 const int64_t* qsa,const uint16_t* signs,const byte* lookup,int* error,int count,hipStream_t stream){
 if(count<1||count>8192)return -1;
 page67::restore<false><<<dim3(24,count),TPB,0,stream>>>(wire,pairs,bases,signs,lookup,error,count);
 page67::copy_qsa<false><<<dim3(96,count),256,0,stream>>>(wire,pairs,qsa,count);
 return int(hipGetLastError());}

extern "C" int lc67_restore_resident(const byte* wire,const int64_t* pairs,const int64_t* limits,const int64_t* bases,
 const int64_t* qsa,const uint16_t* signs,const byte* lookup,int* error,int count,hipStream_t stream){
 if(count<1||count>8192||!limits)return -1;
 page67::restore<true><<<dim3(24,count),TPB,0,stream>>>(wire,pairs,bases,signs,lookup,error,count,limits);
 page67::copy_qsa<true><<<dim3(96,count),256,0,stream>>>(wire,pairs,qsa,count,limits);
 return int(hipGetLastError());}

extern "C" int lc67_restore_resident_layers(const byte* wire,const int64_t* pairs,const int64_t* limits,const int64_t* bases,
 const int64_t* qsa,const uint16_t* signs,const byte* lookup,int* error,int count,int first_layer,int layer_count,hipStream_t stream){
 if(count<1||count>8192||!limits||first_layer<0||layer_count<1||first_layer+layer_count>12)return -1;
 page67::restore<true><<<dim3(layer_count*2,count),TPB,0,stream>>>(wire,pairs,bases,signs,lookup,error,count,limits,first_layer);
 page67::copy_qsa<true><<<dim3(layer_count*8,count),256,0,stream>>>(wire,pairs,qsa,count,limits,first_layer,layer_count*2048);
 return int(hipGetLastError());}

extern "C" int lc67_restore_resident_layers_fused(const byte* wire,const int64_t* pairs,const int64_t* limits,const int64_t* bases,
 const int64_t* qsa,const uint16_t* signs,const byte* lookup,int* error,int count,int first_layer,int layer_count,hipStream_t stream){
 if(count<1||count>8192||!limits||!qsa||first_layer<0||layer_count<1||first_layer+layer_count>12)return -1;
 page67::restore<true,true><<<dim3(layer_count*2,count),TPB,0,stream>>>(wire,pairs,bases,signs,lookup,error,count,limits,first_layer,qsa);
 return int(hipGetLastError());}
