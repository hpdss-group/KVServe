#include <hip/hip_runtime.h>
#include <stdint.h>
// Descriptors are uploaded on the owning stream. No payload visits the CPU.
// pack: [source offset, destination offset, bytes]
__global__ void pack(const uint8_t* src,uint8_t* dst,const int64_t* d,int n){
 int row=blockIdx.y;if(row>=n)return;d+=row*3;
 for(int64_t i=blockIdx.x*blockDim.x+threadIdx.x;i<d[2];i+=gridDim.x*blockDim.x)dst[d[1]+i]=src[d[0]+i];
}
// unpack: [bundle source offset, original bytes, leader source offset, destination slot]
// Materialize independent decode pages in transient HBM only. Persistent bytes
// retain exactly the selected grouped codec format, with no duplicated K metadata.
__global__ void unpack(const uint8_t* src,uint8_t* dst,const int64_t* d,int n,int64_t stride,int* error){
 int row=blockIdx.y;if(row>=n)return;d+=row*4;
 const uint8_t* p=src+d[0];const uint8_t* lead=src+d[2];uint8_t* out=dst+d[3]*stride;
 int meta=int(p[24])|(int(p[25])<<8)|(int(p[26])<<16)|(int(p[27])<<24);int delta=12288-meta;
 uint64_t magic=0,anchor_magic=0;uint32_t length=0,version=0;
 for(int j=0;j<8;j++){magic|=uint64_t(p[j])<<(8*j);anchor_magic|=uint64_t(lead[j])<<(8*j);}
 for(int j=0;j<4;j++){length|=uint32_t(p[12+j])<<(8*j);version|=uint32_t(p[8+j])<<(8*j);}
 if(magic!=0x47434c383357514bULL||anchor_magic!=magic||version!=4||length!=d[1]||(meta!=0&&meta!=12288)||d[1]+delta>stride){
  if(threadIdx.x==0)atomicExch(error,1);return;
 }
 for(int64_t i=blockIdx.x*blockDim.x+threadIdx.x;i<d[1]+delta;i+=gridDim.x*blockDim.x){
  uint8_t v=i<64?p[i]:i<12352?lead[i]:p[i-delta];
  if(i>=12&&i<16)v=uint8_t((uint32_t(d[1]+delta)>>(8*(i-12)))&255);
  if(i>=20&&i<24)v=0;
  if(i>=24&&i<28)v=uint8_t((12288u>>(8*(i-24)))&255);
  if(i>=28&&i<32)v=(i==28?1:0);
  out[i]=v;
 }
}
extern "C" int storage_pack(const uint8_t* s,uint8_t* t,const int64_t* d,int n,hipStream_t stream){
 if(n<1||n>32)return -1;pack<<<dim3(16,n),256,0,stream>>>(s,t,d,n);return int(hipGetLastError());
}
extern "C" int storage_unpack(const uint8_t* s,uint8_t* t,const int64_t* d,int n,int64_t stride,int* error,hipStream_t stream){
 if(n<1||n>128)return -1;unpack<<<dim3(16,n),256,0,stream>>>(s,t,d,n,stride,error);return int(hipGetLastError());
}
