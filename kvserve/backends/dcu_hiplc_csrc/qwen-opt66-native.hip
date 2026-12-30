#include <hip/hip_runtime.h>
#include <chrono>
#include <stdint.h>
struct Control { int* host; int* device; };
extern "C" void* control_create() {
 auto* p=new Control{};
 if(hipHostMalloc((void**)&p->host,64,hipHostMallocMapped|hipHostMallocCoherent)!=hipSuccess){delete p;return nullptr;}
 if(hipHostGetDevicePointer((void**)&p->device,p->host,0)!=hipSuccess){hipHostFree(p->host);delete p;return nullptr;}
 for(int i=0;i<16;i++)p->host[i]=0;
 return p;
}
extern "C" uint64_t control_host(void* h){return (uint64_t)((Control*)h)->host;}
__global__ void signal_done(int* flag,const int* lengths) {
 if(lengths){flag[1]=lengths[0];flag[2]=lengths[1];}
 __threadfence_system();
 atomicExch(flag,1);
}
extern "C" int control_signal(void* h,const int* lengths,hipStream_t stream){
 signal_done<<<1,1,0,stream>>>(((Control*)h)->device,lengths);
 return int(hipGetLastError());
}
extern "C" int control_launch_wait(void* h,hipGraphExec_t graph,hipStream_t stream){
 auto* p=(Control*)h;
 __atomic_store_n(p->host,0,__ATOMIC_RELEASE);
 auto e=hipGraphLaunch(graph,stream); if(e!=hipSuccess)return int(e);
 const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(20);
 unsigned count=0;
 while(__atomic_load_n(p->host,__ATOMIC_ACQUIRE)!=1) {
  if((++count&4095)==0 && std::chrono::steady_clock::now()>deadline)return -99;
  __builtin_ia32_pause();
 }
 return 0;
}
extern "C" int graph_launch_sync(hipGraphExec_t graph,hipStream_t stream){
 auto e=hipGraphLaunch(graph,stream);if(e!=hipSuccess)return int(e);
 return int(hipStreamSynchronize(stream));
}
static inline uint64_t monotonic_ns(){
 return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
extern "C" int control_roundtrip(void* enc_control,void* dec_control,
      hipGraphExec_t enc,hipGraphExec_t dec,hipStream_t stream,uint64_t* out) {
 int status=control_launch_wait(enc_control,enc,stream); if(status)return status;
 auto* host=((Control*)enc_control)->host;
 out[0]=uint32_t(host[1]);out[1]=uint32_t(host[2]);
 out[2]=monotonic_ns();
 return control_launch_wait(dec_control,dec,stream);
}
