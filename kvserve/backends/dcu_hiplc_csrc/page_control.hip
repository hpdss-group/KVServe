// LC67 opt66 coherent completion adapted to 32 independent native-L3 objects.
// No SSD/network operation is hidden in this controller. Encode and restore
// have separate completion boundaries; device buffers remain alive until wait.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <thread>

namespace {
struct alignas(64) Mailbox {
    int done;
    int count;
    int error;
    int lengths[32];
};
struct Control {
    Mailbox* host = nullptr;
    Mailbox* device = nullptr;
    hipGraphExec_t graphs[33]{};
    hipStream_t last_stream = nullptr;
    bool poisoned = false;
    bool capturing = false;
    int device_id = -1;
};
int context(Control* p) {
    if (!p || p->poisoned) return -100;
    int current = -1;
    auto e = hipGetDevice(&current);
    return e != hipSuccess ? int(e) : (current == p->device_id ? 0 : -101);
}
__global__ void publish(Mailbox* box, const int* lengths, int count, const int* error) {
    // Previous nodes in the stream have completed before the release marker.
    box->count = count;
    box->error = error ? *error : 0;
    for (int i = 0; i < count; ++i) box->lengths[i] = lengths[i];
    __threadfence_system();
    atomicExch(&box->done, 1);
}
int wait(Control* p, int* out, int count, int* error, unsigned timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now()
        + std::chrono::milliseconds(timeout_ms);
    unsigned spins = 0;
    while (__atomic_load_n(&p->host->done, __ATOMIC_ACQUIRE) != 1) {
        __builtin_ia32_pause();
        if ((++spins & 4095u) == 0) {
            auto status = hipStreamQuery(p->last_stream);
            if (status != hipSuccess && status != hipErrorNotReady) {
                p->poisoned = true;
                return int(status);
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                p->poisoned = true;
                return -99; // Never silently reuse a mailbox after timeout.
            }
            std::this_thread::yield();
        }
    }
    if (p->host->count != count) { p->poisoned = true; return -102; }
    if (error) *error = p->host->error;
    for (int i = 0; i < count; ++i) out[i] = p->host->lengths[i];
    return 0;
}
}

extern "C" void* lc67_control_create() {
    auto* p = new Control{};
    if (hipGetDevice(&p->device_id) != hipSuccess) { delete p; return nullptr; }
    auto e = hipHostMalloc(reinterpret_cast<void**>(&p->host), sizeof(Mailbox),
                          hipHostMallocMapped | hipHostMallocCoherent);
    if (e != hipSuccess) { delete p; return nullptr; }
    e = hipHostGetDevicePointer(reinterpret_cast<void**>(&p->device), p->host, 0);
    if (e != hipSuccess) { hipHostFree(p->host); delete p; return nullptr; }
    *p->host = Mailbox{};
    return p;
}

extern "C" int lc67_capture_begin(void* handle, hipStream_t stream) {
    auto* p = static_cast<Control*>(handle);
    int rc = context(p); if (rc) return rc;
    if (p->capturing) return -103;
    auto e = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
    if (e == hipSuccess) { p->capturing = true; p->last_stream = stream; }
    return int(e);
}

extern "C" int lc67_capture_abort(void* handle, hipStream_t stream) {
    auto* p = static_cast<Control*>(handle);
    if (!p || !p->capturing) return 0;
    hipGraph_t graph = nullptr;
    auto e = hipStreamEndCapture(stream, &graph);
    if (graph) hipGraphDestroy(graph);
    p->capturing = false;
    p->poisoned = true;
    return int(e);
}

extern "C" int lc67_capture_end(void* handle, hipStream_t stream,
                                 const int* lengths, int count) {
    auto* p = static_cast<Control*>(handle);
    int rc = context(p); if (rc) return rc;
    if (!p->capturing || count < 1 || count > 32 || !lengths || p->graphs[count]) return -103;
    publish<<<1,1,0,stream>>>(p->device, lengths, count, nullptr);
    auto launch_status = hipGetLastError();
    hipGraph_t graph = nullptr;
    auto e = hipStreamEndCapture(stream, &graph);
    p->capturing = false;
    if (launch_status != hipSuccess || e != hipSuccess) {
        if (graph) hipGraphDestroy(graph);
        p->poisoned = true;
        return int(launch_status != hipSuccess ? launch_status : e);
    }
    e = hipGraphInstantiate(&p->graphs[count], graph, nullptr, nullptr, 0);
    hipGraphDestroy(graph);
    if (e != hipSuccess) p->poisoned = true;
    return int(e);
}

extern "C" int lc67_encode_launch_wait(void* handle, hipStream_t stream,
                                        int count, int* out, unsigned timeout_ms) {
    auto* p = static_cast<Control*>(handle);
    int rc = context(p); if (rc) return rc;
    if (count < 1 || count > 32 || !out || !p->graphs[count] || !timeout_ms || p->capturing) return -103;
    p->last_stream = stream;
    __atomic_store_n(&p->host->done, 0, __ATOMIC_RELEASE);
    auto e = hipGraphLaunch(p->graphs[count], stream);
    if (e != hipSuccess) { p->poisoned = true; return int(e); }
    return wait(p, out, count, nullptr, timeout_ms);
}

extern "C" int lc67_restore_complete_wait(void* handle, hipStream_t stream,
                                          const int* device_error, int* host_error,
                                          unsigned timeout_ms) {
    auto* p = static_cast<Control*>(handle);
    int rc = context(p); if (rc) return rc;
    if (!host_error || !device_error || !timeout_ms || p->capturing) return -103;
    p->last_stream = stream;
    __atomic_store_n(&p->host->done, 0, __ATOMIC_RELEASE);
    publish<<<1,1,0,stream>>>(p->device, nullptr, 0, device_error);
    auto e = hipGetLastError();
    if (e != hipSuccess) { p->poisoned = true; return int(e); }
    return wait(p, nullptr, 0, host_error, timeout_ms);
}

extern "C" int lc67_control_destroy(void* handle, hipStream_t stream) {
    auto* p = static_cast<Control*>(handle);
    if (!p) return 0;
    int current = -1;
    auto e = hipGetDevice(&current);
    if (e != hipSuccess || current != p->device_id) return -101;
    if (p->capturing) lc67_capture_abort(p, stream);
    // Teardown must fence even after a timeout. On failure retain memory rather
    // than freeing a mailbox which a device kernel might still reference.
    e = hipStreamSynchronize(stream);
    if (e != hipSuccess) return int(e);
    for (auto graph : p->graphs) if (graph) hipGraphExecDestroy(graph);
    e = hipHostFree(p->host);
    if (e != hipSuccess) return int(e);
    delete p;
    return 0;
}
