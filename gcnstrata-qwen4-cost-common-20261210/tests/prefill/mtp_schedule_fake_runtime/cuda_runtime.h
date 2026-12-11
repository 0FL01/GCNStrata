#pragma once
// Host-only queued DMA double. This directory is never a runtime include path.
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
using cudaError_t=int;
using cudaStream_t=void*;
using cudaEvent_t=void*;
constexpr int cudaSuccess=0,cudaErrorNotReady=1,cudaErrorUnknown=2,cudaMemcpyDeviceToDevice=3;
namespace fake_cuda {
inline int device=0,allocs=0,frees=0,syncs=0,event_allocs=0,event_frees=0;
inline size_t bytes=0;
inline std::string fail;
inline std::vector<std::function<void()>> queue;
inline std::vector<std::string> log;
inline bool failing(const char* name) {log.push_back(name);return fail==name;}
inline cudaStream_t stream=reinterpret_cast<void*>(0x3000);
}
inline const char* cudaGetErrorString(cudaError_t) {return "injected CPU driver failure";}
inline cudaError_t cudaGetDevice(int* value) {
    if(fake_cuda::failing("get_device")) return cudaErrorUnknown;
    *value=fake_cuda::device;return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int value) {
    if(fake_cuda::failing(value==0 ? "restore" : "set_device")) return cudaErrorUnknown;
    fake_cuda::device=value;return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(size_t* free,size_t* total) {
    assert(fake_cuda::device==3);
    if(fake_cuda::failing("memory")) return cudaErrorUnknown;
    *total=16ull<<30;*free=(4ull<<30)-fake_cuda::bytes;return cudaSuccess;
}
inline cudaError_t cudaMalloc(void** p,size_t bytes) {
    assert(fake_cuda::device==3);
    if(fake_cuda::failing("allocation")) return cudaErrorUnknown;
    *p=std::malloc(bytes);assert(*p);++fake_cuda::allocs;fake_cuda::bytes+=bytes;return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
    assert(fake_cuda::device==3 && fake_cuda::queue.empty());
    if(fake_cuda::failing("free")) return cudaErrorUnknown;
    std::free(p);++fake_cuda::frees;fake_cuda::bytes=0;return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst,const void* src,size_t bytes,int kind,cudaStream_t stream) {
    assert(fake_cuda::device==3 && kind==cudaMemcpyDeviceToDevice && stream==fake_cuda::stream);
    if(fake_cuda::failing("copy")) return cudaErrorUnknown;
    fake_cuda::queue.push_back([=]{std::memcpy(dst,src,bytes);});return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    assert(fake_cuda::device==3 && stream==fake_cuda::stream);
    if(fake_cuda::failing("sync")) return cudaErrorUnknown;
    ++fake_cuda::syncs;
    for(auto& op : fake_cuda::queue) op();
    fake_cuda::queue.clear();return cudaSuccess;
}
inline cudaError_t cudaStreamQuery(cudaStream_t stream) {
    assert(fake_cuda::device==3 && stream==fake_cuda::stream);
    if(fake_cuda::failing("query")) return cudaErrorUnknown;
    return fake_cuda::queue.empty() ? cudaSuccess : cudaErrorNotReady;
}
inline cudaError_t cudaEventCreate(cudaEvent_t* event) {
    assert(fake_cuda::device==3);
    if(fake_cuda::failing("event_create")) return cudaErrorUnknown;
    *event=std::malloc(1);assert(*event);++fake_cuda::event_allocs;return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t event) {
    assert(fake_cuda::device==3 && fake_cuda::queue.empty());
    if(fake_cuda::failing("event_destroy")) return cudaErrorUnknown;
    std::free(event);++fake_cuda::event_frees;return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t event,cudaStream_t stream) {
    assert(fake_cuda::device==3 && event && stream==fake_cuda::stream);
    if(fake_cuda::failing("event_record")) return cudaErrorUnknown;
    fake_cuda::queue.push_back([]{});return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float* ms,cudaEvent_t begin,cudaEvent_t end) {
    assert(fake_cuda::device==3 && begin && end && fake_cuda::queue.empty());
    if(fake_cuda::failing("elapsed")) return cudaErrorUnknown;
    *ms=3.5f;return cudaSuccess; // deliberately synthetic, not a performance receipt.
}
