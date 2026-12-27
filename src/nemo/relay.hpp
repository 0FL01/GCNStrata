#pragma once
// Included inside namespace nemo.
// Single-token handoffs through pinned host memory with a kernel instead
// of a copy-engine transfer (SDMA start latency dominates 36 KiB).
__global__ void relay(float4* __restrict__ dst, const float4* __restrict__ src, int count) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i<count) dst[i]=src[i];
}
inline void move_rows(float* dst, const float* src, size_t floats, hipMemcpyKind kind, hipStream_t s) {
    if (floats<=size_t(wide) && !(floats%4)) {
        const int count=int(floats/4);
        relay<<<(count+255)/256,256,0,s>>>(reinterpret_cast<float4*>(dst),reinterpret_cast<const float4*>(src),count);
        HIP_OK(hipGetLastError());
    } else HIP_OK(hipMemcpyAsync(dst,src,floats*4,kind,s));
}
