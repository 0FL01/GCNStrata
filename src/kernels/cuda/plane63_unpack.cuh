#pragma once
namespace plane63 {
// Each word has four signed bytes. Deposit one replacement in place of
// its coarse byte. Index is local: no lane communication or second dot.
__device__ __forceinline__ unsigned replace(unsigned high, unsigned patch) {
    const unsigned shift = (patch & 3u) * 8;
    return (high & ~(255u << shift)) | ((patch & 252u) << shift);
}
template<int Mode>
__device__ __forceinline__ uint4 unpack(uint2 core, unsigned patch) {
    constexpr unsigned hi = 0xf0f0f0f0u, lo = 0x0c0c0c0cu;
    uint4 v = make_uint4((core.x<<4)&hi,(core.y<<4)&hi,core.x&hi,core.y&hi);
    if constexpr (Mode == 1) {
        v.x |= (patch << 2) & lo; v.y |= patch & lo;
        v.z |= (patch >> 2) & lo; v.w |= (patch >> 4) & lo;
    } else if constexpr (Mode == 2) {
        v.x = replace(v.x,patch); v.y = replace(v.y,patch>>8);
        v.z = replace(v.z,patch>>16); v.w = replace(v.w,patch>>24);
    } else static_assert(Mode == 3); // uncorrected ablation
    return v;
}
} // namespace plane63
