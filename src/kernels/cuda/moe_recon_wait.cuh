#pragma once

#if defined(STRATA_HIP_GFX906)
// Use the gfx906 wall clock (25 MHz, as in gpu_stamp). Zero means the first poll found the flag ready.
// The caller's existing system fence publishes the sample and still orders its mapped payload reads.
__device__ __forceinline__ void moe_recon_wait(const volatile uint32_t* flag, uint32_t value,
                                              volatile unsigned long long* ns) {
    const auto start = __builtin_amdgcn_s_memrealtime();
    if (*flag >= value) {
        *ns = 0;
        return;
    }
    do {
        strata_spin_pause();
    } while (*flag < value);
    *ns = (__builtin_amdgcn_s_memrealtime() - start) * 40ull;
}
#endif
