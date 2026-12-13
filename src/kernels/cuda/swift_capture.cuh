#pragma once
#if STRATA_Q4_PHASE_TRACE_BUILD
#include <atomic>
#include <cstdio>

// First actual graph dispatch per owner. Exclude HC self-tests and ordinary prefill.
static void swift_capture(cudaStream_t stream, const char* op) {
    static std::atomic<unsigned> owners{0};
    if (!stream || owners.load() == 15u) return;
    int dev = -1;
    hipStreamCaptureStatus status;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 4 ||
        hipStreamIsCapturing(stream, &status) != hipSuccess || status != hipStreamCaptureStatusActive) return;
    const unsigned bit = 1u << dev;
    if (!(owners.fetch_or(bit) & bit))
        std::fprintf(stderr, "SWIFT_CAPTURE op=%s dev=%d\n", op, dev);
}
#endif
