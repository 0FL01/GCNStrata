#include "strata/kernels/gdn_r3.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "gdn_split_wave.cuh"

namespace strata::kernels {
namespace {
constexpr int codes = 12288 * 2048;
constexpr int outputs = 2 * 12288;

// One thread per original 34-byte block. No conversion of fp16 scale bits.
__global__ void pack(const uint16_t* qkv, const uint16_t* z, uint16_t* bank) {
    const int b = blockIdx.x * 256 + threadIdx.x;
    const auto* src = b < 8192 * 64 ? qkv + 17 * b : z + 17 * (b - 8192 * 64);
    const int pair = b / 32, quartet = b % 16, h = (b / 16) % 2;
    bank[codes / 2 + pair * 32 + 2 * quartet + h] = src[0];
#pragma unroll
    for (int i = 0; i < 16; ++i)
        bank[pair * 512 + quartet * 32 + (i / 4) * 8 + h * 4 + i % 4] = src[i + 1];
}

// Inverse walk in consumer order, including both halves of each scale pair.
__global__ void check_bank(const uint16_t* qkv, const uint16_t* z, const uint16_t* bank, unsigned* bad) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int row = i / 128, step = (i / 64) & 1, lane = i & 63;
    const auto* src = row < 8192 ? qkv + row * 64 * 17 : z + (row - 8192) * 64 * 17;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const auto* b = src + (32 * step + 16 * h + lane / 4) * 17;
        bool mismatch = bank[codes / 2 + (i / 4) * 2 + h] != b[0];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            mismatch |= bank[i * 8 + h * 4 + j] != b[1 + 4 * (lane & 3) + j];
        if (mismatch) atomicOr(bad, 1u);
    }
}

__global__ void probe(float* x) {
    const unsigned i = blockIdx.x * 256 + threadIdx.x;
    const unsigned v = (i * 2654435761u) ^ (i * i * 2246822519u);
    x[i] = float(int(v >> 16) - 32768) / 8192.f;
}

__global__ void check_result(const float* ref, const float* got, unsigned* bad) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (!isfinite(ref[i]) || __float_as_uint(ref[i]) != __float_as_uint(got[i])) atomicOr(bad, 2u);
}
} // namespace

bool gdn_r3_t2(const void* bank, const void* xq, float* qkv, float* z, void* stream) {
    const auto* w = static_cast<const int4*>(bank);
    const auto* d = reinterpret_cast<const half2*>(w + codes / 16);
    gdn_split_wave<2048, 3, false, 2><<<1024, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        w, d, static_cast<const Activation*>(xq), qkv, z);
    return cudaGetLastError() == cudaSuccess;
}

bool gdn_r3_prepare(const void* qkv, const void* z, void* bank, void* scratch, void* xq, void* stream) {
    auto s = static_cast<cudaStream_t>(stream);
    auto* ref = static_cast<float*>(scratch);
    auto* got = ref + outputs;
    auto* bad = reinterpret_cast<unsigned*>(got + outputs);
    const auto* a = static_cast<const uint16_t*>(qkv);
    const auto* b = static_cast<const uint16_t*>(z);
    auto* dst = static_cast<uint16_t*>(bank);
    if (cudaMemsetAsync(bad, 0, sizeof(unsigned), s) != cudaSuccess) return false;
    pack<<<12288 * 64 / 256, 256, 0, s>>>(a, b, dst);
    check_bank<<<12288 * 128 / 256, 256, 0, s>>>(a, b, dst, bad);
    probe<<<16, 256, 0, s>>>(ref);
    if (cudaGetLastError() != cudaSuccess) return false;
    native_quantize_q8_1(ref, xq, 2048, 2, stream);
    if (cudaMemsetAsync(ref, 0xff, 2 * outputs * sizeof(float), s) != cudaSuccess ||
        !native_gdn_front(qkv, z, xq, ref, ref + 16384, 2, stream) ||
        !gdn_r3_t2(bank, xq, got, got + 16384, stream)) return false;
    check_result<<<outputs / 256, 256, 0, s>>>(ref, got, bad);
    unsigned status = ~0u;
    return cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess &&
           cudaMemcpy(&status, bad, sizeof(status), cudaMemcpyDeviceToHost) == cudaSuccess && !status;
}
} // namespace strata::kernels
