// A pair of raw Q8_0 blocks occupies 17 dwords. The two nine-word windows
// overlap exactly at [even tail | odd scale], never crossing the row end.
// Fetch aligned vectors, then realign in VGPRs rather than issuing 16-bit
// strided loads. One lane accounts for all 32 signed products before scaling.
__device__ __forceinline__ float g32_term(const uint8_t* row, int b, const block_q8_1& x) {
#pragma clang fp contract(off)
    static_assert(sizeof(block_q8_0) == 34 && sizeof(block_q8_1) == 36);
    using Quad = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
    const auto* p = row + (b * 17 / 2) * 4;
    uint32_t header;
    Quad a, c;
    __builtin_memcpy(&header, p, 4);
    __builtin_memcpy(&a, p + 4, 16);
    __builtin_memcpy(&c, p + 20, 16);
    const uint32_t words[]{header,a[0],a[1],a[2],a[3],c[0],c[1],c[2],c[3]};
    const uint16_t bits = header >> ((b & 1) * 16);
    half scale;
    __builtin_memcpy(&scale, &bits, 2);
    // Window payload starts at byte 2 (even) or byte 4 (odd).
    const uint32_t select = (b & 1) ? 0x07060504u : 0x05040302u;
    int dot = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t w = __builtin_amdgcn_perm(words[i+1], words[i], select);
        dot = ggml_cuda_dp4a(int(w), get_int_b4(x.qs, i), dot);
    }
    return (__half2float(scale) * __low2float(x.ds)) * float(dot);
}

__device__ __forceinline__ float g32_gu_row(const uint8_t* row, int lane, const block_q8_1* x) {
#pragma clang fp contract(off)
    const float lo = g32_term(row, lane, x[lane]);
    const float hi = g32_term(row, lane + 32, x[lane + 32]);
    return expert_writer_sum<true,32>(lo + hi);
}

__global__ void __launch_bounds__(256) g32_down(const uint8_t* const* resolved,
                                                const block_q8_1* hq, float* parts) {
    const int entry = blockIdx.y, lane = threadIdx.x & 15;
    const int row = blockIdx.x * 16 + (threadIdx.x >> 4);
    const auto* blob = resolved[entry];
    if (!blob) return;
    const auto* w = blob + 1024 * direct_gu_bytes<8> + row * 16 * 34;
    const float s = expert_writer_sum<true,16>(g32_term(w, lane, hq[entry * 16 + lane]));
    if (!lane) parts[entry * 2048 + row] = s;
}
