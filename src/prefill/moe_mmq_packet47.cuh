// Adapted from ggml-cuda/mmq-load-tiles.cuh and mmq.cuh, MIT license
// Copyright (c) 2023-2026 The ggml authors (see third_party/ggml/LICENSE).
// One wave-width of Gate followed by the corresponding Up rows. Keep the
// DP4A padding here, not in the resident packet46 representation.
template<int nth>
__device__ __forceinline__ void packet47_load(const int4* qs, const half2* scales,
        int* tx, float* df, int tid, int first, int k) {
#pragma unroll
    for (int t = tid; t < 64 * 32; t += nth) {
        const int i = t / 32, lane = t % 32;
        const int p = (first + i) * 64 + k + lane / 4;
        const int4 v = qs[4 * p + lane % 4];
        const int g = i * 65 + 2 * lane;
        tx[g] = v.x;
        tx[g + 1] = v.y;
        tx[g + 64 * 65] = v.z;
        tx[g + 64 * 65 + 1] = v.w;
    }
#pragma unroll
    for (int t = tid; t < 64 * 8; t += nth) {
        const int i = t / 8;
        const half2 d = scales[(first + i) * 64 + k + t % 8];
        const int g = t + i / 4;
        df[g] = __low2float(d);
        df[g + 64 * 8 + 64 / 4] = __high2float(d);
    }
}

// ggml_cuda_mmq_write_back_dp4a assigns two adjacent accumulators per
// column to each lane. The second row now lives 512 rather than 64 away.
template<int J, int waves>
__device__ __forceinline__ void packet47_write(const float* sum, const int* ids, float* dst,
        int ld, int left, int first, int lane, int wave) {
    static_assert(J % waves == 0);
#pragma unroll
    for (int c = 0; c < J / waves; ++c) {
        const int j = c * waves + wave;
        if (j >= left) return;
        float* out = dst + ids[j] * ld + first + lane;
        out[0] = sum[2 * c];
        out[512] = sum[2 * c + 1];
    }
}
