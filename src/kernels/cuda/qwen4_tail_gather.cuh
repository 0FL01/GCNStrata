// Q5_K, local T2 only. Each half-wave owns four adjacent gate/up pairs.
// Keep the R16 bank byte-for-byte; change only who fetches each word.
struct TailWords { unsigned a, b, dm, sm, ah, bh; };

template<int Mode>
__device__ __forceinline__ void tail_gather_step(float (&acc)[8], const block_q5_K* weights,
        const unsigned* scales, const GuSlice* staged, int base, int k, int lane) {
    const int pair = (lane / 4) % 4, col = lane % 4;
    const int idx = base + 2 * k + lane / 16;
    // Mode 4 shortens live ranges by consuming gate before fetching up.
    constexpr int groups = Mode == 4 ? 1 : 2;
#pragma unroll
    for (int first = 0; first < 2; first += groups) {
        TailWords words[4 * groups];
#pragma unroll
        for (int h = 0; h < groups; ++h) {
            const int row = idx + 4096 * (first + h);
            unsigned dm = 0, sm = 0, upper[2] = {};
            if constexpr (Mode >= 2) {
                // Four lanes per pair fetch four different rows' metadata.
                __builtin_memcpy(&dm, &weights[row + 8 * col], 4);
                sm = scales[4 * (row + 8 * col) + pair];
            }
            if constexpr (Mode >= 3) {
                // One dword/lane covers two complete 32-byte high planes
                // per 16-lane row. Keep bit 4 (and the wave half) intact.
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    __builtin_memcpy(&upper[j], weights[row + 8 * (2 * j + (lane % 16) / 8)].qh
                                                      + 4 * (lane % 8), 4);
            }
            auto gather = [&](auto index) {
                constexpr int r = decltype(index)::value;
                auto& w = words[4 * h + r];
                const auto& b = weights[row + 8 * r];
                const auto* q = reinterpret_cast<const unsigned*>(b.qs) + 8 * pair + col;
                w.a = q[0]; w.b = q[4];
                if constexpr (Mode >= 2) {
                    w.dm = __builtin_amdgcn_mov_dpp(dm, 0x55 * r, 15, 15, false);
                    w.sm = __builtin_amdgcn_mov_dpp(sm, 0x55 * r, 15, 15, false);
                } else {
                    __builtin_memcpy(&w.dm, &b, 4);
                    w.sm = scales[4 * (row + 8 * r) + pair];
                }
                if constexpr (Mode >= 3) {
                    w.ah = __builtin_amdgcn_ds_swizzle(upper[r / 2], 19 | ((r % 2) << 8));
                    w.bh = __builtin_amdgcn_ds_swizzle(upper[r / 2], 19 | (4 << 5) | ((r % 2) << 8));
                } else {
                    const auto* hi = reinterpret_cast<const unsigned*>(b.qh) + col;
                    w.ah = hi[0]; w.bh = hi[4];
                }
            };
            gather(std::integral_constant<int, 0>{});
            gather(std::integral_constant<int, 1>{});
            gather(std::integral_constant<int, 2>{});
            gather(std::integral_constant<int, 3>{});
        }
        const GuSlice x[2] = {staged[32 * k + lane], staged[128 + 32 * k + lane]};
#pragma unroll
        for (int i = 0; i < 4 * groups; ++i) {
            const auto w = words[i];
            const unsigned ah = w.ah >> (2 * pair), bh = w.bh >> (2 * pair);
            float sd = 0, mn = 0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int a = ((w.a >> (4*j)) & 0x0f0f0f0f) | ((ah << (4-j)) & 0x10101010);
                const int b = ((w.b >> (4*j)) & 0x0f0f0f0f) | ((bh << (4-j)) & 0x10101010);
                const int dot = __dp4a(b, x[j].b, __dp4a(a, x[j].a, 0));
                sd += x[j].d * (dot * int((w.sm >> (8*j)) & 255));
                mn += x[j].d * (x[j].sum * int((w.sm >> (16+8*j)) & 255));
            }
            const float d = __builtin_bit_cast(_Float16, uint16_t(w.dm));
            const float m = __builtin_bit_cast(_Float16, uint16_t(w.dm >> 16));
            acc[4 * first + i] += d * sd - m * mn;
        }
    }
}
