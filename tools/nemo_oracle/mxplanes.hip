// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/mxplanes.hip -o nemo-mxplanes
// Raw vs plane exponents on full-size synthetic banks, one GPU (~6 GiB).
// Bits first, then the cost of the two projections with their packs.
#include "../../src/nemo/graph.hpp"
#include <random>
#include <cstring>

namespace {
using nemo::check;
using namespace nemo::moe_detail;
using Byte = unsigned char;
using Clock = std::chrono::steady_clock;

template<class T> auto device(size_t count) {
    void* p;
    HIP_OK(hipMalloc(&p, count*sizeof(T)));
    return std::unique_ptr<T, decltype(&hipFree)>(static_cast<T*>(p), &hipFree);
}

__device__ unsigned mix(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
// Thread = lane k of group g. `rate` groups per million leave the four codes
// of the base in one lane; insert exact whole-wave marker collisions as well.
template<bool Up>
__global__ void synth(Byte* gguf, unsigned seed, unsigned rate, unsigned base) {
    const int g = blockIdx.x*4 + threadIdx.x/64, k = threadIdx.x%64;
    Byte* dst = gguf + 17*nemo::mx_planes::Shape<Up>::logical(g, k);
    const unsigned h = mix(seed + g), u = mix(h + 977u);
    unsigned x = mix(seed ^ (g*64u + k + 1u)) | 1u;
    unsigned e = base + (x >> 30);
    if (h%1000000u < rate && unsigned(k) == u%64) e = (u >> 8)%3 ? 110 + ((u >> 8)%3)*8 : 0;
    if (!(g/4 % 4096)) {
        e = base;
        if (!(g%4) && k<32) e += (marker>>k)&1u;
    }
    // Generate row-local codes with large cross-row outliers as in H5.
    if constexpr (Up) {
        const unsigned row = nemo::mx_planes::Shape<true>::logical(g, k)/24;
        e = 64 + mix(row)%56 + (x >> 30);
    }
    dst[0] = e;
    for (int j = 1; j <= 16; ++j) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        dst[j] = x >> 24;
    }
}

// Inject an exact DownTiled whole-wave marker collision at expert 1, rt 0, l 0.
__global__ void inject_tiled_marker(Byte* gguf, unsigned base) {
    using D = nemo::mx_planes::DownTiled;
    const int k = threadIdx.x;
    const int w = D::scale_wave(1, 0, 0);
    for (int j = 0; j < 4; ++j) {
        unsigned e = base;
        if (!j && k < 32) e += (marker >> k) & 1u;
        gguf[17 * size_t(D::scale_logical(w, j, k))] = static_cast<Byte>(e);
    }
}

struct Pair {
    std::vector<void*> owned;
    MxBank flat, planes, tiled;
    ~Pair() { for (auto p : owned) (void)hipFree(p); }
    void* reserve(size_t n) {
        owned.push_back(nullptr);
        HIP_OK(hipMalloc(&owned.back(), n));
        return owned.back();
    }
    template<bool Up> void build(unsigned seed, unsigned rate, unsigned base=119, bool corrupt=false) {
        auto gguf = device<Byte>(17*size_t(bank_blocks));
        auto tally = device<unsigned>(4 + pages);
        HIP_OK(hipMemset(tally.get(), 0, 16));
        synth<Up><<<bank_groups/4, 256>>>(gguf.get(), seed, rate, base);
        if constexpr (!Up) inject_tiled_marker<<<1, 64>>>(gguf.get(), base);
        if (corrupt) HIP_OK(hipMemset(gguf.get()+17*257, 255, 1));
        auto* a = static_cast<Words*>(reserve(17*size_t(bank_blocks)));
        auto* e = reinterpret_cast<Byte*>(a + bank_blocks);
        split_mx<<<bank_blocks/256, 256>>>(gguf.get(), a, e);
        HIP_OK(hipGetLastError());
        auto* b = static_cast<Words*>(reserve(plane_bytes<Up>));
        HIP_OK(hipMemcpy(b, a, 16*size_t(bank_blocks), hipMemcpyDeviceToDevice));
        check_codes<<<bank_blocks/256, 256>>>(gguf.get(), b, e, tally.get());
        HIP_OK(hipGetLastError());
        MaskStats image{Up ? 0u : base};
        planes = attach_planes<Up>(b, e, tally.get(), image, [&](size_t n) { return reserve(n); });
        if (!Up && image.escapes < down_waves/4096) throw std::runtime_error("missed marker collision");
        flat = MxBank(a);
        unsigned sum[4];
        HIP_OK(hipMemcpy(sum, tally.get(), 16, hipMemcpyDeviceToHost));
        if (corrupt) {
            if (sum[0] || sum[2]!=1 || sum[1]!=bank_blocks || sum[3]!=bank_blocks)
                throw std::runtime_error("reserved Down exponent not isolated");
        } else {
            std::printf("%s base=%u raw=%.4f%% codes=%u bad=%u scales=%u bad=%u\n", Up ? "up" : "down", image.base,
                        100.*(image.escapes*4)/bank_groups, sum[1], sum[0], sum[3], sum[2]);
            if (sum[0] || sum[2] || sum[1] != unsigned(bank_blocks) || sum[3] != unsigned(bank_blocks))
                throw std::runtime_error("bank roundtrip");
        }
        if constexpr (!Up) {
            using D = nemo::mx_planes::DownTiled;
            HIP_OK(hipMemset(tally.get(), 0, 16));
            auto exp_t = device<Byte>(bank_blocks);
            auto* c = static_cast<Words*>(reserve(plane_bytes<false>));
            const dim3 grid(D::blocks, D::row_tiles, experts);
            pack_down_tiled<<<grid, 64>>>(gguf.get(), reinterpret_cast<Byte*>(c), exp_t.get());
            check_codes_tiled<<<grid, 64>>>(gguf.get(), reinterpret_cast<Byte*>(c), exp_t.get(), tally.get());
            HIP_OK(hipGetLastError());
            MaskStats t_image{base};
            tiled = attach_down_tiled(c, exp_t.get(), tally.get(), t_image, [&](size_t n) { return reserve(n); });
            if (t_image.escapes < 1) throw std::runtime_error("missed tiled marker collision");
            unsigned tsum[4];
            HIP_OK(hipMemcpy(tsum, tally.get(), 16, hipMemcpyDeviceToHost));
            if (corrupt) {
                if (tsum[0] || tsum[2]!=1 || tsum[1]!=bank_blocks || tsum[3]!=bank_blocks)
                    throw std::runtime_error("reserved tiled Down exponent not isolated");
                std::puts("reserved Down exponent rejected (planes + tiled)");
                return;
            }
            std::printf("down_tiled base=%u raw=%.4f%% codes=%u bad=%u scales=%u bad=%u\n", t_image.base,
                        100.*(t_image.escapes*4)/bank_groups, tsum[1], tsum[0], tsum[3], tsum[2]);
            if (tsum[0] || tsum[2] || tsum[1] != unsigned(bank_blocks) || tsum[3] != unsigned(bank_blocks))
                throw std::runtime_error("tiled Down bank roundtrip");
        }
    }
};

constexpr int cap = nemo::tile_rows, sets = 64;
struct Run {
    const Pair &up, &down;
    BatchScratch* b;
    const int* ids; // sets x cap x picks, distinct per token
    // 0 raw, 1 compact Down, 2 compact Up+Down, 3 compact Up + tiled sparse Down.
    void operator()(int mode, int n, int set) const {
        const MxBank& u = mode >= 2 ? up.planes : up.flat;
        const MxBank& d = mode == 3 ? down.tiled : mode ? down.planes : down.flat;
        const int* src = ids + size_t(set%sets)*cap*picks;
        if (n < 64) return project_pair(u, d, src, b->z, b->packed, b->h, b->rows, n, nullptr);
        HIP_OK(hipMemcpyAsync(b->ids, src, n*picks*sizeof(int), hipMemcpyDeviceToDevice, nullptr));
        mx_batch_pair(u, d, *b, n, nullptr);
    }
    void down_only(int mode, int n, int set) const {
        const MxBank& d = mode == 2 ? down.tiled : mode == 1 ? down.planes : down.flat;
        const int* src = ids + size_t(set%sets)*cap*picks;
        const int count = n * picks;
        pack<hidden/32><<<count*hidden/64, 64>>>(b->h, b->packed);
        HIP_OK(hipGetLastError());
        if (n < 64) {
            if (d.tiled) launch_down_tiled(d, src, b->packed, b->rows, n, nullptr);
            else if (d.raw) launch_planes<false>(d, src, b->packed, b->rows, n, nullptr);
            else if (n == 1) mx_single::project_rows<false><<<dim3(latent/mx_single::tile<false>, picks), mx_single::threads<false>,0,nullptr>>>(
                static_cast<const Words*>(d.data), src, b->packed, b->rows);
            else project<false><<<dim3(latent/2, picks, n), 128>>>(d.data, src, b->packed, b->rows);
        } else {
            HIP_OK(hipMemcpyAsync(b->ids, src, count*sizeof(int), hipMemcpyDeviceToDevice, nullptr));
            const int glimit = group_bound(count);
            mx_group_tiles<<<1, experts>>>(b->ids, b->group_order, b->group_tiles, b->group_counts, count, glimit);
            HIP_OK(hipGetLastError());
            if (d.tiled) launch_ws_down_tiled(d, *b, b->rows, glimit, nullptr);
            else if (d.raw) launch_ws_planes<false>(d, *b, b->rows, glimit, nullptr);
            else mx_ws_down<<<dim3(latent/mx_down_rows, glimit), mx_down_threads>>>(
                d.data, b->group_tiles, b->group_counts, b->group_order, b->packed, b->rows);
        }
        HIP_OK(hipGetLastError());
    }
};

void bits(const Run& run) {
    for (int n : {1, 2, 3, 7, 63, 64, 65, 256}) {
        std::vector<float> want, got;
        for (int mode = 0; mode < 4; ++mode) {
            HIP_OK(hipMemset(run.b->h, 0xff, sizeof(run.b->h)));
            HIP_OK(hipMemset(run.b->rows, 0xff, sizeof(run.b->rows)));
            run(mode, n, n);
            auto& out = mode ? got : want;
            const size_t a = size_t(n)*picks*hidden, c = size_t(n)*picks*latent;
            out.resize(a + c);
            HIP_OK(hipMemcpy(out.data(), run.b->h, a*4, hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(out.data()+a, run.b->rows, c*4, hipMemcpyDeviceToHost));
            if (!mode) {
                for (float v : want) if (!std::isfinite(v)) throw std::runtime_error("unwritten output");
            } else if (std::memcmp(want.data(), got.data(), want.size()*4)) {
                size_t i = 0;
                while (!std::memcmp(&want[i], &got[i], 4)) ++i;
                std::fprintf(stderr, "n=%d mode=%d %s[%zu] raw=%a got=%a\n", n, mode, i < a ? "h" : "rows",
                             i < a ? i : i-a, want[i], got[i]);
                throw std::runtime_error("plane projection mismatch");
            }
        }
    }
    std::puts("projections bitwise equal: modes 1,2,3 vs raw, n=1,2,3,7,63,64,65,256");
}

void sparse_down_check(const Run& run) {
    std::mt19937 rng(14906);
    const size_t elems = size_t(cap) * picks * hidden;
    std::vector<float> h(elems);
    // Test 0% (dense signed), 84% sparse, 95% sparse, and 100% zero inputs.
    for (int pct : {0, 84, 95, 100}) {
        for (size_t i = 0; i < elems; ++i) {
            if (pct == 100 || int(rng() % 100) < pct) h[i] = 0.f;
            else h[i] = pct == 0 ? (int(rng() >> 8) - 8388608) / 3700001.f
                                 : float(rng() & 0xffffu) / 4096.f;
        }
        // Exercise exact odd active counts (1,2,3,5,7,31) in early blocks of token 0.
        if (pct == 84) {
            const int counts[] = {0, 1, 2, 3, 4, 5, 7, 31, 32};
            for (int b = 0; b < 9; ++b) {
                std::fill_n(h.data() + b * 32, 32, 0.f);
                for (int e = 0; e < counts[b]; ++e) h[b * 32 + e] = 1.f + 0.125f * e;
            }
        }
        HIP_OK(hipMemcpy(run.b->h, h.data(), elems * 4, hipMemcpyHostToDevice));
        for (int n : {1, 2, 32, 64, 256}) {
            std::vector<float> want(size_t(n) * picks * latent), got(want.size());
            for (int mode = 0; mode < 3; ++mode) {
                HIP_OK(hipMemset(run.b->rows, 0xff, want.size() * 4));
                run.down_only(mode, n, n + pct);
                auto& out = mode ? got : want;
                HIP_OK(hipMemcpy(out.data(), run.b->rows, out.size() * 4, hipMemcpyDeviceToHost));
                if (!mode) {
                    for (float v : want) if (!std::isfinite(v)) throw std::runtime_error("unwritten sparse down");
                } else if (std::memcmp(want.data(), got.data(), want.size() * 4)) {
                    size_t i = 0;
                    while (!std::memcmp(&want[i], &got[i], 4)) ++i;
                    std::fprintf(stderr, "sparse=%d%% n=%d mode=%d rows[%zu] raw=%a got=%a\n",
                                 pct, n, mode, i, want[i], got[i]);
                    throw std::runtime_error("sparse down mismatch");
                }
            }
        }
        if (pct == 84) {
            constexpr int cases[][2] = {{1, 500}, {32, 16}, {256, 6}};
            for (const auto& item : cases) {
                const int n = item[0], calls = item[1];
                std::array<std::vector<double>, 3> us;
                for (int round = 0; round < 14; ++round)
                    for (int i = 0; i < 3; ++i) {
                        const int mode = round % 2 ? 2 - i : i;
                        HIP_OK(hipDeviceSynchronize());
                        const auto t = Clock::now();
                        for (int c = 0; c < calls; ++c) run.down_only(mode, n, c);
                        HIP_OK(hipDeviceSynchronize());
                        if (round > 1) us[mode].push_back(std::chrono::duration<double, std::micro>(Clock::now() - t).count() / calls);
                    }
                for (auto& v : us) std::sort(v.begin(), v.end());
                auto mid = [&](int m) { return (us[m][5] + us[m][6]) / 2; };
                std::printf("down84%% n=%d us/call raw=%.2f planes=%.2f tiled=%.2f | tiled/planes=%+.2f%%\n",
                            n, mid(0), mid(1), mid(2), 100 * (mid(2) / mid(1) - 1));
            }
        }
    }
    std::puts("sparse down bitwise equal across 0%/84%/95%/100% zeros, n=1,2,32,64,256");
}

void cost(const Run& run) {
    constexpr int cases[][2] = {{1, 500}, {32, 16}, {256, 6}};
    for (const auto& item : cases) {
        const int n = item[0], calls = item[1];
        std::array<std::vector<double>,4> us;
        for (int round = 0; round < 14; ++round)
            for (int i = 0; i < 4; ++i) {
                const int mode = round%2 ? 3-i : i; // mirrored order
                HIP_OK(hipDeviceSynchronize());
                const auto t = Clock::now();
                for (int c = 0; c < calls; ++c) run(mode, n, c);
                HIP_OK(hipDeviceSynchronize());
                if (round > 1) us[mode].push_back(std::chrono::duration<double,std::micro>(Clock::now()-t).count()/calls);
            }
        for (auto& v : us) std::sort(v.begin(), v.end());
        auto mid = [&](int m) { return (us[m][5]+us[m][6])/2; };
        std::printf("n=%d us/call raw=%.2f [%.2f,%.2f] down=%.2f [%.2f,%.2f] up+down=%.2f [%.2f,%.2f] tiled=%.2f [%.2f,%.2f] | %+.2f%% %+.2f%% %+.2f%%\n",
                    n, mid(0), us[0][0], us[0][11], mid(1), us[1][0], us[1][11], mid(2), us[2][0], us[2][11],
                    mid(3), us[3][0], us[3][11], 100*(mid(1)/mid(0)-1), 100*(mid(2)/mid(0)-1), 100*(mid(3)/mid(2)-1));
    }
}
} // namespace

int main() try {
    { Pair bad; bad.build<false>(813, 1322, 120, true); }
    Pair up, down;
    // Escape rates of the H5 banks; the rest of the exponents are synthetic.
    up.build<true>(906, 122500);
    down.build<false>(3072, 856);
    auto scratch = device<BatchScratch>(1);
    auto ids = device<int>(size_t(sets)*cap*picks);
    std::mt19937 rng(906);
    std::vector<int> pick(size_t(sets)*cap*picks);
    for (size_t i = 0; i < pick.size(); i += picks)
        for (int k = 0; k < picks;) {
            pick[i+k] = int(rng()%experts);
            if (std::find(&pick[i], &pick[i]+k, pick[i+k]) == &pick[i]+k) ++k;
        }
    HIP_OK(hipMemcpy(ids.get(), pick.data(), pick.size()*sizeof(int), hipMemcpyHostToDevice));
    std::vector<float> z(size_t(cap)*latent);
    for (auto& v : z) v = (int(rng() >> 8)-8388608)/3700001.f;
    std::fill_n(z.begin(), 32, 0.f);
    HIP_OK(hipMemcpy(scratch->z, z.data(), z.size()*sizeof(float), hipMemcpyHostToDevice));
    const Run run{up, down, scratch.get(), ids.get()};
    bits(run);
    cost(run);
    sparse_down_check(run);
    Pair mtp;
    mtp.build<false>(813, 1322, 120);
    bits({up, mtp, scratch.get(), ids.get()});
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
