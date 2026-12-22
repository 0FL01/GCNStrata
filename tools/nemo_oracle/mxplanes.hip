// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/mxplanes.hip -o nemo-mxplanes
// Raw vs plane vs striped Up layouts on full-size synthetic banks, one GPU (~6 GiB).
// Bits first, then round-robin isolated Up-only and paired projection timings.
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
__global__ void synth(Byte* gguf, unsigned seed, unsigned rate) {
    const int g = blockIdx.x*4 + threadIdx.x/64, k = threadIdx.x%64;
    Byte* dst = gguf + 17*nemo::mx_planes::Shape<Up>::logical(g, k);
    const unsigned h = mix(seed + g), u = mix(h + 977u);
    unsigned x = mix(seed ^ (g*64u + k + 1u)) | 1u;
    unsigned e = 119 + (x >> 30);
    if (h%1000000u < rate && unsigned(k) == u%64) e = (u >> 8)%3 ? 110 + ((u >> 8)%3)*8 : 0;
    if (!(g/4 % 4096)) {
        e = 119;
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

struct Pair {
    std::vector<void*> owned;
    MxBank flat, planes, striped;
    ~Pair() { for (auto p : owned) (void)hipFree(p); }
    void* reserve(size_t n) {
        owned.push_back(nullptr);
        HIP_OK(hipMalloc(&owned.back(), n));
        return owned.back();
    }
    template<bool Up> void build(unsigned seed, unsigned rate) {
        auto gguf = device<Byte>(17*size_t(bank_blocks));
        auto tally = device<unsigned>(4 + pages);
        HIP_OK(hipMemset(tally.get(), 0, 16));
        synth<Up><<<bank_groups/4, 256>>>(gguf.get(), seed, rate);
        auto* a = static_cast<Words*>(reserve(17*size_t(bank_blocks)));
        auto* e = reinterpret_cast<Byte*>(a + bank_blocks);
        split_mx<<<bank_blocks/256, 256>>>(gguf.get(), a, e);
        HIP_OK(hipGetLastError());
        auto* b = static_cast<Words*>(reserve(plane_bytes<Up>));
        HIP_OK(hipMemcpy(b, a, 16*size_t(bank_blocks), hipMemcpyDeviceToDevice));
        check_codes<false><<<bank_blocks/256, 256>>>(gguf.get(), b, e, tally.get());
        HIP_OK(hipGetLastError());
        MaskStats image{Up ? 0u : 119u};
        planes = attach_planes<Up>(b, e, tally.get(), image, [&](size_t n) { return reserve(n); });
        if (!Up && image.escapes < down_waves/4096) throw std::runtime_error("missed marker collision");
        flat = MxBank(a);
        unsigned sum[4];
        HIP_OK(hipMemcpy(sum, tally.get(), 16, hipMemcpyDeviceToHost));
        std::printf("%s base=%u raw=%.4f%% codes=%u bad=%u scales=%u bad=%u\n", Up ? "up" : "down", image.base,
                    100.*(image.escapes*4)/bank_groups, sum[1], sum[0], sum[3], sum[2]);
        if (sum[0] || sum[2] || sum[1] != unsigned(bank_blocks) || sum[3] != unsigned(bank_blocks))
            throw std::runtime_error("bank roundtrip");
        if constexpr (Up) {
            HIP_OK(hipMemset(tally.get(), 0, 16));
            auto* c = static_cast<Words*>(reserve(plane_bytes<true>));
            auto exp_s = device<Byte>(bank_blocks);
            HIP_OK(hipMemset(exp_s.get(), 0, bank_blocks));
            constexpr int chunk = bank_blocks / 16;
            static_assert(bank_blocks % chunk == 0 && chunk % 256 == 0 && chunk % 384 == 0);
            for (int i = 0; i < bank_blocks; i += chunk) {
                split_mx_stripe<<<chunk/256, 256>>>(gguf.get() + 17*size_t(i), c + i, exp_s.get() + i);
                check_codes<true><<<chunk/256, 256>>>(gguf.get() + 17*size_t(i), c + i, exp_s.get() + i, tally.get());
                HIP_OK(hipGetLastError());
            }
            MaskStats simage{0u};
            striped = attach_planes<true>(c, exp_s.get(), tally.get(), simage, [&](size_t n) { return reserve(n); }, true);
            unsigned ssum[4];
            HIP_OK(hipMemcpy(ssum, tally.get(), 16, hipMemcpyDeviceToHost));
            std::printf("up_stripe base=%u raw=%.4f%% codes=%u bad=%u scales=%u bad=%u\n", simage.base,
                        100.*(simage.escapes*4)/bank_groups, ssum[1], ssum[0], ssum[3], ssum[2]);
            if (ssum[0] || ssum[2] || ssum[1] != unsigned(bank_blocks) || ssum[3] != unsigned(bank_blocks) ||
                !striped.striped || planes.striped || flat.striped)
                throw std::runtime_error("striped bank roundtrip");
        }
    }
};

constexpr int cap = nemo::tile_rows, sets = 64;
struct Run {
    const Pair &up, &down;
    BatchScratch* b;
    const int* ids; // sets x cap x picks, distinct per token
    // 0: raw, 1: down mask, 2: up row + down mask, 3: up stripe + down mask.
    void operator()(int mode, int n, int set) const {
        const MxBank& u = mode == 3 ? up.striped : mode == 2 ? up.planes : up.flat;
        const MxBank& d = mode ? down.planes : down.flat;
        const int* src = ids + size_t(set%sets)*cap*picks;
        if (n < 64) return project_pair(u, d, src, b->z, b->packed, b->h, b->rows, n, nullptr);
        HIP_OK(hipMemcpyAsync(b->ids, src, n*picks*sizeof(int), hipMemcpyDeviceToDevice, nullptr));
        mx_batch_pair(u, d, *b, n, nullptr);
    }
    // Isolated Up projection (b->packed, and group_tiles for n>=64, already prepared).
    // 0: raw, 1: row (unstriped), 2: stripe.
    void up_only(int kind, int n, int set, int glimit) const {
        const MxBank& u = kind == 2 ? up.striped : kind == 1 ? up.planes : up.flat;
        if (n < 64) {
            const int* src = ids + size_t(set%sets)*cap*picks;
            if (u.raw) launch_planes<true>(u, src, b->packed, b->h, n, nullptr);
            else if (n == 1)
                mx_single::project_rows<true><<<dim3(hidden/mx_single::tile<true>, picks), mx_single::threads<true> >>>(
                    static_cast<const Words*>(u.data), src, b->packed, b->h);
            else project<true><<<dim3(hidden/16, picks, n), 128>>>(u.data, src, b->packed, b->h);
        } else if (u.raw) launch_ws_planes<true>(u, *b, b->h, glimit, nullptr);
        else mx_ws_up<<<dim3(hidden/32, glimit), 128>>>(u.data, b->group_tiles, b->group_counts, b->group_order, b->packed, b->h);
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
    std::puts("projections bitwise equal: modes 1,2,3 (down, row+down, stripe+down) vs raw, n=1,2,3,7,63,64,65,256");
}

void cost(const Run& run) {
    constexpr int cases[][2] = {{1, 2000}, {32, 100}, {256, 60}};
    for (const auto& item : cases) {
        const int n = item[0], calls = item[1];
        pack<latent/32><<<n*latent/64, 64>>>(run.b->z, run.b->packed);
        HIP_OK(hipGetLastError());
        const int glimit = group_bound(n*picks);
        if (n >= 64) {
            HIP_OK(hipMemcpyAsync(run.b->ids, run.ids, n*picks*sizeof(int), hipMemcpyDeviceToDevice, nullptr));
            mx_group_tiles<<<1, experts>>>(run.b->ids, run.b->group_order, run.b->group_tiles, run.b->group_counts, n*picks, glimit);
            HIP_OK(hipGetLastError());
        }
        std::array<std::vector<double>,3> us;
        for (int round = 0; round < 15; ++round)
            for (int i = 0; i < 3; ++i) {
                const int kind = (round + i) % 3;
                HIP_OK(hipDeviceSynchronize());
                const auto t = Clock::now();
                for (int c = 0; c < calls; ++c) run.up_only(kind, n, c, glimit);
                HIP_OK(hipDeviceSynchronize());
                if (round >= 3) us[kind].push_back(std::chrono::duration<double,std::micro>(Clock::now()-t).count()/calls);
            }
        for (auto& v : us) std::sort(v.begin(), v.end());
        auto mid = [&](int m) { return (us[m][5]+us[m][6])/2; };
        std::printf("up_only n=%d us/call raw=%.2f [%.2f,%.2f] row=%.2f [%.2f,%.2f] stripe=%.2f [%.2f,%.2f] | %+.2f%% %+.2f%% (stripe/row %+.2f%%)\n",
                    n, mid(0), us[0][0], us[0][11], mid(1), us[1][0], us[1][11], mid(2), us[2][0], us[2][11],
                    100*(mid(1)/mid(0)-1), 100*(mid(2)/mid(0)-1), 100*(mid(2)/mid(1)-1));
    }
    for (const auto& item : cases) {
        const int n = item[0], calls = item[1];
        std::array<std::vector<double>,4> us;
        for (int round = 0; round < 16; ++round)
            for (int i = 0; i < 4; ++i) {
                const int mode = (round + i) % 4;
                HIP_OK(hipDeviceSynchronize());
                const auto t = Clock::now();
                for (int c = 0; c < calls; ++c) run(mode, n, c);
                HIP_OK(hipDeviceSynchronize());
                if (round >= 4) us[mode].push_back(std::chrono::duration<double,std::micro>(Clock::now()-t).count()/calls);
            }
        for (auto& v : us) std::sort(v.begin(), v.end());
        auto mid = [&](int m) { return (us[m][5]+us[m][6])/2; };
        std::printf("pair n=%d us/call raw=%.2f [%.2f,%.2f] down=%.2f [%.2f,%.2f] row+down=%.2f [%.2f,%.2f] stripe+down=%.2f [%.2f,%.2f] | %+.2f%% %+.2f%% %+.2f%% (stripe/row %+.2f%%)\n",
                    n, mid(0), us[0][0], us[0][11], mid(1), us[1][0], us[1][11], mid(2), us[2][0], us[2][11],
                    mid(3), us[3][0], us[3][11], 100*(mid(1)/mid(0)-1), 100*(mid(2)/mid(0)-1),
                    100*(mid(3)/mid(0)-1), 100*(mid(3)/mid(2)-1));
    }
}
} // namespace

int main() try {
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
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
