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

struct Pair {
    std::vector<void*> owned;
    MxBank flat, planes;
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
            std::puts("reserved Down exponent rejected");
            return;
        }
        std::printf("%s base=%u raw=%.4f%% codes=%u bad=%u scales=%u bad=%u\n", Up ? "up" : "down", image.base,
                    100.*(image.escapes*4)/bank_groups, sum[1], sum[0], sum[3], sum[2]);
        if (sum[0] || sum[2] || sum[1] != unsigned(bank_blocks) || sum[3] != unsigned(bank_blocks))
            throw std::runtime_error("bank roundtrip");
    }
};

constexpr int cap = nemo::tile_rows, sets = 64;
struct Run {
    const Pair &up, &down;
    BatchScratch* b;
    const int* ids; // sets x cap x picks, distinct per token
    // 0 raw, 1 compact Down, 2 compact Up and Down. Single rows move to new experts every call.
    void operator()(int mode, int n, int set) const {
        const MxBank& u = mode == 2 ? up.planes : up.flat;
        const MxBank& d = mode ? down.planes : down.flat;
        const int* src = ids + size_t(set%sets)*cap*picks;
        if (n < 64) return project_pair(u, d, src, b->z, b->packed, b->h, b->rows, n, nullptr);
        HIP_OK(hipMemcpyAsync(b->ids, src, n*picks*sizeof(int), hipMemcpyDeviceToDevice, nullptr));
        mx_batch_pair(u, d, *b, n, nullptr);
    }
};

// Inspect the last plane launch outside cost(). A shared scheduler bug can
// otherwise survive a raw-vs-plane comparison (all modes use the same grid).
void check_tiles(const BatchScratch* b, int n) {
    const int count = n*picks, limit = group_bound(count);
    std::vector<unsigned> tiles(limit);
    std::vector<int> sizes(limit), order(count), ids(count), seen(count);
    HIP_OK(hipMemcpy(tiles.data(), b->group_tiles, limit*sizeof(unsigned), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(sizes.data(), b->group_counts, limit*sizeof(int), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(order.data(), b->group_order, count*sizeof(int), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(ids.data(), b->ids, count*sizeof(int), hipMemcpyDeviceToHost));
    int last = group_tokens, total = 0;
    for (int i = 0; i < limit; ++i) {
        if (tiles[i] == ~0u) { last = 0; continue; }
        const int offset = tiles[i] & ((1u << offset_bits)-1), expert = tiles[i] >> offset_bits;
        const int live = sizes[i];
        if (!last || live < 1 || live > group_tokens || offset + live > count || (mx_longest() && live > last))
            throw std::runtime_error("invalid grouped MX tile schedule");
        for (int j = 0; j < live; ++j) {
            const int slot = order[offset+j];
            if (slot < 0 || slot >= count || ids[slot] != expert || seen[slot]++)
                throw std::runtime_error("invalid grouped MX pick ownership");
        }
        last = live;
        total += live;
    }
    if (total != count) throw std::runtime_error("missing grouped MX picks");
}

void bits(const Run& run) {
    for (int n : {1, 2, 3, 7, 63, 64, 65, 130, 255, 256}) {
        std::vector<float> want, got;
        for (int mode = 0; mode < 3; ++mode) {
            HIP_OK(hipMemset(run.b->h, 0xff, sizeof(run.b->h)));
            HIP_OK(hipMemset(run.b->rows, 0xff, sizeof(run.b->rows)));
            run(mode, n, n == cap ? 0 : n);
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
                std::fprintf(stderr, "n=%d mode=%d %s[%zu] raw=%a planes=%a\n", n, mode, i < a ? "h" : "rows",
                             i < a ? i : i-a, want[i], got[i]);
                throw std::runtime_error("plane projection mismatch");
            }
        }
        if (n >= 64) check_tiles(run.b, n);
    }
    std::printf("grouped MX ownership passed, longest=%d\n", int(mx_longest()));
    std::puts("projections bitwise equal: modes 1,2 vs raw, n=1,2,3,7,63,64,65,130,255,256");
}

void cost(const Run& run) {
    constexpr int cases[][2] = {{1, 2000}, {32, 100}, {256, 60}};
    for (const auto& item : cases) {
        const int n = item[0], calls = item[1];
        std::array<std::vector<double>,3> us;
        for (int round = 0; round < 14; ++round)
            for (int i = 0; i < 3; ++i) {
                const int mode = round%2 ? 2-i : i; // mirrored order
                HIP_OK(hipDeviceSynchronize());
                const auto t = Clock::now();
                for (int c = 0; c < calls; ++c) run(mode, n, c);
                HIP_OK(hipDeviceSynchronize());
                if (round > 1) us[mode].push_back(std::chrono::duration<double,std::micro>(Clock::now()-t).count()/calls);
            }
        for (auto& v : us) std::sort(v.begin(), v.end());
        auto mid = [&](int m) { return (us[m][5]+us[m][6])/2; };
        std::printf("n=%d us/call raw=%.2f [%.2f,%.2f] down=%.2f [%.2f,%.2f] up+down=%.2f [%.2f,%.2f] | %+.2f%% %+.2f%%\n",
                    n, mid(0), us[0][0], us[0][11], mid(1), us[1][0], us[1][11], mid(2), us[2][0], us[2][11],
                    100*(mid(1)/mid(0)-1), 100*(mid(2)/mid(0)-1));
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

    // Set zero at n=cap: one expert per live tile size, then multi-tile
    // experts. Fill by column so each token still has distinct picks.
    static_assert(cap >= group_tokens && cap*picks >= group_tokens*(group_tokens+1)/2);
    int i = 0;
    for (int e = 0; e < group_tokens; ++e)
        for (int j = 0; j <= e; ++j, ++i) pick[(i%cap)*picks + i/cap] = e;
    for (; i < cap*picks; ++i) pick[(i%cap)*picks + i/cap] = group_tokens + i/cap;
    HIP_OK(hipMemcpy(ids.get(), pick.data(), cap*picks*sizeof(int), hipMemcpyHostToDevice));
    // With maxabs=127, half ties hit both signs of the low digit limit.
    constexpr float edge[] = {127, -127, 126.5f, -126.5f, 125.5f, -125.5f, 0.5f, -0.5f};
    for (int j = 32; j < 64; ++j) z[j] = edge[j%8];
    HIP_OK(hipMemcpy(scratch->z, z.data(), z.size()*sizeof(float), hipMemcpyHostToDevice));
    Pair mtp;
    mtp.build<false>(813, 1322, 120);
    bits({up, mtp, scratch.get(), ids.get()});
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
