// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/bulk.hip -o nemo-bulk
// NEMO_D13_BULK arms against the H5MX1 release and the released raw-exponent
// path, on full-size synthetic banks, one GPU (~6 GiB). Bits first, then the
// cost of each projection alone and of the whole pair. Ignores the environment.
#include "../../src/nemo/block.hpp"
#include <cstring>
#include <functional>
#include <random>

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
// Thread = lane k of group g. Up: four consecutive codes per output row, bases
// far apart between rows. Down: codes 119..122; `rate` groups per million get
// one lane outside of them, and some waves collide with the escape marker.
template<bool Up>
__global__ void synth(Byte* gguf, unsigned seed, unsigned rate) {
    const int g = blockIdx.x*4 + threadIdx.x/64, k = threadIdx.x%64;
    const int block = nemo::mx_planes::Shape<Up>::logical(g, k);
    const unsigned h = mix(seed + g), u = mix(h + 977u);
    unsigned x = mix(seed ^ (g*64u + k + 1u)) | 1u, e;
    if constexpr (Up) e = 64 + mix(block/24)%56 + (x >> 30);
    else {
        e = 119 + (x >> 30);
        if (h%1000000u < rate && unsigned(k) == u%64) e = (u >> 8)%3 ? 110 + ((u >> 8)%3)*8 : 0;
        if (!(g/4 % 4096)) e = 119 + (!(g%4) && k < 32 ? (marker >> k)&1u : 0u);
    }
    Byte* dst = gguf + 17*size_t(block);
    dst[0] = e;
    for (int j = 1; j <= 16; ++j) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        dst[j] = x >> 24;
    }
}

struct Bank {
    std::vector<void*> owned;
    MxBank flat, planes;
    ~Bank() { for (auto p : owned) (void)hipFree(p); }
    void* reserve(size_t n) {
        owned.push_back(nullptr);
        HIP_OK(hipMalloc(&owned.back(), n));
        return owned.back();
    }
    template<bool Up> void build(const char* name, unsigned seed, unsigned rate) {
        auto gguf = device<Byte>(17*size_t(bank_blocks));
        auto tally = device<unsigned>(4 + pages);
        HIP_OK(hipMemset(tally.get(), 0, 16));
        synth<Up><<<bank_groups/4, 256>>>(gguf.get(), seed, rate);
        HIP_OK(hipGetLastError());
        auto* a = static_cast<Words*>(reserve(17*size_t(bank_blocks)));
        auto* e = reinterpret_cast<Byte*>(a + bank_blocks);
        split_mx<<<bank_blocks/256, 256>>>(gguf.get(), a, e);
        HIP_OK(hipGetLastError());
        auto* b = static_cast<Words*>(reserve(plane_bytes<Up>));
        HIP_OK(hipMemcpy(b, a, 16*size_t(bank_blocks), hipMemcpyDeviceToDevice));
        MaskStats image{Up ? 0u : 119u};
        planes = attach_planes<Up>(b, e, tally.get(), image, [&](size_t n) { return reserve(n); });
        flat = MxBank(a);
        unsigned sum[4];
        HIP_OK(hipMemcpy(sum, tally.get(), 16, hipMemcpyDeviceToHost));
        if (sum[2] || sum[3] != unsigned(bank_blocks)) throw std::runtime_error("bank roundtrip");
        if (Up) std::printf("%s: row pairs\n", name);
        else std::printf("%s: %.3f%% of waves take the raw escape\n", name, 100.*image.escapes/down_waves);
    }
};

constexpr int cap = batch_capacity, sets = 8, hot = sets;
// Ten distinct experts per token drawn from k^-s popularity (Gumbel top-10),
// ranks reshuffled per set. s=0.8 is the D4 microbenchmark; the engine grouped
// better than that, hence 1.1 on odd sets. Set `hot` fills 64-pick tiles.
std::vector<int> routes(std::mt19937& rng) {
    std::vector<int> ids;
    std::uniform_real_distribution<double> uniform(1e-12, 1 - 1e-12);
    std::vector<int> rank(experts);
    std::vector<std::pair<double,int>> key(experts);
    for (int set = 0; set < sets; ++set) {
        std::iota(rank.begin(), rank.end(), 1);
        std::shuffle(rank.begin(), rank.end(), rng);
        const double skew = set%2 ? 1.1 : 0.8;
        for (int t = 0; t < cap; ++t) {
            for (int e = 0; e < experts; ++e)
                key[e] = {-skew*std::log(double(rank[e])) - std::log(-std::log(uniform(rng))), e};
            std::partial_sort(key.begin(), key.begin()+picks, key.end(), std::greater<>());
            for (int k = 0; k < picks; ++k) ids.push_back(key[k].second);
        }
    }
    for (int t = 0; t < cap; ++t) for (int k = 0; k < picks; ++k) ids.push_back(37*k + 5);
    return ids;
}

void describe(const std::vector<int>& ids, int n) {
    double active = 0, tiles = 0, small = 0;
    for (int set = 0; set < sets; ++set) {
        std::array<int,experts> hits{};
        for (int i = 0; i < n*picks; ++i) ++hits[ids[size_t(set)*cap*picks + i]];
        for (int c : hits) if (c) {
            ++active;
            tiles += (c + group_tokens - 1)/group_tokens;
            small += c < 4;
        }
    }
    std::printf("routes n=%d: %.0f active experts, %.0f tiles, %.0f experts with 1..3 picks\n",
                n, active/sets, tiles/sets, small/sets);
}

enum Variant { Raw, Control, Lean, Share, variants };
constexpr const char* names[variants] = {"raw", "control", "lean", "share"};
constexpr BulkArm arms[variants] = {BulkArm::Control, BulkArm::Control, BulkArm::Lean, BulkArm::Share};

struct Run {
    const Bank &up, &down;
    BatchScratch* b;
    const int* ids;
    const MxBank& bank(const Bank& w, int v) const { return v == Raw ? w.flat : w.planes; }
    void select(int n, int set) const {
        HIP_OK(hipMemcpy(b->ids, ids + size_t(set)*cap*picks, size_t(n)*picks*sizeof(int), hipMemcpyDeviceToDevice));
    }
    void prepare_up(int n) const {
        pack<latent/32><<<n*latent/64, 64>>>(b->z, b->packed);
        HIP_OK(hipGetLastError());
        mx_group_tiles<<<1, experts>>>(b->ids, b->group_order, b->group_tiles, b->group_counts, n*picks, group_bound(n*picks));
        HIP_OK(hipGetLastError());
    }
    void prepare_down(int n) const {
        prepare_up(n);
        run_up(Control, n);
        pack<hidden/32><<<n*picks*hidden/64, 64>>>(b->h, b->packed);
        HIP_OK(hipGetLastError());
    }
    void run_up(int v, int n) const { launch_up(bank(up, v), *b, group_bound(n*picks), nullptr, arms[v]); }
    void run_down(int v, int n) const { launch_down(bank(down, v), *b, group_bound(n*picks), nullptr, arms[v]); }
    void run_pair(int v, int n) const {
        mx_batch_pair(bank(up, v), bank(down, v), *b, n, nullptr, BulkPlan{arms[v], arms[v]});
    }
};

void bits(const Run& run, const char* name) {
    for (int n : {64, 65, 130, 256}) for (int set : {0, 1, hot}) {
        run.select(n, set);
        const size_t a = size_t(n)*picks*hidden, c = size_t(n)*picks*latent;
        std::vector<float> want(a + c), got(a + c);
        for (int v = 0; v < variants; ++v) {
            HIP_OK(hipMemset(run.b->h, 0xff, sizeof(run.b->h)));
            HIP_OK(hipMemset(run.b->rows, 0xff, sizeof(run.b->rows)));
            run.run_pair(v, n);
            auto& out = v == Raw ? want : got;
            HIP_OK(hipMemcpy(out.data(), run.b->h, a*4, hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(out.data()+a, run.b->rows, c*4, hipMemcpyDeviceToHost));
            if (v == Raw) {
                for (float f : want) if (!std::isfinite(f)) throw std::runtime_error("unwritten reference");
            } else if (std::memcmp(want.data(), got.data(), want.size()*4)) {
                size_t i = 0;
                while (!std::memcmp(&want[i], &got[i], 4)) ++i;
                const bool h = i < a;
                const size_t at = h ? i : i-a, width = h ? hidden : latent;
                std::fprintf(stderr, "%s n=%d set=%d arm=%s %s pick=%zu row=%zu raw=%a got=%a\n", name, n, set, names[v],
                             h ? "up" : "down", at/width, at%width, want[i], got[i]);
                throw std::runtime_error("bulk projection mismatch");
            }
        }
    }
    std::printf("bitwise equal with %s: control, lean, share vs raw; n=64,65,130,256; two routes and full tiles\n", name);
}

// Every arm visits every position in both directions on the same inputs.
// The first two rounds warm code objects, clocks and TLBs.
template<class Prepare, class Launch>
void cost(const char* name, const Run& run, int n, Prepare prepare, Launch launch) {
    constexpr int calls = 12, warm = 2, rounds = 16;
    static_assert(rounds % (2*variants) == 0 && rounds/2 == sets);
    std::array<std::vector<double>,variants> ms;
    for (int round = 0; round < warm+rounds; ++round) {
        run.select(n, round/2%sets);
        prepare(n);
        for (int i = 0; i < variants; ++i) {
            const int v = (round/2 + (round%2 ? variants-1-i : i)) % variants;
            HIP_OK(hipDeviceSynchronize());
            const auto start = Clock::now();
            for (int c = 0; c < calls; ++c) launch(v, n);
            HIP_OK(hipDeviceSynchronize());
            if (round >= warm) ms[v].push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count()/calls);
        }
    }
    const auto median = [](std::vector<double> x) {
        std::sort(x.begin(), x.end());
        return (x[x.size()/2-1] + x[x.size()/2])/2;
    };
    std::printf("%-12s n=%3d", name, n);
    for (int v = 0; v < variants; ++v) {
        std::printf("  %s %.3f ms", names[v], median(ms[v]));
        if (v == Control) continue;
        std::vector<double> delta;
        for (int r = 0; r < rounds; ++r) delta.push_back(100*(ms[v][r]/ms[Control][r]-1));
        const auto [lo, hi] = std::minmax_element(delta.begin(), delta.end());
        std::printf(" %+.1f%% [%+.1f,%+.1f]", median(delta), *lo, *hi);
    }
    std::printf("\n");
    std::fflush(stdout);
}
} // namespace

int main() try {
    Bank up, rare, common;
    up.build<true>("up", 906, 0);
    // Escaping groups per million: the H5 Down rate, then a bank where the raw
    // word is a common path (about 40% of waves).
    rare.build<false>("down-h5", 3072, 856);
    common.build<false>("down-raw", 813, 122500);
    auto scratch = device<BatchScratch>(1);
    std::mt19937 rng(906);
    const auto host = routes(rng);
    auto ids = device<int>(host.size());
    HIP_OK(hipMemcpy(ids.get(), host.data(), host.size()*sizeof(int), hipMemcpyHostToDevice));
    std::vector<float> z(size_t(cap)*latent);
    for (auto& v : z) v = (int(rng() >> 8)-8388608)/3700001.f;
    std::fill_n(z.begin(), 32, 0.f);
    HIP_OK(hipMemcpy(scratch->z, z.data(), z.size()*sizeof(float), hipMemcpyHostToDevice));
    const Run h5{up, rare, scratch.get(), ids.get()}, escaped{up, common, scratch.get(), ids.get()};
    bits(h5, "down-h5");
    bits(escaped, "down-raw");
    std::printf("median ms per launch; paired change vs control [min,max] over 16 mirrored rounds\n");
    for (int n : {64, 128, 256}) {
        describe(host, n);
        cost("up", h5, n, [&](int k) { h5.prepare_up(k); }, [&](int v, int k) { h5.run_up(v, k); });
        cost("down-h5", h5, n, [&](int k) { h5.prepare_down(k); }, [&](int v, int k) { h5.run_down(v, k); });
        cost("down-raw", escaped, n, [&](int k) { escaped.prepare_down(k); }, [&](int v, int k) { escaped.run_down(v, k); });
        cost("pair-h5", h5, n, [](int) {}, [&](int v, int k) { h5.run_pair(v, k); });
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
