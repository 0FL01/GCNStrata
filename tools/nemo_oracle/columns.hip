// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/columns.hip -o nemo-columns
// ./nemo-columns checks bits; ./nemo-columns --bench also times each variant
// against the stock row projection, alone and beside a running expert route.
#include "../../src/nemo/graph.hpp"
#include <numeric>
#include <random>
#include <cstring>

namespace {
using nemo::check;
using nemo::QBlock;
namespace columns = nemo::columns;
constexpr int out = columns::rows, spare = 256;

template<class T> auto device(size_t count) {
    void* p;
    HIP_OK(hipMalloc(&p, count*sizeof(T)));
    return std::unique_ptr<T, decltype(&hipFree)>(static_cast<T*>(p), &hipFree);
}
template<class T> auto upload(const std::vector<T>& v) {
    auto p = device<T>(v.size());
    HIP_OK(hipMemcpy(p.get(), v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice));
    return p;
}

// Independent W8A8 reference on GGUF rows: scalar codes, 32-lane block
// accumulation and the prescribed XOR tree. Never skips a zero code.
__global__ void raw_g32(const QBlock* w, const float* x, float* y, int blocks) {
    int row = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x%32;
    float acc = 0;
    for (int i = lane; i < blocks; i += 32) {
        const auto& b = w[row*blocks+i];
        float m = 0;
        for (int j = 0; j < 32; ++j) m = fmaxf(m, fabsf(x[32*i+j]));
        float inv = m ? 127.f/m : 0.f;
        int dot = 0;
        for (int j = 0; j < 32; ++j) dot += int(b.q[j])*int(nearbyintf(x[32*i+j]*inv));
        acc = fmaf(float(dot), __half2float(b.d)*(m/127.f), acc);
    }
    for (int d = 16; d; d >>= 1) acc += __shfl_xor(acc, d, 32);
    if (!lane) y[row] = acc;
}

struct Case { std::vector<float> x; size_t live = 0, groups = 0; };
// Per block: one +-127 anchor, further codes of magnitude 1..127, and dead
// inputs that are exact zeros or nonzero values rounding to a zero code.
// Negative density walks every live count 0..32, hence every padding case.
Case make(int blocks, double density, bool sign, std::mt19937& rng) {
    auto unit = [&] { return double(rng() >> 8) / 16777216.0; };
    Case c;
    c.x.resize(32*blocks);
    int at[32];
    std::iota(at, at+32, 0);
    for (int b = 0; b < blocks; ++b) {
        std::shuffle(at, at+32, rng);
        int n = density < 0 ? b%33 : 0;
        if (density >= 0) for (int j = 0; j < 32; ++j) n += unit() < density;
        const float f = std::ldexp(float(0.5 + unit()), int(rng()%13) - 8);
        for (int j = 0; j < 32; ++j) {
            float v = j >= n ? (n && j%2 ? 0.4f : 0.f) : j ? float(1 + int(unit()*126.99)) : 127.f;
            if (sign && (rng() & 1u)) v = -v;
            c.x[32*b + at[j]] = v*f;
        }
        c.live += n;
        c.groups += (n+3)/4;
    }
    return c;
}

using Launch = void (*)(const void*, const float*, float*, hipStream_t);
struct Arm { const char* name; const void* w; Launch run; };

void same(const char* name, int in, const float* ref, const float* got, int count) {
    for (int i = 0; i < count; ++i)
        if (!std::isfinite(ref[i]) || std::memcmp(ref+i, got+i, sizeof(float))) {
            std::fprintf(stderr, "%d->%d %s row=%d raw=%a got=%a\n", in, out, name, i, ref[i], got[i]);
            throw std::runtime_error("column projection mismatch");
        }
}

__global__ void fill_bank(unsigned* p, int payload) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    unsigned v = i*0x9e3779b9u + 906u;
    v ^= v << 13; v ^= v >> 17; v ^= v << 5;
    p[i] = i < payload ? v : 0x78787878u; // finite block exponents
}

// Memory traffic of the concurrent fork stream: compress, ten experts up and
// down, mix, expand. The router is left out. Values are synthetic.
struct Route {
    static constexpr int picks = nemo::moe_detail::picks, latent = nemo::moe_detail::latent,
                         hidden = nemo::moe_detail::hidden, embed = nemo::moe_detail::embed;
    static constexpr size_t words = 17ull*nemo::moe_detail::bank_blocks/4;
    static constexpr size_t narrow = size_t(embed)*latent/32*34;
    hipStream_t stream{};
    decltype(device<unsigned>(1)) bank = device<unsigned>(words);
    decltype(device<char>(1)) compress = device<char>(narrow), expand = device<char>(narrow);
    decltype(device<float>(1)) x = device<float>(embed), z = device<float>(latent),
        h = device<float>(picks*hidden), rows = device<float>(picks*latent),
        ones = device<float>(latent), routed = device<float>(embed);
    decltype(device<nemo::moe_detail::Packed>(1)) packed = device<nemo::moe_detail::Packed>(picks*hidden/32);
    decltype(device<int>(1)) ids = upload(std::vector<int>{3,57,101,166,219,270,333,388,440,509});
    Route() {
        HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
        fill_bank<<<int(words/256),256>>>(bank.get(), 4*nemo::moe_detail::bank_blocks);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemset(compress.get(), 1, narrow));
        HIP_OK(hipMemset(expand.get(), 1, narrow));
        HIP_OK(hipMemset(x.get(), 0x3f, embed*sizeof(float)));
        HIP_OK(hipMemset(ones.get(), 0x3f, latent*sizeof(float)));
        HIP_OK(hipDeviceSynchronize());
    }
    ~Route() { (void)hipStreamDestroy(stream); }
    void run() {
        using namespace nemo::moe_detail;
        nemo::q8(compress.get(), x.get(), z.get(), Route::embed, Route::latent, stream);
        project_pair(bank.get(), bank.get(), ids.get(), z.get(), packed.get(), h.get(), rows.get(), 1, stream);
        mix_norm<<<1,256,0,stream>>>(rows.get(), ones.get(), ones.get(), z.get());
        nemo::q8(expand.get(), z.get(), routed.get(), Route::latent, Route::embed, stream);
    }
};

template<int K>
void probe(Route* route) {
    constexpr int in = 32*K;
    std::mt19937 rng(906+K);
    std::vector<QBlock> weights(size_t(out)*K);
    for (auto& b : weights) {
        b.d = __float2half((int(rng()%2049)-1024)/31001.f);
        for (auto& q : b.q) q = int(rng() >> 24)-128;
    }
    const size_t bytes = weights.size()*sizeof(QBlock);
    auto raw = upload(weights);
    auto rows = upload(nemo::q8i::convert(weights.data(), bytes, in, out));
    auto tiles = upload(columns::convert<K,false>(weights.data(), bytes));
    auto wide = upload(columns::convert<K,true>(weights.data(), bytes));
    const std::array<Arm,5> arms{{
        {"stock", rows.get(), [](const void* w, const float* x, float* y, hipStream_t s) { nemo::q8(w, x, y, 32*K, out, s); }},
        {"tile1", tiles.get(), columns::launch<K,1,false>},
        {"tile2", tiles.get(), columns::launch<K,2,false>},
        {"wide1", wide.get(), columns::launch<K,1,true>},
        {"wide2", wide.get(), columns::launch<K,2,true>},
    }};
    auto x = device<float>(2*in);
    auto y = device<float>(2*out+spare);
    auto seen = device<unsigned long long>(3);
    std::vector<float> ref(2*out), got(2*out+spare);
    for (double density : {-1., 0., .03, .1, .3, .6, 1.}) for (bool sign : {false, true}) {
        // Two different rows: each arm alone per row, then the stock n=2 batch.
        for (int t = 0; t < 2; ++t) {
            const auto c = make(K, density, sign, rng);
            HIP_OK(hipMemcpy(x.get()+t*in, c.x.data(), in*sizeof(float), hipMemcpyHostToDevice));
            raw_g32<<<out/8,256>>>(raw.get(), x.get()+t*in, y.get(), K);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpy(ref.data()+t*out, y.get(), out*sizeof(float), hipMemcpyDeviceToHost));
            for (const auto& arm : arms) {
                HIP_OK(hipMemset(y.get(), 0xff, (out+spare)*sizeof(float)));
                arm.run(arm.w, x.get()+t*in, y.get(), nullptr);
                HIP_OK(hipGetLastError());
                HIP_OK(hipMemcpy(got.data(), y.get(), (out+spare)*sizeof(float), hipMemcpyDeviceToHost));
                same(arm.name, in, ref.data()+t*out, got.data(), out);
                const auto* tail = reinterpret_cast<const unsigned char*>(got.data()+out);
                if (!std::all_of(tail, tail+spare*sizeof(float), [](unsigned char b) { return b == 0xff; }))
                    throw std::runtime_error("column store past the last row");
            }
            unsigned long long v[3];
            HIP_OK(hipMemset(seen.get(), 0, sizeof(v)));
            columns::count<K>(x.get()+t*in, seen.get(), nullptr);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpy(v, seen.get(), sizeof(v), hipMemcpyDeviceToHost));
            if (v[0] != 1 || v[1] != c.live || v[2] != c.groups) throw std::runtime_error("census mismatch");
        }
        nemo::q8_batch(rows.get(), x.get(), y.get(), in, out, 2, nullptr);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(got.data(), y.get(), 2*out*sizeof(float), hipMemcpyDeviceToHost));
        same("stock n=2", in, ref.data(), got.data(), 2*out);
    }
    std::printf("%d->%d: columns, stock rows (n=1,2) and census match raw Q8 bitwise\n", in, out);
    if (!route) return;

    hipStream_t s;
    hipEvent_t start, stop;
    HIP_OK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    HIP_OK(hipEventCreate(&start));
    HIP_OK(hipEventCreate(&stop));
    auto measure = [&](const Arm& arm, bool loaded) {
        constexpr int reps = 100;
        if (loaded) for (int i = 0; i < 4*reps; ++i) route->run();
        arm.run(arm.w, x.get(), y.get(), s);
        HIP_OK(hipEventRecord(start, s));
        for (int i = 0; i < reps; ++i) arm.run(arm.w, x.get(), y.get(), s);
        HIP_OK(hipEventRecord(stop, s));
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventSynchronize(stop));
        if (loaded) {
            const bool overlapped = hipStreamQuery(route->stream) == hipErrorNotReady;
            (void)hipGetLastError(); // NotReady is the expected answer
            HIP_OK(hipStreamSynchronize(route->stream));
            if (!overlapped) throw std::runtime_error("route load ended before the timed launches");
        }
        float ms;
        HIP_OK(hipEventElapsedTime(&ms, start, stop));
        return 1000.*ms/reps;
    };
    for (double density : {.05, .1, .2, .3, .4, .5, .7, 1.}) {
        const auto c = make(K, density, false, rng);
        HIP_OK(hipMemcpy(x.get(), c.x.data(), in*sizeof(float), hipMemcpyHostToDevice));
        for (bool loaded : {false, true}) {
            std::array<double,5> us{};
            for (int i = 0; i < 10; ++i) { // forward, then reversed
                const int a = i < 5 ? i : 9-i;
                us[a] += measure(arms[a], loaded)/2;
            }
            std::printf("bench %d->%d live=%.3f %s", in, out, double(c.live)/in, loaded ? "route" : "alone");
            for (int a = 0; a < 5; ++a) std::printf(" %s=%.2f", arms[a].name, us[a]);
            std::puts(" us");
        }
    }
    HIP_OK(hipEventDestroy(start));
    HIP_OK(hipEventDestroy(stop));
    HIP_OK(hipStreamDestroy(s));
}
} // namespace

int main(int argc, char** argv) try {
    const bool bench = argc == 2 && std::string(argv[1]) == "--bench";
    if (argc != 1 && !bench) throw std::runtime_error("usage: nemo-columns [--bench]");
    std::unique_ptr<Route> route;
    if (bench) route = std::make_unique<Route>();
    probe<4096/32>(route.get());
    probe<12288/32>(route.get());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
