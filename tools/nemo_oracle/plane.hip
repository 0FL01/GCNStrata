// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/plane.hip -o nemo-plane
#include "../../src/nemo/graph.hpp"
#include <random>
#include <cstring>

namespace {
using nemo::check;
using nemo::QBlock;

template<class T> auto device(size_t count) {
    void* p;
    HIP_OK(hipMalloc(&p, count*sizeof(T)));
    return std::unique_ptr<T, decltype(&hipFree)>(static_cast<T*>(p), &hipFree);
}

// D9 raw GGUF head reference, independent of plane repacking.
__global__ void raw_head(const QBlock* __restrict__ w, const float* __restrict__ x,
                        float* __restrict__ out, int blocks, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 64;
    if (row >= rows) return;
    int lane = threadIdx.x % 64, off = (lane % 4) * 8;
    float acc = 0;
    for (int i = lane / 4; i < blocks; i += 16) {
        const QBlock& b = w[row * blocks + i];
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(float(b.q[off+j]), x[32*i+off+j], dot);
        acc = fmaf(__half2float(b.d), dot, acc);
    }
    for (int d = 32; d; d >>= 1) acc += __shfl_down(acc, d, 64);
    if (!lane) out[row] = acc;
}

// Independent W8A8 reference: GGUF rows before conversion, scalar digit
// generation, 32-lane block accumulation and the prescribed XOR tree.
__global__ void raw_g32(const QBlock* w, const float* x, float* y, int blocks, int rows) {
    int row = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x%32;
    if (row >= rows) return;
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

void probe(int in, int out, int limit = 256, bool head = false) {
    std::mt19937 rng(906);
    std::vector<QBlock> weights(size_t(out)*(in/32));
    for (auto& b : weights) {
        b.d = __float2half((int(rng()%2049)-1024)/31001.f);
        for (auto& q : b.q) q = int(rng() >> 24)-128;
    }
    std::vector<float> input(limit*in), expected(limit*out);
    for (auto& x : input) x = (int(rng() >> 8)-8388608)/3700001.f;
    std::fill_n(input.begin(), 32, 0.f);
    auto w = device<QBlock>(weights.size());
    auto x = device<float>(input.size());
    auto y = device<float>((limit+8)*out);
    const size_t bytes = weights.size()*sizeof(QBlock);
    HIP_OK(hipMemcpy(w.get(), weights.data(), bytes, hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(x.get(), input.data(), input.size()*sizeof(float), hipMemcpyHostToDevice));

    // Compute all reference prefixes before repacking the same allocation in place.
    for (int t = 0; t < limit; ++t) {
        if (head) raw_head<<<(out+3)/4,256>>>(w.get(), x.get()+t*in, y.get()+t*out, in/32, out);
        else raw_g32<<<(out+7)/8,256>>>(w.get(), x.get()+t*in, y.get()+t*out, in/32, out);
    }
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(expected.data(), y.get(), expected.size()*sizeof(float), hipMemcpyDeviceToHost));
    if (head) nemo::repack_plane(w.get(), bytes, in, out);
    else {
        auto converted = nemo::q8i::convert(weights.data(), bytes, in, out);
        HIP_OK(hipMemcpy(w.get(), converted.data(), bytes, hipMemcpyHostToDevice));
    }

    if (head && in==3072 && out==65536) {
        // Both views of the D16 bank. An even, non-quad-aligned spill
        // changes the code and scale bases but not the canonical order.
        for (int spill : {0,2}) {
            int rows=spill ? out-128 : out;
            auto view=nemo::lex_detail::direct(w.get(),out);
            auto order=device<uint16_t>(rows);
            std::vector<uint16_t> dst(rows);
            for (int i=0;i<rows;++i) dst[i]=uint16_t(spill ? rows-1-i : i);
            if (spill) {
                HIP_OK(hipMemcpy(order.get(),dst.data(),rows*sizeof(uint16_t),hipMemcpyHostToDevice));
                view.q+=spill*(in/16);
                view.scales+=spill*(in/64);
                view.order=order.get();
            }
            for (int mode : {1,2}) {
                std::vector<float> got(rows*limit);
                HIP_OK(hipMemset(y.get(),0xff,got.size()*sizeof(float)));
                for (int t=0;t<limit;++t)
                    view.run(x.get()+t*in,y.get()+t*rows,rows,nullptr,mode);
                HIP_OK(hipGetLastError());
                HIP_OK(hipMemcpy(got.data(),y.get(),got.size()*sizeof(float),hipMemcpyDeviceToHost));
                for (int t=0;t<limit;++t) for (int i=0;i<rows;++i)
                    if (std::memcmp(&got[t*rows+dst[i]],&expected[t*out+spill+i],sizeof(float)))
                        throw std::runtime_error("resident head mismatch mode="+std::to_string(mode)+
                                                 " spill="+std::to_string(spill)+" row="+std::to_string(i));
            }
        }
    }

    for (int n : {1,2,7,8,9,127,128,129,256}) {
        if (n > limit) break;
        // Poison live output and a spare token tile to catch missed and excess stores.
        std::vector<float> got((n+8)*out);
        const size_t size = got.size()*sizeof(float);
        HIP_OK(hipMemset(y.get(), 0xff, size));
        if (head) {
            for (int t = 0; t < n; ++t)
                nemo::q8_plane(w.get(), x.get()+t*in, y.get()+t*out, in, out, nullptr);
        } else nemo::q8_batch(w.get(), x.get(), y.get(), in, out, n, nullptr);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(got.data(), y.get(), size, hipMemcpyDeviceToHost));
        for (int i = 0; i < n*out; ++i) {
            if (!std::isfinite(expected[i]) || std::memcmp(&got[i], &expected[i], sizeof(float))) {
                std::fprintf(stderr, "%d->%d n=%d token=%d row=%d raw=%a packed=%a\n",
                             in, out, n, i/out, i%out, expected[i], got[i]);
                throw std::runtime_error("Q8 mismatch");
            }
        }
        const auto* tail = reinterpret_cast<const unsigned char*>(got.data()+n*out);
        if (!std::all_of(tail, tail+8*out*sizeof(float), [](unsigned char b) { return b == 0xff; }))
            throw std::runtime_error("Q8 store past batch n=" + std::to_string(n) + " out=" + std::to_string(out));
    }
}
// Compare the single-row FFN handoff against the two independent D16
// projections, including every packed word and scale, not just output y.
template<int H> void probe_ffn() {
    using namespace nemo::moe_detail;
    constexpr int K = H/32;
    std::mt19937 rng(906);
    auto matrix = [&](int in, int out) {
        std::vector<QBlock> weights(size_t(out)*(in/32));
        for (auto& b : weights) {
            b.d = __float2half((int(rng()%2049)-1024)/310010.f);
            for (auto& q : b.q) q = int(rng() >> 24)-128;
        }
        auto bytes = nemo::q8i::convert(weights.data(), weights.size()*sizeof(QBlock), in, out);
        auto w = device<unsigned char>(bytes.size());
        HIP_OK(hipMemcpy(w.get(), bytes.data(), bytes.size(), hipMemcpyHostToDevice));
        return w;
    };
    auto up = matrix(embed, H), down = matrix(H, embed);
    auto x = device<float>(embed), h = device<float>(H), y = device<float>(embed);
    auto encoded = device<unsigned>(9*K);
    std::vector<float> input(embed), ref(embed), got(embed);
    std::vector<unsigned> packed(9*K), panel(H);
    for (int test=0; test<16; ++test) {
        if (test) for (auto& v : input) v = (int(rng() >> 8)-8388608)/3700001.f;
        HIP_OK(hipMemcpy(x.get(), input.data(), embed*sizeof(float), hipMemcpyHostToDevice));
        activated_up(up.get(), x.get(), h.get(), embed, H, nullptr);
        nemo::q8i::encode<<<K/16,128>>>(reinterpret_cast<const nemo::q8i::F*>(h.get()), encoded.get(), K);
        nemo::q8(down.get(), h.get(), y.get(), H, embed, nullptr);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(packed.data(), encoded.get(), 9*K*sizeof(unsigned), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(ref.data(), y.get(), embed*sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemset(h.get(), 0xff, H*sizeof(float)));
        HIP_OK(hipMemset(y.get(), 0xff, embed*sizeof(float)));
        panel_ffn<H>(up.get(), down.get(), x.get(), h.get(), y.get(), nullptr);
        HIP_OK(hipMemcpy(panel.data(), h.get(), H*sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got.data(), y.get(), embed*sizeof(float), hipMemcpyDeviceToHost));
        for (int i=0; i<H; ++i) {
            const unsigned want = i<8*K ? packed[(i/4%K)*8 + i/(4*K)*4 + i%4] : i<9*K ? packed[i] : ~0u;
            if (panel[i]!=want) throw std::runtime_error("FFN panel mismatch at word " + std::to_string(i));
        }
        if (std::memcmp(ref.data(), got.data(), embed*sizeof(float))) throw std::runtime_error("FFN output mismatch");
    }
    std::printf("FFN %d panel and output match D16 bitwise\n", H);
    // The pair is bigger than L2. Time complete handoffs, including the
    // producer epilogue and any tail from the 1024-thread workgroups.
    constexpr int calls = 512;
    std::array<std::vector<double>,2> us;
    for (int round=0; round<10; ++round) {
        for (int arm=0; arm<2; ++arm) {
            const int direct = arm ^ (round&1);
            HIP_OK(hipDeviceSynchronize());
            const auto start = std::chrono::steady_clock::now();
            for (int i=0; i<calls; ++i) {
                if (direct) panel_ffn<H>(up.get(), down.get(), x.get(), h.get(), y.get(), nullptr);
                else {
                    activated_up(up.get(), x.get(), h.get(), embed, H, nullptr);
                    nemo::q8(down.get(), h.get(), y.get(), H, embed, nullptr);
                }
            }
            HIP_OK(hipGetLastError());
            HIP_OK(hipDeviceSynchronize());
            const auto dt = std::chrono::steady_clock::now()-start;
            if (round>=2) us[direct].push_back(std::chrono::duration<double,std::micro>(dt).count()/calls);
        }
    }
    for (auto& arm : us) std::sort(arm.begin(), arm.end());
    std::printf("FFN %d us/pair float=%.2f panel=%.2f\n", H, (us[0][3]+us[0][4])/2, (us[1][3]+us[1][4])/2);
}
} // namespace

int main() try {
    probe_ffn<4096>();
    probe_ffn<12288>();
    for (int out : {4,24,72,768,3072,4096}) probe(3072, out);
    probe(768, 3072);
    probe(4096, 3072);
    probe(3072, 12288, 9);
    probe(12288, 3072, 9);
    probe(3072, 65536, 9, true); // one independently packed vocabulary shard
    std::puts("G32 and paired head match raw Q8 bitwise");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
