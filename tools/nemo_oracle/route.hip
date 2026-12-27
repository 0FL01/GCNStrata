// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/route.hip -o nemo-route
#include "../../src/nemo/graph.hpp"
#include <random>
#include <cstring>

namespace {
using nemo::check;
using namespace nemo::moe_detail;

// Frozen 3870abd2 router; raw GGUF MX control lives only in this probe.
namespace prior {
__global__ void gate_logits(const float* gate, const float* x, float* logits) {
    __shared__ float partial[4];
    int t = threadIdx.x;
    gate += blockIdx.x * embed;
    x += blockIdx.y * embed;
    logits += blockIdx.y * experts;
    float a = 0.f, b = 0.f;
#pragma unroll
    for (int j = 0; j < embed / 512; ++j) {
        int i = j * 512 + t;
        a = fmaf(gate[i], x[i], a);
        b = fmaf(gate[i+256], x[i+256], b);
    }
    float v = sum_wave(a + b);
    if (!(t & 63)) partial[t >> 6] = v;
    __syncthreads();
    if (!t) logits[blockIdx.x] = (partial[0]+partial[1]) + (partial[2]+partial[3]);
}

__global__ void select_experts(const float* logits, const float* bias, int* ids, float* weights) {
    logits += blockIdx.x * experts;
    ids += blockIdx.x * picks;
    weights += blockIdx.x * picks;
    int lane = threadIdx.x;
    float score[experts / 64];
#pragma unroll
    for (int i = 0; i < experts / 64; ++i) {
        int e = i * 64 + lane;
        score[i] = 1.f / (1.f + expf(-logits[e])) + bias[e];
    }
    float logw = 0.f;
    for (int k = 0; k < picks; ++k) {
        float best = score[0];
        int id = lane;
#pragma unroll
        for (int i = 1; i < experts / 64; ++i) {
            if (score[i] > best) { best = score[i]; id = i * 64 + lane; }
        }
#pragma unroll
        for (int d = 32; d; d >>= 1) {
            float v = __shfl_xor(best, d, 64);
            int j = __shfl_xor(id, d, 64);
            if (v > best || (v == best && j < id)) { best = v; id = j; }
        }
#pragma unroll
        for (int i = 0; i < experts / 64; ++i)
            if (id == i * 64 + lane) score[i] = -__builtin_inff();
        if (lane == k) { ids[k] = id; logw = logits[id]; }
    }
    // Stable normalization even if every selected sigmoid would underflow.
    logw = fminf(logw, 0.f) - log1pf(expf(-fabsf(logw)));
    float mx = lane < picks ? logw : -__builtin_inff();
#pragma unroll
    for (int d = 8; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, 64));
    float w = lane < picks ? expf(logw - mx) : 0.f;
    float total = sum_wave(w);
    if (lane < picks) weights[lane] = 3.16f * w / total;
}

// Pack one 32-value block per lane, independent of the plane writer.
__global__ void pack_raw(const float* x, Packed* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x += 32*i;
    float m = 0;
    for (int j = 0; j < 32; ++j) m = fmaxf(m, fabsf(x[j]));
    Packed row{};
    row.scale = m / (127.f * 254.f);
    for (int j = 0; j < 32; ++j) {
        float z = m ? x[j] * (127.f/m) : 0.f;
        float h = nearbyintf(z);
        int l = int(nearbyintf((z-h)*254.f));
        row.hi[j/4] |= (unsigned(int(h)) & 255u) << (8*(j%4));
        row.lo[j/4] |= (unsigned(l) & 255u) << (8*(j%4));
    }
    dst[i] = row;
}

template<bool up>
__global__ void project_raw(const unsigned char* raw, const int* ids, const Packed* packed, float* y) {
    constexpr int rows = up ? hidden : latent, blocks = (up ? latent : hidden)/32;
    constexpr int lanes = up ? 8 : 64;
    int pick = blockIdx.y, lane = threadIdx.x % lanes;
    int row = (blockIdx.x * 128 + threadIdx.x) / lanes;
    int base = (ids[pick] * rows + row) * blocks;
    float v = 0;
    for (int b = lane; b < blocks; b += lanes) {
        const auto* src = raw + 17*(base+b);
        const auto& a = packed[(up ? 0 : pick)*blocks+b];
        unsigned e = src[0];
        float scale = __uint_as_float(e ? e << 23 : 0x00400000u);
        int hi = 0, lo = 0;
        for (int j = 0; j < 32; ++j) {
            constexpr int mag[] = {0,1,2,3,4,6,8,12};
            int code = src[1+j%16] >> (j >= 16 ? 4 : 0);
            int w = (code & 8) ? -mag[code & 7] : mag[code & 7];
            hi += w * static_cast<signed char>(a.hi[j/4] >> (8*(j%4)));
            lo += w * static_cast<signed char>(a.lo[j/4] >> (8*(j%4)));
        }
        float dot = float(hi * 254 + lo) * a.scale;
        v += scale * (0.5f * dot);
    }
    for (int d = lanes/2; d; d >>= 1) v += __shfl_xor(v, d, 64);
    if (!lane) y[pick*rows+row] = up ? activate(v) : v;
}
} // namespace prior

using Byte = unsigned char;
template<class T> auto device(size_t count = 1) {
    void* p;
    HIP_OK(hipMalloc(&p, count*sizeof(T)));
    return std::unique_ptr<T, decltype(&hipFree)>(static_cast<T*>(p), &hipFree);
}

// Full GGUF strides, both nibble signs, mixed scales including E8M0 zero.
__global__ void generate(Byte* raw, unsigned seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned x = seed + i * 0x9e3779b9u;
    raw[17*i] = i%97 ? 117 + (x >> 29) : 0;
    for (int j = 1; j <= 16; ++j) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        raw[17*i+j] = x >> 24;
    }
}

struct Bank {
    static constexpr size_t bytes = 17ull * bank_blocks;
    decltype(device<Byte>()) raw = device<Byte>(bytes), split = device<Byte>(bytes);
    explicit Bank(unsigned seed) {
        generate<<<bank_blocks/256,256>>>(raw.get(), seed);
        HIP_OK(hipGetLastError());
        split_mx<<<bank_blocks/256,256>>>(raw.get(), reinterpret_cast<Words*>(split.get()),
                                        split.get()+16*bank_blocks);
        HIP_OK(hipGetLastError());
    }
};

struct Input {
    alignas(16) unsigned short compact[experts*embed];
    float gate[experts*embed], x[embed], bias[experts], z[latent], norm[latent];
};
struct Result {
    float logits[experts], weights[picks], h[picks*hidden], rows[picks*latent], mixed[latent];
    int ids[picks];
    alignas(16) Packed packed[picks*hidden/32];
};

template<class T, size_t N>
void same(const char* stage, const T (&a)[N], const T (&b)[N]) {
    for (size_t i = 0; i < N; ++i)
        if (!std::isfinite(a[i]) || std::memcmp(a+i, b+i, sizeof(T))) {
            std::fprintf(stderr, "%s[%zu] old=%a new=%a\n", stage, i, double(a[i]), double(b[i]));
            throw std::runtime_error("route mismatch");
        }
}

// Compare all base-254 digits and scales after undoing the split layout.
template<int B, int N>
void packed_equal(const Packed* raw, const Packed* plane) {
    ActivationRow<B> row;
    for (int k = 0; k < N; ++k) {
        std::memcpy(&row, plane+k*B, sizeof(row));
        for (int i = 0; i < B; ++i) {
            const auto& p = raw[k*B+i];
            for (int j = 0; j < 8; ++j)
                if (p.hi[j] != row.digit[j/4][i][j%4] || p.lo[j] != row.digit[2+j/4][i][j%4] ||
                    std::memcmp(&p.scale, row.scale+i, sizeof(float)))
                    throw std::runtime_error("MX pack mismatch at block " + std::to_string(k*B+i));
        }
    }
}

void probe() {
    Bank up(906), down(3072);
    auto host = std::make_unique<Input>();
    auto input = device<Input>();
    auto counter = device<unsigned>();
    HIP_OK(hipMemset(counter.get(), 0, sizeof(unsigned)));
    auto ref = device<Result>(), got = device<Result>();
    Result a, b;
    std::mt19937 rng(906);
    auto sample = [&] { return (int(rng() >> 8)-8388608)/3700001.f; };
    constexpr int blocks = latent * (embed/32);
    auto compress = device<Byte>(34*blocks);
    std::vector<Byte> bank(34*blocks);
    std::mt19937 codes(19);
    for (int i = 0; i < 32*blocks; ++i) bank[i] = Byte(codes());
    for (int i = 0; i < blocks; ++i) {
        const uint16_t scale = i < embed ? 0 : 0x1800 + codes()%2048;
        std::memcpy(bank.data()+32*blocks+2*i, &scale, sizeof(scale));
    }
    HIP_OK(hipMemcpy(compress.get(), bank.data(), bank.size(), hipMemcpyHostToDevice));
    for (int test = 0; test < 10; ++test) {
        auto& in = *host;
        for (auto& v : in.gate) v = test < 2 ? 0.f : sample()/64;
        for (auto& v : in.x) v = sample();
        for (auto& v : in.bias) v = test < 2 ? 0.f : sample()/16;
        for (auto& v : in.z) v = sample();
        for (auto& v : in.norm) v = sample();
        if (test == 0) std::fill_n(in.z, 32, 0.f); // all scores tied, zero activation block
        if (test == 1) {
            // Every sigmoid underflows; tied biased winners span lanes 0..63.
            in.x[0] = 1.f;
            for (int e = 0; e < experts; ++e) in.gate[e*embed] = -128.f - e%17;
            for (int e : {7,8,63,64,127,128,255,256,504,511}) in.bias[e] = 1.f;
        }
        // Match the loader contract: FP32 control and BF16 storage encode
        // exactly the same weights, not two differently rounded routers.
        for (int i = 0; i < experts*embed; ++i) {
            uint32_t bits;
            std::memcpy(&bits, in.gate+i, sizeof(bits));
            in.compact[i] = bits >> 16;
            bits &= 0xffff0000u;
            std::memcpy(in.gate+i, &bits, sizeof(bits));
        }
        HIP_OK(hipMemcpy(input.get(), host.get(), sizeof(Input), hipMemcpyHostToDevice));
        HIP_OK(hipMemset(ref.get(), 0xff, sizeof(Result)));
        HIP_OK(hipMemset(got.get(), 0xfe, sizeof(Result)));
        auto* d = input.get();
        auto *r = ref.get(), *g = got.get();
        prior::gate_logits<<<experts,256>>>(d->gate, d->x, r->logits);
        gate_logits<true><<<experts,64>>>(reinterpret_cast<const float*>(d->compact), d->x, g->logits);
        prior::select_experts<<<1,64>>>(r->logits, d->bias, r->ids, r->weights);
        select_experts<<<1,64>>>(g->logits, d->bias, g->ids, g->weights);
        // project_pair overwrites the latent pack with the activated hidden pack.
        prior::pack_raw<<<1,latent/32>>>(d->z, r->packed);
        pack<latent/32><<<latent/64,64>>>(d->z, g->packed);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(&a, r, sizeof(a), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(&b, g, sizeof(b), hipMemcpyDeviceToHost));
        same("logits", a.logits, b.logits);
        same("ids", a.ids, b.ids);
        same("weights", a.weights, b.weights);
        HIP_OK(hipMemset(g, 0xfe, sizeof(Result)));
        route_raw<true><<<experts/4,256>>>(reinterpret_cast<const float*>(d->compact), d->x,
            g->logits, d->bias, g->ids, g->weights, counter.get());
        HIP_OK(hipGetLastError());
        Result fused;
        HIP_OK(hipMemcpy(&fused, g, sizeof(fused), hipMemcpyDeviceToHost));
        same("fused logits", a.logits, fused.logits);
        same("fused ids", a.ids, fused.ids);
        same("fused weights", a.weights, fused.weights);
        packed_equal<latent/32,1>(a.packed, b.packed);
        prior::project_raw<true><<<dim3(hidden/16,picks),128>>>(up.raw.get(), r->ids, r->packed, r->h);
        prior::pack_raw<<<picks,hidden/32>>>(r->h, r->packed);
        prior::project_raw<false><<<dim3(latent/2,picks),128>>>(down.raw.get(), r->ids, r->packed, r->rows);
        project_pair(up.split.get(), down.split.get(), g->ids, d->z, g->packed, g->h, g->rows, 1, nullptr);
        mix_norm<<<1,256>>>(r->rows, r->weights, d->norm, r->mixed);
        mix_norm<<<1,256>>>(g->rows, g->weights, d->norm, g->mixed);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(&a, r, sizeof(a), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(&b, g, sizeof(b), hipMemcpyDeviceToHost));
        same("up", a.h, b.h);
        packed_equal<hidden/32,picks>(a.packed, b.packed);
        same("down", a.rows, b.rows);
        same("mix", a.mixed, b.mixed);

        // Reuse dead mixed rows as z. Include a zero G32 and reuse the
        // same arrival counter across both kernels and successive inputs.
        nemo::q8(compress.get(), d->x, r->mixed, embed, latent, nullptr);
        prior::pack_raw<<<1,latent/32>>>(r->mixed, r->packed);
        HIP_OK(hipMemset(g, 0xfe, sizeof(Result)));
        route_packed<<<front_ctas,256>>>(reinterpret_cast<const float*>(d->compact), d->x,
            g->logits, d->bias, g->ids, g->weights, counter.get(), compress.get(), g->mixed, g->packed);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(&a, r, sizeof(a), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(&b, g, sizeof(b), hipMemcpyDeviceToHost));
        same("front logits", a.logits, b.logits);
        same("front ids", a.ids, b.ids);
        same("front weights", a.weights, b.weights);
        same("front z", a.mixed, b.mixed);
        packed_equal<latent/32,1>(a.packed, b.packed);
    }
}
} // namespace

int main() try {
    probe();
    std::puts("BF16 gate/select + split MX match prior router + raw MX bitwise (10 cases)");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
