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

// Compare each packed word and scale, not just dots (which can mask an
// encoding error). Separate launches keep the reference arithmetic independent.
template<bool Packed>
__global__ void encoding(const nemo::q8i::F* x, const float* sums, unsigned* out) {
    using namespace nemo::q8i;
    int i=blockIdx.x*64+threadIdx.x;
    unsigned q;
    float scale;
    if constexpr (Packed) byte_digits(x[i],q,scale);
    else digits(x[i],q,scale);
    float z=leader_sum<Packed>(sums[i]);
    out[3*i]=q;
    out[3*i+1]=__float_as_int(scale);
    out[3*i+2]=i%32 ? 0 : __float_as_int(z);
}

void probe_encoding() {
    constexpr int groups=8192, lanes=8*groups;
    std::vector<float> input(4*lanes), sums(lanes);
    std::mt19937 rng(906);
    for (int g=0;g<groups;++g) {
        float* a=input.data()+32*g;
        if (g<508) {
            // Every signed halfway and its neighbours, first exact, then
            // rounded products: e.g. 0x1.6ad5acp-3 * (127.f/3) rounds to
            // 7.5 (digit 8), but a contracted multiply+bias yields 7.
            float m=g<254 ? 127.f : 3.f;
            float v=(g%254-126.5f)/(127.f/m);
            for (int j=0;j<32;j+=4) {
                a[j]=v; a[j+1]=std::nextafter(v,-m); a[j+2]=std::nextafter(v,m); a[j+3]=-v;
            }
            a[g%32]=m;
        } else if (g<512) {
            // Signed zero, subnormal inputs and scales, and overflow of
            // the reciprocal. Compare under the device's own FTZ mode.
            constexpr float peaks[]={0.f,0x1p-130f,0x1p-126f,0x1p-120f};
            for (int j=0;j<32;++j) a[j]=peaks[g-508]*((j-16)/16.f);
        } else {
            int exponent=int(rng()%240)-120;
            for (int j=0;j<32;++j) a[j]=std::ldexp(float(int(rng()>>8)-8388608),exponent-23);
        }
    }
    for (int i=0;i<lanes;++i) {
        // Force cancellation at the first XOR, with smaller live terms.
        int l=i%32;
        sums[i]=l==0 ? 0x1p50f : l==16 ? -0x1p50f : float(int(rng()>>8)-8388608)/37.f;
    }
    auto x=device<nemo::q8i::F>(lanes);
    auto z=device<float>(lanes);
    auto y=device<unsigned>(3*lanes);
    HIP_OK(hipMemcpy(x.get(),input.data(),input.size()*sizeof(float),hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(z.get(),sums.data(),sums.size()*sizeof(float),hipMemcpyHostToDevice));
    std::vector<unsigned> ref(3*lanes), got(3*lanes);
    encoding<false><<<lanes/64,64>>>(x.get(),z.get(),y.get());
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(ref.data(),y.get(),ref.size()*sizeof(unsigned),hipMemcpyDeviceToHost));
    HIP_OK(hipMemset(y.get(),0xff,got.size()*sizeof(unsigned)));
    encoding<true><<<lanes/64,64>>>(x.get(),z.get(),y.get());
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(got.data(),y.get(),got.size()*sizeof(unsigned),hipMemcpyDeviceToHost));
    for (int i=0;i<3*lanes;++i) if (ref[i]!=got[i]) {
        std::fprintf(stderr,"G32 group=%d lane=%d field=%d raw=%08x packed=%08x\n",i/24,i/3%64,i%3,ref[i],got[i]);
        throw std::runtime_error("G32 digits, scale or leader mismatch");
    }
}

// Synthetic target FFN pair. Compare both the activated row and the output
// against the stock single-row kernels, including exact-zero input groups.
template<int H>
void probe_quad() {
    using namespace nemo::moe_detail;
    std::mt19937 rng(906);
    std::vector<QBlock> weights(size_t(H)*embed/32);
    for (auto& b : weights) {
        b.d=__float2half((int(rng()%2049)-1024)/3100000.f);
        for (auto& q : b.q) q=int(rng()>>24)-128;
    }
    auto w=device<QBlock>(weights.size());
    const auto packed=nemo::q8i::convert(weights.data(),weights.size()*sizeof(QBlock),embed,H);
    HIP_OK(hipMemcpy(w.get(),packed.data(),packed.size(),hipMemcpyHostToDevice));
    auto x=device<float>(embed);
    auto buf=device<float>(H+embed+32);
    auto* h=buf.get();
    auto* y=h+H;
    std::vector<float> input(embed), ref(H+embed+32), got(ref.size());
    const size_t bytes=ref.size()*sizeof(float);
    for (int pass=0;pass<3;++pass) {
        if (pass) for (auto& v : input) v=(int(rng()>>8)-8388608)/3700001.f;
        if (pass==2) for (int i=0;i<embed;i+=64) std::fill_n(input.begin()+i,32,0.f);
        HIP_OK(hipMemcpy(x.get(),input.data(),embed*sizeof(float),hipMemcpyHostToDevice));
        HIP_OK(hipMemset(h,0xff,bytes));
        activated_up(w.get(),x.get(),h,embed,H,nullptr);
        nemo::q8(w.get(),h,y,H,embed,nullptr);
        HIP_OK(hipMemcpy(ref.data(),h,bytes,hipMemcpyDeviceToHost));
        HIP_OK(hipMemset(h,0xff,bytes));
        quad_pair<H>(w.get(),w.get(),x.get(),h,y,nullptr);
        HIP_OK(hipMemcpy(got.data(),h,bytes,hipMemcpyDeviceToHost));
        for (size_t i=0;i<ref.size();++i) if (std::memcmp(&got[i],&ref[i],sizeof(float))) {
            std::fprintf(stderr,"quad H=%d pass=%d index=%zu stock=%a got=%a\n",H,pass,i,ref[i],got[i]);
            throw std::runtime_error("FFN quad mismatch");
        }
    }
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

enum class Path { Regular, Head, GDP, GDPOutput };
void probe(int in, int out, int limit = 256, Path path = Path::Regular) {
    using namespace nemo::gdp_detail;
    const bool gdp=path==Path::GDP, head=path==Path::Head;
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
    // Exercise the real six-way singleton launch and contiguous raw slot,
    // including both partially populated scalar projection CTAs.
    QBlock* banks[6]{};
    if (gdp) {
        int offset=0, b=0;
        for (int rows : {nq,nk,steps*nv,heads,steps*heads,nv}) {
            size_t count=rows*(in/32);
            auto packed=nemo::q8i::convert(weights.data()+offset,count*sizeof(QBlock),in,rows);
            banks[b++]=w.get()+offset;
            HIP_OK(hipMemcpy(w.get()+offset,packed.data(),packed.size(),hipMemcpyHostToDevice));
            offset+=count;
        }
    } else if (head) nemo::repack_plane(w.get(), bytes, in, out);
    else {
        auto converted = nemo::q8i::convert(weights.data(), bytes, in, out);
        HIP_OK(hipMemcpy(w.get(), converted.data(), bytes, hipMemcpyHostToDevice));
    }

    for (int n : {1,2,7,8,9,127,128,129,256}) {
        if (n > limit) break;
        // Poison live output and a spare token tile to catch missed and excess stores.
        std::vector<float> got((n+8)*out);
        const size_t size = got.size()*sizeof(float);
        HIP_OK(hipMemset(y.get(), 0xff, size));
        if (gdp) {
            project<<<integer_rows/nemo::q8i::fused_rows,512>>>(banks[0],banks[1],banks[2],banks[3],banks[4],banks[5],
                x.get(),y.get(),y.get()+channels,y.get()+channels+heads,y.get()+channels+(1+steps)*heads);
        } else if (path==Path::GDPOutput) {
            nemo::q8i::launch_prefetch<nv/32,4,2>(w.get(),x.get(),y.get(),out,nullptr);
        } else if (head) {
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
} // namespace

int main() try {
    probe_encoding();
    probe_quad<nemo::moe_detail::hidden>();
    probe_quad<nemo::moe_detail::dense>();
    using namespace nemo::gdp_detail;
    probe(3072, channels+(1+steps)*heads+nv, 1, Path::GDP);
    probe(nv, 3072, 1, Path::GDPOutput);
    probe(1536, 3072, 1);
    for (int out : {4,24,72,768,3072,4096}) probe(3072, out);
    probe(768, 3072);
    probe(4096, 3072);
    probe(3072, 12288, 9);
    probe(12288, 3072, 9);
    probe(3072, 65536, 9, Path::Head); // one independently packed vocabulary shard
    std::puts("G32 and paired head match raw Q8 bitwise");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
