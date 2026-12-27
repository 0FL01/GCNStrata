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

// Compare real singleton launches against the full tiled recurrence, before
// the output projection can hide low-bit differences. No model is required.
void probe_recurrence() {
    using namespace nemo::gdp_detail;
    hipFuncAttributes attr{};
    HIP_OK(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(head_step)));
    std::printf("GDP head_step: registers=%d LDS=%zu private=%zu\n",
                attr.numRegs, size_t(attr.sharedSizeBytes), size_t(attr.localSizeBytes));
    if (attr.localSizeBytes) throw std::runtime_error("GDP head_step uses private memory");

    constexpr int hist = 3 * channels, bank = hist + nv * dk;
    std::mt19937 rng(1906);
    auto random = [&](int n) {
        std::vector<float> v(n);
        for (auto& x : v) x = (int(rng() >> 8) - 8388608) * 0x1p-23f;
        return v;
    };
    auto upload = [](const std::vector<float>& v) {
        auto p = device<float>(v.size());
        HIP_OK(hipMemcpy(p.get(), v.data(), v.size()*sizeof(float), hipMemcpyHostToDevice));
        return p;
    };
    auto read = [](const float* p, int n) {
        std::vector<float> v(n);
        HIP_OK(hipMemcpy(v.data(), p, n*sizeof(float), hipMemcpyDeviceToHost));
        return v;
    };
    auto compare = [&](const char* what, const float* p, const std::vector<float>& expected) {
        auto got = read(p, expected.size());
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(expected[i]) || std::memcmp(&expected[i], &got[i], sizeof(float))) {
                std::fprintf(stderr, "GDP %s[%zu] reference=%a actual=%a\n", what, i, expected[i], got[i]);
                throw std::runtime_error("GDP recurrence mismatch");
            }
        }
    };
    auto weights = upload(random(4*channels + 2*heads + nv));
    auto banks = upload(random(4*bank));
    auto ref = upload(read(banks.get(), bank));
    nemo::GDPRecurrence g{};
    g.cq = weights.get(); g.ck = g.cq + 4*nq; g.cv = g.ck + 4*nk;
    g.a_log = g.cv + 4*steps*nv; g.dt_bias = g.a_log + heads; g.norm = g.dt_bias + heads;
    for (int i = 0; i < 4; ++i) {
        g.bank_history[i] = banks.get() + i*bank;
        g.bank_matrix[i] = g.bank_history[i] + hist;
    }
    g.ring_select(0);
    nemo::GDPRecurrence tiled = g;
    tiled.history = ref.get(); tiled.matrix = ref.get() + hist;
    for (int n : {1, 2, 7, 15, 16, 17, nemo::tile_rows}) {
        auto slots = random(n*token_words);
        // Both softplus branches, saturated beta, signed zero, repeated memo hit.
        slots[channels] = 24.f;
        slots[channels + 1] = -24.f;
        slots[channels + heads] = -100.f;
        slots[0] = -0.f;
        if (n > 2) std::copy_n(slots.data(), token_words, slots.data() + (n-1)*token_words);
        auto raw = upload(slots);
        auto out = device<float>(n*nv);
        auto chunk = [&](int start, int count) {
            std::vector<float> planes(count*token_words);
            int offset = 0;
            for (int width : {nq, nk, steps*nv, heads, steps*heads, nv}) {
                for (int t = 0; t < count; ++t)
                    std::copy_n(slots.data() + (start+t)*token_words + offset, width,
                                planes.data() + count*offset + t*width);
                offset += width;
            }
            auto batch = upload(planes), prepared = device<float>(count*channels);
            float* d = batch.get() + count*channels;
            float* b = d + count*heads;
            tiled.advance_batch(batch.get(), prepared.get(), d, b, b + count*steps*heads, count, nullptr);
            HIP_OK(hipGetLastError());
            return read(batch.get(), count*nv);
        };
        auto expected = chunk(0, n);
        auto state = read(ref.get(), bank);
        if (n > 16) {
            // Restore the incoming canonical bank, then resume with a paired
            // suffix across both short/paired and paired/paired boundaries.
            HIP_OK(hipMemcpy(ref.get(), g.history, bank*sizeof(float), hipMemcpyDeviceToDevice));
            auto replay = chunk(0, n-16);
            auto checkpoint = read(ref.get(), bank);
            ref = upload(checkpoint);
            tiled.history = ref.get(); tiled.matrix = ref.get() + hist;
            auto suffix = chunk(n-16, 16);
            replay.insert(replay.end(), suffix.begin(), suffix.end());
            if (std::memcmp(replay.data(), expected.data(), n*nv*sizeof(float)))
                throw std::runtime_error("GDP restored output mismatch");
            compare("restored history and matrix", ref.get(), state);
        }
        auto step = [&](int t) {
            g.output = out.get() + t*nv;
            const int slot = n > 2 && t == n-1 ? 0 : t;
            g.advance(raw.get() + slot*token_words, nullptr);
            HIP_OK(hipGetLastError());
            g.speculative = false;
        };
        // Write one or two proposals without promoting either. Hold the old
        // bank, revert, then replay from the same immutable slots.
        if (n <= 2) {
            const int original = g.committed;
            auto before = read(g.history, bank);
            HIP_OK(hipMemset(out.get(), 0xff, n*nv*sizeof(float)));
            for (int t = 0; t < n; ++t) {
                g.ring_speculate();
                auto parent = read(g.read_history, bank);
                step(t);
                compare("parent", g.read_history, parent);
                compare("committed", g.history, before);
            }
            compare("proposal", g.next_history, state);
            compare("proposal output", out.get(), expected);
            g.ring_commit(true);
            if (g.held != original || g.committed == original) throw std::runtime_error("GDP hold failed");
            g.ring_revert();
            if (g.committed != original || g.held != -1 || !g.spec.empty()) throw std::runtime_error("GDP revert failed");
            compare("reverted", g.history, before);
        }
        HIP_OK(hipMemset(out.get(), 0xff, n*nv*sizeof(float)));
        for (int t = 0; t < n; ++t) {
            if (n == 2) g.ring_speculate();
            step(t);
        }
        while (!g.spec.empty()) {
            const int promoted = g.spec.front();
            g.ring_commit();
            if (g.committed != promoted || g.history != g.bank_history[promoted] || g.matrix != g.bank_matrix[promoted])
                throw std::runtime_error("GDP promotion failed");
        }
        compare("output", out.get(), expected);
        compare("history and matrix", g.history, state);
        compare("immutable slots", raw.get(), slots);
    }
    std::puts("GDP singleton, restored chunks and ring replay match full chunks bitwise");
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

// Verify every packed word and both other outputs across pending states.
void probe_wave_norm() {
    constexpr int n=nemo::width, words=n/4+n/32;
    std::mt19937 rng(1906);
    std::vector<float> input(7*n);
    for (auto& f:input) f=(int(rng()>>8)-8388608)*0x1p-23f;
    auto src=device<float>(input.size());
    HIP_OK(hipMemcpy(src.get(),input.data(),input.size()*sizeof(float),hipMemcpyHostToDevice));
    const float* p=src.get();
    auto buf=device<float>(5*n);
    float *r=buf.get(), *x=r+3*n, *shortcut=x+n;
    auto encoded=device<unsigned>(words);
    for (int mode=0;mode<3;++mode) {
        std::vector<unsigned> ref(4*n+words), got(ref.size());
        for (bool wave:{false,true}) {
            HIP_OK(hipMemcpy(r,p,3*n*sizeof(float),hipMemcpyDeviceToDevice));
            HIP_OK(hipMemset(x,0xff,2*n*sizeof(float)));
            nemo::Pending pending;
            if (mode) pending={p+3*n,mode==2?p+4*n:nullptr,p,p+3};
            hipEvent_t ready{};
            HIP_OK(hipEventCreateWithFlags(&ready,hipEventDisableTiming));
            nemo::pending_norm(r,pending,p+6,p+5*n,x,p+9,p+6*n,shortcut,nullptr,ready,wave);
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventSynchronize(ready));
            HIP_OK(hipEventDestroy(ready));
            if (!wave) nemo::q8i::encode<<<6,128>>>(reinterpret_cast<const nemo::q8i::F*>(x),encoded.get(),96);
            HIP_OK(hipGetLastError());
            auto& out=wave?got:ref;
            HIP_OK(hipMemcpy(out.data(),r,3*n*sizeof(float),hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(out.data()+3*n,shortcut,n*sizeof(float),hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(out.data()+4*n,wave?reinterpret_cast<unsigned*>(x):encoded.get(),words*sizeof(unsigned),hipMemcpyDeviceToHost));
        }
        if (got!=ref) throw std::runtime_error("GDP wave norm mismatch mode="+std::to_string(mode));
    }
}

enum class Path { Regular, Head, GDP, Wave, GDPOutput };
void probe(int in, int out, int limit = 256, Path path = Path::Regular) {
    using namespace nemo::gdp_detail;
    const bool gdp=path==Path::GDP || path==Path::Wave, head=path==Path::Head;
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
        if (path==Path::Wave) {
            hipFuncAttributes attr{};
            HIP_OK(hipFuncGetAttributes(&attr,reinterpret_cast<const void*>(project<true>)));
            std::printf("GDP wave: registers=%d LDS=%zu private=%zu\n",attr.numRegs,size_t(attr.sharedSizeBytes),size_t(attr.localSizeBytes));
            auto packed=device<unsigned>(864);
            nemo::q8i::encode<<<6,128>>>(reinterpret_cast<const nemo::q8i::F*>(x.get()),packed.get(),96);
            HIP_OK(hipGetLastError());
            project<true><<<token_words/wave_rows,32*wave_rows>>>(banks[0],banks[1],banks[2],banks[3],banks[4],banks[5],
                reinterpret_cast<const float*>(packed.get()),y.get(),y.get()+channels,y.get()+channels+heads,y.get()+token_words-nv);
            HIP_OK(hipGetLastError());
            HIP_OK(hipDeviceSynchronize());
        } else if (gdp) {
            project<false><<<integer_rows/nemo::q8i::fused_rows,512>>>(banks[0],banks[1],banks[2],banks[3],banks[4],banks[5],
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
    probe_wave_norm();
    probe_recurrence();
    using namespace nemo::gdp_detail;
    probe(3072, channels+(1+steps)*heads+nv, 1, Path::GDP);
    probe(3072, token_words, 1, Path::Wave);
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
