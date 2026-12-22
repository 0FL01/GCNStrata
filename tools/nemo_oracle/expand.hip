// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/expand.hip -o nemo-expand
// D13 routed expansion on synthetic BF16 rows. No model or sidecar is read; the
// loader fixture needs 57 MB in TMPDIR. Errors on live inputs: NEMO_D13_AUDIT=1.
#include "../../src/nemo/graph.hpp"
#include <cstdlib>
#include <random>

namespace {
using nemo::check;
using namespace nemo::d13;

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
template<class T> std::vector<T> download(const T* p, size_t count) {
    std::vector<T> v(count);
    HIP_OK(hipMemcpy(v.data(), p, count*sizeof(T), hipMemcpyDeviceToHost));
    return v;
}
void need(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }

// Original BF16 values next to their independently assembled FP16 fields.
struct Weights {
    std::vector<float> w = std::vector<float>(size_t(embed)*latent);
    std::unique_ptr<Record> record = std::make_unique<Record>();
    explicit Weights(std::mt19937& rng) {
        for (int r = 0; r < embed; ++r) {
            const int top = int(rng()%16)-12; // exponent of the row maximum
            record->exponent[r] = 14-top;
            for (int c = 0; c < latent; ++c) {
                const unsigned v = rng();
                if (c && !((v >> 16)%61)) continue; // exact zeros
                const int drop = c ? int((v >> 8)%14) : 0;
                const unsigned m = v & 127u, sign = (v >> 7) & 1u;
                record->bits[r][c] = uint16_t(sign << 15 | unsigned(29-drop) << 10 | m << 3);
                w[size_t(r)*latent+c] = std::ldexp((sign ? -1.f : 1.f)*float(128+m), top-drop-7);
            }
        }
    }
};

template<class F> void rejects(const char* what, F fn) {
    try { fn(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error(std::string("accepted ")+what);
}

void loader(const Weights& source) {
    auto image = std::make_unique<File>();
    std::memcpy(image->magic, "D13FP16", 8);
    for (size_t i = 0; i < blocks.size(); ++i) {
        image->record[i] = *source.record;
        image->record[i].block = blocks[i];
    }
    const char* dir = std::getenv("TMPDIR");
    std::string path = std::string(dir ? dir : "/tmp")+"/nemo-d13-XXXXXX";
    struct Temporary {
        int fd; const char* path;
        ~Temporary() { if (fd >= 0) { ::close(fd); ::unlink(path); } }
    } file{::mkstemp(path.data()), path.c_str()};
    need(file.fd >= 0, "cannot create sidecar fixture");
    auto put = [&](size_t offset, const void* data, size_t n) {
        auto* p = static_cast<const char*>(data);
        while (n) {
            const auto k = ::pwrite(file.fd, p, n, off_t(offset));
            need(k > 0, "cannot write sidecar fixture");
            p += k; offset += size_t(k); n -= size_t(k);
        }
    };
    put(0, image.get(), sizeof(File));
    {
        Sidecar good(path.c_str());
        need(good.sha.size() == 64, "sidecar identity");
        for (int c = 0; c < latent; ++c)
            need(good.value[image->record[0].bits[7][c]] == std::ldexp(source.w[7*latent+c], source.record->exponent[7]), "FP16 table");

        // Independent Q8_0 rows, then the smallest layout fault: two rows swapped.
        std::vector<nemo::QBlock> q8(size_t(embed)*(latent/32));
        for (size_t b = 0; b < q8.size(); ++b) {
            float top = 0;
            for (int j = 0; j < 32; ++j) top = std::max(top, std::fabs(source.w[32*b+j]));
            q8[b].d = __float2half(top/127.f);
            for (int j = 0; j < 32; ++j)
                q8[b].q[j] = top ? (signed char)(std::nearbyint(source.w[32*b+j]*127.f/top)) : 0;
        }
        const double distance = good.q8_distance(q8.data(), image->record[0]);
        need(distance > 0 && distance < .03, "Q8 distance");
        std::swap_ranges(q8.begin()+latent/32, q8.begin()+2*(latent/32), q8.begin()+2*(latent/32));
        rejects("swapped rows", [&]{ (void)good.q8_distance(q8.data(), image->record[0]); });
    }
    constexpr size_t bits = 8+4+4*size_t(embed);
    struct Fault { const char* name; size_t offset; uint32_t value; size_t bytes; };
    const Fault faults[] = {
        {"magic without NUL", 7, 0x20, 1},
        {"block without experts", 8, 18, 4},
        {"duplicate block", 8+sizeof(Record), 16, 4},
        {"block outside the range", 8+11*sizeof(Record), 31, 4},
        {"row exponent", 12, 4000, 4},
        {"infinite weight", bits, 0x7c00, 2},
        {"nine significant bits", bits, 0x3c04, 2},
        {"fault in the last weight", sizeof(File)-2, 0x7e00, 2},
    };
    for (const auto& f : faults) {
        put(f.offset, &f.value, f.bytes);
        rejects(f.name, [&]{ Sidecar bad(path.c_str()); });
        put(f.offset, reinterpret_cast<const char*>(image.get())+f.offset, f.bytes);
    }
    for (int delta : {1, -1}) {
        need(!::ftruncate(file.fd, off_t(sizeof(File))+delta), "resize fixture");
        rejects(delta > 0 ? "trailing byte" : "truncated file", [&]{ Sidecar bad(path.c_str()); });
    }
    rejects("missing file", []{ Sidecar bad("/nonexistent/d13"); });
    std::puts("loader: valid image accepted, 12 faults rejected");
}

// The ISA question the audit cannot answer alone: FP16 subnormals in FDOT2.
__global__ void subnormal_dot(const unsigned* in, float* out) {
    if (threadIdx.x) return;
    out[0] = __builtin_amdgcn_fdot2(halves(in[0]), halves(in[1]), 0.f, false);
    out[1] = __builtin_amdgcn_fdot2(halves(in[1]), halves(in[0]), 0.f, false);
}
void facts() {
    const auto in = upload(std::vector<unsigned>{0x0001u, 0x3c00u}); // 2^-24, 1
    const auto out = device<float>(2);
    subnormal_dot<<<1,64>>>(in.get(), out.get());
    HIP_OK(hipGetLastError());
    const auto v = download(out.get(), 2);
    for (float f : v) need(f == 0.f || f == 0x1p-24f, "unexpected FDOT2 subnormal result");
    std::printf("FDOT2 FP16 subnormal operands: %s\n", v[0] && v[1] ? "preserved" : "flushed (see the loader's subnormal count)");
}

void arithmetic(const Weights& source, std::mt19937& rng) {
    constexpr int capacity = 256, spare = 16, sampled = 32;
    std::vector<float> gain(latent);
    for (auto& v : gain) v = .25f+float(rng()%1000)/500.f;
    const int e = input_exponent(gain.data());
    const float scale = std::ldexp(1.f, e);

    // The producer's contract: unit RMS times gain, from one-hot (the bound) to
    // zero and a 40-binade spread.
    std::vector<float> x(size_t(capacity)*latent);
    std::normal_distribution<double> normal;
    for (int t = 0; t < capacity; ++t) {
        std::vector<double> v(latent);
        double ss = 0;
        for (int c = 0; c < latent; ++c) {
            v[c] = t == 0 ? c == 5 : t == 1 ? 0. : normal(rng);
            if (t == 2) v[c] = std::ldexp(v[c], -(c%40));
            ss += v[c]*v[c];
        }
        for (int c = 0; c < latent; ++c) {
            float& out = x[size_t(t)*latent+c];
            out = ss > 0 ? float(v[c]/std::sqrt(ss/latent)*gain[c]) : 0.f;
            need(std::fabs(out*scale) <= 32768.f, "activation bound");
        }
    }

    std::vector<Words> packed(size_t(embed)*cells);
    std::memcpy(packed.data(), source.record->bits, sizeof(source.record->bits));
    const auto w = upload(packed);
    const auto s = upload(row_scales(source.record->exponent, e));
    const auto in = upload(x);
    const auto y = device<float>(size_t(capacity+spare)*embed);
    const auto truth = device<double>(size_t(capacity)*embed);
    const Plane plane{w.get(), s.get(), scale};
    reference<<<dim3(embed/256,capacity),256>>>(plane.weights, plane.scales, in.get(), truth.get(), plane.gain);
    HIP_OK(hipGetLastError());
    const auto exact = download(truth.get(), size_t(capacity)*embed);

    // Host FP64 on the original weights: independent of bits, scales and layout.
    std::vector<double> magnitude(size_t(sampled)*embed), weight(embed);
    for (int t = 0; t < sampled; ++t) for (int r = 0; r < embed; ++r) {
        const float *a = &source.w[size_t(r)*latent], *b = &x[size_t(t)*latent];
        double sum = 0, abs = 0, total = 0;
        for (int c = 0; c < latent; ++c) {
            const double p = double(a[c])*double(b[c]);
            sum += p; abs += std::fabs(p); total += std::fabs(double(a[c]));
        }
        const size_t i = size_t(t)*embed+r;
        magnitude[i] = abs; weight[r] = total;
        need(std::fabs(sum-exact[i]) <= 1e-12*abs, "device FP64 reference differs from the host at row "+std::to_string(r));
    }

    for (const bool dot2 : {true, false}) {
        const char* name = dot2 ? "dot2" : "fma";
        plane.run(dot2, in.get(), y.get(), capacity, nullptr, true);
        const auto expected = download(y.get(), size_t(capacity)*embed);
        // Cast (2^-11, or the subnormal floor) plus every FP32 rounding.
        double worst = 0, error = 0, power = 0;
        for (size_t i = 0; i < magnitude.size(); ++i) {
            const double bound = magnitude[i]*((dot2 ? 1.01*0x1p-11 : 0.)+64*0x1p-24)+(dot2 ? weight[i%embed]*0x1p-14/scale : 0.);
            const double d = std::fabs(double(expected[i])-exact[i]);
            need(d <= bound, std::string(name)+" exceeds its error bound at token "+std::to_string(i/embed)+" row "+std::to_string(i%embed));
            if (bound > 0) worst = std::max(worst, d/bound);
            error += d*d; power += exact[i]*exact[i];
        }
        for (int n : {1,2,3,4,7,8,9,15,16,17,31,32,33,127,128,255,256}) for (const bool single : {false, true}) {
            HIP_OK(hipMemset(y.get(), 0xff, size_t(capacity+spare)*embed*sizeof(float)));
            plane.run(dot2, in.get(), y.get(), n, nullptr, single);
            const auto got = download(y.get(), size_t(capacity+spare)*embed);
            const size_t live = size_t(n)*embed;
            const auto where = std::string(name)+(single ? " single" : " tiled")+" n="+std::to_string(n);
            need(!std::memcmp(got.data(), expected.data(), live*sizeof(float)), where+" is not bitwise invariant");
            const auto* tail = reinterpret_cast<const unsigned char*>(got.data()+live);
            need(std::all_of(tail, tail+(got.size()-live)*sizeof(float), [](unsigned char b){ return b == 0xff; }), where+" stores past the batch");
        }
        std::printf("%s: bitwise for 17 batch sizes x 2 tile shapes, rel RMS %.3e, worst/bound %.3f\n",
                    name, std::sqrt(error/power), worst);
    }

    // Kernel throughput only; timing does not depend on the Q8 values.
    const auto q8 = device<unsigned char>(size_t(embed)*(latent/32)*34);
    HIP_OK(hipMemset(q8.get(), 0, size_t(embed)*(latent/32)*34));
    auto price = [&](auto launch) {
        double best = 1e30;
        for (int round = 0; round < 5; ++round) {
            for (int i = 0; i < 20; ++i) launch();
            HIP_OK(hipGetLastError());
            HIP_OK(hipDeviceSynchronize());
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 200; ++i) launch();
            HIP_OK(hipDeviceSynchronize());
            best = std::min(best, std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/200);
        }
        return best;
    };
    for (int n : {1,2,4,16,64,256})
        std::printf("us n=%d q8=%.2f dot2=%.2f fma=%.2f\n", n,
            price([&]{ nemo::q8_batch(q8.get(), in.get(), y.get(), latent, embed, n, nullptr); }),
            price([&]{ plane.run(true, in.get(), y.get(), n, nullptr, Plane::small(n)); }),
            price([&]{ plane.run(false, in.get(), y.get(), n, nullptr, Plane::small(n)); }));
}
} // namespace

int main() try {
    std::mt19937 rng(906);
    const Weights source(rng);
    loader(source);
    facts();
    arithmetic(source, rng);
    std::puts("D13 expansion passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
