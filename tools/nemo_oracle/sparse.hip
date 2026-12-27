// From repo root: hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/sparse.hip -o nemo-sparse
// ./nemo-sparse --bench also compares selection paths through 500K (synthetic, not model fill).
#include "../../src/nemo/graph.hpp"
#include <functional>
#include <numeric>
#include <random>
#include <type_traits>
#include <cstring>

namespace {
using nemo::check;
using namespace nemo::dsa_detail;

struct Device {
    std::vector<void*> allocations;
    ~Device() { for (auto p : allocations) (void)hipFree(p); }
    template<class T> T* alloc(size_t n) {
        void* p;
        HIP_OK(hipMalloc(&p, n*sizeof(T)));
        allocations.push_back(p);
        return static_cast<T*>(p);
    }
    template<class T> T* upload(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        HIP_OK(hipMemcpy(p, v.data(), v.size()*sizeof(T), hipMemcpyHostToDevice));
        return p;
    }
};

// Exercise the actual MI50 front, upstream of score selection. Opposite
// values cancel the mean. Columns 0 and 256 are the first two squares
// accumulated in one lane; swapping which is rounded first changes the
// variance. Project coordinate zero so the difference survives Q8 encoding.
void index_query_parity() {
    constexpr int width = 3072, out = ih*idim, n = 4;
    constexpr float pairs[n][2] = {{0x1.8e39ep+0f,0x1.840c3p+0f}, {0x1.19395p+0f,0x1.115f3p+0f},
                                   {0x1.26f4p-3f,0x1.b6b6ap+0f}, {0x1.1fc68p-2f,0x1.6b30dp+0f}};
    std::vector<float> x(n*width);
    for (int i=0; i<n; ++i) for (int j=0; j<2; ++j) {
        x[i*width+256*j] = pairs[i][j];
        x[i*width+256*j+1] = -pairs[i][j];
    }
    Device dev;
    auto* input = dev.upload(x);
    auto* gain = dev.upload(std::vector<float>(width, 1.f));
    auto* bias = dev.upload(std::vector<float>(width));
    auto* zero = dev.upload(std::vector<unsigned char>(idim*(width/32)*34));
    std::vector<unsigned char> w(out*(width/32)*34);
    for (int i=0; i<out; ++i) {
        const int offset = i*(width/32)*34;
        w[offset+1] = 0x3c; // little-endian binary16 scale 1
        w[offset+2] = 1;
    }
    auto* weight = dev.upload(nemo::q8i::convert(w.data(), w.size(), width, out));
    auto* norm = dev.alloc<float>(n*width);
    auto* bulk = dev.alloc<float>(n*out);
    auto* single = dev.alloc<float>(n*out);
    auto* raw = dev.alloc<float>(idim);
    auto* iw = dev.alloc<float>(ih);
    auto* index = dev.alloc<float>(index_stride);
    auto* counter = dev.upload(std::vector<unsigned>(1));
    norm_query<<<n,256>>>(input, gain, bias, norm);
    nemo::q8_batch(weight, norm, bulk, width, out, n, nullptr);
    for (int i=0; i<n; ++i)
        index_front<<<front_blocks,512>>>(zero, weight, zero, input+i*width, gain, bias,
                                           gain+width-idim, bias+width-idim, raw, single+i*out, iw, index, counter);
    HIP_OK(hipGetLastError());
    std::vector<float> a(n*out), b(n*out);
    HIP_OK(hipMemcpy(a.data(), bulk, a.size()*sizeof(float), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(b.data(), single, b.size()*sizeof(float), hipMemcpyDeviceToHost));
    for (size_t i=0; i<a.size(); ++i)
        if (!(a[i]>0.f && a[i]<40.f && a[i]==b[i])) throw std::runtime_error("MI50 index query mismatch");
    std::puts("MI50 index query matches prefill");
}

std::vector<int> reference_ids(int n, const Element* index, const float* iq, const float* iw) {
    std::vector<double> score(n);
    std::vector<int> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    for (int i = 0; i < n; ++i) {
        for (int h = 0; h < ih; ++h) {
            double dot = 0;
            for (int j = 0; j < idim; ++j) dot += double(index[i*idim+j])*iq[h*idim+j];
            score[i] += std::max(0., dot)*iw[h]; // omit common positive scale
        }
    }
    std::partial_sort(ids.begin(), ids.begin()+top, ids.end(), [&](int a, int b) {
        return score[a] == score[b] ? a < b : score[a] > score[b];
    });
    ids.resize(top);
    // The device emits winners in position order, then earliest cutoff ties.
    const double cut = score[ids.back()];
    auto ties = std::find_if(ids.begin(), ids.end(), [&](int i) { return score[i] == cut; });
    std::sort(ids.begin(), ties);
    return ids;
}

static_assert(std::is_same_v<nemo::TargetDSA, nemo::BasicDSA<true>> && sizeof(Element) == 2);

// Exercise the real cache writer as well as the reader. Each launch covers
// four K/V groups (not the fifth, index normalization) and fits grid.y.
template<bool compressed>
float* populate(Device& dev, int n, const std::vector<float>& k, const std::vector<float>& v) {
    auto* kv = dev.alloc<float>(n*row_slots<compressed>);
    auto* dk = dev.upload(k);
    auto* dv = dev.upload(v);
    for (int i = 0; i < n; i += 32768) {
        store<compressed><<<dim3(4,std::min(32768,n-i)),64>>>(dk+i*dim, dv+i*dim,
            nullptr, nullptr, nullptr, kv+i*row_slots<compressed>, nullptr);
        HIP_OK(hipGetLastError());
    }
    return kv;
}

template<bool compressed>
void probe(int first, int dense) {
    using Attention = std::conditional_t<compressed, nemo::TargetDSA, nemo::DSA>;
    constexpr int sparse = 3, width = heads*dim;
    const int rows = dense+sparse, last = first+rows-1;
    std::mt19937 rng(906);
    auto sample = [&] { return int(rng() >> 28)-8; };
    std::vector<Element> index(last*idim);
    std::vector<float> keys(last*dim), values(last*dim);
    std::vector<float> q(rows*width), iq(sparse*ih*idim);
    // Exact dyadics survive both formats. Distinct per-group peaks catch
    // swapped scale slots. Reference below uses the original FP32 inputs.
    for (int i = 0; i < last*dim; ++i) {
        keys[i] = sample() / (i%dim < 128 ? 4.f : 8.f);
        values[i] = sample() / (i%dim < 128 ? 16.f : 32.f);
    }
    for (auto& x : q) x = sample()/4.f;
    for (auto& x : index) x = sample();
    for (auto& x : iq) x = sample();
    // Multiplied by the kernel's FP32 scale, this rounds to exactly one.
    // Integer dots and signed power-of-two coefficients keep all ties exact.
    const float unit = 22.62741851806640625f;
    const std::vector<float> iw = {unit, -unit, 2*unit, -4*unit, -unit, 2*unit, -unit, unit, 0, 0, 0, 0};
    // Current and future keys outrank ordinary keys in both non-tied queries.
    for (int i = last-sparse; i < last; ++i) {
        std::fill_n(index.data()+i*idim, idim, Element(0));
        index[i*idim] = 1024*(i-last+sparse+1);
    }
    for (int h = 0; h < 2*ih; ++h) iq[h*idim] = iw[h] > 0 ? 8 : -8;

    Device dev;
    auto* kv = populate<compressed>(dev, last, keys, values);
    auto* idx = reinterpret_cast<float*>(dev.upload(index));
    auto* query = dev.upload(q);
    auto* out = dev.alloc<float>(q.size());
    auto* ids = dev.alloc<int>(sparse*top);
    HIP_OK(hipMemset(ids, 0xff, sparse*top*sizeof(int)));
    HIP_OK(hipMemset(out, 0xff, q.size()*sizeof(float)));
    // Force attention to split the three sparse rows into 2 + 1.
    constexpr int available = 2*heads*(top/tile)*stride;
    auto* parts = dev.alloc<float>(available);
    if (dense) Attention::attend_rows(query, kv, nullptr, out, first, dense, parts, available, nullptr);
    Attention::select_rows(idx, dev.upload(iq), dev.upload(iw),
        dev.alloc<unsigned>(sparse*((last+31)/32*32)), dev.alloc<unsigned>(sparse*65536),
        dev.alloc<unsigned>(2*sparse), ids, first+dense, sparse, nullptr);
    HIP_OK(hipGetLastError());
    std::vector<int> got(sparse*top);
    HIP_OK(hipMemcpy(got.data(), ids, got.size()*sizeof(int), hipMemcpyDeviceToHost));
    std::vector<std::vector<int>> expected(rows);
    for (int r = 0; r < rows; ++r) {
        const int n = first+r, s = r-dense;
        if (s < 0) {
            expected[r].resize(n);
            std::iota(expected[r].begin(), expected[r].end(), 0);
            continue;
        }
        expected[r] = reference_ids(n, index.data(), iq.data()+s*ih*idim, iw.data()+s*ih);
        for (int i = 0; i < top; ++i) if (got[s*top+i] != expected[r][i]) {
            std::fprintf(stderr, "n=%d slot=%d got=%d expected=%d\n", n, i, got[s*top+i], expected[r][i]);
            throw std::runtime_error("selection mismatch");
        }
    }
    Attention::attend_rows(query+dense*width, kv, ids, out+dense*width, first+dense, sparse,
                           parts, available, nullptr);
    HIP_OK(hipGetLastError());
    std::vector<float> result(q.size());
    HIP_OK(hipMemcpy(result.data(), out, result.size()*sizeof(float), hipMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
        double worst = 0;
        for (int h = 0; h < heads; ++h) {
            const int offset = r*width+h*dim;
            double mass = 0, acc[dim] = {};
            for (int id : expected[r]) {
                const auto* k = keys.data()+id*dim;
                double dot = 0;
                for (int j = 0; j < dim; ++j) dot += double(k[j])*q[offset+j];
                const double p = std::exp(dot/std::sqrt(double(dim))); // bounded by exp(64)
                mass += p;
                for (int j = 0; j < dim; ++j) acc[j] += p*double(values[id*dim+j]);
            }
            for (int j = 0; j < dim; ++j) {
                const double ref = acc[j]/mass, actual = result[offset+j];
                const double err = std::abs(actual-ref);
                if (!(err <= 2e-5)) {
                    std::fprintf(stderr, "n=%d head=%d d=%d got=%.9g expected=%.9g\n", first+r,h,j,actual,ref);
                    throw std::runtime_error("attention mismatch");
                }
                worst = std::max(worst, err);
            }
        }
        std::printf("%s n=%d %s max_abs=%.3g\n", compressed ? "target-e4m3" : "mtp-fp16", first+r, r < dense ? "dense" : "ids=exact", worst);
    }
}

// Exercise the actual decode kernels directly with adversarial sortable keys.
// Force exact boundary sizes, including ties across chunks and overflow in
// both saturated tails with competitors outside the chosen coarse bin.
void decode_rank_cases() {
    constexpr int n = 90113;
    Device dev;
    auto* keys = dev.alloc<unsigned>(n);
    auto* hist = dev.alloc<unsigned>(65536);
    auto* state = dev.alloc<unsigned>(2);
    auto* ids = dev.alloc<int>(top);
    std::vector<unsigned> input(n);
    std::vector<int> expected(top), actual(top);
    std::mt19937 rng(906);
    for (unsigned base : {0x42100000u,0x80000001u,0xbfa00000u,0xc5000000u}) {
        for (int size : {1,2,8,9,64,65,4097}) {
            const int above = top-std::min(top/2,size/2+1);
            std::fill(input.begin(),input.end(),0x10000000u);
            std::fill_n(input.begin(),above,0xf0000000u);
            for (int j=0; j<size; ++j) input[above+j] = base + j%5;
            std::shuffle(input.begin(),input.end(),rng);
            HIP_OK(hipMemcpy(keys,input.data(),n*sizeof(unsigned),hipMemcpyHostToDevice));
            auto sorted = input;
            std::nth_element(sorted.begin(),sorted.begin()+top-1,sorted.end(),std::greater<unsigned>());
            const unsigned cut = sorted[top-1];
            int m = 0;
            for (int i=0; i<n; ++i) if (input[i]>cut) expected[m++] = i;
            const unsigned need = top-m;
            for (int i=0; i<n && m<top; ++i) if (input[i]==cut) expected[m++] = i;
            HIP_OK(hipMemset(hist,0xa5,65536*sizeof(unsigned)));
            for (int repeat=0; repeat<2; ++repeat) {
                HIP_OK(hipMemset(ids,0xff,top*sizeof(int)));
                HIP_OK(hipMemset(state,0xff,2*sizeof(unsigned)));
                HIP_OK(hipMemset(hist,0,1024*sizeof(unsigned))); // score_long contract
                decode_rank::select(keys,n,hist,state,ids,nullptr);
                HIP_OK(hipGetLastError());
                unsigned result[2], edge;
                HIP_OK(hipMemcpy(result,state,sizeof(result),hipMemcpyDeviceToHost));
                HIP_OK(hipMemcpy(&edge,hist+515,sizeof(edge),hipMemcpyDeviceToHost));
                HIP_OK(hipMemcpy(actual.data(),ids,top*sizeof(int),hipMemcpyDeviceToHost));
                if (result[0]!=cut || result[1]!=need || actual!=expected || edge!=unsigned(size))
                    throw std::runtime_error("decode rank mismatch base="+std::to_string(base)+
                                             " size="+std::to_string(size));
            }
        }
    }
    std::puts("decode rank: 56 exact boundary, tie and overflow comparisons");
}

template<int rows, int last> void benchmark() {
    using Attention = nemo::TargetDSA;
    // Odd row count exercises the query tail; causal lengths cross tile boundaries.
    constexpr int first = last-rows+1, pitch = (last+31)/32*32;
    constexpr int reps = rows == 1 ? 128 : 10;
    std::mt19937 rng(906);
    auto sample = [&] { return float(int(rng() >> 8)-8388608) / 8388608.f; };
    std::vector<Element> index(last*idim);
    std::vector<float> q(rows*ih*idim), weights(rows*ih);
    for (auto& x : index) x = sample();
    for (auto& x : q) x = sample();
    for (auto& x : weights) x = sample();
    // Mix signed scores with all-equal rows (maximal histogram collisions).
    for (int r = rows == 1 ? last%2 : 0; r < rows; r += 8) std::fill_n(weights.data()+r*ih, ih, 0.f);
    // Inject a register-tile case with interleaved high scores, many
    // cutoff ties and losers. The winning positions span all waves.
    if constexpr (rows == 1 && last == 16383) {
        std::fill(q.begin(), q.end(), 0.f);
        std::fill(weights.begin(), weights.end(), 0.f);
        q[0] = weights[0] = 1.f;
        for (int i = 0; i < last; ++i) index[i*idim] = i%13 == 0 ? 2 : i%2;
    }
    Device dev;
    auto* idx = reinterpret_cast<float*>(dev.upload(index));
    auto* iq = dev.upload(q);
    auto* iw = dev.upload(weights);
    auto* keys = dev.alloc<unsigned>(rows*pitch);
    auto* hist = dev.alloc<unsigned>(rows*65536);
    auto* state = dev.alloc<unsigned>(rows*2);
    auto* ids = dev.alloc<int>(rows*top);
    std::vector<unsigned> ref(rows*pitch), got(ref.size());
    std::vector<int> expected(rows*top), actual(expected.size());
    hipEvent_t start, stop;
    HIP_OK(hipEventCreate(&start));
    HIP_OK(hipEventCreate(&stop));
    constexpr bool paired = rows == 1 && last > 16384 && last <= 131072;
    for (int mode = 0; mode < (paired ? 3 : rows == 1 && last > 16384 ? 2 : 1); ++mode) {
        auto run = [&] {
            if (mode == 2) { // D16 same-ELF score + stock long radix
                score_long<<<(last+15)/16,128>>>(idx,iq,iw,keys,hist,last);
                select_long<2>(keys,last,hist,state,ids,nullptr);
            } else Attention::select_rows(idx, iq, iw, keys, hist, state, ids, first, rows, nullptr, mode != 0);
        };
        // Distinct sentinels prevent missing stores from inheriting baseline data.
        HIP_OK(hipMemset(keys, mode, got.size()*sizeof(unsigned)));
        HIP_OK(hipMemset(ids, 0xff, actual.size()*sizeof(int)));
        run();
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(got.data(), keys, got.size()*sizeof(unsigned), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(actual.data(), ids, actual.size()*sizeof(int), hipMemcpyDeviceToHost));
        const unsigned sentinel = mode * 0x01010101u;
        for (int r = 0; r < rows; ++r) {
            if (!std::all_of(got.begin()+r*pitch+first+r, got.begin()+(r+1)*pitch,
                             [=](unsigned u) { return u == sentinel; }))
                throw std::runtime_error("masked score written");
        }
        if (!mode) {
            ref.swap(got);
            expected.swap(actual);
            for (int r = 0; r < rows; ++r) {
                // Independent ranking on the actual device keys: avoid
                // conflating dot-product rounding with selection errors.
                const auto* row = ref.data()+r*pitch;
                std::vector<int> order(first+r);
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin()+top, order.end(), [&](int a, int b) {
                    return row[a] == row[b] ? a < b : row[a] > row[b];
                });
                order.resize(top);
                const unsigned cutoff = row[order.back()];
                std::sort(order.begin(), std::find_if(order.begin(), order.end(),
                          [&](int i) { return row[i] == cutoff; }));
                if (!std::equal(order.begin(), order.end(), expected.begin()+r*top))
                    throw std::runtime_error("rank mismatch row="+std::to_string(r));
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const int offset = r*pitch;
                if (!std::equal(ref.begin()+offset, ref.begin()+offset+first+r, got.begin()+offset))
                    throw std::runtime_error("score mismatch mode="+std::to_string(mode)+" row="+std::to_string(r));
            }
            if (actual != expected) throw std::runtime_error("ID mismatch mode="+std::to_string(mode));
        }
        run();
        HIP_OK(hipEventRecord(start, nullptr));
        for (int i = 0; i < reps; ++i) run();
        HIP_OK(hipEventRecord(stop, nullptr));
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventSynchronize(stop));
        float ms;
        HIP_OK(hipEventElapsedTime(&ms, start, stop));
        std::printf("select last=%d rows=%d decode=%d %s ms=%.4f\n",
                    last, rows, mode, mode ? "scores+ids=exact" : "rank=exact", ms/reps);
        if (paired && mode==1) {
            unsigned info[4];
            HIP_OK(hipMemcpy(info,hist+512,sizeof(info),hipMemcpyDeviceToHost));
            std::printf("decode rank last=%d bin=%u rank=%u coarse=%u edge=%u overflow=%d\n",
                        last,info[0],info[1],info[2],info[3],int(info[3]>decode_rank::slots));
        }
    }
    // Reuse the verified selected IDs, including cutoff ties. Time only
    // attention + merge, not retrieval, initialization or host transfers.
    std::vector<float> k(last*dim), v(last*dim);
    std::vector<float> query(rows*heads*dim);
    for (auto& x : k) x = sample();
    for (auto& x : v) x = sample();
    for (auto& x : query) x = sample();
    auto* kv = populate<true>(dev, last, k, v);
    auto* dq = dev.upload(query);
    auto* out = dev.alloc<float>(query.size());
    constexpr int available = rows*heads*(top/tile)*stride;
    auto* parts = dev.alloc<float>(available);
    auto run = [&] {
        Attention::attend_rows(dq, kv, ids, out, first, rows, parts, available, nullptr);
    };
    run();
    HIP_OK(hipEventRecord(start, nullptr));
    for (int i = 0; i < reps; ++i) run();
    HIP_OK(hipEventRecord(stop, nullptr));
    HIP_OK(hipGetLastError());
    HIP_OK(hipEventSynchronize(stop));
    float ms;
    HIP_OK(hipEventElapsedTime(&ms, start, stop));
    std::printf("target-e4m3 attention last=%d rows=%d ms=%.4f\n", last, rows, ms/reps);
    HIP_OK(hipEventDestroy(start));
    HIP_OK(hipEventDestroy(stop));
}
} // namespace

int main(int argc, char** argv) try {
    index_query_parity();
    if (argc == 2 && std::string(argv[1]) == "--index") return 0;
    for (int first : {2047, 65535, 349998, 499998}) {
        probe<true>(first, first == 2047 ? 2 : 0);
        probe<false>(first, first == 2047 ? 2 : 0);
    }
    if (argc == 2 && std::string(argv[1]) == "--bench") {
        // Both sides of the register-tile boundaries. Even single-row
        // lengths force an all-tied threshold; odd lengths include mixed ties.
        benchmark<1,2049>();
        benchmark<1,4096>();
        benchmark<1,4097>();
        benchmark<1,8192>();
        benchmark<1,8193>();
        benchmark<1,16383>();
        benchmark<1,16384>();
        benchmark<1,16385>();
        decode_rank_cases();
        benchmark<1,20481>();
        benchmark<1,81921>();
        benchmark<1,90113>();
        benchmark<1,131072>();
        benchmark<1,131073>();
        benchmark<1,350000>();
        benchmark<63,350000>();
        benchmark<1,350001>();
        benchmark<1,393216>();
        benchmark<1,393217>();
        benchmark<1,499999>();
        benchmark<1,500000>();
        benchmark<7,500000>();
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
