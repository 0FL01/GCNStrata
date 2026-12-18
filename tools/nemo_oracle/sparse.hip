// From repo root: hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/sparse.hip -o nemo-sparse
// ./nemo-sparse --bench compares selection and H4/H8 attention at 350K (synthetic, not model fill).
#define main nemo_main
#include "../../src/nemo/main.hip"
#undef main
#include <cstring>
#include <type_traits>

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

// Exercise the real append mapping (only the four KV blocks), then verify
// that the digest transformation returns every original byte. Outside timing.
float* upload_panels(Device& dev, const std::vector<Element>& cache) {
    constexpr int chunk = 4096;
    auto* kv = dev.alloc<float>(cache.size()/2);
    auto* src = dev.alloc<float>(chunk*2*dim);
    std::vector<float> input(chunk*2*dim), check_words(chunk*kv_stride);
    const int rows = cache.size()/(2*dim);
    for (int r = 0; r < rows; r += chunk) {
        const int n = std::min(chunk, rows-r);
        const auto* raw = cache.data()+r*2*dim;
        for (int i = 0; i < n; ++i) {
            std::copy_n(raw+i*2*dim, dim, input.data()+i*dim);
            std::copy_n(raw+i*2*dim+dim, dim, input.data()+(n+i)*dim);
        }
        HIP_OK(hipMemcpy(src, input.data(), n*2*dim*sizeof(float), hipMemcpyHostToDevice));
        store<true><<<dim3(4,n),64>>>(src, src+n*dim, nullptr, nullptr, nullptr, kv+r*kv_stride, nullptr);
        HIP_OK(hipGetLastError());
        const size_t words = n*kv_stride;
        HIP_OK(hipMemcpy(check_words.data(), kv+r*kv_stride, words*sizeof(float), hipMemcpyDeviceToHost));
        unpack_panels(check_words.data(), words);
        if (std::memcmp(check_words.data(), raw, words*sizeof(float)))
            throw std::runtime_error("panel store/digest mismatch");
    }
    return kv;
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

void probe(int first, int dense) {
    constexpr int sparse = 3, width = heads*dim;
    const int rows = dense+sparse, last = first+rows-1;
    std::mt19937 rng(906);
    auto sample = [&] { return int(rng() >> 28)-8; };
    std::vector<Element> cache(last*2*dim), index(last*idim);
    std::vector<float> q(rows*width), iq(sparse*ih*idim);
    for (auto& x : cache) x = sample()/4.f;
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
    auto* kv = reinterpret_cast<float*>(dev.upload(cache));
    auto* idx = reinterpret_cast<float*>(dev.upload(index));
    auto* query = dev.upload(q);
    auto* out = dev.alloc<float>(q.size());
    auto* ids = dev.alloc<int>(sparse*top);
    HIP_OK(hipMemset(ids, 0xff, sparse*top*sizeof(int)));
    HIP_OK(hipMemset(out, 0xff, q.size()*sizeof(float)));
    // Force attention to split the three sparse rows into 2 + 1.
    constexpr int available = 2*heads*(top/tile)*stride;
    auto* parts = dev.alloc<float>(available);
    if (dense) nemo::DSA::attend_rows<false>(query, kv, nullptr, out, first, dense, parts, available, nullptr);
    nemo::DSA::select_rows(idx, dev.upload(iq), dev.upload(iw),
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
    nemo::DSA::attend_rows<false>(query+dense*width, kv, ids, out+dense*width, first+dense, sparse,
                           parts, available, nullptr);
    HIP_OK(hipGetLastError());
    std::vector<float> result(q.size());
    HIP_OK(hipMemcpy(result.data(), out, result.size()*sizeof(float), hipMemcpyDeviceToHost));
    if constexpr (sizeof(Element) == 2) {
        auto* packed = upload_panels(dev, cache);
        HIP_OK(hipMemset(out, 0x55, q.size()*sizeof(float)));
        if (dense) nemo::DSA::attend_rows<true>(query, packed, nullptr, out, first, dense, parts, available, nullptr);
        nemo::DSA::attend_rows<true>(query+dense*width, packed, ids, out+dense*width, first+dense,
                                     sparse, parts, available, nullptr);
        HIP_OK(hipGetLastError());
        std::vector<float> paired(q.size());
        HIP_OK(hipMemcpy(paired.data(), out, q.size()*sizeof(float), hipMemcpyDeviceToHost));
        if (std::memcmp(result.data(), paired.data(), q.size()*sizeof(float)))
            throw std::runtime_error("panel attention mismatch first="+std::to_string(first));
        std::printf("first=%d panel store+digest+output=exact\n", first);
    }
    for (int r = 0; r < rows; ++r) {
        double worst = 0;
        for (int h = 0; h < heads; ++h) {
            const int offset = r*width+h*dim;
            double mass = 0, acc[dim] = {};
            for (int id : expected[r]) {
                const auto* k = cache.data()+id*2*dim;
                double dot = 0;
                for (int j = 0; j < dim; ++j) dot += double(k[j])*q[offset+j];
                const double p = std::exp(dot/std::sqrt(double(dim))); // bounded by exp(64)
                mass += p;
                for (int j = 0; j < dim; ++j) acc[j] += p*double(k[dim+j]);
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
        std::printf("n=%d %s max_abs=%.3g\n", first+r, r < dense ? "dense" : "ids=exact", worst);
    }
}

void benchmark() {
    // Odd row count exercises the query tail; causal lengths cross tile boundaries.
    constexpr int rows = 63, last = 350000, first = last-rows+1, pitch = (last+31)/32*32;
    constexpr int reps = 10;
    std::mt19937 rng(906);
    auto sample = [&] { return float(int(rng() >> 8)-8388608) / 8388608.f; };
    std::vector<Element> index(last*idim);
    std::vector<float> q(rows*ih*idim), weights(rows*ih);
    for (auto& x : index) x = sample();
    for (auto& x : q) x = sample();
    for (auto& x : weights) x = sample();
    // Mix signed scores with all-equal rows (maximal histogram collisions).
    for (int r = 0; r < rows; r += 8) std::fill_n(weights.data()+r*ih, ih, 0.f);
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
    for (int mode = 0; mode < 4; ++mode) {
        const bool tiled = mode & 1, striped = mode & 2;
        auto run = [&] {
            nemo::DSA::select_rows(idx, iq, iw, keys, hist, state, ids, first, rows, nullptr, tiled, striped);
        };
        // Distinct sentinels prevent missing stores from inheriting baseline data.
        HIP_OK(hipMemset(keys, mode, got.size()*sizeof(unsigned)));
        HIP_OK(hipMemset(ids, 0xff, actual.size()*sizeof(int)));
        run();
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(got.data(), keys, got.size()*sizeof(unsigned), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(actual.data(), ids, actual.size()*sizeof(int), hipMemcpyDeviceToHost));
        if (!mode) {
            ref.swap(got);
            expected.swap(actual);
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
        std::printf("select last=%d rows=%d tile=%d radix=%d %s ms=%.4f\n",
                    last, rows, tiled, striped, mode ? "scores+ids=exact" : "baseline", ms/reps);
    }
    // Reuse the verified selected IDs, including cutoff ties. Time only
    // attention + merge, not retrieval, initialization or host transfers.
    std::vector<Element> cache(last*2*dim);
    std::vector<float> query(rows*heads*dim);
    for (auto& x : cache) x = sample();
    for (auto& x : query) x = sample();
    auto* kv = reinterpret_cast<float*>(dev.upload(cache));
    auto* dq = dev.upload(query);
    auto* out = dev.alloc<float>(query.size());
    constexpr int available = rows*heads*(top/tile)*stride;
    auto* parts = dev.alloc<float>(available);
    auto* packed = sizeof(Element) == 2 ? upload_panels(dev, cache) : nullptr;
    for (int count : {1, rows}) {
        const int offset = rows-count, words = count*heads*(top/tile)*stride;
        const int outputs = count*heads*dim;
        std::vector<float> baseline(words+outputs), result(baseline.size());
        auto measure = [&](auto layout, int group) {
            constexpr bool paired = decltype(layout)::value;
            const float* cache_ptr = paired ? packed : kv;
            const float* x = dq+offset*heads*dim;
            const int* selected = ids+offset*top;
            auto run = [&] {
                // Match the native one-row grid; grouped kernels use the batch grid.
                if (count == 1 && group == 1) {
                    attend<false, paired><<<dim3(top/tile,heads),64>>>(x, cache_ptr, selected, top, parts, out);
                    merge<<<heads,256>>>(parts, top/tile, out, top);
                } else {
                    nemo::DSA::attend_rows<paired>(x, cache_ptr, selected, out, first+offset, count,
                                                   parts, available, nullptr, group);
                }
            };
            const int sentinel = group + (paired ? 16 : 0);
            HIP_OK(hipMemset(parts, sentinel, words*sizeof(float)));
            HIP_OK(hipMemset(out, sentinel, outputs*sizeof(float)));
            run();
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpy(result.data(), parts, words*sizeof(float), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(result.data()+words, out, outputs*sizeof(float), hipMemcpyDeviceToHost));
            const bool control = !paired && group == 1;
            if (control) baseline.swap(result);
            else if (std::memcmp(result.data(), baseline.data(), result.size()*sizeof(float)))
                throw std::runtime_error("attention bits mismatch group="+std::to_string(group)+
                                         " rows="+std::to_string(count)+" paired="+std::to_string(paired));
            run();
            const int iterations = count == 1 ? 100 : reps;
            HIP_OK(hipEventRecord(start, nullptr));
            for (int i = 0; i < iterations; ++i) run();
            HIP_OK(hipEventRecord(stop, nullptr));
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventSynchronize(stop));
            float ms;
            HIP_OK(hipEventElapsedTime(&ms, start, stop));
            std::printf("attention last=%d rows=%d group=%d layout=H%d %s ms=%.4f\n", last, count, group,
                        paired ? 8 : 4, control ? "baseline" : "partials+output=exact", ms/iterations);
        };
        for (int group : {1, 2, 4}) {
            measure(std::false_type{}, group);
            if constexpr (sizeof(Element) == 2) measure(std::true_type{}, group);
        }
    }
    HIP_OK(hipEventDestroy(start));
    HIP_OK(hipEventDestroy(stop));
}
} // namespace

int main(int argc, char** argv) try {
    probe(2047, 2);
    probe(65535, 0);
    probe(349998, 0);
    if (argc == 2 && std::string(argv[1]) == "--bench") benchmark();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
