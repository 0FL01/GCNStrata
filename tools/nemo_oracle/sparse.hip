// From repo root: hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/sparse.hip -o nemo-sparse
// ./nemo-sparse --bench also compares selection paths at 350K (synthetic, not model fill).
#define main nemo_main
#include "../../src/nemo/main.hip"
#undef main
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

// Keep the exact synthetic index independent of LayerNorm. Pack the prefix
// with just the four KV blocks, then run the full production grid on the
// query suffix with a throwaway index. Bound staging and grid.y at 350K.
float* pack_fixture(Device& dev, const std::vector<float>& cache, int rows, float* query) {
    constexpr int chunk = 4096;
    const int last = cache.size()/(2*dim), prefix = last-rows;
    if (rows > chunk || prefix < 0) throw std::runtime_error("invalid fixture size");
    auto* kv = dev.alloc<float>(last*kv_stride);
    auto* tmp = dev.alloc<float>(2*chunk*dim);
    auto* index = dev.alloc<float>(rows*index_stride);
    std::vector<float> staging(2*chunk*dim);
    for (int base = 0; base < last;) {
        const bool suffix = base == prefix;
        const int n = suffix ? rows : std::min(chunk, prefix-base);
        for (int i = 0; i < n; ++i) {
            const float* src = cache.data()+(base+i)*2*dim;
            std::copy_n(src, dim, staging.data()+i*dim);
            std::copy_n(src+dim, dim, staging.data()+(n+i)*dim);
        }
        HIP_OK(hipMemcpy(tmp, staging.data(), 2*n*dim*sizeof(float), hipMemcpyHostToDevice));
        store<<<dim3(suffix ? store_blocks : 4,n),64>>>(tmp, tmp+n*dim, tmp, tmp, tmp,
                                                         kv+base*kv_stride, index, query);
        HIP_OK(hipGetLastError());
        base += n;
    }
    return kv;
}

// Scalar reconstruction from the unmodified projection, not the device bytes.
// A scale covers eight adjacent channels in each of four 64-channel stripes.
void reconstruct(const float* src, double* dst, bool compressed, bool query = false) {
    if (!compressed) {
        for (int j = 0; j < dim; ++j) dst[j] = query ? src[j] : float(Element(src[j]));
        return;
    }
    float peak[8] = {};
    for (int j = 0; j < dim; ++j) {
        const int g = (j%64)/8;
        peak[g] = std::max(peak[g], std::abs(src[j]));
    }
    for (int j = 0; j < dim; ++j) {
        const float m = peak[(j%64)/8];
        const float a = m ? src[j]*(127.f/m) : 0.f;
        const float hi = std::nearbyint(a);
        const float lo = query ? std::nearbyint((a-hi)*254.f) : 0.f;
        dst[j] = (double(hi)+double(lo)/254.)*m/127.;
    }
}

void require_finite(const std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); ++i) if (!std::isfinite(v[i]))
        throw std::runtime_error("nonfinite attention at word "+std::to_string(i));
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
    std::vector<Element> index(last*idim);
    std::vector<float> cache(last*2*dim);
    std::vector<float> q(rows*width), iq(sparse*ih*idim);
    // Odd numerators keep compressed fixtures off half-integer rounding
    // boundaries even if host and device reciprocals differ by one ulp.
    for (int i = 0; i < last; ++i) {
        float* k = cache.data()+i*2*dim;
        for (int j = 0; j < dim; ++j) k[j] = sample()/4.f + (NE_K8 ? 1.f/128 : 0.f);
        for (int j = 0; j < dim; ++j) k[dim+j] = sample()/4.f + (NE_V8 ? 1.f/128 : 0.f);
    }
    for (auto& x : q) x = sample()/4.f + (NE_K8 ? 1.f/128 : 0.f);
    for (auto& x : index) x = sample();
    for (auto& x : iq) x = sample();
    // Force unit query steps without contributing to the reference dots.
    for (size_t j = 31; j < iq.size(); j += 32) iq[j] = 127;
    for (size_t j = 31; j < index.size(); j += 32) index[j] = 0;
    // Multiplied by the kernel's FP32 scale, this rounds to exactly one.
    // Integer dots and signed power-of-two coefficients keep all ties exact.
    const float unit = 22.62741851806640625f;
    const std::vector<float> iw = {unit, -unit, 2*unit, -4*unit, 0, 0, 0, 0, -unit, 2*unit, -unit, unit};
    // Current and future keys outrank ordinary keys in both non-tied queries.
    for (int i = last-sparse; i < last; ++i) {
        std::fill_n(index.data()+i*idim, idim, Element(0));
        index[i*idim] = 1024*(i-last+sparse+1);
    }
    for (int h = 0; h < sparse*ih; ++h) iq[h*idim] = iw[h] > 0 ? 8 : -8;

    Device dev;
    // Encode the integer fixture exactly, including the three large sentinels.
    std::vector<float> packed(last*index_stride);
    for (int i = 0; i < last; ++i) {
        float* row = packed.data()+i*index_stride;
        const float scale = i < last-sparse ? 1.f : float(index[i*idim]);
        std::fill_n(row+idim/4, index_groups, scale);
        for (int j = 0; j < idim; ++j)
            reinterpret_cast<signed char*>(row)[j] = int(float(index[i*idim+j])/scale);
    }
    auto* idx = dev.upload(packed);
    auto* query = dev.upload(q);
    auto* kv = pack_fixture(dev, cache, rows, query);
    auto* out = dev.alloc<float>(q.size());
    auto* ids = dev.alloc<int>(sparse*top);
    HIP_OK(hipMemset(ids, 0xff, sparse*top*sizeof(int)));
    HIP_OK(hipMemset(out, 0xff, q.size()*sizeof(float)));
    // Force attention to split the three sparse rows into 2 + 1.
    constexpr int available = 2*heads*(top/tile)*stride;
    auto* parts = dev.alloc<float>(available);
    HIP_OK(hipMemset(parts, 0xff, available*sizeof(float)));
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
    for (int r = 0; r < rows; ++r) {
        const int n = r < dense ? first+r : top, tiles = (n+tile-1)/tile;
        const int* selected = r < dense ? nullptr : ids+(r-dense)*top;
        attend<false><<<dim3(tiles,heads),64>>>(query+r*width, kv, selected, n, parts, out+r*width);
        if (tiles > 1) merge<<<heads,256>>>(parts, tiles, out+r*width, n);
    }
    HIP_OK(hipGetLastError());
    std::vector<float> result(q.size()), batch(q.size());
    HIP_OK(hipMemcpy(result.data(), out, result.size()*sizeof(float), hipMemcpyDeviceToHost));
    require_finite(result);
    for (int group : {1, 2, 4}) {
        HIP_OK(hipMemset(out, 0xff, q.size()*sizeof(float)));
        HIP_OK(hipMemset(parts, 0xff, available*sizeof(float)));
        if (dense) nemo::DSA::attend_rows(query, kv, nullptr, out, first, dense, parts, available, nullptr);
        nemo::DSA::attend_rows(query+dense*width, kv, ids, out+dense*width, first+dense, sparse,
                               parts, available, nullptr, group);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(batch.data(), out, batch.size()*sizeof(float), hipMemcpyDeviceToHost));
        require_finite(batch);
        if (std::memcmp(batch.data(), result.data(), result.size()*sizeof(float)))
            throw std::runtime_error("single/batched attention bits mismatch group="+std::to_string(group));
    }
    std::vector<double> decoded(top*2*dim);
    for (int r = 0; r < rows; ++r) {
        double worst = 0;
        for (size_t i = 0; i < expected[r].size(); ++i) {
            const float* src = cache.data()+expected[r][i]*2*dim;
            double* dst = decoded.data()+i*2*dim;
            reconstruct(src, dst, NE_K8);
            reconstruct(src+dim, dst+dim, NE_V8);
        }
        for (int h = 0; h < heads; ++h) {
            const int offset = r*width+h*dim;
            double query_ref[dim], mass = 0, acc[dim] = {};
            reconstruct(q.data()+offset, query_ref, NE_K8, true);
            for (size_t i = 0; i < expected[r].size(); ++i) {
                const double* k = decoded.data()+i*2*dim;
                double dot = 0;
                for (int j = 0; j < dim; ++j) dot += k[j]*query_ref[j];
                const double p = std::exp(dot/std::sqrt(double(dim))); // bounded by exp(64)
                mass += p;
                for (int j = 0; j < dim; ++j) acc[j] += p*k[dim+j];
            }
            for (int j = 0; j < dim; ++j) {
                const double ref = acc[j]/mass, actual = result[offset+j];
                const double err = std::abs(actual-ref);
                if (!std::isfinite(ref) || !(err <= 2e-5)) {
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
    std::vector<float> index(last*index_stride);
    std::vector<float> q(rows*ih*idim), weights(rows*ih);
    for (int i = 0; i < last; ++i) {
        float* row = index.data()+i*index_stride;
        for (int j = 0; j < idim; ++j) reinterpret_cast<signed char*>(row)[j] = int(127*sample());
        for (int g = 0; g < index_groups; ++g) row[idim/4+g] = (1.f+0.25f*sample())/127.f;
    }
    for (auto& x : q) x = sample();
    for (auto& x : weights) x = sample();
    // Mix signed scores with all-equal rows (maximal histogram collisions).
    for (int r = 0; r < rows; r += 8) std::fill_n(weights.data()+r*ih, ih, 0.f);
    Device dev;
    auto* idx = dev.upload(index);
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
    std::vector<float> cache(last*2*dim);
    std::vector<float> query(rows*heads*dim);
    for (auto& x : cache) x = sample();
    for (auto& x : query) x = sample();
    auto* dq = dev.upload(query);
    auto* kv = pack_fixture(dev, cache, rows, dq);
    auto* out = dev.alloc<float>(query.size());
    constexpr int available = rows*heads*(top/tile)*stride;
    auto* parts = dev.alloc<float>(available);
    std::vector<float> baseline(available+query.size()), result(baseline.size());
    for (int group : {1, 2, 4}) {
        auto run = [&] {
            nemo::DSA::attend_rows(dq, kv, ids, out, first, rows, parts, available, nullptr, group);
        };
        HIP_OK(hipMemset(parts, 0xff, available*sizeof(float)));
        HIP_OK(hipMemset(out, 0xff, query.size()*sizeof(float)));
        run();
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(result.data(), parts, available*sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(result.data()+available, out, query.size()*sizeof(float), hipMemcpyDeviceToHost));
        require_finite(result);
        if (group == 1) baseline.swap(result);
        else if (std::memcmp(result.data(), baseline.data(), result.size()*sizeof(float)))
            throw std::runtime_error("attention bits mismatch group="+std::to_string(group));
        run();
        HIP_OK(hipEventRecord(start, nullptr));
        for (int i = 0; i < reps; ++i) run();
        HIP_OK(hipEventRecord(stop, nullptr));
        HIP_OK(hipGetLastError());
        HIP_OK(hipEventSynchronize(stop));
        float ms;
        HIP_OK(hipEventElapsedTime(&ms, start, stop));
        std::printf("attention last=%d rows=%d group=%d %s ms=%.4f\n", last, rows, group,
                    group == 1 ? "baseline" : "partials+output=exact", ms/reps);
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
