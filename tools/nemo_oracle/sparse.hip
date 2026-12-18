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

void check_store() {
    // Dyadic inputs keep the CPU reference away from rounding boundaries.
    // Include a constant row, signed gains, biases and different group ranges.
    constexpr int rows = 5;
    static_assert(idim == 128 && index_stride == 36);
    std::vector<float> raw(rows*idim), w(idim), b(idim);
    for (int j = 0; j < idim; ++j) {
        w[j] = ((j*19%29)-14)/8.f;
        b[j] = ((j*7%23)-11)/32.f;
        for (int r = 0; r < rows; ++r)
            raw[r*idim+j] = r ? (r-2)+((j*13+r*7)%17-8)*0.25f : 2.f;
    }
    Device dev;
    auto* x = dev.upload(raw);
    auto* gain = dev.upload(w);
    auto* bias = dev.upload(b);
    auto* kv = dev.upload(std::vector<float>(rows*dim));
    auto* cache = dev.alloc<float>(rows*kv_stride);
    auto* packed = dev.alloc<float>(rows*index_stride);
    std::vector<float> batch(rows*index_stride), single(batch.size());
    const size_t bytes = batch.size()*sizeof(float);
    HIP_OK(hipMemset(packed, 0xff, bytes));
    store<<<dim3(5,rows),64>>>(kv, kv, x, gain, bias, cache, packed);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(batch.data(), packed, bytes, hipMemcpyDeviceToHost));
    HIP_OK(hipMemset(packed, 0x80, bytes));
    for (int r = 0; r < rows; ++r)
        store<<<5,64>>>(kv, kv, x+r*idim, gain, bias, cache+r*kv_stride, packed+r*index_stride);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(single.data(), packed, bytes, hipMemcpyDeviceToHost));
    if (std::memcmp(batch.data(), single.data(), bytes)) throw std::runtime_error("store partition mismatch");
    for (int r = 0; r < rows; ++r) {
        const float* src = raw.data()+r*idim;
        const float* row = batch.data()+r*index_stride;
        const double mean = std::accumulate(src, src+idim, 0.)/idim;
        double var = 0;
        for (int j = 0; j < idim; ++j) var += (src[j]-mean)*(src[j]-mean);
        const double inv = 1./std::sqrt(var/idim+1e-6);
        for (int g = 0; g < 4; ++g) {
            double values[32], peak = 0;
            for (int i = 0; i < 32; ++i) {
                const int j = g*32+i;
                values[i] = (src[j]-mean)*inv*w[j]+b[j];
                peak = std::max(peak, std::abs(values[i]));
            }
            const double scale = peak/127., actual = row[32+g];
            if (!std::isfinite(actual) || std::abs(actual-scale) > 2e-6*scale)
                throw std::runtime_error("store scale mismatch row="+std::to_string(r)+" group="+std::to_string(g));
            for (int i = 0; i < 32; ++i) {
                const int expected = scale ? int(std::nearbyint(values[i]/scale)) : 0;
                const int j = g*32+i;
                if (reinterpret_cast<const signed char*>(row)[j] != expected)
                    throw std::runtime_error("store byte mismatch row="+std::to_string(r)+" channel="+std::to_string(j));
            }
        }
    }
    std::puts("store single=batch bytes=exact scales=fp64-checked");
}

void check_scores(const unsigned* keys, int n) {
    // Monotone encoding maps -inf and +inf to these two endpoints.
    for (int i = 0; i < n; ++i) if (keys[i] <= 0x007fffffu || keys[i] >= 0xff800000u)
        throw std::runtime_error("nonfinite score n="+std::to_string(n)+" key="+std::to_string(i));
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
    auto* kv = reinterpret_cast<float*>(dev.upload(cache));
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
    auto* out = dev.alloc<float>(q.size());
    auto* ids = dev.alloc<int>(sparse*top);
    HIP_OK(hipMemset(ids, 0xff, sparse*top*sizeof(int)));
    HIP_OK(hipMemset(out, 0xff, q.size()*sizeof(float)));
    // Force attention to split the three sparse rows into 2 + 1.
    constexpr int available = 2*heads*(top/tile)*stride;
    auto* parts = dev.alloc<float>(available);
    if (dense) nemo::DSA::attend_rows(query, kv, nullptr, out, first, dense, parts, available, nullptr);
    const int pitch = (last+31)/32*32;
    auto* diq = dev.upload(iq);
    auto* diw = dev.upload(iw);
    auto* keys = dev.alloc<unsigned>(sparse*pitch);
    auto* hist = dev.alloc<unsigned>(sparse*65536);
    auto* state = dev.alloc<unsigned>(2*sparse);
    std::vector<unsigned> scores(sparse*pitch), single_scores(pitch);
    HIP_OK(hipMemset(keys, 0xff, scores.size()*sizeof(unsigned)));
    nemo::DSA::select_rows(idx, diq, diw, keys, hist, state, ids, first+dense, sparse, nullptr, true, true);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(scores.data(), keys, scores.size()*sizeof(unsigned), hipMemcpyDeviceToHost));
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
    nemo::DSA::attend_rows(query+dense*width, kv, ids, out+dense*width, first+dense, sparse,
                           parts, available, nullptr);
    HIP_OK(hipGetLastError());
    std::vector<float> result(q.size());
    HIP_OK(hipMemcpy(result.data(), out, result.size()*sizeof(float), hipMemcpyDeviceToHost));
    // Replay the actual decode dispatch, not a one-row batch attention launch.
    std::vector<int> single_ids(top);
    std::vector<float> single(width);
    for (int r = 0; r < rows; ++r) {
        const int n = first+r, s = r-dense;
        if (s >= 0) {
            HIP_OK(hipMemset(keys, 0, pitch*sizeof(unsigned)));
            HIP_OK(hipMemset(ids, 0xff, top*sizeof(int)));
            nemo::DSA::select_rows(idx, diq+s*ih*idim, diw+s*ih, keys, hist, state, ids, n, 1, nullptr);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpy(single_scores.data(), keys, n*sizeof(unsigned), hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(single_ids.data(), ids, top*sizeof(int), hipMemcpyDeviceToHost));
            check_scores(scores.data()+s*pitch, n);
            check_scores(single_scores.data(), n);
            if (!std::equal(single_scores.begin(), single_scores.begin()+n, scores.begin()+s*pitch) ||
                !std::equal(single_ids.begin(), single_ids.end(), got.begin()+s*top))
                throw std::runtime_error("decode/batch selection mismatch n="+std::to_string(n));
        }
        const int count = std::min(n, top), tiles = (count+tile-1)/tile;
        HIP_OK(hipMemset(out, 0xff, width*sizeof(float)));
        HIP_OK(hipMemset(parts, 0xff, available*sizeof(float)));
        attend<false><<<dim3(tiles,heads),64>>>(query+r*width, kv, s < 0 ? nullptr : ids, count, parts, out);
        if (tiles > 1) merge<<<heads,256>>>(parts, tiles, out, count);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(single.data(), out, width*sizeof(float), hipMemcpyDeviceToHost));
        for (int i = 0; i < width; ++i)
            if (!std::isfinite(single[i]) || !std::isfinite(result[r*width+i]))
                throw std::runtime_error("nonfinite attention n="+std::to_string(n));
        if (std::memcmp(single.data(), result.data()+r*width, width*sizeof(float)))
            throw std::runtime_error("decode/batch attention mismatch n="+std::to_string(n));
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
        std::printf("n=%d %s decode=batch max_abs=%.3g\n", first+r, r < dense ? "dense" : "scores+ids=exact", worst);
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
        for (int r = 0; r < rows; ++r) check_scores(got.data()+r*pitch, first+r);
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
    std::vector<float> baseline(available+query.size()), result(baseline.size());
    for (int group : {1, 2, 4}) {
        auto run = [&] {
            nemo::DSA::attend_rows(dq, kv, ids, out, first, rows, parts, available, nullptr, group);
        };
        HIP_OK(hipMemset(parts, group, available*sizeof(float)));
        HIP_OK(hipMemset(out, group, query.size()*sizeof(float)));
        run();
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(result.data(), parts, available*sizeof(float), hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(result.data()+available, out, query.size()*sizeof(float), hipMemcpyDeviceToHost));
        for (float v : result) if (!std::isfinite(v)) throw std::runtime_error("nonfinite benchmark attention");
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
    check_store();
    probe(2047, 2);
    probe(65535, 0);
    probe(349998, 0);
    if (argc == 2 && std::string(argv[1]) == "--bench") benchmark();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
