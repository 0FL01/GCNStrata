// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/attend.hip -o nemo-attend
// Single-row sparse attention: attend_mqa + merge vs dsa_single.hpp, bit for
// bit on both cache formats. Any argument adds timings, alone and beside a
// bandwidth-heavy side stream (synthetic; not an engine speed claim).
#include "../../src/nemo/graph.hpp"
#include <cstring>
#include <numeric>
#include <random>

constexpr const char* exact_text = "attend compressed=%d kind=%d bitwise=exact\n";
constexpr const char* diff_text = "attend compressed=%d kind=%d head=%d channel=%d stock=%a single=%a bad_in_head=%d\n";
constexpr const char* time_text = "attend compressed=%d loaded=%d pass=%d stock_us=%.2f single_us=%.2f merge_us=%.2f fold_us=%.2f\n";
constexpr const char* diff_error = "attention bits differ";
constexpr const char* finite_error = "nonfinite stock attention";
constexpr const char* guard_error = "partial scratch overrun";
constexpr const char* main_error = "%s\n";

namespace {
using nemo::check;
using namespace nemo::dsa_detail;
constexpr int rows = 4096, words = heads*(top/tile)*stride, guard = 1024;

struct Device {
    std::vector<void*> allocations;
    ~Device() { for (auto p : allocations) (void)hipFree(p); }
    float* alloc(size_t n) {
        void* p;
        HIP_OK(hipMalloc(&p, n*4));
        allocations.push_back(p);
        return static_cast<float*>(p);
    }
    template<class T> T* upload(const std::vector<T>& v) {
        static_assert(sizeof(T)==4);
        float* p = alloc(v.size());
        HIP_OK(hipMemcpy(p, v.data(), v.size()*4, hipMemcpyHostToDevice));
        return reinterpret_cast<T*>(p);
    }
};
struct Stream {
    hipStream_t s = nullptr;
    Stream() { HIP_OK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking)); }
    ~Stream() { (void)hipStreamDestroy(s); }
};

template<bool compressed>
void probe(int kind, bool timing) {
    Device dev;
    Stream work, side;
    std::mt19937 rng(906+kind);
    std::normal_distribution<float> normal;
    // Ordinary, sharply peaked, almost flat, exactly flat, mixed row scales.
    const float gain[] = {1.f, 16.f, 0x1p-20f, 0.f, 4.f};
    std::vector<float> k(rows*dim), v(rows*dim), q(heads*dim);
    for (int i=0; i<rows; ++i) {
        const float a = kind==4 ? std::ldexp(1.f, int(rng()%12)-8) : 1.f;
        for (int j=0; j<dim; ++j) {
            k[i*dim+j] = a*normal(rng);
            v[i*dim+j] = a*normal(rng);
        }
    }
    for (auto& x : q) x = gain[kind]*normal(rng);
    std::vector<int> ids(rows);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize(top);
    // Strict winners, then ties, each in position order as selection emits.
    std::sort(ids.begin(), ids.begin()+1500);
    std::sort(ids.begin()+1500, ids.end());

    float* cache = dev.alloc(rows*row_slots<compressed>);
    store<compressed><<<dim3(4,rows),64,0,work.s>>>(dev.upload(k), dev.upload(v), nullptr, nullptr, nullptr, cache, nullptr);
    HIP_OK(hipGetLastError());
    const float* query = dev.upload(q);
    const int* selected = dev.upload(ids);
    float* parts = dev.alloc(words+guard);
    float* out[2] = {dev.alloc(q.size()), dev.alloc(q.size())};
    auto run = [&](int arm) {
        if (arm==0) nemo::BasicDSA<compressed>::attend_rows(query, cache, selected, out[0], rows, 1, parts, words, work.s);
        else if (arm==1) single_attend::launch<compressed>(query, cache, selected, parts, out[1], work.s);
        else if (arm==2) merge<<<dim3(heads,1),256,0,work.s>>>(parts, top/tile, out[0], top);
        else single_attend::finish(parts, out[1],work.s);
        HIP_OK(hipGetLastError());
    };
    std::vector<float> got[2];
    std::vector<unsigned> tail(guard);
    for (int rep=0; rep<3; ++rep) for (int arm=0; arm<2; ++arm) {
        HIP_OK(hipMemsetAsync(parts, 0xff, (words+guard)*4, work.s));
        HIP_OK(hipMemsetAsync(out[arm], 0xff, q.size()*4, work.s));
        run(arm);
        HIP_OK(hipStreamSynchronize(work.s));
        got[arm].resize(q.size());
        HIP_OK(hipMemcpy(got[arm].data(), out[arm], q.size()*4, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(tail.data(), parts+words, guard*4, hipMemcpyDeviceToHost));
        for (unsigned x : tail) if (x!=~0u) throw std::runtime_error(guard_error);
        if (!arm) {
            for (float x : got[0]) if (!std::isfinite(x)) throw std::runtime_error(finite_error);
            continue;
        }
        // A whole head off by one ulp points at the denominator, scattered
        // channels at a dot, probability or value chain.
        bool failed = false;
        for (int h=0; h<heads; ++h) {
            int bad = 0, first = 0;
            for (int j=dim-1; j>=0; --j)
                if (std::memcmp(&got[0][h*dim+j], &got[1][h*dim+j], 4)) { ++bad; first = j; }
            if (bad) std::printf(diff_text, compressed, kind, h, first, got[0][h*dim+first], got[1][h*dim+first], bad);
            failed |= bad!=0;
        }
        if (failed) throw std::runtime_error(diff_error);
    }
    std::printf(exact_text, compressed, kind);
    if (!timing || kind) return;

    constexpr int reps = 64, hogs = 500;
    const void* weights = dev.upload(std::vector<unsigned>(size_t(12288)*96*34/4));
    const float* x = dev.upload(std::vector<float>(3072, 1.f));
    float* sink = dev.alloc(12288);
    hipEvent_t start, stop;
    HIP_OK(hipEventCreate(&start));
    HIP_OK(hipEventCreate(&stop));
    for (int loaded=0; loaded<2; ++loaded) for (int pass=0; pass<6; ++pass) {
        float us[4];
        for (int j=0; j<4; ++j) {
            const int arm = pass&1 ? 3-j : j;
            run(arm&1); // merge and fold need partials in their own layout
            if (loaded) for (int i=0; i<hogs; ++i) nemo::q8(weights, x, sink, 3072, 12288, side.s);
            HIP_OK(hipEventRecord(start, work.s));
            for (int i=0; i<reps; ++i) run(arm);
            HIP_OK(hipEventRecord(stop, work.s));
            HIP_OK(hipEventSynchronize(stop));
            float ms;
            HIP_OK(hipEventElapsedTime(&ms, start, stop));
            us[arm] = ms*1000/reps;
            HIP_OK(hipStreamSynchronize(side.s));
        }
        std::printf(time_text, compressed, loaded, pass, us[0], us[1], us[2], us[3]);
    }
    HIP_OK(hipEventDestroy(start));
    HIP_OK(hipEventDestroy(stop));
}
// Direct dense multirow workload in a sparse scratch allocation. Change
// both the row projection and the gather positions on every row.
void batch_probe(int n) {
    Device d;
    Stream st;
    auto s=st.s;
    constexpr int L=90112;
    std::mt19937 gen(83291);
    std::normal_distribution<float> normal;
    std::vector<float> q(n*heads*dim), k(L*dim), v(L*dim);
    for(auto* a:{&q,&k,&v}) for(auto& val:*a) val=normal(gen);
    auto* cache=d.alloc(L*row_slots<true>);
    store<true><<<dim3(4,L),64,0,s>>>(d.upload(k),d.upload(v),nullptr,nullptr,nullptr,cache,nullptr);
    HIP_OK(hipGetLastError());
    std::vector<int> list(L), selected;
    std::iota(list.begin(),list.end(),0);
    for(int r=0;r<n;++r){
        std::shuffle(list.begin(),list.end(),gen);
        std::sort(list.begin(),list.begin()+top-5);
        std::sort(list.begin()+top-5,list.begin()+top);
        selected.insert(selected.end(),list.begin(),list.begin()+top);
    }
    auto* idx=d.upload(selected); auto* x=d.upload(q);
    auto* tmp=d.alloc(n*words+guard);auto* out=d.alloc(q.size());
    std::vector<float> base(q.size()),cmp(q.size());
    std::vector<unsigned> tail(guard);
    auto work=[&](bool alt){
        if(alt)single_attend::rows(x,cache,idx,tmp,out,n,s);
        else{
            attend_mqa<true><<<dim3(heads/4,top/tile,n),64,0,s>>>(x,cache,idx,tmp);
            merge<<<dim3(heads,n),256,0,s>>>(tmp,top/tile,out,top);
        }
        HIP_OK(hipGetLastError());
    };
    for(int a=0;a<2;++a){
        HIP_OK(hipMemsetAsync(tmp,0xff,(n*words+guard)*4,s));
        HIP_OK(hipMemsetAsync(out,0xff,q.size()*4,s));
        work(a);HIP_OK(hipStreamSynchronize(s));
        auto& got=a?cmp:base;
        HIP_OK(hipMemcpy(got.data(),out,q.size()*4,hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(tail.data(),tmp+n*words,guard*4,hipMemcpyDeviceToHost));
        for(unsigned v:tail)if(v!=~0u)throw std::runtime_error(guard_error);
        for(float v:got)if(!std::isfinite(v))throw std::runtime_error(finite_error);
    }
    if(std::memcmp(cmp.data(),base.data(),q.size()*4))throw std::runtime_error(diff_error);
    hipEvent_t start,stop;HIP_OK(hipEventCreate(&start));HIP_OK(hipEventCreate(&stop));
    for(int j:{0,1,1,0}) {
        HIP_OK(hipEventRecord(start,s));
        for(int it=0;it<32;++it)work(j);
        HIP_OK(hipEventRecord(stop,s));HIP_OK(hipEventSynchronize(stop));
        float ms;HIP_OK(hipEventElapsedTime(&ms,start,stop));
        std::printf("batch n=%d alt=%d us/row=%.4f exact=%zu\n",n,j,1000*ms/(32*n),q.size());
    }
    HIP_OK(hipEventDestroy(start));HIP_OK(hipEventDestroy(stop));
}
} // namespace

int main(int argc, char**) try {
    if(single_attend::enabled("NEMO_D19_BATCH4")) {for(int n:{2,16,64,86})batch_probe(n);return 0;}
    for (int kind=0; kind<5; ++kind) {
        probe<true>(kind, argc>1);
        probe<false>(kind, argc>1);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, main_error, e.what());
    return 1;
}
