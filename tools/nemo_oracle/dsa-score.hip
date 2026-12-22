// Synthetic single-query MI50 differential. No model, captures or cache files.
#include "../../src/nemo/graph.hpp"

namespace {
using nemo::check;
using namespace nemo::dsa_detail;

template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { HIP_OK(hipMalloc(reinterpret_cast<void**>(&p), n*sizeof(T))); }
    explicit Buffer(const std::vector<T>& v): Buffer(v.size()) {
        HIP_OK(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));
    }
    ~Buffer() { (void)hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    std::vector<T> read(size_t n) const {
        std::vector<T> v(n);
        HIP_OK(hipMemcpy(v.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));
        return v;
    }
};

void probe(int n, bool ties) {
    std::mt19937 rng(906+n);
    auto sample = [&] { return int(rng() >> 8)*0x1p-22f-2.f; };
    std::vector<Element> k(n*idim);
    for (auto& x : k) x = sample();
    std::vector<float> q(ih*idim);
    for (auto& x : q) x = sample();
    std::vector<float> w = {0.73f,-1.34f,0.27f,-0.019f};
    if (ties) std::fill(w.begin(),w.end(),0.f);
    Buffer<Element> index(k);
    Buffer<float> iq(q), iw(w);
    Buffer<unsigned> keys(n+64), hist(65536), state(2);
    Buffer<int> ids(top);
    auto run = [&](bool paired, bool select) {
        launch_score(paired,reinterpret_cast<const float*>(index.p),iq.p,iw.p,keys.p,hist.p,n,nullptr);
        if (select) finish_long(keys.p,n,hist.p,state.p,ids.p,nullptr);
    };
    std::vector<unsigned> stock;
    std::vector<int> selected;
    for (bool paired : {false,true}) {
        const unsigned sentinel = paired ? 0x55555555u : 0xaaaaaaaau;
        HIP_OK(hipMemset(keys.p,sentinel&255,(n+64)*sizeof(unsigned)));
        HIP_OK(hipMemset(hist.p,0xff,1024*sizeof(unsigned)));
        HIP_OK(hipMemset(ids.p,paired ? 0xfe : 0xff,top*sizeof(int)));
        run(paired,false);
        HIP_OK(hipGetLastError());
        auto h = hist.read(1024);
        if (std::any_of(h.begin(),h.end(),[](unsigned x){return x!=0;}))
            throw std::runtime_error("histogram not reset");
        auto got = keys.read(n+64);
        if (!std::all_of(got.begin()+n,got.end(),[=](unsigned x){return x==sentinel;}))
            throw std::runtime_error("tail overwritten");
        got.resize(n);
        finish_long(keys.p,n,hist.p,state.p,ids.p,nullptr);
        HIP_OK(hipGetLastError());
        auto actual = ids.read(top);
        if (!paired) {
            stock.swap(got);
            selected.swap(actual);
        } else {
            const auto diff = std::mismatch(stock.begin(),stock.end(),got.begin());
            if (diff.first!=stock.end()) throw std::runtime_error("score mismatch row="+std::to_string(diff.first-stock.begin()));
            if (actual!=selected) throw std::runtime_error("ordered selection mismatch");
        }
    }
    std::printf("n=%d ties=%d keys+ids+tail+hist=exact\n",n,ties);
    if (ties || (n!=90112 && n!=350000 && n!=500000)) return;
    hipEvent_t start,stop;
    HIP_OK(hipEventCreate(&start));
    HIP_OK(hipEventCreate(&stop));
    constexpr int reps=64;
    for (bool select : {false,true}) {
        for (int pass=0; pass<6; ++pass) {
            float us[2];
            for (int arm=0; arm<2; ++arm) {
                const bool paired = arm^(pass&1);
                for (int j=0; j<4; ++j) run(paired,select);
                HIP_OK(hipEventRecord(start,nullptr));
                for (int j=0; j<reps; ++j) run(paired,select);
                HIP_OK(hipEventRecord(stop,nullptr));
                HIP_OK(hipGetLastError());
                HIP_OK(hipEventSynchronize(stop));
                float ms;
                HIP_OK(hipEventElapsedTime(&ms,start,stop));
                us[paired] = ms*1000/reps;
            }
            std::printf("n=%d path=%s pass=%d first=%s reps=%d stock_us=%.3f pair_us=%.3f saved_us=%.3f\n",
                        n,select ? "score+select" : "score",pass,pass&1 ? "pair" : "stock",reps,us[0],us[1],us[0]-us[1]);
        }
    }
    HIP_OK(hipEventDestroy(start));
    HIP_OK(hipEventDestroy(stop));
}
} // namespace

int main() try {
    (void)nemo::dsa_detail::d13_score();
    for (int n : {16385,90111,90112,90113,131072,131073,262144,262145,350000,393216,393217,499999,500000}) {
        probe(n,false);
        probe(n,true);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"nemo-dsa-score: %s\n",e.what());
    return 1;
}
