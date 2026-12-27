// From repo root: hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/sparse.hip -o nemo-sparse
// ./nemo-sparse --bench also compares selection paths through 500K (synthetic, not model fill).
#include "../../src/nemo/graph.hpp"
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

// Synthetic AB/BA score + ordered selection. No model or capture needed.
void stream_probe(int n) {
    Device dev;
    auto* keys = dev.alloc<unsigned>(n+64);
    auto* hist = dev.alloc<unsigned>(65536);
    auto* state = dev.alloc<unsigned>(2);
    auto* ids = dev.alloc<int>(top);
    auto* counters = dev.alloc<unsigned>(stream_select::bins);
    auto* partial = dev.alloc<float>(heads*(top/tile)*stride);
    HIP_OK(hipMemset(counters,0,stream_select::bins*sizeof(unsigned)));
    std::mt19937 rng(906+n);
    auto sample = [&] { return int(rng() >> 8)*0x1p-22f-2.f; };
    std::vector<Element> k(n*idim);
    std::vector<float> q(ih*idim), weights(ih);
    for (auto& x : k) x = sample();
    for (auto& x : q) x = sample();
    auto* idx = reinterpret_cast<float*>(dev.upload(k));
    auto* iq = dev.upload(q);
    auto* iw = dev.alloc<float>(ih);
    auto run = [&](bool fused) {
        if (fused) stream_select::run(idx,iq,iw,keys,n,counters,hist,partial,state,ids,nullptr);
        else nemo::TargetDSA::select_rows(idx,iq,iw,keys,hist,state,ids,n,1,nullptr);
    };
    std::vector<unsigned> stock(n), got(n+64), reset(stream_select::bins);
    std::vector<int> expected(top), actual(top);
    unsigned threshold[2]{};
    for (int kind=0; kind<17; ++kind) {
        weights = {0.73f,-1.34f,0.27f,-0.019f};
        if (kind==1) std::fill(weights.begin(),weights.end(),0.f);
        if (kind>=2) {
            // Zero with interleaved strict winners, and saturated positive
            // and negative bins with >64 ties and other scores in the edge.
            std::fill(q.begin(),q.end(),0.f);
            q[0] = 1.f;
            weights = {kind==2 ? 1.f : kind==3 ? 0x1p+18f : -0x1p-18f,0.f,0.f,0.f};
            for (int i=0; i<n; ++i) k[i*idim] = kind==2 ? float(i%97==0) : float(1+i%5);
            if (kind>=5) {
                // Negative central scores, threshold ties crossing the 64-key
                // register limit, then a completely flat nonzero edge.
                weights[0]=-1.f;
                for (int i=0; i<n; ++i) {
                    const int j=(i*127)%n;
                    if (kind==9) {
                        // Packed nonzero coarse bin with too few highest ties:
                        // the maximum shortcut must yield to the exact radix.
                        q[1]=0.005f;
                        k[i*idim]=1.f; k[i*idim+1]=float(j%127)/128.f;
                    } else if (kind==10) {
                        // A strict winner from another bin precedes a large
                        // tied cutoff, including CTAs with no tied positions.
                        k[i*idim]=j<1200 ? 1 : (i/1024)%3==0 ? 2 : 3;
                    } else if (kind>=15) {
                        // Compact edge at its capacity and one past it.
                        k[i*idim]=i<4096+kind-15 ? 2 : 3;
                    } else if (kind>=11) {
                        // More than two distinct leading keys are needed in all
                        // four saturated tails. Exercise full-key radix even on
                        // the largest input. The output must match by position.
                        weights[0]=(kind&1 ? -1.f : 1.f)*(kind<13 ? 0x1p18f : 0x1p-18f);
                        k[i*idim]=1.f+float(i%256)/256.f;
                    } else k[i*idim]=kind==8 ? 2 : j<top-32 ? 1 : j<top-32+63+kind-5 ? 2 : 3;
                }
            }
            HIP_OK(hipMemcpy(iq,q.data(),q.size()*sizeof(float),hipMemcpyHostToDevice));
            HIP_OK(hipMemcpy(idx,k.data(),k.size()*sizeof(Element),hipMemcpyHostToDevice));
        }
        HIP_OK(hipMemcpy(iw,weights.data(),ih*sizeof(float),hipMemcpyHostToDevice));
        unsigned info[4] = {};
        for (int rep=0; rep<3; ++rep) {
            const unsigned poison = rep ? 0x55555555u : 0xaaaaaaaau;
            HIP_OK(hipMemset(keys,poison&255,(n+64)*sizeof(unsigned)));
            HIP_OK(hipMemset(hist,0xff,65536*sizeof(unsigned)));
            HIP_OK(hipMemset(ids,0xff,top*sizeof(int)));
            HIP_OK(hipMemset(state,0xff,2*sizeof(unsigned)));
            run(rep!=0);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpy(got.data(),keys,got.size()*sizeof(unsigned),hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(actual.data(),ids,top*sizeof(int),hipMemcpyDeviceToHost));
            if (!std::all_of(got.begin()+n,got.end(),[=](unsigned x){return x==poison;}))
                throw std::runtime_error("score tail overwritten");
            if (!rep) {
                std::copy_n(got.begin(),n,stock.begin());
                std::nth_element(got.begin(),got.begin()+top-1,got.begin()+n,
                                 [](unsigned a,unsigned b){return a>b;});
                const unsigned cut = got[top-1];
                int m = 0;
                for (int i=0; i<n; ++i) if (stock[i]>cut) expected[m++] = i;
                threshold[0] = cut; threshold[1] = top-m;
                for (int i=0; i<n && m<top; ++i) if (stock[i]==cut) expected[m++] = i;
            } else {
                if (!std::equal(stock.begin(),stock.end(),got.begin())) throw std::runtime_error("score mismatch");
                unsigned observed[2];
                HIP_OK(hipMemcpy(observed,state,sizeof(observed),hipMemcpyDeviceToHost));
                if (observed[0]!=threshold[0] || observed[1]!=threshold[1])
                    throw std::runtime_error("score cutoff or tie quota mismatch");
                HIP_OK(hipMemcpy(info,hist+256,sizeof(info),hipMemcpyDeviceToHost));
                if (kind>=15 && info[0]!=unsigned(4096+kind-15))
                    throw std::runtime_error("missed compact boundary");
                if (kind>=11 && kind<15 && info[0]!=unsigned(n))
                    throw std::runtime_error("missed saturated radix");
                if (kind>=5 && kind<=7 && info[3]!=unsigned(63+kind-5))
                    throw std::runtime_error("missed register boundary");
                HIP_OK(hipMemcpy(reset.data(),counters,reset.size()*sizeof(unsigned),hipMemcpyDeviceToHost));
                if (std::any_of(reset.begin(),reset.end(),[](unsigned x){return x!=0;}))
                    throw std::runtime_error("stale histogram");
            }
            if (actual!=expected) throw std::runtime_error("ordered selection mismatch n="+std::to_string(n)+
                " kind="+std::to_string(kind)+" rep="+std::to_string(rep));
        }
        std::printf("n=%d kind=%d exact edge=%u bucket=%u need=%u fine=%u\n",n,kind,info[0],info[1],info[2],info[3]);
        if (kind ? (n!=131072 || (kind!=3 && kind!=8 && kind!=9 && kind!=11)) : (n!=9215 && n!=24576 && n!=81920 && n!=90112)) continue;
        const int repeats = kind ? 8 : 128;
        hipEvent_t start,stop;
        HIP_OK(hipEventCreate(&start));
        HIP_OK(hipEventCreate(&stop));
        for (int pass=0; pass<6; ++pass) {
            float us[2];
            for (int j=0; j<2; ++j) {
                const int arm = (j+pass)&1;
                for (int i=0; i<4; ++i) run(arm);
                HIP_OK(hipEventRecord(start,nullptr));
                for (int i=0; i<repeats; ++i) run(arm);
                HIP_OK(hipEventRecord(stop,nullptr));
                HIP_OK(hipGetLastError());
                HIP_OK(hipEventSynchronize(stop));
                float ms;
                HIP_OK(hipEventElapsedTime(&ms,start,stop));
                us[arm] = ms*1000/repeats;
            }
            std::printf("n=%d pass=%d stock_us=%.3f fused_us=%.3f saved_us=%.3f\n",n,pass,us[0],us[1],us[0]-us[1]);
        }
        HIP_OK(hipEventDestroy(start));
        HIP_OK(hipEventDestroy(stop));
    }
}

// Same-ELF differential, independent of the graph's environment defaults.
// Compare device keys BEFORE ranking can hide a one-bit score error, and
// check the complete causal selection too. No model or captured data.
void score_pair(int rows, int last, int reps = 0) {
    const int first = last-rows+1, pitch = score_pitch(last);
    const bool single = rows == 1;
    const bool counted = single && last <= stream_select::max_n;
    const char* path = !single ? "tiled" : counted ? "stream" : "long";
    std::mt19937 rng(19019+last);
    auto sample = [&] { return int(rng() >> 8)*0x1p-22f-2.f; };
    std::vector<Element> k(last*idim);
    std::vector<float> q(rows*ih*idim), w(rows*ih);
    for (auto& x : q) x = sample();
    for (auto& x : w) x = sample();
    if (reps) {
        for (auto& x : k) x = sample();
    } else {
        // Both signs of every finite half including subnormals and zeros.
        for (size_t i=0; i<k.size(); ++i) {
            const uint16_t bits = (i%31744) | ((i/31744)%2 << 15);
            std::memcpy(&k[i], &bits, sizeof(bits));
        }
        std::shuffle(k.begin(), k.end(), rng);
        if (!single) {
            // A plain half-mirror without the logical lane permutation
            // loses the small addend. Exercise both key owners and a flat row.
            std::fill_n(q.data(), ih*idim, 0.f);
            q[0] = q[4] = q[16] = w[0] = 1.f;
            for (int i=0; i<last; i+=3) {
                k[i*idim] = 2048;
                k[i*idim+4] = 0x1p-15f;
                k[i*idim+16] = -2048;
            }
            if (rows >= 4) std::fill_n(w.data()+ih, ih, 0.f);
        }
    }
    Device dev;
    auto* index = reinterpret_cast<float*>(dev.upload(k));
    auto* iq = dev.upload(q);
    auto* iw = dev.upload(w);
    constexpr int guard = 64;
    const size_t words = guard + size_t(rows + (single ? 0 : 3))*pitch + guard;
    auto* storage = dev.alloc<unsigned>(words);
    auto* keys = storage+guard;
    auto* counters = dev.alloc<unsigned>(stream_select::bins);
    auto* hist = dev.alloc<unsigned>(rows*65536);
    auto* state = dev.alloc<unsigned>(rows*2);
    auto* ids = dev.alloc<int>(rows*top);
    auto* partial = dev.alloc<float>(heads*(top/tile)*stride);
    auto select = [&](bool test) {
        if (counted)
            stream_select::run(index,iq,iw,keys,last,counters,hist,partial,state,ids,nullptr,test);
        else
            nemo::TargetDSA::select_rows(index,iq,iw,keys,hist,state,ids,first,rows,nullptr,true,
                                         ScorePlan{!single && test, single && test});
    };
    std::vector<unsigned> ref(words), got(words), quota(rows*2), observed(rows*2);
    std::vector<int> expected(rows*top), actual(rows*top);
    std::vector<unsigned> bins(stream_select::bins), votes(bins.size());
    for (int arm=0; arm<2; ++arm) {
        HIP_OK(hipMemset(counters,0,bins.size()*sizeof(unsigned)));
        if (counted) {
            // emit clears the votes. Compare them before that can happen.
            (arm ? stream_select::score_ready<true> : stream_select::score_long<true>)
                <<<(last+15)/16,128>>>(index,iq,iw,keys,counters,hist,last);
            HIP_OK(hipGetLastError());
            HIP_OK(hipMemcpy(votes.data(),counters,votes.size()*sizeof(unsigned),hipMemcpyDeviceToHost));
            if (std::accumulate(votes.begin(),votes.end(),0) != last || (arm && votes != bins))
                throw std::runtime_error("score vote mismatch n="+std::to_string(last));
            bins = votes;
            HIP_OK(hipMemset(counters,0,bins.size()*sizeof(unsigned)));
        }
        // Neither sentinel is an ordered key for a finite score.
        const int poison = arm ? 0xff : 0;
        HIP_OK(hipMemset(storage,poison,words*sizeof(unsigned)));
        HIP_OK(hipMemset(ids,arm ? 0xfe : 0xff,actual.size()*sizeof(int)));
        HIP_OK(hipMemset(state,poison,observed.size()*sizeof(unsigned)));
        HIP_OK(hipMemset(hist,0xff,rows*65536*sizeof(unsigned)));
        select(arm);
        HIP_OK(hipGetLastError());
        HIP_OK(hipMemcpy(got.data(),storage,words*sizeof(unsigned),hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(observed.data(),state,observed.size()*sizeof(unsigned),hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(actual.data(),ids,actual.size()*sizeof(int),hipMemcpyDeviceToHost));
        for (size_t i=0; i<words; ++i) {
            const int r = i < guard ? -1 : int((i-guard)/pitch);
            const int col = r < 0 ? -1 : int((i-guard)%pitch);
            const bool valid = r >= 0 && r < rows && col < first+r;
            if (valid ? (!got[i] || got[i]==~0u || (arm && got[i]!=ref[i]))
                      : got[i] != (arm ? ~0u : 0u)) {
                std::fprintf(stderr,"%s last=%d arm=%d row=%d col=%d ref=%08x got=%08x\n",
                             path,last,arm,r,col,ref[i],got[i]);
                throw std::runtime_error("score bits or bounds");
            }
        }
        if (arm && (actual != expected || observed != quota))
            throw std::runtime_error("ordered IDs or cutoff mismatch n="+std::to_string(last));
        if (counted) {
            HIP_OK(hipMemcpy(votes.data(),counters,votes.size()*sizeof(unsigned),hipMemcpyDeviceToHost));
            if (std::any_of(votes.begin(),votes.end(),[](unsigned x){return x!=0;}))
                throw std::runtime_error("score counters not reset");
        }
        if (!arm) { got.swap(ref); actual.swap(expected); observed.swap(quota); }
    }
    std::printf("%s last=%d rows=%d keys=%zu bits+guards+cutoff+ids=exact\n",
                path,last,rows,size_t(rows)*(first+last)/2);
    if (!reps) return;
    hipEvent_t start, stop;
    HIP_OK(hipEventCreate(&start));
    HIP_OK(hipEventCreate(&stop));
    for (int pass=0; pass<6; ++pass) {
        float us[2];
        for (int j=0; j<2; ++j) {
            const int arm = (pass+j)&1;
            select(arm);
            HIP_OK(hipEventRecord(start,nullptr));
            for (int i=0; i<reps; ++i) select(arm);
            HIP_OK(hipEventRecord(stop,nullptr));
            HIP_OK(hipGetLastError());
            HIP_OK(hipEventSynchronize(stop));
            float ms;
            HIP_OK(hipEventElapsedTime(&ms,start,stop));
            us[arm] = ms*1000/reps;
        }
        std::printf("%s select last=%d rows=%d pass=%d stock_us=%.3f test_us=%.3f saved_us_per_row=%.3f\n",
                    path,last,rows,pass,us[0],us[1],(us[0]-us[1])/rows);
    }
    HIP_OK(hipEventDestroy(start));
    HIP_OK(hipEventDestroy(stop));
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
    for (int mode = 0; mode < (rows == 1 && last > 16384 ? 2 : 1); ++mode) {
        auto run = [&] {
            Attention::select_rows(idx, iq, iw, keys, hist, state, ids, first, rows, nullptr, mode != 0);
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
    if (argc==2 && std::string(argv[1])=="--d19-tiled") {
        score_pair(2,2050);
        score_pair(3,2111);
        score_pair(4,2112);
        score_pair(5,2113);
        score_pair(6,65535);
        score_pair(7,65536);
        score_pair(9,65537);
        score_pair(63,499999);
        score_pair(128,36997,8);
        score_pair(256,90112,4);
        score_pair(64,350000,4);
        score_pair(32,500000,4);
        return 0;
    }
    if (argc==2 && std::string(argv[1])=="--d19-score") {
        for (int n : {8192,8193,16383,16384,16385,65535,65536,65537,131071,131072,
                      131073,262144,262145,393216,393217,499999}) score_pair(1,n);
        for (int n : {36997,90112,131072,350000,500000}) score_pair(1,n,128);
        return 0;
    }
    if (argc==2 && std::string(argv[1])=="--stream") {
        for (int n : {8192,9215,16384,16385,24576,65536,65537,81920,90112,131071,131072}) stream_probe(n);
        return 0;
    }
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
