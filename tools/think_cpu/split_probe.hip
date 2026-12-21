// NEMO_SPLIT_GDP on real cards without the model: bits first, then cost.
// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -Isrc -pthread tools/think_cpu/split_probe.hip -o split-probe
// GPU_MAX_HW_QUEUES=16 ./split-probe      (idle cards; about 0.3 GiB on each)
//
// Uses the engine's own project<>, SplitLink and event order. Passes of 12
// chained blocks are queued without host synchronization, as in a stage.
#include "../../src/nemo/graph.hpp"
#include <cstdio>

namespace {
using namespace nemo;
namespace gd=nemo::gdp_detail;
constexpr int inputs=12, repeats=40, words=gd::channels+gd::heads+gd::steps*gd::heads+gd::nv;
constexpr int out_rows[6]={gd::nq,gd::nk,gd::steps*gd::nv,gd::heads,gd::steps*gd::heads,gd::nv};
static_assert(words%4==0);

struct Card {
    int d;
    hipStream_t s{};
    hipEvent_t ready{};
    void* w[6]{};
    float *source=nullptr, *x=nullptr, *y=nullptr, *kept=nullptr;
    template<class T> void alloc(T** p,size_t bytes) { HIP_OK(hipMalloc(p,bytes)); }
    Card(int device,const std::vector<QBlock>& raw,const std::vector<float>& in): d(device) {
        HIP_OK(hipSetDevice(d));
        HIP_OK(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
        HIP_OK(hipEventCreateWithFlags(&ready,hipEventDisableTiming | hipEventDisableSystemFence));
        size_t at=0;
        for (int j=0;j<6;++j) {
            const size_t n=size_t(out_rows[j])*(width/32);
            const auto v=q8i::convert(raw.data()+at,n*sizeof(QBlock),width,out_rows[j]);
            alloc(&w[j],v.size());
            HIP_OK(hipMemcpy(w[j],v.data(),v.size(),hipMemcpyHostToDevice));
            at+=n;
        }
        alloc(&source,in.size()*sizeof(float));
        HIP_OK(hipMemcpy(source,in.data(),in.size()*sizeof(float),hipMemcpyHostToDevice));
        alloc(&x,width*sizeof(float));
        alloc(&y,words*sizeof(float));
        alloc(&kept,size_t(inputs)*words*sizeof(float));
    }
    template<int Moved> void project() {
        float *decay=y+gd::channels, *beta=decay+gd::heads, *gate=beta+gd::steps*gd::heads;
        gd::project<Moved><<<(gd::integer_rows-Moved)/q8i::fused_rows,512,0,s>>>(w[0],w[1],w[2],w[3],w[4],w[5],x,y,decay,beta,gate);
        HIP_OK(hipGetLastError());
    }
    std::vector<float> results() {
        std::vector<float> v(size_t(inputs)*words);
        HIP_OK(hipStreamSynchronize(s));
        HIP_OK(hipMemcpy(v.data(),kept,v.size()*sizeof(float),hipMemcpyDeviceToHost));
        return v;
    }
};
enum class Kind { Empty, Full, Home, Split, Trip };
struct Cost { double wall, host; }; // us per block; host = time spent queuing
Cost run(Card& c,Kind kind,SplitLink* link,int helper,int rounds) {
    using Clock=std::chrono::steady_clock;
    auto us=[](auto a,auto b){ return std::chrono::duration<double,std::micro>(b-a).count(); };
    HIP_OK(hipSetDevice(c.d));
    double wall=0, host=0;
    for (int r=0;r<rounds;++r) {
        const auto t0=Clock::now();
        for (int i=0;i<inputs;++i) {
            // Producer and consumer stand in for the norm and for prepare.
            SplitLink::copy(c.x,c.source+size_t(i)*width,width,c.s);
            if (kind==Kind::Full) c.project<0>();
            const bool shared=kind==Kind::Split || kind==Kind::Trip;
            if (shared) HIP_OK(hipEventRecord(c.ready,c.s));
            if (kind==Kind::Split || kind==Kind::Home) c.project<gd::moved>();
            if (shared) {
                link->single(0,helper,c.x,c.y+gd::nq+gd::nk-gd::moved,c.ready);
                HIP_OK(hipStreamWaitEvent(c.s,link->done,0));
            }
            SplitLink::copy(c.kept+size_t(i)*words,c.y,words,c.s);
        }
        const auto t1=Clock::now();
        HIP_OK(hipStreamSynchronize(c.s));
        host+=us(t0,t1); wall+=us(t0,Clock::now());
    }
    return {wall/(rounds*inputs),host/(rounds*inputs)};
}
} // namespace

int main() try {
    int n=0;
    HIP_OK(hipGetDeviceCount(&n));
    if (n!=4) throw std::runtime_error("expected four visible GPUs");
    std::mt19937 rng(906);
    size_t rows=0;
    for (int r:out_rows) rows+=r;
    std::vector<QBlock> raw(rows*(width/32));
    for (auto& b:raw) {
        b.d=__float2half((int(rng()%2049)-1024)/31001.f);
        for (int j=0;j<32;j+=4) { const unsigned v=rng(); std::memcpy(b.q+j,&v,4); }
    }
    std::vector<float> in(size_t(inputs)*width);
    for (auto& v:in) v=(int(rng()>>8)-8388608)/3700001.f;
    std::fill_n(in.begin(),32,0.f); // the all-zero activation block
    const QBlock* k=raw.data()+size_t(gd::nq)*(width/32);
    int bad=0;
    std::printf("us per block, relay in/out included in every column\n"
                "home helper  bits   empty   full   home  split   trip | gain  host(full) host(split)\n");
    for (int home=0;home<4;++home) {
        Card c(home,raw,in);
        SplitLink link(home);
        for (int h=1;h<4;++h) if (h!=home) link.add(0,h,k);
        (void)run(c,Kind::Full,nullptr,-1,2); // lazy runtime setup
        const auto want=c.results();
        const auto empty=run(c,Kind::Empty,nullptr,-1,repeats), full=run(c,Kind::Full,nullptr,-1,repeats), part=run(c,Kind::Home,nullptr,-1,repeats);
        for (int h=1;h<4;++h) if (h!=home) {
            int wrong=0;
            for (int t=0;t<8;++t) {
                // Poison every output first: a missing row must not pass.
                HIP_OK(hipMemsetAsync(c.y,0xff,words*sizeof(float),c.s));
                HIP_OK(hipMemsetAsync(c.kept,0xff,size_t(inputs)*words*sizeof(float),c.s));
                (void)run(c,Kind::Split,&link,h,1);
                const auto got=c.results();
                wrong+=std::memcmp(got.data(),want.data(),got.size()*sizeof(float))!=0;
            }
            bad+=wrong;
            const auto split=run(c,Kind::Split,&link,h,repeats), trip=run(c,Kind::Trip,&link,h,repeats);
            std::printf("%4d %6d  %s %6.1f %6.1f %6.1f %6.1f %6.1f | %+5.1f  %6.1f %6.1f\n",home,h,wrong?"FAIL":"same",
                        empty.wall,full.wall,part.wall,split.wall,trip.wall,full.wall-split.wall,full.host,split.host);
            std::fflush(stdout);
        }
    }
    std::puts(bad ? "MISMATCH" : "all split outputs are bit-identical");
    return bad!=0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"split-probe: %s\n",e.what());
    return 2;
}
