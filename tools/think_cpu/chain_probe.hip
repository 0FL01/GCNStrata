// NEMO_GDP_CHAIN / NEMO_SHARED_CHAIN on one real stage: bits first, then cost.
// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -Isrc -pthread tools/think_cpu/chain_probe.hip -o chain-probe
// ./chain-probe MODEL.gguf [0|1|2|3]      (that card must be free: the whole stage is loaded)
//
// Every arm runs the engine's Stage::step on the same weights, inputs and
// positions, so the expert route competes for the card exactly as in decode.
// "r3" is the best measured arm of step_probe, the one a chain has to beat.
// Columns: whole stage against base and against r3; then prepare + recurrence +
// output alone and beside the expert route, as in step_probe; then the shared
// expert's two projections alone.
#include "../../src/nemo/graph.hpp"
#include <cstdio>

namespace {
using namespace nemo;
using Clock=std::chrono::steady_clock;
double us(Clock::time_point a) { return std::chrono::duration<double,std::micro>(Clock::now()-a).count(); }
struct Arm { const char* name; int rows, out, gdp, shared; };
constexpr Arm arms[]={{"base",0,0,0,0},{"r3",64,2,0,0},{"gdp1",0,2,1,0},{"gdp2",0,0,2,0},{"r3+shared",64,2,0,1},{"gdp2+shared",0,0,2,1}};
constexpr int count=sizeof(arms)/sizeof(arms[0]), tokens=72, skip=8, rounds=8;

struct Probe {
    Stage& st;
    float *input=nullptr, *output=nullptr;
    explicit Probe(Stage& s): st(s) {
        const size_t bytes=size_t(tokens)*wide*sizeof(float);
        HIP_OK(hipHostMalloc(&input,bytes,hipHostMallocPortable));
        HIP_OK(hipHostMalloc(&output,bytes,hipHostMallocPortable));
        std::mt19937 rng(906);
        std::normal_distribution<float> normal;
        for (size_t i=0;i<size_t(tokens)*wide;++i) input[i]=normal(rng);
    }
    ~Probe() { (void)hipHostFree(input); (void)hipHostFree(output); }
    void arm(const Arm& a) {
        for (auto& b:st.blocks) {
            if (b->gdp) { b->gdp->step_rows=a.rows; b->gdp->out_prefetch=a.out; b->gdp->chain_level=a.gdp; }
            if (b->moe) b->moe->chain->on=a.shared;
        }
    }
    // Mean stage time after the first tokens of a sequence from position 0.
    double sequence() {
        st.select();
        for (auto& b:st.blocks) for (auto& x:b->l.states) HIP_OK(hipMemset(x.ptr,0,x.count*sizeof(float)));
        HIP_OK(hipDeviceSynchronize());
        std::fill_n(output,size_t(tokens)*wide,0.f);
        Clock::time_point t0;
        for (int pos=0;pos<tokens;++pos) {
            if (pos==skip) t0=Clock::now();
            const int id=1000+pos;
            (void)st.step(&id,pos,1,input+size_t(pos)*wide,output+size_t(pos)*wide,true);
        }
        return us(t0)/(tokens-skip);
    }
    static void check_words(const Chain& c) {
        std::vector<unsigned> w(chain_words);
        HIP_OK(hipMemcpy(w.data(),c.words,w.size()*sizeof(unsigned),hipMemcpyDeviceToHost));
        bool ok=w[0]==c.tickets && w[chain_done]==c.done;
        for (int i=chain_parts;i<chain_words;++i) ok&=w[i]%gdp_detail::chain_split==0;
        if (!ok) throw std::runtime_error("chain counters differ from the host's");
    }
    // Every output edge plus all recurrent state after the last token.
    std::vector<float> result() {
        std::vector<float> v(output,output+size_t(tokens)*wide);
        for (auto& b:st.blocks) {
            for (auto& x:b->l.states) {
                const size_t at=v.size();
                v.resize(at+x.count);
                HIP_OK(hipMemcpy(v.data()+at,x.ptr,x.count*sizeof(float),hipMemcpyDeviceToHost));
            }
            if (b->gdp) check_words(*b->gdp->chain);
            if (b->moe) check_words(*b->moe->chain);
        }
        return v;
    }
    Block& block() {
        for (auto& x:st.blocks) if (x->gdp && x->moe) return *x;
        throw std::runtime_error("stage has no GDP+MoE block");
    }
    // Negative if the route drained before the measured kernels did.
    double mixer(bool loaded) {
        Block& b=block();
        constexpr int launches=32, routes=80;
        const hipStream_t front=st.stream, side=st.fork->stream;
        HIP_OK(hipDeviceSynchronize());
        if (loaded) for (int i=0;i<routes;++i) b.moe->route(b.shortcut,side);
        const auto t0=Clock::now();
        for (int i=0;i<launches;++i) b.gdp->advance(b.y,front);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(front));
        const double t=us(t0)/launches;
        const bool busy=!loaded || hipStreamQuery(side)==hipErrorNotReady;
        (void)hipGetLastError(); // a not-ready query is sticky
        HIP_OK(hipStreamSynchronize(side));
        return busy ? t : -t;
    }
    double expert() {
        Block& b=block();
        constexpr int launches=32;
        HIP_OK(hipDeviceSynchronize());
        const auto t0=Clock::now();
        for (int i=0;i<launches;++i) b.moe->finish(b.x,b.y,st.stream,nullptr,false);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(st.stream));
        return us(t0)/launches;
    }
};
double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    const size_t n=v.size();
    return (v[(n-1)/2]+v[n/2])/2;
}
} // namespace

int main(int argc,char** argv) try {
    if (argc<2 || argc>3) throw std::runtime_error("usage: chain-probe MODEL.gguf [0|1|2|3]");
    const int d=argc==3 ? std::atoi(argv[2]) : 1;
    if (d<0 || d>3) throw std::runtime_error("expected stage 0, 1, 2 or 3");
    if (remote_detail::enabled()) throw std::runtime_error("unset NEMO_REMOTE_ROUTE: the route must be local");
    // The arms set every GDP switch themselves; allocate the counters for all.
    if (unsetenv("NEMO_GDP_STEP") || unsetenv("NEMO_GDP_OUT") || setenv("NEMO_GDP_CHAIN","2",1) || setenv("NEMO_SHARED_CHAIN","1",1))
        throw std::runtime_error("setenv failed");
    Model model(argv[1]);
    Stage stage(model,d,1024);
    Probe p(stage);
    p.arm(arms[0]);
    (void)p.sequence(); // lazy runtime setup
    (void)p.sequence();
    const auto want=p.result();
    for (float x:want) if (!std::isfinite(x)) throw std::runtime_error("nonfinite reference");
    std::vector<double> whole[count], alone[count], loaded[count], pair[count];
    int wrong[count]={}, drained=0;
    for (int r=0;r<rounds;++r) for (int j=0;j<count;++j) {
        const int i=r%2 ? count-1-j : j;
        p.arm(arms[i]);
        whole[i].push_back(p.sequence());
        const auto got=p.result();
        wrong[i]+=got.size()!=want.size() || std::memcmp(got.data(),want.data(),got.size()*sizeof(float))!=0;
        alone[i].push_back(p.mixer(false));
        const double t=p.mixer(true);
        drained+=t<0;
        loaded[i].push_back(std::fabs(t));
        pair[i].push_back(p.expert());
    }
    std::printf("stage %d, median of %d rounds, us\n%-12s %5s %8s %8s %8s %8s %8s %8s\n",d,rounds,"arm","bits","stage","vs base","vs r3","alone","loaded","shared");
    const double base=median(whole[0]), r3=median(whole[1]);
    int bad=0;
    for (int i=0;i<count;++i) {
        const double t=median(whole[i]);
        std::printf("%-12s %5s %8.1f %+7.2f%% %+7.2f%% %8.1f %8.1f %8.1f\n",arms[i].name,wrong[i]?"FAIL":"same",t,100*(t/base-1),100*(t/r3-1),
                    median(alone[i]),median(loaded[i]),median(pair[i]));
        bad+=wrong[i];
    }
    if (drained) std::printf("warning: the route drained early in %d loaded runs\n",drained);
    std::puts(bad ? "MISMATCH" : "all arms are bit-identical");
    return bad!=0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"chain-probe: %s\n",e.what());
    return 2;
}
