// NEMO_GDP_STEP / NEMO_GDP_OUT on one real stage: bits first, then cost.
// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -Isrc -pthread tools/think_cpu/step_probe.hip -o step-probe
// ./step-probe MODEL.gguf [1|2]      (that card must be free: the whole stage is loaded)
//
// Every arm runs the engine's Stage::step on the same weights, inputs and
// positions, so the expert route competes for the card exactly as in decode.
// Columns: whole stage; then prepare + recurrence + output alone, and the same
// three kernels while the block's expert route keeps the card busy.
#include "../../src/nemo/graph.hpp"
#include <cstdio>

namespace {
using namespace nemo;
using Clock=std::chrono::steady_clock;
double us(Clock::time_point a) { return std::chrono::duration<double,std::micro>(Clock::now()-a).count(); }
struct Arm { const char* name; int rows, out; };
constexpr Arm arms[]={{"base",0,0},{"step64",64,0},{"step32",32,0},{"step16",16,0},{"out2",0,2},{"step64+out2",64,2},{"step16+out2",16,2}};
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
        for (auto& b:st.blocks) if (b->gdp) { b->gdp->step_rows=a.rows; b->gdp->out_prefetch=a.out; }
    }
    void reset() {
        st.select();
        for (auto& b:st.blocks) for (auto& x:b->l.states) HIP_OK(hipMemset(x.ptr,0,x.count*sizeof(float)));
        HIP_OK(hipDeviceSynchronize());
    }
    // Mean stage time after the first tokens of a sequence from position 0.
    double sequence() {
        reset();
        std::fill_n(output,size_t(tokens)*wide,0.f);
        Clock::time_point t0;
        for (int pos=0;pos<tokens;++pos) {
            if (pos==skip) t0=Clock::now();
            const int id=1000+pos;
            (void)st.step(&id,pos,1,input+size_t(pos)*wide,output+size_t(pos)*wide,true);
        }
        return us(t0)/(tokens-skip);
    }
    // Every output edge plus all recurrent state after the last token.
    std::vector<float> result() {
        std::vector<float> v(output,output+size_t(tokens)*wide);
        for (auto& b:st.blocks) for (auto& x:b->l.states) {
            const size_t at=v.size();
            v.resize(at+x.count);
            HIP_OK(hipMemcpy(v.data()+at,x.ptr,x.count*sizeof(float),hipMemcpyDeviceToHost));
        }
        return v;
    }
    // Negative if the route drained before the measured kernels did.
    double kernels(bool loaded) {
        Block* b=nullptr;
        for (auto& x:st.blocks) if (!b && x->gdp && x->moe) b=x.get();
        if (!b) throw std::runtime_error("stage has no GDP+MoE block");
        constexpr int launches=32, routes=80;
        const hipStream_t front=st.stream, side=st.fork->stream;
        HIP_OK(hipDeviceSynchronize());
        if (loaded) for (int i=0;i<routes;++i) b->moe->route(b->shortcut,side);
        const auto t0=Clock::now();
        for (int i=0;i<launches;++i) b->gdp->advance(b->y,front);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(front));
        const double t=us(t0)/launches;
        const bool busy=!loaded || hipStreamQuery(side)==hipErrorNotReady;
        (void)hipGetLastError(); // a not-ready query is sticky
        HIP_OK(hipStreamSynchronize(side));
        return busy ? t : -t;
    }
};
double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    const size_t n=v.size();
    return (v[(n-1)/2]+v[n/2])/2;
}
} // namespace

int main(int argc,char** argv) try {
    if (argc<2 || argc>3) throw std::runtime_error("usage: step-probe MODEL.gguf [1|2]");
    const int d=argc==3 ? std::atoi(argv[2]) : 1;
    if (d!=1 && d!=2) throw std::runtime_error("expected stage 1 or 2");
    if (remote_detail::enabled()) throw std::runtime_error("unset NEMO_REMOTE_ROUTE: the route must be local");
    Model model(argv[1]);
    Stage stage(model,d,1024);
    Probe p(stage);
    p.arm(arms[0]);
    (void)p.sequence(); // lazy runtime setup
    (void)p.sequence();
    const auto want=p.result();
    for (float x:want) if (!std::isfinite(x)) throw std::runtime_error("nonfinite reference");
    std::vector<double> whole[count], alone[count], loaded[count];
    int wrong[count]={}, drained=0;
    for (int r=0;r<rounds;++r) for (int j=0;j<count;++j) {
        const int i=r%2 ? count-1-j : j;
        p.arm(arms[i]);
        whole[i].push_back(p.sequence());
        const auto got=p.result();
        wrong[i]+=got.size()!=want.size() || std::memcmp(got.data(),want.data(),got.size()*sizeof(float))!=0;
        alone[i].push_back(p.kernels(false));
        const double t=p.kernels(true);
        drained+=t<0;
        loaded[i].push_back(std::fabs(t));
    }
    std::printf("stage %d, median of %d rounds, us\n%-13s %5s %8s %7s %8s %8s\n",d,rounds,"arm","bits","stage","delta","alone","loaded");
    const double base=median(whole[0]);
    int bad=0;
    for (int i=0;i<count;++i) {
        const double t=median(whole[i]);
        std::printf("%-13s %5s %8.1f %+6.2f%% %8.1f %8.1f\n",arms[i].name,wrong[i]?"FAIL":"same",t,100*(t/base-1),median(alone[i]),median(loaded[i]));
        bad+=wrong[i];
    }
    if (drained) std::printf("warning: the route drained early in %d loaded runs\n",drained);
    std::puts(bad ? "MISMATCH" : "all arms are bit-identical");
    return bad!=0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"step-probe: %s\n",e.what());
    return 2;
}
