// NEMO_TAIL_NORM on one real stage: bits first, then cost.
// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -Isrc -pthread tools/think_cpu/tail_probe.hip -o tail-probe
// ./tail-probe MODEL.gguf [0|1|2|3]      (that card must be free: the whole stage is loaded)
//
// Every arm runs the engine's Stage::step on the same weights, inputs and
// positions, so the expert route competes for the card exactly as in decode.
// "per norm" is the stage saving divided by the norm launches the arm removed.
// Other lab flags in the environment apply to all three arms.
#include "../../src/nemo/graph.hpp"
#include <cstdio>

namespace {
using namespace nemo;
using Clock=std::chrono::steady_clock;
double us(Clock::time_point a) { return std::chrono::duration<double,std::micro>(Clock::now()-a).count(); }
constexpr const char* names[]={"base","mixer","all"}; // NEMO_TAIL_NORM=0, 1, 2
constexpr int arms=3, tokens=72, skip=8, rounds=12;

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
    void arm(int level) { for (auto& b:st.blocks) if (b->tail) b->tail->level=level; }
    // Norm launches Block::step leaves out at this level.
    int removed(int level) const {
        int n=0;
        for (size_t i=0;i<st.blocks.size();++i) {
            const auto& b=*st.blocks[i];
            const bool next=i+1<st.blocks.size();
            n+=level>0 && b.tail && (b.ffn || next);
            n+=level>1 && b.tail && b.moe && next;
        }
        return n;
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
    // Every output edge, all recurrent state and the K/V and index rows.
    std::vector<float> result() {
        std::vector<float> v(output,output+size_t(tokens)*wide);
        const auto append=[&](const float* p,size_t n) {
            const size_t at=v.size();
            v.resize(at+n);
            HIP_OK(hipMemcpy(v.data()+at,p,n*sizeof(float),hipMemcpyDeviceToHost));
        };
        for (auto& b:st.blocks) {
            for (auto& x:b->l.states) append(x.ptr,x.count);
            for (auto& x:b->l.caches) append(x.ptr,size_t(tokens)*x.count);
            unsigned left=0;
            if (b->tail) HIP_OK(hipMemcpy(&left,b->tail->counter,sizeof(left),hipMemcpyDeviceToHost));
            if (left) throw std::runtime_error("counter not reset in block "+std::to_string(b->idx));
        }
        return v;
    }
};
double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    const size_t n=v.size();
    return (v[(n-1)/2]+v[n/2])/2;
}
} // namespace

int main(int argc,char** argv) try {
    if (argc<2 || argc>3) throw std::runtime_error("usage: tail-probe MODEL.gguf [0|1|2|3]");
    const int d=argc==3 ? std::atoi(argv[2]) : 1;
    if (d<0 || d>3) throw std::runtime_error("expected stage 0, 1, 2 or 3");
    if (remote_detail::enabled()) throw std::runtime_error("unset NEMO_REMOTE_ROUTE: the route must be local");
    if (setenv("NEMO_TAIL_NORM","2",1)) throw std::runtime_error("setenv failed"); // allocate for every arm
    Model model(argv[1]);
    Stage stage(model,d,1024);
    Probe p(stage);
    p.arm(0);
    (void)p.sequence(); // lazy runtime setup
    (void)p.sequence();
    const auto want=p.result();
    // Output edges only: packed K/V rows are not floats.
    for (size_t i=0;i<size_t(tokens)*wide;++i) if (!std::isfinite(want[i])) throw std::runtime_error("nonfinite reference");
    std::vector<double> time[arms];
    int wrong[arms]={};
    for (int r=0;r<rounds;++r) for (int j=0;j<arms;++j) {
        const int i=r%2 ? arms-1-j : j;
        p.arm(i);
        time[i].push_back(p.sequence());
        const auto got=p.result();
        wrong[i]+=got.size()!=want.size() || std::memcmp(got.data(),want.data(),got.size()*sizeof(float))!=0;
    }
    std::printf("stage %d, median of %d rounds, us\n%-6s %5s %8s %8s %8s %9s\n",d,rounds,"arm","bits","stage","delta","removed","per norm");
    const double base=median(time[0]);
    int bad=0;
    for (int i=0;i<arms;++i) {
        const double t=median(time[i]);
        const int n=p.removed(i);
        std::printf("%-6s %5s %8.1f %+7.2f%% %8d %9.2f\n",names[i],wrong[i]?"FAIL":"same",t,100*(t/base-1),n,n ? (base-t)/n : 0.);
        bad+=wrong[i];
    }
    std::puts(bad ? "MISMATCH" : "all arms are bit-identical");
    return bad!=0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"tail-probe: %s\n",e.what());
    return 2;
}
