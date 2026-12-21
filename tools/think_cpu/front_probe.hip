// NEMO_DSA_FRONT on one real stage: bits first, then cost.
// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -Isrc -pthread tools/think_cpu/front_probe.hip -o front-probe
// ./front-probe MODEL.gguf [0|1|2]      (that card must be free: the whole stage is loaded)
//
// Both arms run the engine's Stage::step on the same weights, inputs, state and
// cache prefix, so the expert route competes for the card exactly as in decode.
// Compared: every output edge, GDP state, and the K/V and index rows written.
// Columns: whole stage, then its first DSA+MoE block repeated on its own.
#include "../../src/nemo/graph.hpp"
#include <cstdio>

namespace {
using namespace nemo;
using Clock=std::chrono::steady_clock;
double us(Clock::time_point a) { return std::chrono::duration<double,std::micro>(Clock::now()-a).count(); }
constexpr int depths[]={8192,90112}; // short: one-CTA selection; long: radix launches
constexpr int steps=72, skip=8, rounds=8, pool=1024, repeat=64;
static_assert(steps<=tile_rows);

struct Probe {
    Stage& st;
    float *input=nullptr, *output=nullptr;
    std::vector<int> ids;
    std::vector<float> saved;
    explicit Probe(Stage& s): st(s), ids(tile_rows) {
        HIP_OK(hipHostMalloc(&input,size_t(pool)*wide*sizeof(float),hipHostMallocPortable));
        HIP_OK(hipHostMalloc(&output,size_t(tile_rows)*wide*sizeof(float),hipHostMallocPortable));
        std::mt19937 rng(906);
        std::normal_distribution<float> normal;
        for (size_t i=0;i<size_t(pool)*wide;++i) input[i]=normal(rng);
    }
    ~Probe() { (void)hipHostFree(input); (void)hipHostFree(output); }
    void arm(bool on) { for (auto& b:st.blocks) if (b->front) b->front->on=on; }
    void fill(int from,int to) {
        for (int pos=from;pos<to;pos+=tile_rows) {
            for (int i=0;i<tile_rows;++i) ids[i]=1000+(pos+i)*7919%100000;
            const int row=pos/tile_rows*97%(pool-tile_rows);
            (void)st.step(ids.data(),pos,tile_rows,input+size_t(row)*wide,output,true);
        }
    }
    static void append(std::vector<float>& v,const float* p,size_t n) {
        const size_t at=v.size();
        v.resize(at+n);
        HIP_OK(hipMemcpy(v.data()+at,p,n*sizeof(float),hipMemcpyDeviceToHost));
    }
    void save() {
        saved.clear();
        st.select();
        for (auto& b:st.blocks) for (auto& x:b->l.states) append(saved,x.ptr,x.count);
    }
    void restore() {
        st.select();
        size_t at=0;
        for (auto& b:st.blocks) for (auto& x:b->l.states) {
            HIP_OK(hipMemcpy(x.ptr,saved.data()+at,x.count*sizeof(float),hipMemcpyHostToDevice));
            at+=x.count;
        }
    }
    // Mean time of one stage pass after the first tokens.
    double sequence(int base) {
        restore();
        std::fill_n(output,size_t(steps)*wide,0.f);
        Clock::time_point t0;
        for (int i=0;i<steps;++i) {
            if (i==skip) t0=Clock::now();
            const int id=1000+i;
            (void)st.step(&id,base+i,1,input+size_t(i)*wide,output+size_t(i)*wide,true);
        }
        return us(t0)/(steps-skip);
    }
    std::vector<float> result(int base) {
        st.select();
        std::vector<float> v(output,output+size_t(steps)*wide);
        for (auto& b:st.blocks) {
            for (auto& x:b->l.states) append(v,x.ptr,x.count);
            for (auto& x:b->l.caches) append(v,x.ptr+size_t(base)*x.count,size_t(steps)*x.count);
        }
        return v;
    }
    double block(int base) {
        st.select();
        Block* b=nullptr;
        for (auto& x:st.blocks) if (!b && x->front) b=x.get();
        HIP_OK(hipDeviceSynchronize());
        Pending p;
        const auto t0=Clock::now();
        for (int i=0;i<repeat;++i) b->step(st.r,base,st.stream,st.fork.get(),p);
        flush(st.r,p,st.stream);
        HIP_OK(hipGetLastError());
        HIP_OK(hipStreamSynchronize(st.stream));
        return us(t0)/repeat;
    }
};
double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    const size_t n=v.size();
    return (v[(n-1)/2]+v[n/2])/2;
}
} // namespace

int main(int argc,char** argv) try {
    if (argc<2 || argc>3) throw std::runtime_error("usage: front-probe MODEL.gguf [0|1|2]");
    const int d=argc==3 ? std::atoi(argv[2]) : 1;
    if (d<0 || d>2) throw std::runtime_error("expected stage 0, 1 or 2");
    if (setenv("NEMO_DSA_FRONT","1",1)) throw std::runtime_error("setenv failed");
    Model model(argv[1]);
    Stage stage(model,d,depths[1]+2*tile_rows);
    int sparse=0;
    for (auto& b:stage.blocks) sparse+=bool(b->front);
    if (!sparse) throw std::runtime_error("stage has no DSA+MoE block");
    Probe p(stage);
    const char* names[2]={"stock","front"};
    int bad=0, at=0;
    for (int base:depths) {
        p.arm(false);
        p.fill(at,base); // the previous depth's trial rows are overwritten here
        p.save();
        (void)p.sequence(base); // lazy runtime setup
        (void)p.sequence(base);
        const auto want=p.result(base);
        for (size_t i=0;i<size_t(steps)*wide;++i) if (!std::isfinite(want[i])) throw std::runtime_error("nonfinite reference");
        std::vector<double> whole[2], alone[2];
        int wrong[2]={};
        for (int r=0;r<rounds;++r) for (int j=0;j<2;++j) {
            const int i=r%2 ? 1-j : j;
            p.arm(i==1);
            whole[i].push_back(p.sequence(base));
            const auto got=p.result(base);
            wrong[i]+=got.size()!=want.size() || std::memcmp(got.data(),want.data(),got.size()*sizeof(float))!=0;
            alone[i].push_back(p.block(base));
        }
        p.restore();
        at=base;
        std::printf("stage %d, %d rows, %d DSA+MoE blocks, median of %d rounds, us\n%-6s %5s %8s %8s %8s %8s\n",
                    d,base,sparse,rounds,"arm","bits","stage","delta","block","delta");
        for (int i=0;i<2;++i) {
            const double s=median(whole[i]), b=median(alone[i]), s0=median(whole[0]), b0=median(alone[0]);
            std::printf("%-6s %5s %8.1f %+7.2f%% %8.1f %+8.1f\n",names[i],wrong[i]?"FAIL":"same",s,100*(s/s0-1),b,b-b0);
            bad+=wrong[i];
        }
    }
    std::puts(bad ? "MISMATCH" : "both arms are bit-identical");
    return bad!=0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"front-probe: %s\n",e.what());
    return 2;
}
