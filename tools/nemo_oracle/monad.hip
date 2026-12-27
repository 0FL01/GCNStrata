// hipcc -O3 -std=c++17 --offload-arch=gfx906 -Iinclude -pthread tools/nemo_oracle/monad.hip -o nemo-monad
// The fused GDP out + FFN norm + shared Up + shared Down dispatch against the
// stock launches it replaces: every output bit, repeated launches (gate reset),
// both mixer forms, then latency alone and beside a second weight stream.
#include "../../src/nemo/graph.hpp"
#include <random>
#include <cstring>

constexpr char mismatch[]="fused chain differs from stock";
constexpr char expired[]="device wait expired";
constexpr char idle_side[]="side stream drained before the timed chains";
constexpr char timing[]="gdp=%d side=%d stock=%.2f us fused=%.2f us\n";
constexpr char passed[]="fused chain bitwise equal to stock (2 forms x %d launches)\n";
constexpr char failed[]="nemo-monad: %s\n";

namespace {
using namespace nemo;
using Clock=std::chrono::steady_clock;
constexpr int hidden=moe_detail::hidden, mixed=gdp_detail::nv, launches=12, laps=200;

struct Free { void operator()(void* p) const { (void)hipFree(p); } };
template<class T> using Device=std::unique_ptr<T,Free>;
template<class T> Device<T> device(size_t count=1) {
    void* p=nullptr;
    HIP_OK(hipMalloc(&p,count*sizeof(T)));
    Device<T> out(static_cast<T*>(p));
    HIP_OK(hipMemset(p,0,count*sizeof(T)));
    return out;
}

// q8i layout: 32*S code bytes, then S positive fp16 scales in [2^-11, 2^-9).
Device<unsigned char> matrix(int in, int out, std::mt19937& rng) {
    const size_t S=size_t(out)*(in/32);
    std::vector<unsigned> image(34*S/4);
    for (size_t i=0; i<8*S; ++i) image[i]=rng();
    for (size_t i=8*S; i<image.size(); ++i) image[i]=0x10001000u+(rng()&0x07ff07ffu);
    auto p=device<unsigned char>(34*S);
    HIP_OK(hipMemcpy(p.get(),image.data(),34*S,hipMemcpyHostToDevice));
    return p;
}

struct Input { float mix[mixed], mixer[width], gain[width], write[3], retain[3], read[3]; };
struct State { float r[wide], x[width], y[width], h[hidden]; };

struct Chain {
    const Input* in;
    const void *out, *up, *down;
    monad::Gate* gate;
    unsigned* fault;
    hipStream_t s;
    void run(State* a, bool gdp, bool fused) const {
        if (!gdp) HIP_OK(hipMemcpyAsync(a->y,in->mixer,sizeof(a->y),hipMemcpyDeviceToDevice,s));
        if (fused) {
            monad::launch(gdp?out:nullptr,in->mix,a->y,a->r,in->write,in->retain,in->read,in->gain,a->x,
                          up,a->h,down,gate,fault,s);
            return;
        }
        if (gdp) q8i::launch_prefetch<mixed/32,4,2>(out,in->mix,a->y,width,s);
        Pending p;
        p.u=a->y; p.write=in->write; p.retain=in->retain;
        pending_norm(a->r,p,in->read,in->gain,a->x,nullptr,nullptr,nullptr,s);
        moe_detail::activated_up(up,a->x,a->h,width,hidden,s);
        q8(down,a->h,a->y,hidden,width,s);
        HIP_OK(hipGetLastError());
    }
};

void probe() {
    std::mt19937 rng(1906);
    const auto out=matrix(mixed,width,rng), up=matrix(width,hidden,rng), down=matrix(hidden,width,rng);
    const auto load=matrix(width,12288,rng);
    auto sample=[&] { return (int(rng()>>8)-8388608)/4100001.f; };
    Input host;
    for (auto& v:host.mix) v=sample();
    for (auto& v:host.mixer) v=sample();
    for (auto& v:host.gain) v=1.f+sample()/8;
    for (auto& v:host.write) v=sample();
    for (auto& v:host.retain) v=sample();
    for (auto& v:host.read) v=0.5f+sample()/8;
    std::fill_n(host.mix+64,32,0.f); // one zero activation group
    std::vector<float> residual(wide);
    for (auto& v:residual) v=sample();
    auto input=device<Input>();
    HIP_OK(hipMemcpy(input.get(),&host,sizeof(host),hipMemcpyHostToDevice));
    auto gate=device<monad::Gate>();
    void* word=nullptr;
    HIP_OK(hipHostMalloc(&word,sizeof(unsigned),hipHostMallocCoherent));
    auto* fault=static_cast<unsigned*>(word);
    *fault=0;
    hipStream_t s, side;
    HIP_OK(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
    HIP_OK(hipStreamCreateWithFlags(&side,hipStreamNonBlocking));
    const auto side_x=device<float>(width), side_y=device<float>(12288);
    const Chain chain{input.get(),out.get(),up.get(),down.get(),gate.get(),fault,s};
    auto ref=device<State>(), got=device<State>();
    auto reset=[&] {
        for (auto* p:{ref.get(),got.get()})
            HIP_OK(hipMemcpy(p->r,residual.data(),sizeof(p->r),hipMemcpyHostToDevice));
    };
    auto a=std::make_unique<State>(), b=std::make_unique<State>();
    for (const bool gdp:{true,false}) {
        reset();
        for (int i=0; i<launches; ++i) {
            chain.run(ref.get(),gdp,false);
            chain.run(got.get(),gdp,true);
            HIP_OK(hipStreamSynchronize(s));
            if (*fault) throw std::runtime_error(expired);
            HIP_OK(hipMemcpy(a.get(),ref.get(),sizeof(State),hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(b.get(),got.get(),sizeof(State),hipMemcpyDeviceToHost));
            if (std::memcmp(a.get(),b.get(),sizeof(State))) throw std::runtime_error(mismatch);
            for (float v:a->y) if (!std::isfinite(v)) throw std::runtime_error(mismatch);
        }
        // The side stream is a synthetic 40 MB Q8 loop, denser than the route.
        for (const bool busy:{false,true}) {
            double us[2]={};
            for (int lap=0; lap<4; ++lap) {
                const bool fused=lap==1 || lap==2;
                if (busy) for (int i=0; i<4*laps; ++i)
                    q8i::launch_prefetch<96,8,3>(load.get(),side_x.get(),side_y.get(),12288,side);
                const auto t=Clock::now();
                for (int i=0; i<laps; ++i) chain.run(fused?got.get():ref.get(),gdp,fused);
                HIP_OK(hipStreamSynchronize(s));
                us[fused]+=std::chrono::duration<double,std::micro>(Clock::now()-t).count()/(2*laps);
                if (busy) {
                    const auto state=hipStreamQuery(side);
                    (void)hipGetLastError();
                    if (state==hipSuccess) throw std::runtime_error(idle_side);
                    HIP_OK(hipStreamSynchronize(side));
                }
            }
            std::printf(timing,int(gdp),int(busy),us[0],us[1]);
        }
        if (*fault) throw std::runtime_error(expired);
    }
    std::printf(passed,launches);
    HIP_OK(hipStreamDestroy(s));
    HIP_OK(hipStreamDestroy(side));
    HIP_OK(hipHostFree(word));
}
} // namespace

int main() try {
    probe();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,failed,e.what());
    return 1;
}
