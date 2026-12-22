// Exercise the fixed-temperature fast path against serial FP64 in ID order.
#include "../src/nemo/sampling.hpp"
#include <cassert>
#include <cstdio>
namespace nemo {
constexpr int vocab=262144;
#include "../src/nemo/unit_draw.hpp"
}
// Reproduce a wave64 tile, including the prefix below its first maximum.
// Perturb each exp to stress the guard, not as a device error model.
static void wave(nemo::unit_draw::Tile& t, const float* x, int start, std::mt19937_64& rng) {
    double mass[64]{}, before[64]{};
    for (int i=start;i<start+nemo::unit_draw::size;++i) {
        double e=std::exp(double(x[i]))*(1+((rng()&1) ? 0x1p-48 : -0x1p-48));
        mass[i%64]+=e;
        if (i<t.id) before[i%64]+=e;
    }
    for (int d=32;d;d>>=1) for (int i=0;i<d;++i) {
        mass[i]+=mass[i+d]; before[i]+=before[i+d];
    }
    t.mass=mass[0]; t.before=before[0];
}

static void check(bool stress) {
    using namespace nemo;
    namespace u=unit_draw;
    std::mt19937_64 rng(stress ? 9912513 : 458002);
    constexpr int edges[]={0,255,256,65535,65536,131071,131072,196607,196608,vocab-1};
    std::vector<float> x(vocab);
    std::vector<double> cdf(vocab);
    int direct=0, fallback=0;
    for (int caseid=0;caseid<(stress ? 120 : 96);++caseid) {
        int winner;
        if (stress) {
            for (float& f:x) f=caseid%3 ? float(int(rng()%2049)-1024)/4.f : -256.f;
            for (int i:edges) x[i]=caseid%2 ? 256.f : -256.f;
            winner=int(std::max_element(x.begin(),x.end())-x.begin());
        } else {
            double scale=caseid%4==0 ? 0 : caseid%4==1 ? .001 : caseid%4==2 ? 18 : 120;
            winner=int(rng()%vocab);
            for (auto& f:x) f=float(scale*(double(rng()>>11)*0x1p-53-1));
            x[winner]=caseid%3==0 ? 0 : 7+(caseid%17);
            if (caseid%5==1) x[winner^1]=x[winner];
            if (caseid%7==2) x[winner]=256;
        }
        std::vector<u::Tile> tiles(u::count);
        double total=0;
        for (int i=0;i<vocab;++i) cdf[i]=total+=std::exp(double(x[i])-x[winner]);
        for (int b=0;b<u::count;++b) {
            int start=b*u::size;
            auto& t=tiles[b];
            t.id=int(std::max_element(x.begin()+start,x.begin()+start+u::size)-x.begin());
            t.peak=x[t.id];
            if (stress) { wave(t,x.data(),start,rng); continue; }
            // Deliberately reverse sums to perturb rounding.
            for (int i=start+u::size-1;i>=start;--i) {
                double e=std::exp(double(x[i]));
                t.mass+=e;
                if (i<t.id) t.before+=e;
            }
        }
        assert(u::pick(tiles.data(),0)==-1 && u::pick(tiles.data(),1.-0x1p-53)==-1);
        for (int j=0;j<512;++j) {
            auto seed=rng(); double p=sampling_detail::uniform(seed);
            if (j>=256) {
                int pos=stress ? (j%2 ? edges[(j/2)%std::size(edges)] : tiles[rng()%u::count].id)
                               : (j%2 ? winner : int(rng()%vocab));
                double boundary=cdf[pos]/total;
                p=std::clamp(boundary+(p-.5)*std::ldexp(1.,-20-j%36),0.,1.-0x1p-53);
            }
            int id=u::pick(tiles.data(),p);
            if (id<0) { ++fallback; continue; }
            ++direct;
            assert(id==std::upper_bound(cdf.begin(),cdf.end(),p*total)-cdf.begin());
            if (!j) assert(id==sampling_detail::sample_full(x,1,seed));
        }
    }
    assert(direct>1000 && fallback>1000);
    std::printf("unit draw (%s): %d certified, %d deferred\n",stress ? "wave" : "reverse",direct,fallback);
}

int main() {
    check(false);
    check(true);
}
