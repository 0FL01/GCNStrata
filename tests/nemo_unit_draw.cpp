// Exercise the fixed-temperature fast path against serial FP64 in ID order.
#include "../src/nemo/sampling.hpp"
#include <cassert>
#include <cstdio>
namespace nemo {
constexpr int vocab=262144;
#include "../src/nemo/unit_draw.hpp"
}
int main() {
    using namespace nemo;
    namespace u=unit_draw;
    std::mt19937_64 rng(458002);
    std::vector<float> x(vocab);
    std::vector<double> cdf(vocab);
    int direct=0, fallback=0;
    for (int caseid=0;caseid<96;++caseid) {
        double scale=caseid%4==0 ? 0 : caseid%4==1 ? .001 : caseid%4==2 ? 18 : 120;
        int winner=int(rng()%vocab);
        for (auto& f:x) f=float(scale*(double(rng()>>11)*0x1p-53-1));
        x[winner]=caseid%3==0 ? 0 : 7+(caseid%17);
        if (caseid%5==1) x[winner^1]=x[winner];
        if (caseid%7==2) x[winner]=256;
        std::vector<u::Tile> tiles(u::count);
        double total=0;
        for (int i=0;i<vocab;++i) cdf[i]=total+=std::exp(double(x[i])-x[winner]);
        for (int b=0;b<u::count;++b) {
            int start=b*u::size;
            auto& t=tiles[b];
            // Deliberately reverse sums to perturb rounding; keep lowest ID on ties.
            t.id=int(std::max_element(x.begin()+start,x.begin()+start+u::size)-x.begin());
            t.peak=x[t.id];
            for (int i=start+u::size-1;i>=start;--i) {
                double e=std::exp(double(x[i]));
                t.mass+=e;
                if (i<t.id) t.before+=e;
            }
        }
        for (int j=0;j<512;++j) {
            auto seed=rng(); double p=sampling_detail::uniform(seed);
            if (j>=256) {
                double boundary=cdf[j%2 ? winner : rng()%vocab]/total;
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
    std::printf("unit draw: %d certified, %d deferred\n",direct,fallback);
}
