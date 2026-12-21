// Certified draw vs the serial FP64 oracle. CPU only: the tile summary is
// computed here in ID order, the device kernel uses a tree of the same terms.
#include "../src/nemo/sampling.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
namespace nemo {
constexpr int vocab=262144;
#include "../src/nemo/draw.hpp"
}
using namespace nemo; using namespace nemo::draw_detail;
static void summarize_cpu(const std::vector<float>& x, double temp, std::vector<Tile>& out) {
    out.resize(tiles);
    for (int b=0;b<tiles;++b) {
        auto& t=out[b]; int w=b*tile;
        for (int i=b*tile;i<(b+1)*tile;++i) if (x[i]>x[w]) w=i;
        t.score=x[w]; t.id=w;
        for (int k=0;k<nodes;++k) {
            t.below[k]=t.above[k]=0;
            for (int i=b*tile;i<(b+1)*tile;++i) if (i!=w)
                (i<w ? t.below : t.above)[k]+=std::exp((double(x[i])-x[w])*(node(k)/temp));
        }
    }
}
// Model cdf_detail::choose, including the 64-lane inclusive scan and
// sequential replay of each lane. A near boundary must decline, not guess.
static int settle_cpu(const std::vector<float>& x, double peak, double temp, const Draw& d) {
    const int start=d.block*tile;
    double w[tile], mass[64]={};
    for (int i=0;i<tile;++i) mass[i/4]+=w[i]=std::exp((double(x[start+i])-peak)/temp);
    for (int shift=1;shift<64;shift*=2)
        for (int lane=63;lane>=shift;--lane) mass[lane]+=mass[lane-shift];
    int id=-1;
    for (int lane=0;lane<64;++lane) {
        double prefix=lane ? mass[lane-1] : 0;
        for (int j=0;j<4;++j) {
            const int i=lane*4+j;
            const double end=prefix+w[i];
            if (d.target-prefix>d.slack && end-d.target>d.slack) {
                if (id!=-1) throw std::runtime_error("overlapping intervals");
                id=start+i;
            }
            prefix=end;
        }
    }
    return id;
}
int main(int argc,char** argv) {
    const int rounds=argc>1 ? std::atoi(argv[1]) : 60, shard=argc>2 ? std::atoi(argv[2]) : 0;
    std::mt19937_64 rng(1701+shard);
    auto uni=[&]{ return double(rng()>>11)*0x1p-53; };
    std::vector<float> x(vocab); std::vector<Tile> t; Draw d; long n=0, bad=0, second=0, settled=0, dense=0; double ns=0;
    const char* names[]={"reasoning","uncertain","flat","ties","near-one","edge tiles","steep"};
    long per[7][4]={};
    for (int c=0;c<7;++c) for (int r=0;r<rounds;++r) {
        // Zipf-like body, random placement; head shape varies by case.
        const double slope=1.1+.8*uni(), top=c==0 ? 6+8*uni() : c==1 ? 1.5*uni() : 0;
        for (int i=0;i<vocab;++i) x[i]=float(-slope*std::log(1+uni()*vocab)-2+.3*uni());
        if (c==2) for (auto& v:x) v=float(1e-3*uni());
        for (int h=0;h<(c==2?0:12);++h) x[rng()%vocab]=float(4-.7*h+uni());
        const int w=c==5 ? (r%2 ? vocab-1-int(rng()%3) : int(rng()%3)) : int(rng()%vocab);
        if (c!=2) x[w]=float(4.8+top);
        if (c==3) { for (int h=0;h<1+r%5;++h) x[rng()%vocab]=x[w]; x[(w+1)%vocab]=x[w]; }
        if (c==4) x[w]=60;
        if (c==6) for (auto& v:x) v*=9;
        const double T=r%4==1 ? .7 : r%4==2 ? 1.3 : 1.;
        summarize_cpu(x,T,t); d.base=T;
        // Effective temperature follows the Y.5 formula for arbitrary margins.
        const double m=r%5==0 ? 1. : r%5==1 ? 0. : uni(), eff=T/(1+.5*(1-m));
        std::vector<double> cdf(vocab); double peak=*std::max_element(x.begin(),x.end()), mass=0;
        for (int i=0;i<vocab;++i) cdf[i]=mass+=std::exp((double(x[i])-peak)/eff);
        for (int s=0;s<200;++s) {
            const uint64_t seed=rng(); double u=sampling_detail::uniform(seed);
            int truth;
            if (s<150) truth=int(std::upper_bound(cdf.begin(),cdf.end(),u*mass)-cdf.begin());
            else { // adversarial: aim at interval ends, a few ulps to 1e-6 away
                const int i=s%2 ? w : int(rng()%vocab);
                u=std::min(1-0x1p-53,std::max(0.,cdf[i]/mass*(1+(uni()-.5)*std::pow(10.,-6-int(rng()%10)))));
                truth=int(std::upper_bound(cdf.begin(),cdf.end(),u*mass)-cdf.begin());
            }
            const auto a=std::chrono::steady_clock::now();
            const int id=d.pick(t.data(),eff,u);
            ns+=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-a).count(); ++n;
            if (s<150) ++per[c][0];
            if (id>=0) { bad+=id!=truth; if (s<150) ++per[c][1]; }
            else if (d.block>=0) {
                bad+=truth/tile!=d.block; ++second;
                const int one=settle_cpu(x,peak,eff,d);
                if (one>=0) { bad+=one!=truth; ++settled; }
                if (s<150) ++per[c][one>=0 ? 2 : 3];
            }
            else { ++dense; if (s<150) ++per[c][3]; }
            if (s==0 && sampling_detail::sample_full(x,eff,seed)!=truth) throw std::runtime_error("oracle mismatch");
        }
    }
    std::printf("%ld draws, wrong %ld, host %.2f us/draw\n%-11s %8s %8s %8s\n",n,bad,ns/n/1e3,"ordinary","direct%","1 pass%","2 pass%");
    for (int c=0;c<7;++c) std::printf("%-11s %8.2f %8.2f %8.2f\n",names[c],100.*per[c][1]/per[c][0],100.*per[c][2]/per[c][0],100.*per[c][3]/per[c][0]);
    std::printf("settled %ld/%ld, dense fallback %ld\n",settled,second,dense+second-settled);
    if (bad || !settled || !dense) return 1;
    std::puts("Nemo certified draw OK");
}
