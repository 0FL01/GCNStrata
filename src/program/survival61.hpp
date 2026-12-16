#pragma once
#include "dflash2_philox.hpp"
#include <cstdio>
#include <stdexcept>

namespace strata::draft61 {
// Lab only. Predict P(all proposals through step d accepted), not the
// conditional hit rate given that the drafter reached that position.
struct Survival {
    static constexpr int F=19, H=16;
    double mean[F], sd[F], W[F][H], bias[H], v[H];
    explicit Survival(const char* path) {
        std::FILE* f=std::fopen(path,"rb");
        if(!f) throw std::runtime_error("cannot open survival model");
        auto read=[f](double* dst, int n) {
            return std::fread(dst,sizeof(double),n,f)==size_t(n) &&
                std::all_of(dst,dst+n,[](double x){return std::isfinite(x);});
        };
        bool ok=read(mean,F) && read(sd,F);
        for (auto& row:W) ok=ok && read(row,H);
        ok=ok && read(bias,H) && read(v,H) && std::fgetc(f)==EOF;
        std::fclose(f);
        if(!ok || *std::min_element(sd,sd+F)<=0.) throw std::runtime_error("invalid survival model");
    }
    template<class Policy>
    int choose(const float* lattice,uint64_t seed,uint64_t p,const Policy& policy,double rate) const {
        double x[7][F]={};
        double ps=0,rs=0,omin=10,rmin=10,smin=10,mg=0,mp=0,mo=0;
        int pred=0;
        for(int i=0;i<7;++i) {
            const float* e=lattice+16*(16*i+pred);
            pred=int(std::max_element(e,e+16)-e);
            double sum=0,a=-1e30,b=-1e30;
            for(int j=0;j<16;++j) if(j!=pred) {
                sum+=std::exp(double(e[j])-e[pred]);
                b=std::max(b,std::min(a,double(e[j])));
                a=std::max(a,double(e[j]));
            }
            const double u=uniform(seed,p+i),r=std::log((1.01-u)/(.01+u));
            const double g=std::min(8.,e[pred]-a),o=std::clamp(-std::log(sum),-8.,8.);
            const double risk=-std::log1p(std::exp(-.55*o-.4*r)),pos=std::log1p(double(pred));
            mg+=g; mp+=pos; mo+=o; ps+=pos; rs+=risk;
            omin=std::min(omin,o); rmin=std::min(rmin,r); smin=std::min(smin,risk);
            const double row[]={g,o,std::min(3.,a-b),pos,r,r*o/4,risk,std::max(0.,o-3),std::min(0.,o),
                                double(i),std::sqrt(double(i)),rs,ps,omin,rmin,smin};
            std::copy_n(row,16,x[i]);
        }
        double surv=1.,expected=1.,best=-1e30;
        int width=4;
        for(int i=0;i<7;++i) {
            x[i][16]=mg/7; x[i][17]=mp/7; x[i][18]=mo/7;
            double h[H];std::copy_n(bias,H,h);
            for(int j=0;j<F;++j) {
                const double val=(x[i][j]-mean[j])/sd[j];
                for(int k=0;k<H;++k) h[k]+=val*W[j][k];
            }
            double l=0.;for(int k=0;k<H;++k) l+=std::tanh(h[k])*v[k];
            surv=std::min(surv,1./(1.+std::exp(-l))); expected+=surv;
            if(i%2==0) {
                const int t=i+2;
                constexpr double prior[]={13.5,14.4,15.6,17.4};
                const double price=policy.measured_width(t)?policy.cost(t):prior[i/2];
                const double reward=expected-rate*price;
                if(reward>best) {best=reward;width=t;}
            }
        }
        return width-1;
    }
};
} // namespace strata::draft61
