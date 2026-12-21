#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace nemo::contrast {
struct Geometry {
    double margin, parallel, orth_rms;
    int top;
};
// Full raw target probabilities, including ties. Both the contrast and
// projection axis are centered so arbitrary additive biases cancel.
inline Geometry project(const std::vector<float>& z,const std::vector<float>& ref,
                        double cap,const std::string& kind,std::vector<float>& out) {
    if(z.size()<2 || ref.size()!=z.size() || !std::isfinite(cap) || cap<0 || cap>2)
        throw std::runtime_error("invalid contrast input");
    const int n=int(z.size());
    double first=-INFINITY,second=-INFINITY,sum=0,diff=0;
    int top=0;
    for(int i=0;i<n;++i) {
        double a=z[i],b=ref[i];
        if(!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("invalid score");
        if(a>first) { second=first; first=a; top=i; }
        else if(a>second) second=a;
        sum+=a; diff+=a-b;
    }
    double mean=sum/n,shift=diff/n,zz=0,zd=0,dd=0,mass=0;
    for(int i=0;i<n;++i) {
        double a=z[i]-mean,d=(double(z[i])-ref[i])-shift;
        zz+=a*a; zd+=a*d; dd+=d*d; mass+=std::exp(double(z[i])-first);
    }
    const double margin=-std::expm1(second-first)/mass,c=zz?zd/zz:0;
    double w=cap*(1-margin),scalar=1,delta=0;
    if(kind=="full") delta=w;
    else if(kind=="orth") { delta=w; scalar-=w*c; }
    else if(kind=="parallel") scalar+=w*c;
    else if(kind=="sharp") scalar+=w;
    else if(kind=="reverse") delta=-w;
    else if(kind=="t1") delta=-1;
    else if(kind!="t2") throw std::runtime_error("unknown contrast");
    // Any constant offset is immaterial. Keep raw target and reference
    // exactly unchanged in their respective control arms.
    out.resize(n);
    for(int i=0;i<n;++i) {
        out[i]=delta==-1 ? ref[i] : float(scalar*z[i]+delta*(double(z[i])-ref[i]));
        if(!std::isfinite(out[i])) throw std::runtime_error("contrast overflow");
    }
    return {margin,c,std::sqrt(std::max(0.,dd-c*zd)/n),top};
}
} // namespace nemo::contrast
