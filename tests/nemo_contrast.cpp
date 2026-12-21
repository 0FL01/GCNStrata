#include "../src/nemo/contrast.hpp"
#include <cassert>
int main() {
    std::vector<float> a{1,2,3,4},b{2,2,5,0},full,orth,par,control;
    auto g=nemo::contrast::project(a,b,.5,"full",full);
    nemo::contrast::project(a,b,.5,"orth",orth);
    nemo::contrast::project(a,b,.5,"parallel",par);
    assert(std::abs(g.margin-(1-std::exp(-1.))/(1+std::exp(-1.)+std::exp(-2.)+std::exp(-3.)))<1e-12);
    double dot=0;
    for(int i=0;i<4;i++) {
        assert(std::abs(full[i]+a[i]-orth[i]-par[i])<1e-6);
        dot+=(a[i]-2.5)*(orth[i]-a[i]);
    }
    assert(std::abs(dot)<1e-6);
    nemo::contrast::project(a,b,.5,"t1",control); assert(control==b);
    nemo::contrast::project(a,b,0,"full",control); assert(control==a);
    assert(nemo::contrast::project({0,0},{1,1},.5,"sharp",control).margin==0);
    try {nemo::contrast::project({NAN,0},{1,1},.5,"t1",control);assert(false);} catch(const std::runtime_error&) {}
}
