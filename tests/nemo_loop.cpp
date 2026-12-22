// Block-12 second visit: selection, gate and committed-row accounting.
#include "../src/nemo/loop.hpp"
#include <cassert>
#include <cstdio>
#include <limits>
using namespace nemo::loop;

// Model::ThinkTokens semantics: 1 opens, 2 (EOS), 3 and 4 close.
struct Ids {
    int age(int parent,int id) const {
        if(id==1) return 1;
        return parent && id!=2 && id!=3 && id!=4 ? parent+1 : 0;
    }
};
template<class F> static bool throws(F f) {
    try { f(); } catch(const std::runtime_error&) { return true; }
    return false;
}

static void selection() {
    assert(read(nullptr)==Mode::Off);
    for(Mode m:{Mode::Shadow,Mode::Replay,Mode::Reroute,Mode::Fixed}) assert(read(label(m))==m);
    assert(read("fixed")==Mode::Fixed);
    for(const char* bad:{"","off","1","Replay","replay "}) assert(throws([&]{ read(bad); }));
    // Shadow claims T1's digest; the others share it with nothing.
    assert(recipe(Mode::Shadow)=="12:12:1:0:0:steer:-1");
    assert(recipe(Mode::Replay)=="12:12:2:post-replay1:0.5:0.02:0.1:steer:-1");
    assert(recipe(Mode::Replay)!=recipe(Mode::Reroute));
    assert(recipe(Mode::Fixed)=="12:12:2:1:0.5:held1:steer:-1"); // neither T1's nor T2's
}

static void gate() {
    const float inf=std::numeric_limits<float>::infinity();
    // Exactly zero, not small: these rows must keep one-pass bits.
    for(float rel:{0.f,.008f,quiet,-1.f,std::nanf("")}) assert(dose(rel)==0.f);
    assert(dose(inf)==limit && dose(2.f)==limit);
    float last=0;
    for(int i=0;i<=20000;++i) {
        const float rel=i*1e-4f, d=dose(rel);
        assert(d>=last && d<=limit && d<=gain*rel);
        assert(d-last<=gain*1.1e-4f); // continuous at both knees
        last=d;
    }
    assert(ramp(0)==0.f && ramp(64)==0.f && ramp(65)==1.f/128 && ramp(191)<1.f && ramp(192)==1.f && ramp(100000)==1.f);
}

static void accounting() {
    std::vector<int> tokens{9,1};                       // THINK opens at index 1
    while(tokens.size()<202) tokens.push_back(9);       // index i has age i
    tokens.push_back(3);                                // closes at 202
    tokens.push_back(9);
    std::vector<Visit> all(tokens.size(),Visit{0,0,0,0});
    for(int i=65;i<202;++i) all[i]={i,0,.01f,0};
    all[150]={150,switched,.1f,.04f};
    all[151]={151,capped,.4f,.1f};
    auto from=[&](int reused) { return std::vector<Visit>(all.begin()+reused,all.end()); };

    Summary x=summarize(Ids{},tokens,from(0),0,100);
    assert(x.rows==137 && x.output==102 && x.open==2 && x.capped==1 && x.switched==1 && !x.mismatched);
    assert(x.rel_p50==10000 && x.rel_p90==10000);
    assert(x.dose==1022);                               // .14/137
    assert(x.switch_energy>54490 && x.switch_energy<54500); // .01/(.01+.16+135*.0001)

    x=summarize(Ids{},tokens,from(151),151,151);        // ages still derive from the reused prefix
    assert(x.rows==51 && x.output==51 && x.open==1 && !x.switched && !x.switch_energy && !x.mismatched);
    x=summarize(Ids{},tokens,from(204),204,204);
    assert(!x.rows && !x.mismatched);

    all[202]={202,0,.01f,0};                            // stale draft on a row outside THINK
    all[160].age=0;                                     // late row that never reached the gate
    all[161].rel=std::nanf("");
    x=summarize(Ids{},tokens,from(0),0,100);
    assert(x.mismatched==3 && x.rows==135);
    assert(throws([&]{ summarize(Ids{},tokens,from(1),0,100); }));
    assert(throws([&]{ summarize(Ids{},tokens,from(101),101,100); }));
}

int main() {
    selection(); gate(); accounting();
    std::puts("NEMO_LOOP selection, one-pass identity, bound and exposure accounting hold");
}
