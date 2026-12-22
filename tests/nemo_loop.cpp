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
    for(Mode m:{Mode::Shadow,Mode::Replay,Mode::Reroute,Mode::Fixed,Mode::Exit,Mode::Memory,Mode::Deep,Mode::Neutral})
        assert(read(label(m))==m);
    assert(read("fixed")==Mode::Fixed);
    for(const char* bad:{"","off","1","Replay","replay "}) assert(throws([&]{ read(bad); }));
    // Shadow claims T1's digest; the others share it with nothing.
    assert(recipe(Mode::Shadow)=="12:12:1:0:0:steer:-1");
    assert(recipe(Mode::Replay)=="12:12:2:post-replay1:0.5:0.02:0.1:steer:-1");
    assert(recipe(Mode::Replay)!=recipe(Mode::Reroute));
    assert(recipe(Mode::Fixed)=="12:12:2:1:0.5:held1:steer:-1"); // neither T1's nor T2's
    assert(recipe(Mode::Memory)=="12:12:2:1:0.5:held1:memory1:steer:-1");
    assert(recipe(Mode::Deep)=="12:12:2:1:0.5:onset2048:steer:-1");
}

// Deep. 6 closes a user block, 7 and 8 delimit a tool result, as a client that
// appends a user block to every result renders them.
static void persistence() {
    const Ids ids{};
    auto second=[](int age) { return age>hold && !shallow(age); };
    assert(!shallow(0) && !shallow(hold) && shallow(hold+1) && shallow(onset) && !shallow(onset+1));
    assert(!second(hold) && !second(onset) && second(onset+1));

    std::vector<int> all;
    auto put=[&](int id,int n=1) { all.insert(all.end(),n,id); };
    auto turn=[&](int thought,int suffix) {               // thought counts the opening ID
        put(7); put(9,300); put(8); put(9,suffix); put(6);
        const int from=int(all.size());
        put(1); put(9,thought-1); put(3); put(4); put(9,20); put(2);
        return from;
    };
    put(9,50); put(6);
    const int brief=turn(onset,40);                       // the last length that stays T1
    const int hard=turn(onset+300,40);
    const int next=turn(500,0);                           // nothing carries over

    // One fold from zero, as prefill after any rewind or donor.
    std::vector<int> ages;
    for(int id:all) ages.push_back(ids.age(ages.empty() ? 0 : ages.back(),id));
    for(int i=0;i<int(all.size());++i)
        assert(second(ages[i])==(i>=hard+onset && i<hard+onset+300));
    assert(ages[brief+onset-1]==onset && ages[next+499]==500);
    // Decode knows the phase before the verified ID; its draft row starts from
    // that ID, right or wrong about the next one.
    for(size_t i=1;i+1<all.size();++i) {
        const int child=ids.age(ages[i-1],all[i]);
        assert(ids.age(child,all[i+1])==ages[i+1]);
        assert(!ids.age(child,3) && !second(ids.age(child,1)));
    }
    // Cut inside the hard thought (STOP, then continue it): same onset.
    int age=0;
    const int cut=hard+onset-1;
    for(int i=0;i<=cut;++i) age=ids.age(age,all[i]);
    assert(age==onset && second(ids.age(age,all[cut+1])));
    // What the client put before the thought does not matter.
    age=0;
    for(int i=hard;i<int(all.size());++i) { age=ids.age(age,all[i]); assert(age==ages[i]); }

    std::vector<Visit> visits;
    for(int a:ages) {
        if(a<=hold) visits.push_back({0,0,0,0});
        else if(second(a)) visits.push_back({a,0,.04f,.02f});
        else visits.push_back({a,capped,0,0});
    }
    const Summary x=summarize(ids,all,visits,0,int(all.size()));
    assert(!x.mismatched && !misplaced(visits));
    assert(x.open==300 && x.capped==2*(onset-hold)+(500-hold) && x.rows==x.open+x.capped);
    visits[hard+onset-1].flags=0;                         // T2 one row early
    visits[hard+onset].flags=capped;                      // T1 one row late
    assert(misplaced(visits)==2);
}

static void turning() {
    const float nan=std::nanf("");
    // p, m, s in the plane: only the part of m across p enters, never further
    // than the part of s across p.
    auto at=[](float px,float py,float mx,float my,float sx,float sy) {
        return turn(px*px+py*py,mx*mx+my*my,px*mx+py*my,sx*sx+sy*sy,px*sx+py*sy);
    };
    Turn x=at(2,0,3,4,0,1);                              // shortened: 4 across, 1 allowed
    assert(x.share==.25f && x.along==1.5f && x.norm==5.f);
    x=at(2,0,3,4,5,1); // tan(effort angle) = 1/7, not 1/2
    assert(std::fabs(x.share*4.f/2.f-1.f/7.f)<1e-6f);
    assert(std::fabs(x.norm-(4.f+4.f/49.f))<1e-6f);
    x=at(2,0,3,4,-1,1); // a shrinking base must not increase the step
    assert(x.share==.25f && x.norm==5.f);
    x=at(2,0,-3,.5f,0,1);                                // smaller than the effort step: taken whole
    assert(x.share==1.f && x.along==-1.5f && x.norm==4.25f);
    x=at(2,0,0,-1,0,1);                                  // the same size is not a cut
    assert(x.share==1.f && x.norm==5.f);
    // Nothing recalled, a readout along p, or no effort step yet: the first input.
    for(Turn same:{at(2,0,0,0,0,1),at(2,0,7,0,0,1),at(2,0,3,4,0,0),at(2,0,3,4,1,0)})
        assert(same.share==0.f && same.norm==4.f);
    for(Turn none:{turn(0,1,0,1,0),turn(nan,1,0,1,0),turn(4,nan,0,1,0),turn(4,1,0,nan,0)}) assert(none.share==0.f);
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

static void exits() {
    const float nan=std::nanf(""), inf=std::numeric_limits<float>::infinity();
    auto parse=[](const char* s) { return read_exit(Mode::Exit,s); };
    // Parameters belong to exit alone, and exit has no silent default.
    read_exit(Mode::Off,nullptr);
    assert(throws([&]{ parse(nullptr); }) && throws([]{ read_exit(Mode::Fixed,"zero"); }) &&
           throws([]{ read_exit(Mode::Off,"live"); }));
    for(const char* bad:{"","Zero","live ","1","0,0,0,0,0,0,0","0,0,0,0,0,0,0,0,","0,0,0,0,0,0,0,0,0",
                         "0,0,0,nan,0,0,0,0","0,0,0,inf,0,0,0,0","0,0,0, 1,0,0,0,0","0,0,0,,0,0,0,0","0,0,0,1e99,0,0,0,0"})
        assert(throws([&]{ parse(bad); }));
    assert(throws([&]{ parse(("0,0,0,0,0,0,0,"+std::string(spec_limit,'0')).c_str()); }));
    const Exit live=parse("live"), mixed=parse("1,-1,0.5,0,0,0,2.5e-1,-3");
    assert(mixed.held[0]==1 && mixed.held[1]==-1 && mixed.held[2]==.5f && mixed.route[2]==.25f && mixed.route[3]==-3);

    // The corners claim the digests of the treatments they must reproduce.
    assert(recipe(Mode::Exit,parse("zero"))==recipe(Mode::Shadow));
    assert(recipe(Mode::Exit,parse("0,-0,0,0,0,0,0,0"))==recipe(Mode::Shadow));
    assert(recipe(Mode::Exit,parse("1,0,0,0,0,0,0,0"))==recipe(Mode::Fixed));
    assert(recipe(Mode::Exit,parse("1,0,0,0,1,0,0,0"))=="12:12:2:1:0.5:steer:-1");
    assert(recipe(Mode::Exit,live)==recipe(Mode::Exit,parse("0,1,0,0,0,0,0,1")));
    assert(recipe(Mode::Exit,live)=="12:12:2:exit1:00000000:3f800000:00000000:00000000"
                                    ":00000000:00000000:00000000:3f800000:steer:-1");
    assert(recipe(Mode::Exit,live)!=recipe(Mode::Exit,parse("0,1,0,0,0,0,0,1.0000001")));

    // Signals abstain at exactly zero and stay in [0,1].
    assert(familiar(0,4)==1.f && familiar(1,4)==.75f && familiar(4,4)==0.f && familiar(9,4)==0.f);
    assert(familiar(0,0)==0.f && familiar(1,0)==0.f && familiar(nan,4)==0.f);
    assert(decisive(0,0)==0.f && decisive(0,1)==0.f && decisive(-1,2)==0.f && decisive(nan,1)==0.f && decisive(1,nan)==0.f);
    assert(decisive(1,0)==1.f && decisive(1,3)==.25f && decisive(1e-6f,1)<1.1e-6f && decisive(inf,1)==0.f);

    const Exit zero;
    for(int i=0;i<=10;++i) for(int j=0;j<=10;++j) {
        const float f=i*.1f, d=j*.1f;
        assert(opening(zero.held,f,d)==0.f && opening(zero.route,f,d)==0.f);
        const float h=opening(live.held,f,d), r=opening(live.route,f,d);
        assert(h>=0 && h<=gain && r<=h+1e-6f);          // routing never leads activation
        assert(i || (h==0.f && r==0.f));                 // new ground: exactly T1
        assert(j || r==0.f);                             // a tie: no jump
        assert(std::fabs(opening(mixed.route,f,d))<=gain);
    }
    const Exit t2=parse("1,0,0,0,1,0,0,0");
    assert(opening(t2.held,.3f,.7f)==gain && opening(t2.route,.3f,.7f)==gain);
    const float big[4]={-9,0,0,0}, bad[4]={nan,0,0,0};
    assert(opening(big,1,1)==-gain && opening(bad,1,1)==0.f);

    // Shipped T2 and Fixed in their own arithmetic; the split form elsewhere.
    const float a=.1f, h=.7f, b=-1.3f;
    assert(correction(a,h,b,0,0)==0.f);
    assert(correction(a,h,b,gain,gain)==gain*(b-a));
    assert(correction(a,h,b,gain,0)==gain*(h-a));
    assert(std::fabs(correction(a,h,b,.25f,.5f)-(.25f*(h-a)+.5f*(b-h)))<1e-6f);

    std::vector<Visit> visits(12,Visit{0,0,0,0});
    std::vector<Signal> signals(12,Signal{.9f,.9f,.5f,.5f});   // must be ignored at age 0
    for(int i=2;i<12;++i) {
        visits[i]={70+i,0,.1f,.05f};
        signals[i]={i<8 ? .25f : .75f,.5f,-.25f,.125f,.0036f,.0064f};
    }
    const ExitSummary e=summarize_exit(visits,signals,100,104);  // rows 104.. were sampled
    assert(e.activation_rms==60000 && e.routing_rms==80000 && e.total_rms==100000);
    assert(e.familiar_p10==250000 && e.familiar_p50==250000 && e.familiar_p90==750000);
    assert(e.familiar_head==250000 && e.familiar_tail==750000);
    assert(e.decisive_p10==500000 && e.decisive_p50==500000 && e.held==250000 && e.route==125000);
    const ExitSummary none=summarize_exit(visits,signals,100,200); // nothing sampled yet
    assert(none.familiar_p50==250000 && !none.familiar_head && !none.familiar_tail);
    assert(!summarize_exit({},{},5,5).held);
    signals.pop_back();
    assert(throws([&]{ summarize_exit(visits,signals,100,104); }));
}

static void witness() {
    const Exit exit=read_exit(Mode::Exit,"witness");
    assert(exit.witness && !read_exit(Mode::Exit,"live").witness);
    assert(throws([]{ read_exit(Mode::Exit,"witness "); }));
    // Starts from T2's gains but never claims T2's digest.
    assert(opening(exit.held,.6f,.2f)==gain && opening(exit.route,.6f,.2f)==gain);
    assert(recipe(Mode::Exit,exit)=="12:12:2:1:0.5:witness1:steer:-1");

    // The step replaces expert 9 by 10. Everything familiar, decisive and hence
    // any eight weights can see is fixed from here on; only the finished block
    // differs, and it must be able to decide both ways.
    constexpr int picks=10, experts=12;
    const int first[picks]={0,1,2,3,4,5,6,7,8,9}, second[picks]={10,8,7,6,5,4,3,2,1,0};
    float probe[experts], block[experts], bias[experts]={};
    for(int i=0;i<experts;++i) probe[i]=block[i]=3;
    probe[9]=0; probe[10]=1; block[9]=0;
    auto trust=[&](float newcomer) {
        block[10]=newcomer;
        return corroborated(first,second,picks,probe,block,bias);
    };
    assert(trust(-1)==0.f && trust(0)==0.f);              // prefers the old expert, or neither
    assert(trust(1)==1.f && trust(2)==1.f);               // at least as sure as the probe
    const float some=trust(.5f);
    assert(some>.52f && some<.54f);                       // (s(.5)-s(0))/(s(1)-s(0))
    float last=0;
    for(int i=-20;i<=20;++i) { const float t=trust(i*.1f); assert(t>=last && t<=1.f); last=t; }
    assert(trust(std::nanf(""))==0.f);
    bias[9]=.2f;                                          // the router ranks with its bias
    assert(trust(.5f)==0.f && trust(2)==1.f);
    bias[9]=0;
    block[10]=-9;                                         // no change, only another order: T2
    const int same[picks]={9,8,7,6,5,4,3,2,1,0};
    assert(corroborated(first,same,picks,probe,block,bias)==1.f);
    // Two changes are judged together, in either order.
    const int two[picks]={11,10,0,1,2,3,4,5,6,7}, swapped[picks]={10,11,7,6,5,4,3,2,1,0};
    probe[8]=0; probe[11]=1; block[8]=0; block[10]=2; block[11]=-1;
    const float pair=corroborated(first,two,picks,probe,block,bias);
    assert(pair>.32f && pair<.33f && std::fabs(pair-corroborated(first,swapped,picks,probe,block,bias))<1e-5f);

    // Full trust is T2's own expression, none is Fixed's, bit for bit.
    const float a=.1f, h=.7f, b=-1.3f;
    auto apply=[&](float t,float dose,int flags) {
        float gains[2]={gain,gain};
        Visit v{200,switched|capped,.1f,.05f};
        Signal s{.6f,.2f,gain,gain,.0036f,.0064f};        // orthogonal parts, .06 and .08
        admit(t,gains,v,s);
        assert(gains[0]==gain && gains[1]==t*gain && s.route==gains[1] && s.decisive==t && s.familiar==.6f);
        assert(v.age==200 && v.rel==.1f && v.flags==flags && std::fabs(v.dose-dose)<1e-6f);
        return correction(a,h,b,gains[0],gains[1]);
    };
    assert(apply(1,.05f,switched)==gain*(b-a));
    assert(apply(0,.03f,switched|capped)==gain*(h-a));
    apply(.5f,.0360555f,switched|capped);                 // |.5*.06 , .25*.08|
}

static void neutrality() {
    assert(recipe(Mode::Neutral)=="12:12:2:1:0.5:neutral1:steer:-1");
    // One expert row d, written to three lanes of different strength, against an
    // effort vector over all lanes. Same arithmetic as neutral_response.
    constexpr int n=4;
    using Wide=std::vector<float>;
    const Wide s{1,-2,.5f,0, 0,1,1,-1, 2,0,-.5f,1};
    const float lane[3]={.5f,1.f,1.5f};
    auto dot=[](const Wide& a,const Wide& b) { float x=0; for(size_t i=0;i<a.size();++i) x+=a[i]*b[i]; return x; };
    auto expand=[&](const Wide& d) { Wide u; for(float k:lane) for(float x:d) u.push_back(k*x); return u; };
    auto dose=[&](const Wide& u) { return redosed(dot(u,s),dot(s,s)); };
    auto write=[&](const Wide& u) { Wide out; const float c=dose(u); for(int i=0;i<3*n;++i) out.push_back(neutral(u[i],c,s[i])); return out; };

    for(const Wide& d:{Wide{1,2,-1,.5f},Wide{-3,.25f,0,1},Wide{0,0,0,2}}) {
        const Wide u=expand(d), kept=write(u);
        assert(std::fabs(dose(u))>.01f && std::fabs(dose(kept))<1e-6f); // T1's dose, whatever the experts did
        assert(dot(kept,kept)<dot(u,u));                  // only ever removes
        // Anything across the effort vector is untouched.
        Wide q{3,1,-2,1, 1,0,2,1, -1,2,0,1};
        const float c=dose(q);
        for(int i=0;i<3*n;++i) q[i]-=c*s[i];
        assert(std::fabs(dot(kept,q)-dot(u,q))<1e-4f);
    }
    // No component along s: shipped T2's write, bit for bit. No vector: likewise.
    const Wide across=expand({0,1,0,0});                  // the lanes cancel
    assert(dose(across)==0.f && write(across)==across);
    assert(neutral(.3f,redosed(0,7),5)==.3f && redosed(3,0)==0.f);

    // A pure change of dose is all that can be removed, and has a unit.
    Wide less=s;
    for(float& x:less) x*=-.25f;
    assert(dose(less)==-.25f);
    for(float x:write(less)) assert(x==0.f);

    // The ten counters: share, size and energy of the dose T2 takes back.
    const Visit back=taken(100,-.25f), more=taken(101,.125f);
    assert(back.age==100 && back.flags==switched && back.rel==.25f && back.dose==.25f);
    assert(more.flags==0 && more.rel==.125f && more.dose==0.f);
    std::vector<int> tokens{1};
    std::vector<Visit> visits(64,Visit{0,0,0,0});
    while(tokens.size()<68) tokens.push_back(9);
    for(int age=65;age<=68;++age) visits.push_back(taken(age,age<68 ? -.25f : .25f));
    const Summary x=summarize(Ids{},tokens,visits,0,68);
    assert(!x.mismatched && x.rows==4 && x.open==3 && x.switched==3 && !x.capped);
    assert(x.rel_p50==250000 && x.dose==187500 && x.switch_energy==750000);
}

int main() {
    neutrality();
    selection(); persistence(); turning(); gate(); accounting(); exits(); witness();
    std::puts("NEMO_LOOP selection, one-pass identity, bound, exit corners and exposure accounting hold");
}
