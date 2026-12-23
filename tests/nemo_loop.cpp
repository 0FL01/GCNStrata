// Block-12 second visit: selection, gate and committed-row accounting.
#include "../src/nemo/loop.hpp"
#include "../src/nemo/proposal.hpp"
#include "../src/nemo/firm.hpp"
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
    Work work(const Work& parent,int age,int id) const { return attend(parent,age,id,3,4); }
};
template<class F> static bool throws(F f) {
    try { f(); } catch(const std::runtime_error&) { return true; }
    return false;
}

static void selection() {
    assert(read(nullptr)==Mode::Off);
    for(Mode m:{Mode::Shadow,Mode::Replay,Mode::Reroute,Mode::Fixed,Mode::Exit,Mode::Memory,Mode::Deep,Mode::Steady,
                Mode::Reread,Mode::Ready,Mode::ReadyShadow,Mode::Circuit,Mode::Ground,
                Mode::Finish,Mode::Outset,Mode::Adrift,Mode::Returns,Mode::Renew,
                Mode::Retrace,Mode::Firm,Mode::Broad,Mode::Asked,Mode::Hindsight})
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

static void steadiness() {
    assert(recipe(Mode::Steady)=="12:12:1:0:0:steady1:64:steer:-1");
    const Effort usual{50,100};                           // mean .5
    auto dose=[&](float level) { return steady({level*hold+7,164},{7,100},usual); };
    assert(dose(.5f)==1.f && dose(.25f)==1.25f && dose(.75f)==.75f); // towards max effort: more shift
    assert(dose(1.5f)==0.f && dose(9)==0.f && dose(-.5f)==2.f && dose(-9)==2.f);
    assert(steady({9,64},{0,0},{})==1.f && steady({900,127},{0,63},{0,63})==1.f); // nothing to compare with
    assert(consecutive(0,0) && consecutive(4,5) && !consecutive(0,1) && !consecutive(5,0) && !consecutive(1,1));

    // A long prefix must not create spurious drift by cancellation.
    for(float x:{.3f,3.3f,30.3f,130.3f}) {
        Effort old;
        for(int i=0;i<490000;++i) { old.sum+=x; ++old.count; }
        Effort now=old;
        for(int i=0;i<hold;++i) { now.sum+=x; ++now.count; }
        assert(steady(now,old,old)==1.f);
    }

    // Tiles as Stage::adapt cuts them. x stands for effort_read.
    std::vector<int> ids;
    std::vector<float> x;
    auto put=[&](int id,float v,int n=1) { while(n--) { ids.push_back(id); x.push_back(v); } };
    auto think=[&](float v,int n) { const int from=int(ids.size()); put(1,v); put(9,v,n-1); put(3,99); return from; };
    struct Trace { std::vector<Effort> rows; std::vector<Visit> visits; };
    auto walk=[&](Trace& out,int from,int tile) {
        const Ids control{};
        const int n=int(ids.size());
        out.rows.resize(n); out.visits.resize(n);
        int age=0;
        for(int i=0;i<from;++i) age=control.age(age,ids[i]);
        for(int lo=from;lo<n;lo+=tile) for(int t=lo, hi=std::min(lo+tile,n);t<hi;) {
            age=control.age(age,ids[t]);
            const int start=age;
            int end=t+1;
            for(;end<hi;++end) {
                const int next=control.age(age,ids[end]);
                if((next>hold)!=(start>hold) || !consecutive(age,next)) break;
                age=next;
            }
            std::vector<float> values(x.begin()+t,x.begin()+end);
            std::fill(out.visits.begin()+t,out.visits.begin()+end,Visit{0,0,0,0});
            follow(start,t,end-t,values.data(),out.rows.data(),out.visits.data());
            t=end;
        }
    };
    auto same=[](const Trace& a,const Trace& b) {
        return a.rows.size()==b.rows.size() &&
               !std::memcmp(a.rows.data(),b.rows.data(),a.rows.size()*sizeof(Effort)) &&
               !std::memcmp(a.visits.data(),b.visits.data(),a.visits.size()*sizeof(Visit));
    };

    put(9,99,70);                                         // outside THINK x must not matter
    const int first=think(.5f,400);  put(9,-99,30);
    const int harder=think(.25f,300); put(9,99,5);
    // usual is now 275/700. A thought may change on the way.
    const int mixed=int(ids.size());
    put(1,275.f/700); put(9,275.f/700,199); put(9,-4,100); put(9,8,100); put(3,0);
    Trace whole;
    walk(whole,0,256);
    auto at=[&](int from,int age) { return whole.visits[from+age-1]; };
    for(int age=65;age<=400;++age) assert(at(first,age).dose==1.f && !at(first,age).rel && !at(first,age).flags);
    for(int age=65;age<=300;++age) assert(at(harder,age).dose==1.25f && at(harder,age).flags==switched);
    assert(!at(harder,64).age && at(harder,65).age==65);
    assert(std::fabs(at(mixed,200).dose-1)<1e-4f && at(mixed,205).dose>1.f);
    assert(at(mixed,264).dose==2.f && at(mixed,264).flags==(switched|capped));
    assert(at(mixed,364).dose==0.f && at(mixed,364).flags==capped);
    const Summary all=summarize(Ids{},ids,whole.visits,0,int(ids.size()));
    assert(!all.mismatched && all.rows==336+236+336);

    // Uneven values: the same bits from any partition, after a cut anywhere on
    // a restored prefix, and with a wrong draft written ahead of every token.
    for(size_t i=0;i<x.size();++i) x[i]=.3f+.17f*float(int(i*7919%101)-50)/50;
    walk(whole,0,256);
    for(int tile:{1,7,64,100}) { Trace t; walk(t,0,tile); assert(same(whole,t)); }
    for(int cut:{1,first+64,first+65,harder,harder+100,mixed+1}) {
        Trace t=whole;
        std::fill(t.rows.begin()+cut,t.rows.end(),Effort{1e9f,5});
        walk(t,cut,64);
        assert(same(whole,t));
    }
    Trace drafted;
    drafted.rows.resize(ids.size()); drafted.visits.resize(ids.size());
    const Ids control{};
    for(int i=0,age=0;i<int(ids.size());++i) {
        age=control.age(age,ids[i]);
        float v=x[i], wrong=-3;
        drafted.visits[i]={0,0,0,0};
        follow(age,i,1,&v,drafted.rows.data(),drafted.visits.data());
        if(i+1<int(ids.size())) follow(control.age(age,9),i+1,1,&wrong,drafted.rows.data(),drafted.visits.data());
    }
    assert(same(whole,drafted));
}

static void rereading() {
    assert(recipe(Mode::Reread)=="12:12:2:1:0.5:reread1:14,19:64:0.5:steer:-1");
    struct Acts { int age(int parent,int id) const { return acting(parent,id,1,3,4); } };
    const Acts ids{};
    assert(ids.age(-3,1)==1 && !ids.age(5,2) && !ids.age(-5,2) && !ids.age(0,3) && !ids.age(0,4));
    assert(!deciding(0) && deciding(1) && deciding(hold) && !deciding(hold+1) && deciding(-1) && deciding(-hold) && !deciding(-hold-1));

    // 7 and 8 delimit a tool result, 6 closes a user block.
    std::vector<int> all;
    auto put=[&](int id,int n=1) { all.insert(all.end(),n,id); return int(all.size()); };
    const int first=put(6)+50;
    put(9,50); put(1);
    const int done=put(9,99);                             // a thought of 100 IDs
    put(3); put(9,5); put(4); put(9,80); put(2);          // text, then a call
    put(7); put(9,300); put(8); put(9,30);
    const int brief=put(6);
    put(1);
    const int call=put(9,19);                             // ends in a call, never closed
    put(4); put(9,3); put(2); put(6);
    const int n=int(all.size());

    std::vector<int> ages;
    int plain=0, open=0;
    for(int i=0;i<n;++i) {
        ages.push_back(ids.age(i ? ages.back() : 0,all[i]));
        plain=Ids{}.age(plain,all[i]);
        assert((ages[i]>0 ? ages[i] : 0)==plain);         // T2 sees the ages it always saw
    }
    assert(ages[first]==1 && ages[done-1]==100 && ages[done]==-1 && ages[done+6]==-7);
    assert(ages[done+86]==-87 && !ages[done+87] && ages[brief]==1 && ages[call]==-1 && ages[call+3]==-4 && !ages[call+4]);

    // mark_rows over the segments Stage::mark launches.
    struct Trace { std::vector<int> known; std::vector<Visit> visits; };
    auto mark=[&](Trace& out,int pos,const int* tokens,int count,int age) {
        int covered=0;
        for(const Segment& x:segments(ids,tokens,count,age)) {
            assert(x.at==covered && x.count>0);
            covered+=x.count;
            const int at=pos+x.at, before=at ? out.known[at-1] : 0;
            for(int i=0;i<x.count;++i) {
                out.known[at+i]=tally(before,x.age,i);
                out.visits[at+i]=deciding(x.age) ? Visit{row_age(x.age,i),capped,0,0} : Visit{0,0,0,0};
            }
        }
        assert(covered==count);
    };
    auto blank=[&] { return Trace{std::vector<int>(n+1,-7),std::vector<Visit>(n+1,Visit{9,9,9,9})}; };
    auto walk=[&](Trace& out,int from,int tile) {
        for(int i=from;i<n;i+=tile) mark(out,i,all.data()+i,std::min(tile,n-i),i ? ages[i-1] : 0);
    };
    auto same=[&](const Trace& a,const Trace& b) {
        return !std::memcmp(a.known.data(),b.known.data(),n*sizeof(int)) &&
               !std::memcmp(a.visits.data(),b.visits.data(),n*sizeof(Visit));
    };
    Trace whole=blank();
    walk(whole,0,n);
    for(int i=0;i<n;++i) {
        open+=ages[i]<=0;
        assert(whole.known[i]==open && withheld(whole.known.data(),i)==(ages[i]>0));
        assert(whole.visits[i].age==(deciding(ages[i]) ? ages[i] : 0));
    }
    // The same from any partition, after a cut anywhere, and with a wrong draft
    // (another thought, or its end) written ahead of every token.
    for(int tile:{1,7,64,256}) { Trace t=blank(); walk(t,0,tile); assert(same(whole,t)); }
    for(int cut:{1,first+3,first+64,done,done+64,brief,call+1}) {
        Trace t=whole;
        std::fill(t.known.begin()+cut,t.known.end(),-7);
        walk(t,cut,64);
        assert(same(whole,t));
    }
    for(int wrong:{1,3}) {
        Trace t=blank();
        for(int i=0;i<n;++i) {
            mark(t,i,&all[i],1,i ? ages[i-1] : 0);
            mark(t,i+1,&wrong,1,ages[i]);
        }
        assert(same(whole,t));
    }

    whole.visits.resize(n);
    auto report=[&](int prompt) { return summarize_reread(ids,all,whole.visits,0,prompt); };
    Summary x=report(call);
    assert(x.rows==64+64+20+4 && x.capped==64+4 && x.output==4 && !x.open && !x.mismatched && !x.rel_p50);
    whole.visits[first+3]={4,1500<<2,.2f,.1f};            // mostly thoughts
    whole.visits[done]={-1,500<<2,.4f,.2f};
    x=report(n);
    assert(x.rows==152 && x.open==2 && x.switched==1 && x.capped==68 && !x.output && !x.mismatched);
    assert(x.rel_p50==200000 && x.dose==150000 && x.switch_energy==488281);
    whole.visits[done-1].age=100;                         // late THINK is T2's
    whole.visits[brief].flags=(reads+1)<<2;
    assert(report(n).mismatched==2);
    assert(throws([&]{ report(n+1); }));
}

static void readiness() {
    using namespace nemo::proposal;
    // Neither changes the target, so both claim shipped T2's digest.
    assert(recipe(Mode::Ready)=="12:12:2:1:0.5:steer:-1" && recipe(Mode::ReadyShadow)==recipe(Mode::Ready));
    assert(proposes(Mode::Ready) && proposes(Mode::ReadyShadow) && !proposes(Mode::Off) && !proposes(Mode::Shadow));
    const Controls c{1,3,4,5};                            // [ARGS] is 5, EOS 2, 9 and up are text
    assert(stays(9,c) && stays(5,c) && !stays(1,c) && !stays(2,c) && !stays(3,c) && !stays(4,c));
    assert(reseed(7,1)!=7 && reseed(7,1)!=reseed(7,2) && reseed(7,1)!=reseed(8,1) && reseed(7,1)==reseed(7,1));

    // A branch that follows script; the draw differs from the first choice at odd.
    auto run=[&](std::vector<int> script,int odd=-1) {
        std::vector<int> fed;
        const Opening o=rehearse(c,42,[&](int id,uint64_t seed) {
            const int i=int(fed.size());
            assert(seed==reseed(42,2+i));
            fed.push_back(id);
            const int next=i<int(script.size()) ? script[i] : 20;
            return Choice{next,i==odd ? next+1 : next};
        });
        // It starts by ending the thought and feeds back its own choices.
        assert(o.rows==int(fed.size()) && o.rows<=window && fed[0]==c.close);
        for(size_t i=1;i<fed.size();++i) assert(fed[i]==o.ids[i-1]);
        return o;
    };
    Opening o=run({4,30,5,31});
    assert(o.supported && o.size==window && o.rows==window && o.ids[0]==4 && o.ids[3]==31);
    o=run({4,30,5,2});
    assert(o.supported && o.size==4 && o.rows==4);        // a whole call inside the window
    o=run({40,41,4,30,5});
    assert(o.supported);                                  // text before the call must agree too
    for(int odd:{0,1,4,window-1}) {
        o=run({4,30,5,31},odd);
        assert(!o.supported && o.size==odd && o.rows==odd+1);
    }
    assert(!run({40,41,42}).supported);                   // no call in sight
    assert(!run({4,30,2}).supported); // no arguments marker
    assert(!run({4,5,2}).supported); // no name
    assert(!run({40,2}).supported);                       // a final answer
    assert(!run({1}).supported && !run({3}).supported);   // more thinking

    const Opening call=run({4,30,5,2}), vague=run({4,30,5,2},1);
    int asked=0, passes=0;
    auto choose=[&](Audit& a,int id,bool inside,bool act,int other,const Opening& opening) {
        return decide(id,inside,act,c,a,[&] { ++asked; return other; },[&] { ++passes; return opening; });
    };
    Audit a;
    assert(choose(a,9,false,true,3,call)==9 && !asked);   // actions are never touched
    for(int id:{1,2,3,4}) assert(choose(a,id,true,true,3,call)==id);
    assert(!asked && a.draws==4 && !a.proposals);         // nor is a stock end of the thought
    assert(choose(a,9,true,true,10,call)==9 && asked==1 && !passes);
    assert(choose(a,9,true,true,3,vague)==9 && passes==1 && a.proposals==1 && !a.supported && a.rows==2);
    assert(choose(a,9,true,true,3,call)==3 && a.supported==1 && a.accepted==1 && !a.after);
    // The action itself is a fresh stock draw; the audit only compares it.
    for(int id:{4,30,5}) assert(choose(a,id,false,true,3,call)==id);
    assert(!a.compared);
    choose(a,33,false,true,3,call);
    assert(a.compared==1 && a.same_tool==1 && !a.same_action && passes==2);

    // Shadow never changes an ID, keeps the first opening and counts what followed.
    Audit s;
    const Opening later=run({4,31,5,2});
    assert(choose(s,9,true,false,3,call)==9);
    assert(choose(s,9,true,false,3,later)==9 && choose(s,9,true,false,9,later)==9);
    assert(s.proposals==2 && s.supported==2 && !s.accepted && s.after==3);
    for(int id:{3,4,30,5,2}) choose(s,id,id==3,false,9,later);
    assert(s.compared==1 && s.same_tool==1 && s.same_action==1 && s.after==3);
    choose(s,9,true,false,3,call);                        // the next thought starts over
    choose(s,4,true,false,9,call);                        // a call that ends it directly
    choose(s,31,false,false,9,call);
    assert(s.after==4 && s.compared==2 && s.same_tool==1 && s.same_action==1);
    choose(s,9,true,false,3,call);
    choose(s,2,true,false,9,call);                        // ended without any action
    choose(s,4,false,false,9,call);
    assert(s.compared==2 && !s.held.supported && s.at==-1);

    // The law: a closing chance p becomes p+(1-p)*p*s, and one stock close is
    // expected per thought, so proposals average at most 1-p. The slack is about
    // seven standard deviations. Seeded, not timed.
    auto lengths=[&](double p,double agree) {
        auto uniform=[](uint64_t x) { return double(reseed(x,0)>>11)*0x1.0p-53; };
        Audit law;
        const int n=20000;
        uint64_t seed=1;
        for(int i=0;i<n;++i) for(int id=9;id!=3;) {
            seed+=2;
            id=decide(uniform(seed)<p ? 3 : 9,true,true,c,law,
                [&] { return uniform(reseed(seed,1))<p ? 3 : 9; },
                [&] { return uniform(reseed(seed,2))<agree ? call : vague; });
            if(id==3) { law.held={}; law.at=-1; }
        }
        assert(law.proposals<1.05*n);
        return double(law.draws)/n;
    };
    for(double agree:{0.,.5,1.}) {
        const double p=.02, expected=1/(p+(1-p)*p*agree);
        assert(std::fabs(lengths(p,agree)/expected-1)<.04);
    }
}

static void hazards() {
    using namespace nemo::proposal;
    assert(half(0x3c00)==1.f && half(0xc000)==-2.f && half(0x0001)==0x1p-24f && half(0x7bff)==65504.f && half(0)==0.f);
    const Controls c{1,3,4,5};
    Tape tape;
    int pos=0;
    bool forced=false;
    auto feed=[&](int id,double p,bool exact=true) {
        tape.row(pos++,id,c,[&](bool needed) { forced|=needed; return Chance{p,exact}; });
    };
    feed(9,.7); feed(3,.7);                               // outside THINK nothing is asked
    assert(!forced && tape.done.empty());
    feed(1,.7);                                           // position 2 opens
    feed(9,0,false); feed(9,.25,false); feed(5,.5);
    assert(!forced && tape.done.empty());
    feed(3,.9);
    assert(forced && tape.done.size()==1);
    const Thought t=tape.done[0];
    assert(t.from==2 && t.rows==3 && t.exact==1 && t.hazard==.75 && t.loose==.25 && t.last==.9);
    assert(t.closed==.625 && t.saved==.875);              // 0 + .25 + (.25+.75*.5)
    for(int cut:t.cuts) assert(cut==4 || cut==5);         // never where p was 0
    feed(9,.7); feed(1,.7); feed(9,.1); feed(1,.2);       // reopening ends one and starts another
    feed(4,.3);                                           // a call without [/THINK]
    assert(tape.done.size()==3 && tape.done[1].rows==1 && tape.done[2].rows==0 && tape.done[2].last==.3);
    assert(!tape.done[2].saved && !tape.open);

    // No chance until the end means no saving, however long the thought.
    feed(1,0);
    for(int i=0;i<50000;++i) feed(9,0,false);
    feed(3,1);
    assert(tape.done.back().rows==50000 && !tape.done.back().saved && !tape.done.back().hazard);

    // Cuts follow the closing law: .25 against .75*.5 above.
    long early=0, all=0;
    for(int i=0;i<4000;++i) {
        Thought x;
        x.go_on(3*i+1,{.25,true});
        x.go_on(3*i+2,{.5,true});
        for(int cut:x.cuts) { early+=cut==3*i+1; ++all; }
    }
    assert(std::fabs(double(early)/all-.4)<.02);
    // A constant support s saves between s and all of the ceiling.
    for(double s:{.1,.5,.9}) {
        Thought full, part;
        for(int i=0;i<300;++i) {
            const double p=i%7 ? 0 : .03;
            full.go_on(i,{p,true});
            part.go_on(i,{p*s,true});
        }
        assert(part.saved>=s*full.saved && part.saved<=full.saved);
    }
}

static void circuits() {
    assert(recipe(Mode::Circuit)=="12:12:2:1:0.5:circuit1:14-18:steer:-1" && !proposes(Mode::Circuit));
    assert(!circling(13) && circling(14) && circling(18) && !circling(19));
    using V=std::vector<double>;
    auto dot=[](const V& x,const V& y) {
        double sum=0;
        for(size_t i=0;i<x.size();++i) sum+=x[i]*y[i];
        return sum;
    };
    auto at=[&](const V& a,const V& b,const V& c) {
        return innovation(dot(a,a),dot(a,b),dot(b,b),dot(a,c),dot(b,c),dot(c,c));
    };
    const V a{8,0,0}, b{1,2,0};
    // Nothing new: the same step again, more or less of it, a second retain of
    // everything present, or no second step at all. Exactly one pass.
    for(const V& c:{V{1,2,0},V{-.5,-1,0},V{-.9,-.2,0},V{0,0,0}}) assert(at(a,b,c).share==0.f);
    Step x=at(a,b,{1,2,1});                              // a repeat plus something new
    assert(x.share==1.f && std::fabs(x.first-1)<1e-6 && std::fabs(x.before)<1e-6 && std::fabs(x.fresh-1)<1e-6);
    x=at(a,b,{-.8,0,1});                                 // retain plus something new
    assert(x.share==1.f && std::fabs(x.before+.1)<1e-6 && std::fabs(x.first)<1e-6 && std::fabs(x.fresh-1)<1e-6);
    x=at(a,b,{0,0,10});                                  // never longer than the first step
    assert(std::fabs(x.share*10-std::sqrt(5.))<1e-5);
    x=at({2,4,0},b,{1,2,1});                             // first step along the residual
    assert(x.share==1.f && x.before==0.f && x.first==1.f && x.fresh==1.f);
    assert(at(a,{0,0,0},{0,0,1}).share==0.f);            // no first step to compare with
    const float nan=std::nanf("");
    assert(innovation(1,0,1,nan,0,1).share==0.f && innovation(1,0,nan,0,0,1).share==0.f);

    // Orthogonal to what came in and to the first step, and bounded by the latter.
    uint64_t seed=0;
    auto draw=[&] { return nemo::proposal::uniform(nemo::proposal::reseed(7,++seed))-.5; };
    for(int i=0;i<2000;++i) {
        V p(16), q(16), r(16), written(16);
        for(int j=0;j<16;++j) { p[j]=20*draw(); q[j]=draw(); r[j]=(i%5)*draw()+.7*q[j]-.05*p[j]; }
        const Step s=at(p,q,r);
        for(int j=0;j<16;++j) written[j]=s.share*(r[j]-s.before*p[j]-s.first*q[j]);
        const double size=std::sqrt(dot(q,q));
        assert(std::sqrt(dot(written,written))<=size*(1+1e-4));
        assert(std::fabs(dot(written,q))<1e-3*size*size);
        assert(std::fabs(dot(written,p))<1e-3*size*std::sqrt(dot(p,p)));
        assert((i%5==0)==(s.share==0.f));
    }

    // Records start with the opening ID.
    const std::vector<int> tokens{9,1,9,9,3,9};
    std::vector<Visit> visits(tokens.size(),Visit{0,0,0,0});
    for(int i=1;i<4;++i) visits[i]={i,switched,.5f,.25f};
    const Summary sum=summarize(Ids{},tokens,visits,0,int(tokens.size()),0);
    assert(sum.rows==3 && sum.open==3 && sum.switched==3 && !sum.mismatched && sum.dose==250000);
    assert(summarize(Ids{},tokens,visits,0,int(tokens.size())).mismatched==3);
}

static void grounding() {
    assert(recipe(Mode::Ground)=="12:12:2:1:0.5:ground1:14,19:0.5:steer:-1" && !proposes(Mode::Ground));
    // Half evidence or more: nothing, exactly. Below that: exactly back to half.
    assert(restored(0)==0.f && restored(reads/2)==0.f && restored(reads/2+1)>0.f && restored(reads)==gain);
    float last=0;
    for(int c=0;c<=reads;++c) {
        const float w=restored(c);
        const double own=double(c)/reads;
        assert(w>=last && w<=gain && w-last<.001f);       // no jump where it opens
        if(w>0) assert(std::fabs((1-own)+w*own-.5)<1e-6);
        last=w;
    }

    const Ids ids{};
    std::vector<int> all(51,9);
    auto put=[&](int id,int n=1) { all.insert(all.end(),n,id); return int(all.size()); };
    const int first=int(all.size());
    put(1); const int done=put(9,299);                    // longer than Reread's 64 and a tile
    put(3); put(4); put(9,80); put(2); put(7); put(9,300);
    const int brief=put(8);
    put(1); put(9,19); put(1); put(9,5); put(4); put(9,3); put(2); // reopened once
    const int n=int(all.size());
    std::vector<int> ages;
    int own=0;
    for(int id:all) { ages.push_back(ids.age(ages.empty() ? 0 : ages.back(),id)); own+=ages.back()>0; }
    assert(own==300+20+6 && ages[done-1]==300 && !ages[done]);

    // mark_rows and the runs, over the segments Stage::mark launches.
    struct Trace { std::vector<int> known, asked; std::vector<Visit> visits; };
    auto mark=[&](Trace& out,int pos,const int* tokens,int count,int age) {
        int covered=0;
        for(const Segment& x:segments(ids,tokens,count,age,true)) {
            assert(x.at==covered && x.count>0);
            covered+=x.count;
            const int at=pos+x.at, before=at ? out.known[at-1] : 0;
            for(int i=0;i<x.count;++i) {
                out.known[at+i]=tally(before,x.age,i);
                out.asked[at+i]=asks(x.age,true);
                out.visits[at+i]=asks(x.age,true) ? Visit{row_age(x.age,i),capped,0,0} : Visit{0,0,0,0};
            }
        }
        assert(covered==count);
    };
    auto blank=[&] { return Trace{std::vector<int>(n+1,-7),std::vector<int>(n+1,-7),std::vector<Visit>(n+1,Visit{9,9,9,9})}; };
    auto walk=[&](Trace& out,int from,int tile) {
        for(int i=from;i<n;i+=tile) mark(out,i,all.data()+i,std::min(tile,n-i),i ? ages[i-1] : 0);
    };
    auto same=[&](const Trace& a,const Trace& b) {
        return !std::memcmp(a.known.data(),b.known.data(),n*sizeof(int)) &&
               !std::memcmp(a.asked.data(),b.asked.data(),n*sizeof(int)) &&
               !std::memcmp(a.visits.data(),b.visits.data(),n*sizeof(Visit));
    };
    Trace whole=blank();
    walk(whole,0,n);
    for(int i=0;i<n;++i) {                                // THINK asks and is withheld, nothing else
        assert(whole.asked[i]==(ages[i]>0) && withheld(whole.known.data(),i)==(ages[i]>0));
        assert(whole.visits[i].age==ages[i]);
    }
    assert(whole.known[n-1]==n-own);
    for(int tile:{1,7,64,256}) { Trace t=blank(); walk(t,0,tile); assert(same(whole,t)); }
    for(int cut:{1,first,first+65,done-1,done,brief+1,brief+20}) {
        Trace t=whole;
        std::fill(t.known.begin()+cut,t.known.end(),-7);
        walk(t,cut,64);
        assert(same(whole,t));
    }
    for(int wrong:{1,3,9}) {                              // a draft ahead of every token
        Trace t=blank();
        for(int i=0;i<n;++i) {
            mark(t,i,&all[i],1,i ? ages[i-1] : 0);
            mark(t,i+1,&wrong,1,ages[i]);
        }
        assert(same(whole,t));
    }

    whole.visits.resize(n);
    auto report=[&](int prompt) { return summarize_ground(ids,all,whole.visits,0,prompt); };
    Summary x=report(brief);
    assert(x.rows==own && x.output==26 && x.capped==own && !x.open && !x.switched && !x.mismatched && !x.dose);
    whole.visits[first+3]={4,1500<<2,.2f,restored(1500)*.2f}; // 4 of 55 rows are private
    whole.visits[first+10]={11,100<<2,.1f,0};             // 11 of 62: under its share, untouched
    x=report(n);
    assert(x.rows==own && x.open==1 && x.switched==1 && x.capped==own-2 && !x.output && !x.mismatched);
    assert(x.rel_p50==100000 && x.dose==31733 && x.switch_energy==390625);
    whole.visits[first+10].dose=.05f;                     // written although mostly evidence
    whole.visits[done].age=301;                           // outside THINK
    whole.visits[brief].flags=(reads+1)<<2;
    assert(report(n).mismatched==3);
    assert(throws([&]{ report(n+1); }));
}

static void renewing() {
    assert(recipe(Mode::Renew)=="12:12:2:1:0.5:renew1:14,19:2048:0.5:steer:-1");
    // Ties on either comparison stay closed. Independent two-counter reference.
    for(int old=0;old<=reads;++old) for(int now=0;now<=reads-old;++now) {
        const int c=leading(old+current_vote*now);
        assert(c==(old>now ? old : 0));
        assert(renews(c,8192,2048)==(old>now && old>512));
        assert(!renews(c,500000,2047));
    }
    const Ids ids{};
    std::vector<int> all(2047,9);
    all.push_back(1);                                     // exactly the dense boundary
    all.insert(all.end(),2047,9);
    all.push_back(3);                                     // 2048 outside, 2048 earlier
    all.push_back(1); all.insert(all.end(),300,9);
    all.push_back(1); all.insert(all.end(),17,9);         // reopen without a close
    const int n=int(all.size());
    std::vector<int> known(n);
    std::vector<Visit> v(n);
    for(int tile:{1,7,256,n}) {
        int age=0;
        for(int p=0;p<n;p+=tile) for(auto x:segments(ids,all.data()+p,std::min(tile,n-p),age,true)) {
            const int start=p+x.at;
            for(int j=0;j<x.count;++j) {
                const int i=start+j;
                known[i]=tally(start ? known[start-1] : 0,x.age,j);
                if(!x.age) continue;
                const int a=row_age(x.age,j);
                const int opening=i<4096 ? 2047 : i<4397 ? 4096 : 4397;
                assert(i+1-a==opening);
                for(int k:{0,2047,4094,4095,4096,4396,4397,i}) if(k<=i) {
                    const bool masked=withheld(known.data(),k) && past(k,i+1,a);
                    assert(masked==(k>=2047 && k!=4095 && k<opening));
                }
                v[i]={a,i==2047 ? capped : 0,0,0};
            }
        }
        v[4096]={1,1024<<2,.2f,.1f};                     // 1024/2048 > 2048/4097
        v[4097]={2,1023<<2,.1f,0};
        for(int from:{0,2048,4095,4096,4097,4398}) {
            std::vector<Visit> suffix(v.begin()+from,v.end());
            auto r=summarize_ground(ids,all,suffix,from,4398,true);
            assert(!r.mismatched && r.output==17 && r.capped==(from==0));
            assert(r.switched==(from<=4096) && r.open==r.switched);
        }
    }
    v[4097].dose=.05f; v[2047].flags=0; v[4397].flags=capped;
    assert(summarize_ground(ids,all,v,0,n,true).mismatched==3);
}

static void finishing() {
    assert(recipe(Mode::Finish)=="12:12:2:1:0.5:finish1:512:16384:steer:-1" && !proposes(Mode::Finish));
    const Ids ids{};
    std::vector<int> all, starts, lengths;
    auto put=[&](int id,int n=1) { all.insert(all.end(),n,id); };
    auto think=[&](int n) { starts.push_back(int(all.size())); lengths.push_back(n); put(1); put(9,n-1); put(3); };
    auto act=[&](int n) { put(4); put(9,n-1); put(2); };  // n IDs before EOS
    auto read=[&](int n) { put(9,n); };                   // results, users and meters alike
    read(3000);
    think(100); act(100);  read(5000);                    // much text, but not the model's
    think(200); act(2498); read(300);                     // the first attempt
    think(150); act(80);   read(400);
    think(90);  act(511);  read(50);
    think(80);  act(512);  read(300);                     // the second
    think(300); act(60);   read(16000);
    think(100); act(60);   read(reach-16300);             // the last ID of the reach
    think(100); act(900);  read(10);                      // one attempt at something else
    think(100); act(600);  read(10);
    think(100); act(5);
    const std::vector<bool> expected{0,0,0,0,0,1,1,0,0,1};
    const int n=int(all.size());

    std::vector<int> ages;
    std::vector<Work> works;
    for(int i=0;i<n;++i) {
        ages.push_back(ids.age(i ? ages[i-1] : 0,all[i]));
        works.push_back(ids.work(i ? works[i-1] : Work{},ages[i],all[i]));
    }
    for(size_t k=0;k<starts.size();++k)                   // one choice from the opening ID on
        for(int i=0;i<lengths[k];++i) assert(ages[starts[k]+i]==i+1 && works[starts[k]+i].through==expected[k]);

    auto fold=[&](Work w,const std::vector<int>& more) {
        int age=0;
        for(int id:more) { age=ids.age(age,id); w=ids.work(w,age,id); }
        return w;
    };
    std::vector<int> call(601,9), cut(700,9);             // calls without a thought count too
    call.front()=4; call.back()=2;
    Work w=fold({},call);
    assert(!w.through && !w.read && w.size==-1);
    w=fold(w,call);
    assert(w.through);
    std::vector<int> thought(50000,9);                    // no thought uses up the reach
    thought.front()=1;
    const Work same=fold(w,thought);
    assert(same.through && same.read==w.read);
    cut.front()=4; cut.push_back(1);                      // never ended, so never counted
    assert(fold(fold({},call),cut).read==0 && !fold(fold({},call),cut).through);
    assert(!fold(w,std::vector<int>(reach,9)).through && fold(w,std::vector<int>(reach-1,9)).through);

    // Tiles as Stage::adapt cuts them.
    auto walk=[&](std::vector<Visit>& out,int from,int tile) {
        int age=from ? ages[from-1] : 0;
        Work work=from ? works[from-1] : Work{};
        for(int lo=from;lo<n;lo+=tile) for(int t=lo, hi=std::min(lo+tile,n);t<hi;) {
            age=ids.age(age,all[t]);
            const int start=age;
            const bool late=start>hold;
            work=ids.work(work,start,all[t]);
            const bool rest=late && work.through;
            int end=t+1;
            for(;end<hi;++end) {
                const int next=ids.age(age,all[end]);
                if((next>hold)!=late) break;
                age=next;
                work=ids.work(work,age,all[end]);
            }
            for(int i=t;i<end;++i)
                out[i]=late ? Visit{start+i-t,rest ? capped : 0,rest ? 0.f : .04f,rest ? 0.f : .02f} : Visit{0,0,0,0};
            t=end;
        }
    };
    auto equal=[](const std::vector<Visit>& a,const std::vector<Visit>& b) {
        return a.size()==b.size() && !std::memcmp(a.data(),b.data(),a.size()*sizeof(Visit));
    };
    std::vector<Visit> whole(n);
    walk(whole,0,n);
    for(int tile:{1,7,64,256}) { std::vector<Visit> v(n); walk(v,0,tile); assert(equal(whole,v)); }
    for(int from:{1,starts[1]+70,starts[5],starts[5]+64,starts[5]+200,starts[7]-1,n-1}) {
        std::vector<Visit> v=whole;
        std::fill(v.begin()+from,v.end(),Visit{7,7,7,7});
        walk(v,from,64);
        assert(equal(whole,v));
    }

    Summary x=summarize(ids,all,whole,0,n);
    assert(x.rows==680 && x.capped==308 && x.open==372 && !x.mismatched && !misattributed(ids,all,whole,0));
    const int from=starts[5]+100;                         // the choice comes from the reused prefix
    const std::vector<Visit> tail(whole.begin()+from,whole.end());
    assert(!misattributed(ids,all,tail,from) && !summarize(ids,all,tail,from,n).mismatched);
    whole[starts[5]+70].flags=0;
    whole[starts[0]+70].flags=capped;
    assert(misattributed(ids,all,whole,0)==2);
}

// 6 closes a user block, 8 a tool result.
struct Blocks : Ids {
    bool returns=false;
    Work work(const Work& parent,int age,int id) const {
        return returns ? returned(parent,age,id,3,4,8,6) : begin(parent,age,id,3,4,8,6);
    }
};
static void openings(bool returns,bool synthetic) {
    assert(read("outset-returns")==Mode::Returns && opens(Mode::Returns) && carries(Mode::Returns));
    assert(recipe(Mode::Returns)=="12:12:2:1:0.5:outset1:64:512:returns1:steer:-1");
    assert(recipe(Mode::Outset)=="12:12:2:1:0.5:outset1:64:512:steer:-1");
    assert(carries(Mode::Outset) && carries(Mode::Finish) && !carries(Mode::Off) && !carries(Mode::Ground));
    assert(ramp(whole+1)==1.f && ramp(whole+hold)==1.f);
    const Blocks ids{{},returns};
    std::vector<int> all, starts, lengths;
    auto put=[&](int id,int n=1) { all.insert(all.end(),n,id); };
    auto think=[&](int n) { starts.push_back(int(all.size())); lengths.push_back(n); put(1); put(9,n-1); };
    auto act=[&](int n) { put(3); put(4); put(9,n-1); put(2); }; // n IDs before EOS
    auto result=[&] { put(9,5); put(8); };
    auto user=[&] { put(9,5); put(6); };
    std::vector<int> meters;
    auto meter=[&] {
        if(synthetic) put(9,2);
        meters.push_back(int(all.size()));
        if(synthetic) put(2);
        user();
    };
    user();                   think(100); act(60);        // about the request itself
    result(); result(); meter(); think(300); act(20);
    result(); meter();        think(20);  act(511);       // a meter; one ID short of substantial
    result();                 think(64);  think(70); act(512); // reopened, then the attempt
    result();                 think(200); act(20);
    result(); meter();        think(90);  act(20);        // a meter is no new request
    user();                   think(90);  act(20);        // a new one
    result();                 think(65);  act(600);
    const std::vector<bool> expected{0,1,1,1,1,0,0,0,1};
    const int n=int(all.size());

    std::vector<int> ages;
    std::vector<Work> works;
    for(int i=0;i<n;++i) {
        ages.push_back(ids.age(i ? ages[i-1] : 0,all[i]));
        works.push_back(ids.work(i ? works[i-1] : Work{},ages[i],all[i]));
    }
    long changed=0, alone=0;
    for(size_t k=0;k<starts.size();++k) for(int i=0;i<lengths[k];++i) {
        assert(ages[starts[k]+i]==i+1 && outset(i+1,works[starts[k]+i])==(expected[k] && i<hold));
        if(i<hold) ++(expected[k] ? changed : alone);
    }
    for(int i=0;i<n;++i) if(!ages[i]) assert(!outset(ages[i],works[i]));
    assert(works.back().tried && !works.back().seen);
    assert(works[starts[6]].tried && works[starts[6]].seen && !works[starts[7]].tried);
    if(synthetic) {
        // Alternatives at the same result: EOS inside THINK or after a bare call is real.
        const Work result=works[meters.front()]; // synthetic EOS
        assert(result.seen && !result.own && result.size==-1);
        for(int id:{1,4}) {
            const Work draft=ids.work(result,ids.age(0,id),id);
            assert(draft.own && !ids.work(draft,0,2).seen);
        }
        assert(!Blocks{}.work(result,0,2).seen); // original Outset consumes the result
    }

    // Tiles as Stage::adapt cuts them. dose stands for the ramp that the row ran at.
    auto walk=[&](std::vector<Visit>& out,int from,int tile) {
        int age=from ? ages[from-1] : 0;
        Work work=from ? works[from-1] : Work{};
        for(int lo=from;lo<n;lo+=tile) for(int t=lo, hi=std::min(lo+tile,n);t<hi;) {
            age=ids.age(age,all[t]);
            const int start=age;
            work=ids.work(work,start,all[t]);
            const bool opening=outset(start,work), late=start>hold || opening;
            int end=t+1;
            for(;end<hi;++end) {
                const int next=ids.age(age,all[end]);
                if((next>hold)!=(start>hold) || outset(next,work)!=opening || (opening && !consecutive(age,next))) break;
                age=next;
                work=ids.work(work,age,all[end]);
            }
            for(int i=t;i<end;++i)
                out[i]=late ? Visit{start+i-t,0,.04f,ramp((opening ? whole+start : start)+i-t)} : Visit{0,0,0,0};
            t=end;
        }
    };
    auto equal=[](const std::vector<Visit>& a,const std::vector<Visit>& b) {
        return a.size()==b.size() && !std::memcmp(a.data(),b.data(),a.size()*sizeof(Visit));
    };
    std::vector<Visit> visits(n);
    walk(visits,0,n);
    for(int i=0;i<n;++i) assert(visits[i].dose==(outset(ages[i],works[i]) ? 1.f : ramp(ages[i]))); // else T2's
    for(int tile:{1,7,64,256}) { std::vector<Visit> v(n); walk(v,0,tile); assert(equal(visits,v)); }
    for(int from:{1,meters.front(),starts[1],starts[1]+30,starts[1]+64,starts[4]-1,meters.back(),starts[6]+3,n-1}) {
        std::vector<Visit> v=visits;
        std::fill(v.begin()+from,v.end(),Visit{7,7,7,7});
        walk(v,from,64);
        assert(equal(visits,v));
    }

    const Summary x=summarize_outset(ids,all,visits,0,n);
    assert(changed==276 && alone==256 && x.rows==changed && x.open==changed && x.capped==alone && x.switched==5);
    assert(!x.mismatched && !x.output && x.dose==1000000 && x.rel_p50==40000);
    const int from=starts[1]+30;                          // the choice comes from the reused prefix
    const Summary y=summarize_outset(ids,all,std::vector<Visit>(visits.begin()+from,visits.end()),from,from);
    assert(!y.mismatched && y.rows==changed-30 && y.output==y.rows && y.switched==4);
    visits[starts[1]].age=0;                              // left alone, though it should not be
    visits[starts[0]+3].age=4;                            // and the reverse
    assert(summarize_outset(ids,all,visits,0,n).mismatched==2);
}

static void drifting() {
    assert(recipe(Mode::Adrift)=="12:12:2:1:0.5:adrift1:128:4:8:8:2:steer:-1");
    assert(!carries(Mode::Adrift) && !proposes(Mode::Adrift));
    const float nan=std::nanf("");
    auto draw=[seed=uint64_t(0)]() mutable { return nemo::proposal::reseed(11,++seed); };

    // Going on from itself, no difference at all, the oldest first, and too few to say.
    for(int count:{8,9,40,4000}) {
        std::vector<float> up(count), down(count);
        for(int i=0;i<count;++i) { up[i]=float(i+1); down[i]=float(count-i); }
        assert(order(up.data(),count)==0.f && order(down.data(),count)==2.f);
        assert(order(std::vector<float>(count,3.f).data(),count)==0.f);
        assert(order(std::vector<float>(count,0.f).data(),count)==0.f);
    }
    assert(order(std::vector<float>{4,3,2,1,0,0,0}.data(),7)==0.f);
    std::vector<float> mixed{0,9,0,0,8,0,0,0,7,6};        // lags 9, 6, 2, 1
    assert(std::fabs(order(mixed.data(),10)-(4.5f-2.5f)/(5.5f-2.5f))<1e-6f);
    // Any order equally likely: 1 at every count, so length does not open the gate.
    for(int count:{8,20,120}) {
        double sum=0;
        std::vector<float> x(count);
        for(int i=0;i<20000;++i) {
            for(float& v:x) v=float(draw()>>40);
            sum+=order(x.data(),count);
        }
        assert(std::fabs(sum/20000-1)<.02);
    }
    for(float x:{-1.f,0.f,.5f,nan}) assert(opened(x)==0.f);
    assert(opened(.75f)==.5f && opened(1.f)==1.f && opened(2.f)==1.f);
    assert(completes(1)==128 && completes(128)==128 && completes(129)==256);

    // Rows as (ID, picks). A narrow band of experts that moves on is progress; topic
    // draws from one of six fixed sets.
    std::vector<int> ids;
    std::vector<Trail> picks;
    auto put=[&](int id,int low,int span) {
        Trail x{};
        for(auto& p:x.picks) p=(unsigned short)(low+int(draw()%span));
        ids.push_back(id); picks.push_back(x);
    };
    auto moving=[&](int n,int base,bool open) {
        for(int i=0;i<n;++i) put(open && !i ? 1 : 9,base+i/16,64);
    };
    auto circling=[&](int n,bool open) {
        int topic=0;
        for(int i=0;i<n;++i) {
            if(i%stretch==0) topic=int(draw()%6);
            put(open && !i ? 1 : 9,32*topic,32);
        }
    };
    auto close=[&] { put(3,0,512); for(int i=0;i<50;++i) put(9,0,512); };
    for(int i=0;i<70;++i) put(9,0,512);
    const int progress=int(ids.size());
    moving(7000,0,true); close();
    const int circles=int(ids.size());
    circling(6016,true); moving(3000,200,false); close();   // 47 stretches, then new ground
    const int again=int(ids.size());
    moving(4096,0,true);                                  // 32 stretches, then the same once more
    for(int i=0;i<2048;++i) { ids.push_back(9); picks.push_back(picks[again+i]); }
    close();
    const int brief=int(ids.size());
    circling(2048,true); close();                         // ends before it can open
    const int n=int(ids.size());

    // Stage::follow_trail over tiles as Stage::adapt cuts them.
    struct Trace { std::vector<Trail> trail; std::vector<float> more; std::vector<Visit> visits; };
    auto blank=[&] { return Trace{std::vector<Trail>(n+1),std::vector<float>(n+1),std::vector<Visit>(n+1)}; };
    auto run=[&](Trace& out,int pos,int start,int count,const Trail* source) {
        for(int i=0;i<count;++i) {
            out.trail[pos+i]=start ? source[i] : Trail{};
            out.trail[pos+i].order=0;
            out.more[pos+i]=0;
            out.visits[pos+i]={0,0,0.f,0.f};
        }
        if(!start) return;
        Trail* thought=out.trail.data()+pos-(start-1);
        for(int last=completes(start);last<start+count;last+=stretch) {
            const int present=last/stretch-1;
            if(present<earlier) continue;
            auto counts=[&](int s) {
                std::vector<int> c(512);
                for(int i=0;i<stretch;++i) for(int p:thought[s*stretch+i].picks) ++c[p];
                return c;
            };
            const auto now=counts(present);
            std::vector<float> likeness;
            for(int s=0;s<present;++s) {
                const auto then=counts(s);
                float v=0;
                for(int e=0;e<512;++e) v+=std::sqrt(float(now[e]*then[e]));
                likeness.push_back(v);
            }
            thought[last-1].order=order(likeness.data(),present);
        }
        if(start>hold) for(int i=0;i<count;++i) out.more[pos+i]=amplified(thought,start+i,out.visits[pos+i]);
    };
    const Ids control{};
    std::vector<int> ages;
    for(int id:ids) ages.push_back(control.age(ages.empty() ? 0 : ages.back(),id));
    auto walk=[&](Trace& out,int from,int tile) {
        for(int lo=from;lo<n;lo+=tile) for(int t=lo, hi=std::min(lo+tile,n);t<hi;) {
            int end=t+1;
            while(end<hi && (ages[end]>hold)==(ages[t]>hold) && consecutive(ages[end-1],ages[end])) ++end;
            run(out,t,ages[t],end-t,picks.data()+t);
            t=end;
        }
    };
    auto same=[&](const Trace& a,const Trace& b) {
        return !std::memcmp(a.trail.data(),b.trail.data(),n*sizeof(Trail)) &&
               !std::memcmp(a.more.data(),b.more.data(),n*sizeof(float)) &&
               !std::memcmp(a.visits.data(),b.visits.data(),n*sizeof(Visit));
    };
    Trace whole=blank();
    walk(whole,0,n);
    auto more=[&](int from,int age) { return whole.more[from+age-1]; };
    for(int age=1;age<=7000;++age) assert(more(progress,age)==0.f); // however long
    for(int from:{progress,circles,again,brief}) for(int age=1;age<=2048;++age) assert(more(from,age)==0.f);
    double sum=0;
    for(int age=2049;age<=6016;++age) { assert(more(circles,age)>=0.f && more(circles,age)<=amplify); sum+=more(circles,age); }
    assert(sum/(6016-2048)>.5);                           // ties between other topics count as recent
    assert(more(circles,9016)==0.f);                      // closed again on new ground
    assert(more(again,4096)==0.f && more(again,4096+8*stretch+1)==amplify);

    // The same bits from any partition, after a cut anywhere on a restored prefix, and
    // with a wrong draft written ahead of every row.
    for(int tile:{100,256}) { Trace t=blank(); walk(t,0,tile); assert(same(whole,t)); }
    for(int cut:{progress+1,circles+2048,circles+3000,again+4223,again+4224,again+4225}) {
        Trace t=whole;
        for(int i=cut;i<n;++i) { t.trail[i]=Trail{{511,511,511,511,511,511,511,511,511,511},7}; t.more[i]=7; t.visits[i]={7,7,7,7}; }
        walk(t,cut,256);
        assert(same(whole,t));
    }
    Trace drafted=blank();
    const Trail wrong{{500,501,502,503,504,505,506,507,508,509},0};
    for(int i=0;i<n;++i) {
        run(drafted,i,ages[i],1,&picks[i]);
        run(drafted,i+1,control.age(ages[i],9),1,&wrong);
    }
    assert(same(whole,drafted));

    whole.visits.resize(n);
    // L after appending one recorded ID to a reused prefix. Same age, different
    // ordering; the row is prompt, not generated, and needs no future visits.
    auto landmark=[&](int from,int age) {
        const int i=from+age-1;
        const std::vector<int> prefix(ids.begin(),ids.begin()+i+1);
        const auto z=summarize(control,prefix,{whole.visits[i]},i,i+1);
        assert(z.rows==1 && !z.output && !z.mismatched && z.rel_p50==z.rel_p90);
        return z;
    };
    assert(!landmark(progress,2048).switched && landmark(progress,2049).switched==1);
    const auto on=landmark(progress,5121), back=landmark(again,5121);
    assert(on.switched==1 && back.switched==1 && on.rel_p50<back.rel_p50);
    assert(!on.dose && back.dose==1000000);
    const Summary x=summarize(control,ids,whole.visits,0,n);
    assert(!x.mismatched && x.rows==(7000+9016+6144+2048)-4*hold && x.open>0 && x.capped>0 && x.capped<=x.open);
    assert(x.switched==(7000+9016+6144)-3*2048);
    const auto all=courses(control,ids,whole.visits,0);
    assert(all.size()==3 && all[0].from==progress && all[0].rows==7000 && !all[0].opens && !all[0].changed);
    assert(all[1].from==circles && all[1].rows==9016 && all[1].opens>2048 && all[1].half>=all[1].opens);
    assert(all[2].from==again && all[2].opens>4096 && all[2].peak>1.f);
    // A thought cut off by the reused prefix is not reported.
    const std::vector<Visit> tail(whole.visits.begin()+circles+1,whole.visits.end());
    assert(courses(control,ids,tail,circles+1).size()==1);
    assert(throws([&]{ courses(control,ids,tail,circles); }));
}

static void retracing() {
    assert(recipe(Mode::Retrace)=="12:12:2:1:0.5:retrace1:128:4:8:8:2:16:4:steer:-1");
    assert(!carries(Mode::Retrace) && !proposes(Mode::Retrace));
    assert(compared(3,0)==3 && compared(40,0)==16 && compared(40,16)==16 && compared(40,30)==30);
    auto draw=[seed=uint64_t(0)]() mutable { return nemo::proposal::reseed(13,++seed); };

    // One topic of 32 experts per stretch; different topics have nothing in common.
    std::vector<int> ids;
    std::vector<Place> picks;
    auto put=[&](int id,int topic) {
        Place x{};
        for(auto& p:x.picks) p=(unsigned short)(32*topic+int(draw()%32));
        ids.push_back(id); picks.push_back(x);
    };
    auto think=[&](const std::vector<int>& topics,int rest) {
        const int from=int(ids.size());
        for(int topic:topics) for(int i=0;i<stretch;++i) put(int(ids.size())==from ? 1 : 9,topic);
        for(int i=0;i<rest;++i) put(9,15);
        put(3,0);
        for(int i=0;i<50;++i) put(9,0);
        return from;
    };
    for(int i=0;i<70;++i) put(9,0);
    // Nothing before it: eight stretches to compare with, four to average, never back.
    const int alone=think({0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3},0);
    std::vector<int> round;
    for(int i=0;i<30;++i) round.push_back(i%4);
    const int lost=think(round,20);                       // over the same four, from the start
    const int on=think({4,5,6,7,8,9,10,11},10);           // as short, but on new ground
    const int n=int(ids.size());

    // Stage::follow_places over tiles as Stage::adapt cuts them.
    struct Trace { std::vector<Place> rows; std::vector<float> more; std::vector<Visit> visits; };
    auto blank=[&] { return Trace{std::vector<Place>(n+1),std::vector<float>(n+1),std::vector<Visit>(n+1)}; };
    auto likeness=[](const Place* a,const Place* b) {     // two last rows
        std::vector<int> x(512), y(512);
        for(int i=0;i<stretch;++i) {
            for(int p:(a-i)->picks) ++x[p];
            for(int p:(b-i)->picks) ++y[p];
        }
        float v=0;
        for(int e=0;e<512;++e) v+=std::sqrt(float(x[e]*y[e]));
        return v;
    };
    auto run=[&](Trace& out,int pos,int start,int count,const Place* source) {
        const int base=pos ? out.rows[pos-1].whole : 0;
        for(int i=0;i<count;++i) {
            out.rows[pos+i]=start ? source[i] : Place{};
            out.rows[pos+i].order=0;
            out.rows[pos+i].whole=wholes(base,start,i);
            out.more[pos+i]=0;
            out.visits[pos+i]={0,0,0.f,0.f};
        }
        if(!start) return;
        for(int last=completes(start);last<start+count;last+=stretch) {
            const int at=pos+last-start, total=out.rows[at].whole-1, some=compared(total,last/stretch-1);
            std::vector<float> v;
            for(int k=0;k<some;++k) v.push_back(likeness(&out.rows[at],&out.rows[ends(out.rows.data(),at,total-some+k)]));
            out.rows[at].order=retraced(v.data(),some);
        }
        if(start>hold) for(int i=0;i<count;++i)
            out.more[pos+i]=resumed(out.rows.data()+pos-(start-1),start+i,out.visits[pos+i]);
    };
    const Ids control{};
    std::vector<int> ages;
    for(int id:ids) ages.push_back(control.age(ages.empty() ? 0 : ages.back(),id));
    auto walk=[&](Trace& out,int from,int tile) {
        for(int lo=from;lo<n;lo+=tile) for(int t=lo, hi=std::min(lo+tile,n);t<hi;) {
            int end=t+1;
            while(end<hi && (ages[end]>hold)==(ages[t]>hold) && consecutive(ages[end-1],ages[end])) ++end;
            run(out,t,ages[t],end-t,picks.data()+t);
            t=end;
        }
    };
    auto same=[&](const Trace& a,const Trace& b) {
        return !std::memcmp(a.rows.data(),b.rows.data(),n*sizeof(Place)) &&
               !std::memcmp(a.more.data(),b.more.data(),n*sizeof(float)) &&
               !std::memcmp(a.visits.data(),b.visits.data(),n*sizeof(Visit));
    };
    Trace whole=blank();
    walk(whole,0,n);
    auto reads=[&](int from,int age) { return bool(whole.visits[from+age-1].flags&switched); };
    auto more=[&](int from,int age) { return whole.more[from+age-1]; };
    assert(whole.rows[n-1].whole==16+30+8 && ends(whole.rows.data(),n-1,16)==lost+stretch-1);
    assert(!reads(alone,1536) && reads(alone,1537));
    for(int age=1;age<=2048;++age) assert(more(alone,age)==0.f);
    assert(!reads(lost,512) && more(lost,512)==0.f && more(lost,513)==amplify);
    assert(!reads(on,512) && reads(on,513));
    for(int age=1;age<=1034;++age) assert(more(on,age)==0.f);

    // From ID 3073 on, Adrift's own gate over this thought alone.
    std::vector<Trail> own(30*stretch);
    for(int s=earlier;s<30;++s) {
        std::vector<float> v;
        for(int k=0;k<s;++k) v.push_back(likeness(&whole.rows[lost+(s+1)*stretch-1],&whole.rows[lost+(k+1)*stretch-1]));
        own[(s+1)*stretch-1].order=order(v.data(),s);
    }
    for(int age=3073;age<=30*stretch+20;++age) {
        Visit v{};
        assert(amplified(own.data(),age,v)==more(lost,age) && !std::memcmp(&v,&whole.visits[lost+age-1],sizeof(v)));
    }

    // The same bits from any partition, after a cut, and behind wrong drafts.
    for(int tile:{100,256}) { Trace t=blank(); walk(t,0,tile); assert(same(whole,t)); }
    for(int cut:{alone+1,lost,lost+511,lost+512,lost+513,on-1,on+600}) {
        Trace t=whole;
        for(int i=cut;i<n;++i) { t.rows[i]=Place{{511,511,511,511,511,511,511,511,511,511},7,99999}; t.more[i]=7; t.visits[i]={7,7,7,7}; }
        walk(t,cut,256);
        assert(same(whole,t));
    }
    Trace drafted=blank();
    const Place wrong{{500,501,502,503,504,505,506,507,508,509},0,0};
    for(int i=0;i<n;++i) {
        run(drafted,i,ages[i],1,&picks[i]);
        run(drafted,i+1,control.age(ages[i],9),1,&wrong);
    }
    assert(same(whole,drafted));

    whole.visits.resize(n);
    const long late=2048+3860+1034-3*hold, readings=(2048-1536)+(3860-512)+(1034-512);
    Summary x=summarize_retrace(control,ids,whole.visits,0,n);  // a replay: every row
    assert(!x.mismatched && x.rows==late && !x.output && x.switched==readings && x.open>0 && x.switch_energy>0);
    x=summarize_retrace(control,ids,whole.visits,0,on);         // only the last thought was sampled
    assert(!x.mismatched && x.rows==late && x.output==1034-hold && x.switched==1034-512 && !x.open && !x.dose);
    const int cut=lost+700;                                     // the count comes from the reused prefix
    x=summarize_retrace(control,ids,std::vector<Visit>(whole.visits.begin()+cut,whole.visits.end()),cut,n);
    assert(!x.mismatched);
    const auto all=courses(control,ids,whole.visits,0);
    assert(all.size()==3 && !all[0].opens && all[1].opens==513 && all[1].half==513 && !all[2].opens);
    whole.visits[lost+600].flags=0;                             // no reading where the IDs imply one
    whole.visits[lost+300].flags=switched;                      // and the reverse
    assert(summarize_retrace(control,ids,whole.visits,0,n).mismatched==2);
}

// Firm: the exact law over every pair of draws, then the accounting on recorded IDs.
static void firming() {
    using namespace nemo::firm;
    assert(recipe(Mode::Firm)==recipe(Mode::Ready) && samples(Mode::Firm) && samples(Mode::Ready));
    assert(!proposes(Mode::Firm) && !carries(Mode::Firm) && !samples(Mode::Off) && !samples(Mode::Retrace));
    const Controls c{1,3,4,5};
    auto near=[](double a,double b) { return std::abs(a-b)<1e-12; };

    // 6 and 7 are equal, 0 is rare. In turn the first choice is an ordinary ID, EOS, [THINK].
    for(int lead:{4,2,1}) {
        std::vector<float> scores{-6,-1,-.5f,-3,1,-2,.25f,.25f};
        const int n=int(scores.size());
        scores[lead]=2;
        std::vector<double> p(n), out(n);
        double mass=0;
        for(float x:scores) mass+=std::exp(double(x));
        for(int i=0;i<n;++i) p[i]=std::exp(double(scores[i]))/mass;
        double changed=0, expected=0;
        for(int winner:{lead,-1}) {                       // known, and after a restore
            std::fill(out.begin(),out.end(),0.);
            changed=expected=0;
            for(int i=0;i<n;++i) {
                expected+=p[i]*beaten(scores.data(),n,i,c);
                for(int j=0;j<n;++j) {
                    Audit a;
                    const int id=decide(i,false,winner,c,a,[&]{ return j; },[&](int x){ return scores[x]; });
                    assert(a.draws==1 && a.changed==(id!=i) && a.selected==a.changed && a.second>=a.changed);
                    out[id]+=p[i]*p[j];
                    changed+=p[i]*p[j]*a.changed;
                }
            }
            assert(near(changed,expected) && changed>0);
            for(int i=0;i<n;++i) {
                double above=0, below=0;
                for(int j=0;j<n;++j) if(j!=1 && j!=2) {
                    if(scores[j]>scores[i]) above+=p[j];
                    if(scores[j]<scores[i]) below+=p[j];
                }
                assert(near(out[i],i==1 || i==2 ? p[i] : p[i]*(1-above+below)));
            }
            assert(near(out[6],out[7]) && out[0]<p[0]);
        }
    }

    // Nothing is drawn again inside THINK, for the first choice, EOS or [THINK].
    auto never=[]() -> int { assert(false); return 0; };
    auto flat=[](int) { return 0.f; };
    Audit a;
    assert(decide(9,true,8,c,a,never,flat)==9 && !a.draws);
    for(int id:{8,1,2}) assert(decide(id,false,8,c,a,never,flat)==id);
    assert(a.draws==3 && !a.second);
    // Replacements after the reply's first [ARGS] are content.
    auto rising=[](int x) { return float(x); };
    assert(decide(6,false,8,c,a,[]{ return 7; },rising)==7 && a.changed==1 && a.selected==1);
    assert(decide(5,false,5,c,a,never,rising)==5);
    assert(decide(7,false,8,c,a,[]{ return 6; },rising)==7 && a.changed==1 && a.second==2);
    assert(decide(6,false,8,c,a,[]{ return 7; },rising)==7 && a.changed==2 && a.selected==1);

    // A thought and its call; a result; a call without a thought; one that ends a thought
    // by itself; an answer that the recording cuts.
    const std::vector<int> ids{1,9,9,3,4,9,5,9,9,2, 7,8, 4,9,5,9,2, 7,8, 1,9,4,9,2, 1,3,9};
    auto chance=[](int pos) { return pos==5 || pos==8 ? .75 : pos==7 ? .25 : pos==12 ? .125 : 0.; };
    Tape tape;
    const Ids think{};
    int age=0, asked=0;
    for(int i=0;i<int(ids.size());++i) {
        tape.row(i,ids[i],age>0,c,[&]{ ++asked; return chance(i); });
        age=think.age(age,ids[i]);
    }
    const auto all=tape.all();
    assert(all.size()==4 && tape.done.size()==3 && asked==6+5+2+1);
    assert(all[0].from==4 && all[0].rows==6 && all[0].other==3 && all[0].worst==.75 && all[0].at==5);
    assert(all[0].kept==.25 && all[0].content==1.);
    assert(all[1].from==12 && all[1].rows==5 && all[1].kept==.875 && !all[1].content);
    assert(all[2].from==22 && all[2].rows==2 && all[2].kept==1 && !all[2].other);
    assert(all[3].from==26 && all[3].rows==1);
}

// Broad: two softmaxes joined by their weights are the softmax of the union, and only long
// thoughts that open on a large batch of results are widened. 6 ends a user block, 8 a result.
struct Batches : Ids {
    Work work(const Work& parent,int age,int id) const { return ingest(parent,age,id,3,4,8); }
};
static void broadening() {
    assert(recipe(Mode::Broad)=="12:12:2:1:0.5:broad2:14,19:4096:8192:2048:steer:-1");
    assert(carries(Mode::Broad) && !opens(Mode::Broad) && !samples(Mode::Broad));

    struct Read { float peak, sum; double out; };
    auto attend=[](const std::vector<float>& logit,const std::vector<float>& value,int from,int to) {
        Read r{logit[from],0.f,0.};
        for(int i=from;i<to;++i) r.peak=std::max(r.peak,logit[i]);
        for(int i=from;i<to;++i) {
            const float w=std::exp(logit[i]-r.peak);
            r.sum+=w;
            r.out+=double(w)*value[i];
        }
        r.out/=r.sum;
        return r;
    };
    auto draw=[seed=uint64_t(0)]() mutable {
        return float(nemo::proposal::uniform(nemo::proposal::reseed(17,++seed)));
    };
    const int n=64, cut=24;
    // The rows left out weigh less, alike, more; far apart, nothing may overflow.
    for(float lead:{4.f,0.f,-4.f,300.f,-300.f}) {
        std::vector<float> logit(n), value(n);
        for(int i=0;i<n;++i) { logit[i]=8.f*draw()+(i<cut ? lead : 0.f); value[i]=2.f*draw()-1.f; }
        const Read a=attend(logit,value,0,cut), b=attend(logit,value,cut,n), whole=attend(logit,value,0,n);
        const float share=left_out(a.peak,a.sum,b.peak,b.sum);
        assert(share>=0.f && share<=1.f && std::fabs(a.out+share*(b.out-a.out)-whole.out)<1e-5);
        if(lead==300.f) assert(share==0.f);              // shipped T2's read, bit for bit
        if(lead==-300.f) assert(share==1.f);
    }

    // Both limits, to the ID: the size of the batch and the growth since.
    const Batches ids{};
    auto opened=[&](int size,int gap) {
        Work w;
        for(int i=1;i<size;++i) w=ids.work(w,0,9);
        w=ids.work(w,0,8);
        for(int i=0;i<gap;++i) w=ids.work(w,0,9);
        return ids.work(w,1,1).exposed;
    };
    assert(opened(bulk,0) && opened(bulk,bulk-1) && !opened(bulk-1,0) && !opened(bulk,bulk));

    std::vector<int> all, starts;
    auto put=[&](int id,int count=1) { all.insert(all.end(),count,id); };
    auto result=[&](int count) { put(9,count-1); put(8); };
    auto done=[&] { put(9,2); put(2); };                  // the client's own turn
    auto user=[&](int count=6) { put(9,count-1); put(6); };
    auto turn=[&](int thought) { starts.push_back(int(all.size())); put(1); put(9,thought-1); put(3); put(4); put(9,19); put(2); };
    user();                                      turn(3000); // the request
    for(int i=0;i<6;++i) result(1400);
    done(); user();                              turn(3000); // six results, exposed
    result(300); done(); user();                 turn(2048); // exposed, but short
    result(300); done(); user();                 turn(2200); // exposed
    result(300); done(); user();                 turn(3000); // 8250 IDs since
    result(5000); done(); user();                turn(10);
    result(5000); done(); user();                turn(2100); // two turns of the model's, no batch
    user(9000);                                  turn(2100); // a long request is none either
    result(4200); done(); result(4200); user();  turn(2100); // the client's turn ends nothing
    const std::vector<bool> expected{0,1,1,1,0,0,0,0,1};
    const int total=int(all.size());
    std::vector<int> ages;
    std::vector<Work> works;
    for(int i=0;i<total;++i) {
        ages.push_back(ids.age(i ? ages[i-1] : 0,all[i]));
        works.push_back(ids.work(i ? works[i-1] : Work{},ages[i],all[i]));
    }
    assert(starts.size()==expected.size());
    for(size_t k=0;k<starts.size();++k) assert(works[starts[k]].exposed==expected[k]);

    // Tiles and restored prefixes give the same rows; everything else has none.
    auto walk=[&](int from,int tile) {
        std::vector<Visit> out(total,Visit{0,0,0.f,0.f});
        for(int at=from;at<total;at+=tile)
            for(const auto& x:exposures(ids,all.data()+at,std::min(tile,total-at),at ? ages[at-1] : 0,at ? works[at-1] : Work{}))
                for(int i=0;i<x.count;++i) out[at+x.at+i]={x.age+i,i%2 ? switched : 0,.25f,.125f};
        return out;
    };
    auto visits=walk(0,total);
    for(int i=0;i<total;++i) assert(visits[i].age==(widened(ages[i],works[i]) ? ages[i] : 0));
    for(int tile:{1,7,64,1000}) for(int from:{0,starts[1]-1,starts[1]+onset,starts[1]+2500,starts[8]}) {
        const auto v=walk(from,tile);
        for(int i=from;i<total;++i) assert(v[i].age==visits[i].age);
    }
    const Summary x=summarize_broad(ids,all,visits,0,total);
    assert(x.rows==952+152+52 && x.open==x.rows && x.switched==x.rows/2 && !x.output && !x.mismatched);
    assert(x.capped==952+952+52+52 && x.rel_p50==250000 && x.dose==125000);
    const int from=starts[1]+onset+100;                   // the choice comes from the reused prefix
    const Summary y=summarize_broad(ids,all,std::vector<Visit>(visits.begin()+from,visits.end()),from,from);
    assert(!y.mismatched && y.rows==x.rows-100 && y.output==y.rows);
    visits[starts[1]+onset].flags=capped;                 // marked, but never read twice
    visits[starts[0]+onset].age=onset+1;                  // and one that should have been left alone
    assert(summarize_broad(ids,all,visits,0,total).mismatched==2);
}

// Asked: which user blocks are requests, which rows ask, and what the second read holds.
// 5 and 6 delimit a user block, 8 ends a tool result.
struct Requests : Ids {
    Work work(const Work& parent,int age,int id) const { return petition(parent,age,id,3,4,8,5,6); }
};
static void petitioning() {
    assert(recipe(Mode::Asked)=="12:12:2:1:0.5:asked1:14,19:2048:8:steer:-1");
    assert(carries(Mode::Asked) && !opens(Mode::Asked) && !samples(Mode::Asked));
    // No row left out, or none with weight: shipped T2's read, bit for bit.
    for(float peak:{-90.f,0.f,.5f,90.f}) assert(left_out(peak,1.f,-3.402823466e38f,0.f)==0.f);

    std::vector<int> all, turns, asked;                   // asked: where a request opens
    std::vector<bool> own;
    auto put=[&](int id,int count=1,bool model=false) { all.insert(all.end(),count,id); own.insert(own.end(),count,model); };
    auto user=[&](int count) { put(5); put(9,count-2); put(6); };
    auto request=[&](int count) { asked.push_back(int(all.size())); user(count); };
    auto result=[&](int count) { put(9,count-1); put(8); };
    auto call=[&](int thought) {
        turns.push_back(int(all.size()));
        put(1,1,true); put(9,thought-1,true); put(3,1,true); put(4,1,true); put(9,18,true); put(2);
    };
    auto answer=[&](int thought) {
        turns.push_back(int(all.size()));
        put(1,1,true); put(9,thought-1,true); put(3,1,true); put(9,30,true); put(2);
    };
    put(9,1900);                                          // system prompt and tools
    request(100);                              call(100); // crosses row 2048
    result(700); put(9,2); put(2); user(20);   call(300); // the client's turn and its meter
    result(300); user(20);                     call(80);  // a meter right behind the result
    result(50);                                answer(60);
    request(40);                               call(90);
    result(50);                                answer(50);
    request(reads+1);                          call(70);  // more than one read can hold
    const std::vector<int> known{1,1,1,1,2,2,3}, seats{100,100,100,100,140,140,140};

    const Requests ids{};
    const int total=int(all.size());
    std::vector<int> ages;
    std::vector<Work> works;
    for(int i=0;i<total;++i) {
        ages.push_back(ids.age(i ? ages[i-1] : 0,all[i]));
        works.push_back(ids.work(i ? works[i-1] : Work{},ages[i],all[i]));
        assert(works[i].own==own[i] && works[i].at==i+1);
    }
    assert(turns.size()==known.size() && asked.size()==3);
    for(size_t k=0;k<turns.size();++k) {
        const Asked& x=works[turns[k]].asks;
        assert(x.n==known[k] && x.from[0]==asked[known[k]-1] && fitting(x).total()==seats[k]);
        for(int i=0;i<x.n;++i) assert(all[x.from[i]]==5 && all[x.from[i]+x.count[i]-1]==6);
    }
    // The long one is passed over, the two before it are not.
    const Asked two=fitting(works[turns[6]].asks);
    assert(two.n==2 && two.from[0]==asked[1] && two.from[1]==asked[0]);
    for(int s=0;s<two.total();++s) assert(two.slot(two.row(s))==s);
    assert(two.row(two.total())==-1 && two.slot(asked[0]-1)==-1 && two.slot(asked[0]+100)==-1);
    // Only the latest are kept. A user block that the model writes itself is none.
    Work w;
    for(int k=0;k<requests+2;++k) for(int id:{5,9,6}) w=ids.work(w,0,id);
    assert(w.asks.n==requests && w.asks.from[0]==3*(requests+1) && w.asks.from[requests-1]==6);
    w=ids.work(ids.work(w,1,1),2,5);
    assert(w.own && !w.asking && w.asks.from[0]==3*(requests+1));

    // Any partition, any restored prefix and any wrong draft give the same rows and requests.
    const auto whole=recalls(ids,all.data(),total,0,Work{});
    auto same=[](const Asked& a,const Asked& b) {
        return a.n==b.n && !std::memcmp(a.from,b.from,sizeof(a.from)) && !std::memcmp(a.count,b.count,sizeof(a.count));
    };
    auto spread=[&](std::vector<int>& mark,std::vector<Asked>& what,int at,const std::vector<Recall>& runs) {
        for(const auto& x:runs) for(int i=0;i<x.run.count;++i) {
            mark[at+x.run.at+i]=x.run.age>0 ? x.run.age+i : -1;
            what[at+x.run.at+i]=x.asked;
        }
    };
    std::vector<int> marks(total,0);
    std::vector<Asked> what(total);
    spread(marks,what,0,whole);
    for(int i=0;i<total;++i) assert(marks[i]==(!own[i] ? 0 : ages[i] ? ages[i] : -1));
    for(int tile:{1,7,64,256}) for(int from:{0,turns[1]-1,turns[1]+1,turns[1]+300,asked[1]+5,turns[6]}) {
        std::vector<int> m(total,0);
        std::vector<Asked> q(total);
        for(int at=from;at<total;at+=tile)
            spread(m,q,at,recalls(ids,all.data()+at,std::min(tile,total-at),at ? ages[at-1] : 0,at ? works[at-1] : Work{}));
        for(int i=from;i<total;++i) assert(m[i]==marks[i] && same(q[i],what[i]));
    }

    // Records as mark_asked and recall leave them: a quarter of the seats left out in thoughts.
    std::vector<Visit> visits;
    long capped_rows=0, open=0, rows=0;
    for(int i=0;i<total;++i) {
        rows+=own[i];
        if(!own[i]) { visits.push_back({0,0,0.f,0.f}); continue; }
        if(i<reads) { ++capped_rows; visits.push_back({marks[i],capped,0.f,0.f}); continue; }
        const bool left=marks[i]>0;
        open+=left;
        visits.push_back({marks[i],left ? what[i].total()/4<<2 : 0,left ? .25f : 0.f,left ? .125f : 0.f});
    }
    assert(capped_rows==48 && rows==100+300+80+60+90+50+70+5*20+2*31);
    const Summary x=summarize_asked(ids,all,visits,0,total);
    assert(!x.mismatched && x.rows==rows && x.capped==capped_rows && x.open==open && !x.output && !x.switched);
    assert(x.rel_p50==250000 && x.dose>0 && x.dose<125000 && x.switch_energy>0 && x.switch_energy<250000);
    const int from=turns[4]+30;                           // the requests come from the reused prefix
    const std::vector<Visit> tail(visits.begin()+from,visits.end());
    const Summary y=summarize_asked(ids,all,tail,from,from);
    assert(!y.mismatched && y.output==y.rows && y.rows==60+20+50+31+70+20);

    const auto by=replies(ids,all,visits,0,4);
    assert(by.size()==turns.size());
    for(size_t k=0;k<by.size();++k)
        assert(by[k].from==turns[k] && by[k].asked==seats[k] && by[k].ended && by[k].calls==(k!=3 && k!=5));
    assert(by[0].thought==100 && by[0].action==20 && by[0].read==100+20-48 && by[3].action==31);
    assert(by[1].read==320 && by[1].left==75. && by[1].share==75. && by[1].peak==.25f);
    assert(replies(ids,all,tail,from,4).size()==2);       // the turn that the prefix cuts is not reported
    const std::vector<int> open_turn(all.begin(),all.end()-1);
    assert(!replies(ids,open_turn,std::vector<Visit>(visits.begin(),visits.end()-1),0,4).back().ended);

    visits[turns[1]].flags=capped;                        // marked, but never read twice
    visits[turns[2]].flags=(seats[2]+1)<<2;               // more left out than was asked
    visits[turns[2]-1].age=-1;                            // a row that is not the model's
    assert(summarize_asked(ids,all,visits,0,total).mismatched==3);
}

// Hindsight: which rows belong to a turn, and one gate per turn from its first rows. 7 opens arguments.
struct Turns : Ids {
    Work work(const Work& parent,int,int id) const { return proceed(parent,id,1,7); }
};
static void redirecting() {
    assert(recipe(Mode::Hindsight)=="12:12:2:1:0.5:hindsight1:22:32:steer:-1");
    assert(carries(Mode::Hindsight) && !opens(Mode::Hindsight) && !samples(Mode::Hindsight));
    for(float x:{-1.f,0.f,std::nanf("")}) assert(admitted(x)==0.f);
    assert(admitted(.5f)==.5f && admitted(1.f)==1.f && admitted(std::numeric_limits<float>::infinity())==1.f);

    std::vector<int> all, expected, from;
    std::vector<float> values;                            // read.r of each row
    auto put=[&](int id,int count=1) { all.insert(all.end(),count,id); };
    auto outside=[&](int id,int count=1) {                // not a row of a turn
        put(id,count);
        expected.resize(all.size(),0);
        values.resize(all.size(),100.f);
    };
    auto turn=[&](float value,int thought,int rest) {
        from.push_back(int(all.size()));
        put(1); put(9,thought-1); put(3); put(9,rest);
        for(int k=1;k<=thought+1+rest;++k) expected.push_back(k);
        values.resize(all.size(),value);
    };
    auto arguments=[&](int count) { put(7); put(9,count); expected.resize(all.size(),-1); values.resize(all.size(),100.f); };
    outside(9,50);
    turn(.75f,100,4); arguments(20); outside(2); outside(9,30); outside(8);
    turn(9.f,10,5); outside(2);                           // too short for a gate
    outside(4); outside(9,3); outside(7); outside(9,40); outside(2); // a call without a thought
    turn(3.f,40,20); arguments(1);
    put(1); put(9,40);                                    // nothing opens again behind the arguments
    expected.resize(all.size(),-1); values.resize(all.size(),100.f);
    outside(2);
    turn(0.f,50,10); outside(2);
    const float bias=-.25f;                               // levels .5, 2.75 and -.25
    const Turns ids{};
    const int total=int(all.size());
    std::vector<int> ages;
    std::vector<Work> works;
    for(int i=0;i<total;++i) {
        ages.push_back(ids.age(i ? ages[i-1] : 0,all[i]));
        works.push_back(ids.work(i ? works[i-1] : Work{},ages[i],all[i]));
        assert(works[i].turn==expected[i]);
    }
    // A thought that opens within a turn does not start another.
    Work w;
    for(int id:{1,9,3,1,9}) w=ids.work(w,0,id);
    assert(w.turn==5);

    // As Stage::redirect, from any prefix and in any tiles.
    struct State { std::vector<float> gates; std::vector<Visit> visits; };
    auto run=[&](State s,int at,int tile) {
        for(;at<total;at+=tile) {
            const int n=std::min(tile,total-at);
            for(int i=at;i<at+n;++i) { s.gates[i]=0.f; s.visits[i]={0,0,0.f,0.f}; }
            for(const auto& x:strides(ids,all.data()+at,n,at ? ages[at-1] : 0,at ? works[at-1] : Work{})) {
                const bool reads=x.age<=overture;
                assert(!reads || x.age+x.count-1<=overture);
                std::vector<float> levels(x.count,std::nanf("")); // not looked at behind the overture
                if(reads) std::copy_n(values.begin()+at+x.at,x.count,levels.begin());
                foresee(x.age,at+x.at,x.count,levels.data(),bias,s.gates.data(),s.visits.data());
            }
        }
        return s;
    };
    const State whole=run({std::vector<float>(total,7.f),std::vector<Visit>(total,Visit{7,7,7.f,7.f})},0,256);
    for(int tile:{1,2,7,64,256}) for(int cut:{0,from[0]+1,from[0]+overture-1,from[0]+overture,from[0]+60,from[2]+5}) {
        State s=whole;                                    // and wrong drafts behind the prefix
        for(int i=cut;i<total;++i) { s.gates[i]=9.f; s.visits[i]={9,9,9.f,9.f}; }
        s=run(s,cut,tile);
        assert(!std::memcmp(s.gates.data(),whole.gates.data(),total*sizeof(float)));
        assert(!std::memcmp(s.visits.data(),whole.visits.data(),total*sizeof(Visit)));
    }
    for(int i=0;i<total;++i) {
        const int k=std::max(0,expected[i]);
        const float gate=k<overture ? 0.f : i<from[1] ? .5f : i<from[3] ? 1.f : 0.f;
        assert(whole.visits[i].age==k && whole.visits[i].dose==gate);
        if(!k || k>=overture) assert(whole.gates[i]==gate);
    }

    const Summary x=summarize_hindsight(ids,all,whole.visits,0,total);
    assert(!x.mismatched && !x.output && x.rows==73+29+29 && x.open==73+29 && x.capped==29 && x.switched==3);
    assert(x.rel_p50==500000 && x.switch_energy==666667 && x.dose==long((73*.5+29)/131*1e6+.5));
    // Cut behind a decision: the rows count, the turn does not.
    const int cut=from[0]+50;
    std::vector<Visit> tail(whole.visits.begin()+cut,whole.visits.end());
    const Summary y=summarize_hindsight(ids,all,tail,cut,from[3]);
    assert(!y.mismatched && y.switched==2 && y.rows==55+29+29 && y.output==29);

    const auto by=verdicts(ids,all,whole.visits,0);
    assert(by.size()==3 && by[0].from==from[0] && by[1].from==from[2] && by[2].from==from[3]);
    assert(by[0].rows==105 && by[0].calls && by[0].reading==.5f && by[0].gate==.5f);
    assert(by[1].rows==61 && by[1].calls && by[1].reading==2.75f && by[1].gate==1.f);
    assert(by[2].rows==61 && !by[2].calls && by[2].reading==0.f && by[2].gate==0.f);
    assert(verdicts(ids,all,tail,cut).size()==2);

    std::vector<Visit> bad=whole.visits;
    bad[from[0]+70].dose=.25f;                            // the gate moved
    bad[from[0]+80].age=1;
    bad[from[1]+3].dose=.5f;                              // open before it could be known
    bad[from[0]-1].age=1;                                 // a row of the prompt
    assert(summarize_hindsight(ids,all,bad,0,total).mismatched==4);
}

int main() {
    firming(); broadening(); petitioning(); redirecting();
    circuits(); grounding(); renewing(); finishing(); drifting(); retracing();
    openings(false,false); openings(true,false); openings(true,true);
    steadiness(); rereading(); readiness(); hazards();
    selection(); persistence(); turning(); gate(); accounting(); exits(); witness();
    std::puts("NEMO_LOOP selection, one-pass identity, bound, exit corners and exposure accounting hold");
}
