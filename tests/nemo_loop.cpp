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
    for(Mode m:{Mode::Shadow,Mode::Replay,Mode::Reroute,Mode::Fixed,Mode::Exit,Mode::Memory,Mode::Evidence})
        assert(read(label(m))==m);
    assert(read("fixed")==Mode::Fixed);
    for(const char* bad:{"","off","1","Replay","replay "}) assert(throws([&]{ read(bad); }));
    // Shadow claims T1's digest; the others share it with nothing.
    assert(recipe(Mode::Shadow)=="12:12:1:0:0:steer:-1");
    assert(recipe(Mode::Replay)=="12:12:2:post-replay1:0.5:0.02:0.1:steer:-1");
    assert(recipe(Mode::Replay)!=recipe(Mode::Reroute));
    assert(recipe(Mode::Fixed)=="12:12:2:1:0.5:held1:steer:-1"); // neither T1's nor T2's
    assert(recipe(Mode::Memory)=="12:12:2:1:0.5:held1:memory1:steer:-1");
    assert(recipe(Mode::Evidence)=="12:12:2:1:0.5:evidence1:8:steer:-1");
}

// 6 is [/INST], 7 and 8 delimit a tool result.
struct Turns : Ids { int results=7, results_end=8, user=6; };
static void results() {
    const Turns ids{};
    std::vector<int> all;
    std::vector<char> live;                              // as decode would see it, ID by ID
    Evidence e;
    auto put=[&](int id) { all.push_back(id); e.read(ids,id); live.push_back(e.repeated(int(all.size())-1)); };
    auto text=[&](int which,int n) { for(int i=0;i<n;++i) put(1000+which*1000000+i); };
    auto think=[&] { put(1); text(90,100); put(3); };
    auto call=[&] { put(4); text(91,5); put(2); };
    auto result=[&](int which,int n) { put(7); text(which,n); put(8); };
    auto repeated=[&] { const bool now=live.back(); think(); call(); return now; };

    text(0,50); put(6); assert(!repeated());             // no result yet
    result(1,200); assert(!repeated());                  // a new one
    result(1,200); assert(repeated());                   // the same again, whatever it says
    put(7); text(1,200); text(2,20); put(8); assert(repeated());   // with a new tail
    put(7); text(1,50); text(3,200); put(8); assert(!repeated());  // mostly new
    put(7); text(4,3); put(8); assert(!repeated());      // short status lines compare whole
    put(7); text(4,3); put(8); assert(repeated());
    put(7); text(4,2); put(77); put(8); assert(!repeated());       // exactly half is still new
    result(5,0); assert(!repeated());                    // so does silence
    result(5,0); assert(repeated());
    result(1,200); result(6,500); assert(!repeated());   // parallel calls: one of them is news,
    result(7,500); result(1,200); assert(!repeated());   // in either order
    result(6,500); result(7,500); assert(repeated());
    put(4); text(8,300); put(2); result(8,300); assert(repeated()); // the model's own words
    result(9,40000); assert(!repeated());                // the table grows
    result(9,40000); result(1,200); assert(repeated());
    put(1); put(7); text(10,300); put(8); put(6); put(3); // controls inside a thought mean nothing
    assert(live.back());
    text(11,20); put(6); assert(!repeated());            // a user message is news
    result(1,200); assert(repeated());

    // A tile looks a position up after later IDs were read; it must find what
    // decode found. Constant within a thought.
    int age=0;
    for(size_t i=0;i<all.size();++i) {
        age=ids.age(age,all[i]);
        assert(e.repeated(int(i))==bool(live[i]));
        if(age) assert(live[i]==live[i-1]);
    }
    const auto marks=e.boundaries();
    e.reset(); assert(!e.size() && !e.repeated(1<<30));  // a rewind reads the IDs again
    for(int id:all) e.read(ids,id);
    assert(e.boundaries().size()==marks.size());
    for(size_t i=0;i<marks.size();++i) {
        const auto &a=marks[i], &b=e.boundaries()[i];
        assert(a.from==b.from && a.repeated==b.repeated && a.seen==b.seen && a.total==b.total);
    }

    std::vector<Visit> visits;
    age=0;
    for(size_t i=0;i<all.size();++i) {
        age=ids.age(age,all[i]);
        if(age<=hold) visits.push_back({0,0,0,0});
        else if(live[i]) visits.push_back({age,capped,0,0});
        else visits.push_back({age,0,.04f,.02f});
    }
    const Summary x=summarize(ids,all,visits,0,int(all.size()));
    assert(!x.mismatched && x.open && x.capped && x.open+x.capped==x.rows);
    assert(!misplaced(ids,all,visits,0));
    const int from=int(all.size())-20;                   // inside the last thought, prefix reused
    std::vector<Visit> tail(visits.begin()+from,visits.end());
    assert(tail[0].flags==capped && !misplaced(ids,all,tail,from));
    tail[0].flags=0;
    assert(misplaced(ids,all,tail,from)==1);
    assert(throws([&]{ misplaced(ids,all,tail,from+1); }));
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

int main() {
    selection(); results(); turning(); gate(); accounting(); exits();
    std::puts("NEMO_LOOP selection, one-pass identity, bound, exit corners and exposure accounting hold");
}
