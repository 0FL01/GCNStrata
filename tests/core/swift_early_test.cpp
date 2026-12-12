// CPU only: c++ -std=c++17 tests/core/swift_early_test.cpp -o swift-early-test
#include "../../src/core/swift_early_contract.hpp"
#include <cassert>
#include <initializer_list>
#include <limits>

namespace swift = strata::core::swift;
struct Sampling {
    bool greedy = true, logit_bias = false;
    int penalty_last_n = 0;
    float temperature = 0, penalty_repeat = 1, penalty_freq = 0, penalty_present = 0;
};

int main() {
    using A = swift::Admission;
    using swift::admit;
    assert(admit(nullptr,false,false,true,false,false)==A::off);
    assert(admit("0",false,false,true,false,false)==A::off);
    assert(admit("1",false,false,true,false,false)==A::on);
    assert(admit("yes",false,false,true,false,false)==A::invalid);
    assert(admit("1",false,false,false,false,false)==A::invalid);
    assert(admit("1",false,false,true,true,false)==A::invalid);
    assert(admit("1",false,false,true,false,true)==A::invalid);
    assert(admit("1",true,false,false,false,false)==A::off); // bare T1
    assert(admit("1",false,true,false,false,false)==A::off); // forced tape, no HEAD4
    Sampling s;
    assert(swift::neutral(s,false,false));
    assert(!swift::neutral(s,true,false) && !swift::neutral(s,false,true));
    s.penalty_repeat=1.1f; assert(!swift::neutral(s,false,false));
    s={}; s.penalty_last_n=64; assert(!swift::neutral(s,false,false));
    s={}; s.penalty_present=1; assert(!swift::neutral(s,false,false));
    s={}; s.penalty_freq=1; assert(!swift::neutral(s,false,false));
    s={}; s.logit_bias=true; assert(!swift::neutral(s,false,false));
    s={}; s.greedy=false; assert(!swift::neutral(s,false,false));
    s={}; assert(swift::neutral(s,false,false));

    struct Pick { float value; int id, bad; } pick{1,7,0};
    assert(swift::normalize(pick,8));
    pick={1,8,0}; assert(!swift::normalize(pick,8) && pick.id==0);
    pick={1,-1,0}; assert(!swift::normalize(pick,8));
    pick={1,7,1}; assert(!swift::normalize(pick,8));
    pick={std::numeric_limits<float>::quiet_NaN(),0,0}; assert(!swift::normalize(pick,8));
    pick={-std::numeric_limits<float>::infinity(),8,1}; assert(!swift::normalize(pick,8) && pick.id==0);

    using R = swift::Recovery;
    assert(swift::recovery(nullptr)==R::off && swift::recovery("0")==R::off);
    assert(swift::recovery("1")==R::reuse && swift::recovery("audit")==R::audit);
    assert(swift::recovery("yes")==R::invalid);
    struct Payload {
        int steps=7, tokens[2]={0,1}, top_ids[2]={1,0};
        float unary[2]={0,1}, prob[2]={1,1};
    } r;
    assert(swift::valid_payload(r,8));
    r.steps=6; assert(!swift::valid_payload(r,8));
    r={}; r.tokens[1]=-1; assert(!swift::valid_payload(r,8));
    r={}; r.top_ids[1]=8; assert(!swift::valid_payload(r,8));
    r={}; r.unary[1]=NAN; assert(!swift::valid_payload(r,8));
    r={}; r.unary[0]=INFINITY; assert(!swift::valid_payload(r,8));
    r={}; r.prob[1]=NAN; assert(!swift::valid_payload(r,8));

    const int next[]={10,20};
    for (int depth : {1,2}) {
        const int picks[]={depth==1 ? 30 : 10,30};
        swift::Lease base;
        base.begin(2047);
        assert(!base.offer(next,next));
        assert(base.offer(next,picks) && base.rows==depth && base.correction==30);
        for (auto mode : {R::off,R::reuse,R::audit})
        for (bool early : {false,true})
        for (int j=0;j<=17;++j) {
            auto l=base;
            if (j==15) l.invalidate(); // aborted before drain
            const bool ready=l.finish(j==1 ? 3-depth : depth,early,j!=2,base.epoch+(j==14),j==3,mode);
            assert(ready==((early || mode!=R::off) && j!=2 && j!=3 && j!=14 && j!=15));
            if (j==16) assert(!l.finish(depth,true,true,base.epoch,false,mode));
            if (j==4) l.invalidate(); // reset/gap
            if (j==5) l.begin(2047); // same position, later epoch
            // Bad rejection depth, truncated keep, forced replacement token, stale KV,
            // non-B8, stale completion, nonfinite return and STOP all fail closed.
            const bool hit=l.take(2047+(j==6),depth+(j==7),depth-1+(j==8),30+(j==9),j==10 ? 7 : 8,
                                  2047+depth+(j==11),base.epoch+(j==12),j==13,j==17);
            assert(hit==(j==0 && (early || mode!=R::off)));
            assert(!l.finish(depth,true,true,base.epoch,false,mode));
            assert(!l.take(2047,depth,depth-1,30,8,2047+depth,base.epoch,false,false));
        }
        base.finish(depth,true,true,base.epoch,false,R::off);
        assert(!base.take(2047,depth,depth-1,30,8,2047+depth,base.epoch,false,true));
    }
    for (unsigned fail=0;fail<4;++fail) {
        swift::Drain state;
        unsigned joined=0;
        const bool safe=state.close([&]{ joined|=1; return !(fail&1); },[&]{ joined|=2; return !(fail&2); });
        assert(joined==3 && safe==(fail==0));
        assert(state.close([]{return true;},[]{return true;})==safe); // sticky retention
    }
}
