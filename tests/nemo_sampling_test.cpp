// g++ -O3 -std=c++17 tests/nemo_sampling_test.cpp -o nemo_sampling_test
#include "../src/nemo/sampling.hpp"
#include "../src/nemo/think.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>

// Independent full-vocabulary oracle: materialize every ID's cumulative mass
// and linearly find the first interval strictly above the seeded draw.
static int reference_full(const std::vector<float>& scores, double temp, uint64_t seed) {
    const double peak=*std::max_element(scores.begin(),scores.end());
    std::vector<double> cdf(scores.size());
    std::transform(scores.begin(),scores.end(),cdf.begin(),[&](double x){return std::exp((x-peak)/temp);});
    std::partial_sum(cdf.begin(),cdf.end(),cdf.begin());
    std::mt19937_64 rng(seed);
    const double target=std::ldexp(double(rng()>>11),-53)*cdf.back();
    return int(std::find_if(cdf.begin(),cdf.end(),[&](double x){return x>target;})-cdf.begin());
}

// Preserve the original materialized Session::sample reference for ranked paths.
static int reference(const std::vector<float>& scores, double temp, double p, int k,
                     uint64_t seed, double min_p) {
    using Tokens=std::vector<int>;
    const int vocab=int(scores.size());
    if (!temp || k==1) return int(std::max_element(scores.begin(),scores.end())-scores.begin());
    if (!k && p==1 && !min_p) return reference_full(scores,temp,seed);
    if (!k) k=vocab;
    Tokens order(vocab); std::iota(order.begin(),order.end(),0);
    auto better=[&](int a,int b){return scores[a]!=scores[b]?scores[a]>scores[b]:a<b;};
    // Relative floor after temperature, before normalizing for top-p.
    // Avoid sorting the entire Tekken vocabulary at the recommended floor.
    if (min_p>0) {
        double peak=*std::max_element(scores.begin(),scores.end());
        auto end=std::partition(order.begin(),order.end(),[&](int i){
            return (double(scores[i])-peak)/temp>=std::log(min_p);
        });
        order.erase(end,order.end());
        k=std::min(k,int(order.size()));
    }
    if (k<int(order.size())) std::nth_element(order.begin(),order.begin()+k,order.end(),better);
    std::sort(order.begin(),order.begin()+k,better);
    std::vector<double> cdf(k);
    double mass=0;
    for (int i=0;i<k;++i) cdf[i]=mass+=std::exp((double(scores[order[i]])-scores[order[0]])/temp);
    int last=int(std::lower_bound(cdf.begin(),cdf.end(),p*mass)-cdf.begin());
    double u=double(std::mt19937_64(seed)()>>11)*0x1.0p-53;
    return order[std::min(last,int(std::upper_bound(cdf.begin(),cdf.begin()+last+1,u*cdf[last])-cdf.begin()))];
}

static void check(const std::vector<float>& scores, double temp, double p, int k,
                  uint64_t seed, double min_p, int repeats=1) {
    using Clock=std::chrono::steady_clock;
    double old_us=0, new_us=0;
    for (int i=0;i<repeats;++i) {
        auto start=Clock::now();
        int expected=reference(scores,temp,p,k,seed+i,min_p);
        auto mid=Clock::now();
        int actual=nemo::sample_cpu(scores,temp,p,k,seed+i,min_p);
        auto end=Clock::now();
        old_us+=std::chrono::duration<double,std::micro>(mid-start).count();
        new_us+=std::chrono::duration<double,std::micro>(end-mid).count();
        if (expected!=actual) {
            std::fprintf(stderr,"n=%zu temp=%g p=%g k=%d seed=%llu min_p=%g: expected %d got %d\n",
                         scores.size(),temp,p,k,(unsigned long long)(seed+i),min_p,expected,actual);
            std::exit(1);
        }
    }
    if (repeats>1) std::printf("n=%zu p=%g k=%d min_p=%g mean us: reference %.1f sample_cpu %.1f\n",
                               scores.size(),p,k,min_p,old_us/repeats,new_us/repeats);
}

static void check_brake() {
    using namespace nemo;
    const ThinkTokens ids{10,11,12};
    int age=-1;
    for(int id:{7,10,7,8,10}) age=think_age(ids,age,id);
    assert(age==0);
    for(int i=1;i<=192;++i) {
        age=think_age(ids,age,7);
        assert(age==i);
        if(i<=32) assert(brake_bonus(age,2.5f)==0);
    }
    for(int id:{ids.close,ids.tools,2}) assert(think_age(ids,age,id)==-1);
    assert(think_age(ids,-1,7)==-1 && brake_bonus(-1,2.5f)==0);
    assert(brake_bonus(112,2.5f)==1.25f && brake_bonus(50000,2.5f)==2.5f);
    const float bonus=brake_bonus(age,2.5f);
    assert(brake_score(4,12,bonus)==4 && brake_score(6,12,bonus)==7.25f);
    std::vector<float> scores(64,-100);
    scores[5]=12;
    scores[ids.close]=brake_score(10,12,bonus);
    assert(sample_cpu(scores,0,1,0,42,0)==ids.close);
    check(scores,0.6,0.95,32,42,0.02);
    scores[ids.close]=brake_score(9,12,bonus);
    assert(sample_cpu(scores,0,1,0,42,0)==5);
}

static void check_action() {
    using nemo::ActionPolicy;
    for(auto invalid:{"action:","action:1.1","action:-1.1","action:nan","action:0:think","action:0+1"}) {
        try { ActionPolicy p(invalid); assert(false); } catch(const std::runtime_error&) {}
    }
    assert(!ActionPolicy("exit:0:0").enabled && !ActionPolicy("off").enabled);
    assert(ActionPolicy("action:+0.25").gain==0.25f && ActionPolicy("action:-0.25").gain==-0.25f);
    for(auto invalid:{"dal:","dal:1.1","dal:nan","dal:0:1"}) {
        try { ActionPolicy p(invalid); assert(false); } catch(const std::runtime_error&) {}
    }
    const nemo::ThinkTokens controls{10,11,9,20,30};
    // Neutral tool calls, THINK, close, tool selection and long arguments,
    // EOS, another thought and turn boundaries even without a preceding EOS.
    const int ids[]={1,9,32,10,1000,11,9,1000,32,1001,1002,1003,1004,1005,1006,1007,1008,1009,
                     2,1000,10,11,10,11,20,11,21,11,30,11,31,11,1};
    for(auto name:{"action:0","action:1","action:-1","dal:0","dal:-.25"}) {
        ActionPolicy p(name);
        assert(p.frozen==(name[0]=='d'));
        auto active=[&](int n){ return p.active(ids,n,controls,21,31); };
        auto expected=[](int n){ return (n>=6 && n<=18) || (n>=22 && n<=32 && n%2==0); };
        const int size=sizeof(ids)/sizeof(int);
        for(int n=0;n<=size;++n) assert(active(n)==expected(n));
        for(int n=size;n>=0;--n) {
            p.discard();
            assert(active(n)==expected(n));
            assert(active(n)==expected(n)); // repeated digest
            if(n<size) assert(active(n+1)==expected(n+1));
        }
        p.discard();
        assert(active(18));
        p.discard();
        assert(!active(4));
    }
}

static void check_exit() {
    using namespace nemo;
    for(auto invalid:{"exit:","exit:1","exit:0:1.1","exit:-5:0","exit:0:nan","exit:0:0:1","exit:0+1"}) {
        try { ExitPolicy p(invalid); assert(false); } catch(const std::runtime_error&) {}
    }
    const ExitPolicy off("off"), t1("exit:1:0"), t2("exit:1:0.5"), reverse("exit:0:-1");
    assert(!off.probe(32,5,11));
    for(auto policy:{t1,t2}) {
        assert(!policy.probe(-1,5,11) && !policy.probe(31,5,11));
        assert(policy.probe(32,5,11) && !policy.probe(32,11,11));
        assert(policy.near(6,12) && !policy.near(5.99f,12));
    }
    assert(t1.correct(10,14)==11 && t2.correct(10,14)==13);
    assert(t2.correct(10,30)==14 && t2.correct(10,-10)==6 && reverse.correct(10,13)==7);
    std::vector<float> scores(64,-100);
    scores[5]=12;
    for(auto policy:{t1,t2}) {
        scores[11]=policy.correct(10,14);
        assert(sample_cpu(scores,0,1,0,42,0)==(policy.mix ? 11 : 5));
        check(scores,0.6,0.95,32,42,0.02);
    }
}

int main(int argc, char**) {
    check_action();
    check_exit();
    check_brake();
    std::mt19937_64 rng(42);
    for (int n:{1,7,256,257,4095,4096,8193}) {
        std::vector<float> scores(n);
        for (int trial=0;trial<80;++trial) {
            for (float& x:scores) {
                if (trial%3==0) x=(rng()&1)?0.0f:-0.0f;
                else if (trial%3==1) x=float(int(rng()%13)-6);
                else x=std::uniform_real_distribution<float>(-5,5)(rng);
            }
            for (int k:{0,1,2,40,256,257,n}) if (k<=n) {
                double floor[]={0,1,0.05,std::exp(-2.0)};
                double p[]={1,0.5,0.95,1e-20,0.9999999999999999};
                check(scores,trial%11==0?0:1,p[trial%5],k,rng(),floor[trial%4]);
            }
        }
    }
    float max=std::numeric_limits<float>::max();
    check({-max,max,max,0},1e-300,1,0,42,0.1);
    // Seed 42 draws ~0.755: the higher logit wins in ID order, not rank order.
    if (nemo::sample_cpu({0,1},1,1,0,42,0)!=1 || nemo::sample_cpu({0,1},1,1,2,42,0)!=0)
        return 1;
    std::vector<float> sparse(513,-max);
    sparse[256]=sparse[512]=max;
    for (uint64_t seed=0;seed<32;++seed) check(sparse,1e-300,1,0,seed,0);
    std::normal_distribution<float> normal(0,3);
    for (int n:{131072,262144}) {
        std::vector<float> scores(n);
        for (float& x:scores) x=normal(rng);
        check(scores,0.8,1,0,rng(),0,argc>1?30:1);
        for (int k:{0,40,1024}) for (double floor:{0.0,0.05})
            check(scores,0.8,0.95,k,rng(),floor,argc>1?10:1);
    }
    std::puts("Nemo CPU sampling parity OK");
}
