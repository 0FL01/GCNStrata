// Profile t2-broad on the host: which rows are widened, in every partition, after a cut and
// behind rejected drafts; the joined softmax.
#include "../src/nemo/think.hpp"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#include <string>
using namespace nemo::broad;

// 1 opens a thought, 3 and 4 ([TOOL_CALLS]) end it, 2 is EOS, 8 ends a tool result,
// 6 a user block, which nothing looks at. 9 is text.
static const nemo::ThinkTokens ids{1,3,4,8};

static void joining() {
    struct Sum { float peak, sum; double out; };
    auto attend=[](const std::vector<float>& logit,const std::vector<float>& value,int from,int to) {
        Sum r{logit[from],0.f,0.};
        for(int i=from;i<to;++i) r.peak=std::max(r.peak,logit[i]);
        for(int i=from;i<to;++i) {
            const float w=std::exp(logit[i]-r.peak);
            r.sum+=w;
            r.out+=double(w)*value[i];
        }
        r.out/=r.sum;
        return r;
    };
    std::mt19937 random(17);
    auto draw=[&] { return float(random()>>8)*0x1p-24f; };
    const int n=64, cut=24;
    // The rows left out weigh less, alike, more; far apart, nothing may overflow.
    for(float lead:{4.f,0.f,-4.f,300.f,-300.f}) {
        std::vector<float> logit(n), value(n);
        for(int i=0;i<n;++i) { logit[i]=8.f*draw()+(i<cut ? lead : 0.f); value[i]=2.f*draw()-1.f; }
        const Sum a=attend(logit,value,0,cut), b=attend(logit,value,cut,n), whole=attend(logit,value,0,n);
        const float share=left_out(a.peak,a.sum,b.peak,b.sum);
        assert(share>=0.f && share<=1.f && std::fabs(a.out+share*(b.out-a.out)-whole.out)<1e-5);
        if(lead==300.f) assert(share==0.f);              // shipped T2's read, bit for bit
        if(lead==-300.f) assert(share==1.f);
    }
}

static Work feed(Work w,int count,int id=9) {
    for(int i=0;i<count;++i) w=ids.work(w,0,id);
    return w;
}
static void limits() {
    assert(std::string(recipe)=="broad2:14,19:4096:8192:2048");
    assert(ids.age(0,1)==1 && ids.age(7,9)==8 && ids.age(7,1)==1 && !ids.age(0,9));
    for(int end:{2,3,4}) assert(!ids.age(7,end));
    // Both to the ID: the size of the batch and the growth since.
    auto exposed=[](Work w,int size,int gap) {
        w=feed(feed(feed(w,size-1),1,8),gap);
        return ids.work(w,1,1).exposed;
    };
    assert(exposed({},bulk,0) && exposed({},bulk,bulk-1));
    assert(!exposed({},bulk-1,0) && !exposed({},bulk,bulk));
    // The same after 490K IDs of older context whose last turn was the model's.
    const Work old=ids.work(ids.work(feed({},490000),0,4),0,2);
    assert(!old.inflow && old.since==bulk && !old.own);
    assert(exposed(old,bulk,0) && !exposed(old,bulk-1,0) && !exposed(old,bulk,bulk));
    // Text alone is no batch, however long.
    assert(!ids.work(feed({},50000),1,1).exposed);
    // The first onset IDs are shipped T2, and an exposed thought stays so to its end.
    Work w=ids.work(feed(feed({},bulk-1),1,8),1,1);
    for(int age=2;age<=3*bulk;++age) { w=ids.work(w,age,9); assert(widened(age,w)==(age>onset)); }
    assert(!widened(0,w));
    // Reopened without a close: a thought of its own, now too far from the batch.
    w=ids.work(w,1,1);
    assert(!w.exposed && !widened(onset+1,w));
}

struct Tape { std::vector<int> all, starts; };
static Tape session() {
    Tape t;
    auto put=[&](int id,int count=1) { t.all.insert(t.all.end(),count,id); };
    auto result=[&](int count) { put(9,count-1); put(8); };
    auto done=[&] { put(9,2); put(2); };                 // the client's own turn
    auto user=[&](int count=6) { put(9,count-1); put(6); };
    auto turn=[&](int thought) {
        t.starts.push_back(int(t.all.size()));
        put(1); put(9,thought-1); put(3); put(4); put(9,19); put(2);
    };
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
    return t;
}

static void coverage() {
    const Tape tape=session();
    const auto& all=tape.all;
    const auto& starts=tape.starts;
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

    for(int tile:{1,7,64,256}) for(int from:{0,starts[1]-1,starts[1]+onset,starts[1]+2500,starts[8]}) {
        Work work=from ? works[from-1] : Work{};
        for(int at=from;at<total;at+=tile) {
            const int n=std::min(tile,total-at);
            const Run run=exposure(ids,all.data()+at,n,at ? ages[at-1] : 0,work);
            for(int i=0;i<n;++i)
                assert((i>=run.at && i<run.at+run.count)==widened(ages[at+i],works[at+i]));
            const Work& e=works[at+n-1];
            assert(work.own==e.own && work.inflow==e.inflow && work.exposed==e.exposed && work.since==e.since);
            for(int wrong:{1,2,3,4,8,9}) {
                Work speculative=work;
                const int age=ids.age(ages[at+n-1],wrong);
                assert(exposure(ids,&wrong,1,ages[at+n-1],speculative).count==
                       widened(age,ids.work(e,age,wrong)));
            }
        }
    }
}

int main() {
    joining();
    limits();
    coverage();
    std::puts("t2-broad exposure, joined softmax and coverage hold");
}
