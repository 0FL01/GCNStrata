// t2-brief on the host: which rows are the brief, which queries carry the prior however a
// prefix was computed, and the bound on the prior. The device kernels call the same rules.
#include "../src/nemo/brief.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
using namespace nemo;
using Ids=std::vector<int>;

// ThinkTokens::age of model.hpp.
struct Think {
    int age(int parent,int id) const {
        return id==34 ? 1 : parent && id!=35 && id!=9 && id!=2 ? parent+1 : 0;
    }
};
static const Think think;
static const brief::Controls controls{17,18,3,4,8};

struct Parent { brief::Opening opening; int age=0; };
static Parent after(const Ids& ids,int n) {
    Parent p;
    for(int i=0;i<n;++i) { p.opening.step(controls,ids[i],i); p.age=think.age(p.age,ids[i]); }
    return p;
}
// Which of rows pos..pos+n carry the prior, computed as one tile.
static std::vector<bool> tile(const Ids& ids,int pos,int n) {
    auto p=after(ids,pos);
    brief::Focus focus;
    focus.mark(think,controls,p.opening,ids.data()+pos,pos,n,p.age);
    const auto whole=after(ids,pos+n);
    assert(p.opening.evidence==whole.opening.evidence && p.opening.count==whole.opening.count);
    std::vector<bool> out(n);
    for(int at=0;at<n;) { // as BasicDSA::batch walks it
        bool on;
        const auto x=focus.stretch(at,n,on);
        assert(x.from==at && x.to>at && x.to<=n);
        for(;at<x.to;++at) out[at]=on;
    }
    if(std::count(out.begin(),out.end(),true)) for(int i=0;i<pos+n;++i)
        assert(focus.rows.has(i)==whole.opening.rows.has(i));
    return out;
}

static Ids conversation(bool results) {
    Ids ids{1,17,1001,1002,18,17,1003,18,5,1004,1005,6,36,1006,37,3,1007,1008,4};
    for(int id:{34,1009,35,9,1010,32,1011,2}) ids.push_back(id);
    if(results) for(int id:{7,1012,8,3,1013,4}) ids.push_back(id); // the status turn is last
    for(int id:{34,1014,1015,35,1016,34,1017,9,1018,2}) ids.push_back(id);
    return ids;
}

static void rows() {
    const Ids ids=conversation(true);
    const auto p=after(ids,int(ids.size())).opening;
    // Two system prompts and the request; no BOS, delimiter, schema, setting or later turn.
    for(int i=0;i<int(ids.size());++i)
        assert(p.rows.has(i)==((ids[i]>=1001 && ids[i]<=1003) || ids[i]==1007 || ids[i]==1008));
    assert(p.rows.has(16) && p.rows.has(17) && !p.rows.has(18));
    const auto on=tile(ids,0,int(ids.size()));
    int age=0;
    bool result=false;
    for(int i=0;i<int(ids.size());++i) {
        age=think.age(age,ids[i]);
        result|=ids[i]==8;
        assert(on[i]==(result && age>0));
    }
    assert(std::count(on.begin(),on.end(),true)==5);
    // Without a tool result every row is T2's.
    const Ids plain=conversation(false);
    const auto off=tile(plain,0,int(plain.size()));
    assert(!std::count(off.begin(),off.end(),true));
    // More pieces than Rows holds, here images in the request: the whole prompt stays T2.
    Ids images{1,3};
    for(int i=0;i<brief::spans+1;++i) { images.push_back(1001); images.push_back(10); }
    for(int id:{4,7,1002,8,34,1003}) images.push_back(id);
    assert(after(images,int(images.size())).opening.overflow);
    const auto none=tile(images,0,int(images.size()));
    assert(!std::count(none.begin(),none.end(),true));
}

// Prefill in any tiles, also from a rewound or restored prefix, and pipelined decode, where
// a draft child that may be wrong runs from a copy of its parent.
static void partitions() {
    std::mt19937 rng(20119);
    const int pool[]={34,35,9,2,7,8,3,4,17,18,10};
    for(int trial=0;trial<400;++trial) {
        Ids ids=conversation(rng()%2);
        for(int n=int(rng()%200);n>0;--n) ids.push_back(rng()%6 ? 1000+int(rng()%50) : pool[rng()%11]);
        if(trial%3==0) std::shuffle(ids.begin(),ids.end(),rng);
        const int n=int(ids.size());
        const auto cold=tile(ids,0,n);
        for(int i=0;i<n;) {
            const int size=std::min(n-i,1+int(rng()%64));
            const auto part=tile(ids,i,size);
            assert(std::equal(part.begin(),part.end(),cold.begin()+i));
            i+=size;
        }
        Parent parent;
        auto one=[&](Parent from,int id,int pos) {
            brief::Focus focus;
            focus.mark(think,controls,from.opening,&id,pos,1,from.age);
            return !focus.runs.empty();
        };
        for(int i=0;i<n;++i) {
            assert(one(parent,ids[i],i)==cold[i]);
            parent.opening.step(controls,ids[i],i);
            parent.age=think.age(parent.age,ids[i]);
            const int draft=rng()%2 || i+1==n ? pool[rng()%11] : ids[i+1];
            const bool on=one(parent,draft,i+1);
            if(i+1<n && draft==ids[i+1]) assert(on==cold[i+1]); // an accepted draft is final
        }
    }
}

static void bound() {
    const int total=2048;
    const float two=std::log(2.f);
    assert(brief::prior(0,total)==0 && brief::prior(total,total)==0 && brief::prior(total/2,total)==0);
    assert(brief::prior(1,total)==two && brief::prior(total/3,total)==two);
    float last=two;
    for(int kept=1;kept<=total;++kept) {
        const float x=brief::prior(kept,total);
        assert(x>=0 && x<=last); // fades out, never jumps back
        last=x;
    }
    for(int i=0;i<=10000;++i) {
        const double p=i/10000., moved=2*p/(1+p)-p;
        assert(moved>=0 && moved<=3-2*std::sqrt(2.)+1e-12);
    }
    assert(brief::covers(14) && brief::covers(19) && !brief::covers(24) && !brief::covers(9));
}

int main() {
    rows();
    partitions();
    bound();
    std::puts("brief: rows, partitions and bound");
}
