// Exercise the real asynchronous schedule with cheap, position-tagged rows.
// A chained draft never counts as a committed hidden/token pair.
#include "../src/nemo/runtime/flow.hpp"
#include <cassert>
#include <sstream>
#include <vector>

namespace {
struct Device {
    static constexpr int long_gate=9;
    static constexpr float cutoff=1.5f;
    struct Stage {
        int pos=0;
        std::deque<int> pending;
        void commit() {
            assert(!pending.empty() && pending.front()==pos+1);
            ++pos;
            pending.pop_front();
        }
    } stages[3];
    struct Edge { int pos=-1, id=-1; uint64_t epoch=0; } edges[3][2][3];
    Edge& edge(int d,int p,uint64_t epoch) { return edges[d][epoch%2][p%3]; }
    std::array<int,3> hidden{{-1,-1,-1}};
    int tip=0, row=-1, chosen=-1, wins=0, kept=0, copies=0, fault=-1;
    std::vector<int> mtp=std::vector<int>(4096,-1);
    void stage(int d,int id,int p,bool spec,uint64_t epoch) {
        if (d==1 && p==fault) throw std::runtime_error("injected");
        Stage& s=stages[d];
        assert(p==s.pos+int(s.pending.size())+1);
        if (spec) {assert(s.pending.size()<2);s.pending.push_back(p);}
        else {assert(s.pending.empty());s.pos=p;}
        if (d) verify(d-1,p,id,epoch);
        if ((p+d)%7==0) std::this_thread::yield();
        edge(d,p,epoch)={p,id,epoch};
    }
    void verify(int d,int p,int id,uint64_t epoch) {
        const auto v=edge(d,p,epoch);
        assert(v.id==id && v.pos==p && v.epoch==epoch);
    }
    void tail(int id,int p,uint64_t epoch) {verify(2,p,id,epoch);hidden[p%3]=p;}
    void head(int,int p) {assert(tip+1==p && hidden[p%3]==p);tip=p;}
    void step_previous(int id,int r) {assert(tip==r);step(r,id,r);}
    void step(int h,int id,int r) {
        assert(h==r && (!h || hidden[h%3]==h));
        mtp[r]=id;row=r;chosen=1000+r+2;
    }
    void chain(int id,int r) {
        assert(row==r-1 && id>=0);mtp[r]=-2;row=r;chosen=r+2;
    }
    float gap() const {return row%4==0 ? 1.f : 2.f;}
    int pick(int r,bool,bool restart,int window) {
        assert(r==row && (restart || window==r-1+(chosen>=1000+r+2)));
        return restart ? r+2 : chosen;
    }
    void append(int id,int r) {assert(tip==r);mtp[r]=id;}
    void forward(int id) {append(id,tip);++tip;for(auto& s:stages) s.pos=tip;}
    void fence() {}
    int window() const {return tip;}
    int copy(int,int) const {return tip%13==0 ? tip+3 : -1;}
    void copied() {++copies;}
    void commit(int d) {stages[d].commit();}
    void flush(int d) {stages[d].pending.clear();}
    void sibling(int id,int p,uint64_t epoch) {
        auto& pending=stages[0].pending;
        assert(pending.size()==1 && pending.front()==p);
        pending.push_back(p);edge(0,p+1,epoch)={p,id,epoch};
    }
    void restore(int) {++kept;}
    void adopt(int p,uint64_t old,uint64_t epoch) {
        auto& s=stages[0];assert(s.pending.size()==2);s.pending.pop_front();s.commit();
        auto v=edge(0,p+1,old);assert(v.pos==p && v.epoch==old);
        v.epoch=epoch;edge(0,p,epoch)=v;++wins;
    }
    void checked(bool b) {assert(b);}
};
using Flow=d13::Flow<Device>;

void exercise(bool late) {
    Device d;
    Flow f(d,late);
    constexpr int ctx=2048;
    std::vector<int> expected;
    for (int p=1;p<ctx;++p) {
        const int id=p+(p%8==6 ? 1000 : (p%37==0 ? 2000 : 0));
        expected.push_back(id);
        const int guess=f.decode(id,p,ctx);
        assert(guess==-1 || guess==p+1);
        if (p%11==0) f.quiet(p);
        if (p%31==0 || p+1==ctx) {
            f.halt(p);
            for (auto& s:d.stages) assert(s.pos==p && s.pending.empty());
            assert(std::equal(expected.begin(),expected.end(),d.mtp.begin()));
        }
    }
    assert(d.wins && d.kept && d.copies);
    f.shutdown();
    std::ostringstream out;f.report(out);
    assert(out.str().find("d13 pass n=")!=std::string::npos);
}
void failure() {
    Device d;d.fault=3;Flow f(d,false);
    try {for(int i=1;i<10;++i) f.decode(i,i,20);assert(false);}
    catch(const std::runtime_error& x) {f.abandon();assert(std::string(x.what())=="injected");}
}
}
int main() {exercise(false);exercise(true);failure();}
