// Host-only checks that t2-echo acts on stalls only, from the prefix alone.
#include "../src/nemo/echo.hpp"
#include <cassert>
#include <cstdio>
#include <random>
#include <set>

using namespace nemo;
using Tokens=std::vector<int>;
constexpr int BOS=1, EOS=2, OPEN=34, CLOSE=35, TOOLS=9;
const ThinkTokens controls{OPEN,CLOSE,TOOLS};

struct Fixture {
    std::vector<EchoSpan> table;
    EchoHistory echo;
    explicit Fixture(int ctx): table(EchoHistory::capacity_for(ctx)) {
        echo.bind(controls,table.data(),int(table.size()));
    }
};

// The kernel's rule: a span acts on a query at or after its own position.
std::set<int> rows(Veil v,int query) {
    std::set<int> out;
    for(int i=0;i<v.count;++i) {
        const auto& s=v.spans[i];
        assert(s.rows>0 && s.rows<=EchoHistory::block && s.lo>=0 && s.lo+s.rows<s.from);
        if(s.from>query) continue;
        for(int r=0;r<s.rows;++r) assert(out.insert(s.lo+r).second);
    }
    return out;
}

// Direct quadratic definition. Reads only t[0,query-2]: the ID before the
// query is still a guess when speculation launches it.
std::set<int> reference(const Tokens& t,int query) {
    struct Turn { Tokens output; std::vector<std::pair<int,int>> thoughts; bool repeat; };
    std::vector<Turn> done;
    std::set<int> out;
    int begin=0;
    for(int i=0;i<=query-2;++i) {
        if(t[i]!=EOS) continue;
        Turn turn{{},{},false};
        const int first=int(std::find(t.begin()+begin,t.begin()+i,OPEN)-t.begin());
        turn.output.assign(t.begin()+first,t.begin()+i);
        for(int a=first;a<i;++a) {
            if(t[a]!=OPEN) continue;
            int b=a+1;
            while(t[b]!=OPEN && t[b]!=CLOSE && t[b]!=TOOLS && t[b]!=EOS) ++b;
            if(b>a+1 && t[b]!=OPEN) turn.thoughts.push_back({a,b});
        }
        begin=i+1;
        if(!turn.thoughts.empty() && std::count(turn.output.begin(),turn.output.end(),TOOLS))
            for(auto& old:done) turn.repeat|=!old.thoughts.empty() && old.output==turn.output;
        const bool stalled=turn.repeat && !done.empty() && done.back().repeat;
        done.push_back(turn);
        if(!stalled) continue;
        for(auto& old:done) if(old.output==turn.output || old.output==done[done.size()-2].output)
            for(auto& x:old.thoughts) for(int r=x.first;r<x.second;++r) out.insert(r);
    }
    return out;
}

Tokens sequence(int from,int count) {
    Tokens t(count);
    for(int i=0;i<count;++i) t[i]=from+i;
    return t;
}

struct Tape {
    Tokens ids{BOS};
    std::vector<std::pair<int,int>> thoughts;
    void turn(const Tokens& thought,int action,int result=600) {
        const int lo=int(ids.size());
        ids.push_back(OPEN);
        ids.insert(ids.end(),thought.begin(),thought.end());
        thoughts.push_back({lo,int(ids.size())});
        for(int id:{CLOSE,TOOLS,500,action,EOS,7,result,8}) ids.push_back(id);
    }
    // Hidden rows for a query at the end must be exactly these whole thoughts.
    void expect(std::initializer_list<int> hidden) const {
        const int n=int(ids.size());
        std::set<int> expected;
        for(int i:hidden) for(int r=thoughts[i].first;r<thoughts[i].second;++r) expected.insert(r);
        Fixture f(n);
        f.echo.extend(ids.data(),0,n);
        assert(rows(f.echo.at(n),n)==expected);
        assert(reference(ids,n)==expected);
    }
};

const Tokens A=sequence(1000,443), B=sequence(2000,60), C=sequence(3000,60);

void stalls() {
    // An alternating cycle. One repeated turn is not yet a stall.
    Tape t;
    t.turn(A,510); t.turn(B,511); t.turn(C,512); t.turn(A,510);
    t.expect({});
    t.turn(B,511);
    t.expect({0,1,3,4}); // originals too, but not the unrelated thought
    // The veil starts two rows after EOS, never inside the turn itself.
    const int eos=t.thoughts.back().second+4, n=int(t.ids.size());
    assert(t.ids[eos]==EOS);
    Fixture f(n);
    f.echo.extend(t.ids.data(),0,n);
    assert(rows(f.echo.at(eos+1),eos+1).empty());
    assert(rows(f.echo.at(eos+2),eos+2).size()==2*444+2*61);
    // A continued cycle hides each new copy; a novel turn ends the stall.
    t.turn(A,510);
    t.expect({0,1,3,4,5});
    t.turn(C,513);
    t.turn(A,510);
    t.expect({0,1,3,4,5});

    // Period one. A changing clock in the result does not make it progress.
    Tape same;
    same.turn(B,510,600); same.turn(B,510,601);
    same.expect({});
    same.turn(B,510,602);
    same.expect({0,1,2});
}

void ordinary_work() {
    // The same thought before different actions, as in successive reads.
    Tape reads;
    for(int i=0;i<8;++i) reads.turn(B,510+i);
    reads.expect({});
    // The same action after thoughts that share all but the final detail.
    Tape details;
    for(int i=0;i<8;++i) { Tokens x=B; x.back()=4000+i; details.turn(x,510); }
    details.expect({});
    // Verbatim reruns, each after a new edit.
    Tape cycle;
    for(int i=0;i<8;++i) { cycle.turn(C,520+i); cycle.turn(B,510); }
    cycle.expect({});
    // No tool call, or no reasoning.
    Tape plain;
    for(int i=0;i<4;++i) {
        plain.ids.insert(plain.ids.end(),{OPEN,100,101,CLOSE,102,EOS,7});
    }
    for(int i=0;i<4;++i) plain.ids.insert(plain.ids.end(),{TOOLS,500,EOS,7,OPEN,CLOSE,TOOLS,500,EOS,7});
    plain.expect({});
}

// Few distinct turns, so stalls are common, mixed with malformed control order.
void grow(Tokens& t,size_t size,std::mt19937& rng) {
    const int alphabet[]={OPEN,OPEN,CLOSE,TOOLS,EOS,100,100,101};
    while(t.size()<size) {
        if(rng()%6==0) {
            for(int i=0;i<4;++i) t.push_back(alphabet[rng()%8]);
            continue;
        }
        t.push_back(OPEN);
        t.push_back(100+int(rng()%2));
        if(rng()%2) t.push_back(CLOSE);
        for(int id:{TOOLS,500+int(rng()%5==0),EOS,int(600+rng()%3)}) t.push_back(id);
    }
    t.resize(size);
}

void prefix_function() {
    std::mt19937 rng(906);
    size_t exposed=0;
    for(int round=0;round<40;++round) {
        Tokens t{BOS};
        grow(t,240,rng);
        const int size=int(t.size());
        std::vector<std::set<int>> expected;
        for(int q=0;q<=size;++q) expected.push_back(reference(t,q));
        exposed+=expected.back().size();
        Fixture bulk(size),chunks(size),single(size);
        bulk.echo.extend(t.data(),0,size);
        for(int p=0;p<size;) {
            const int n=std::min(size-p,1+int(rng()%17));
            chunks.echo.extend(t.data()+p,p,n);
            p+=n;
        }
        for(int p=0;p<size;++p) {
            single.echo.extend(t.data()+p,p,1);
            single.echo.extend(t.data()+p,p,1); // decode may fall back to forward
            // Every query decode has in flight already has its final veil.
            for(int q=p;q<=std::min(p+2,size);++q) assert(rows(single.echo.at(q),q)==expected[q]);
        }
        for(int q=0;q<=size;++q)
            for(auto* f:{&bulk,&chunks,&single}) assert(rows(f->echo.at(q),q)==expected[q]);
        // A rewind rebuilds from a shorter prefix and may take another suffix.
        const int keep=int(rng()%size);
        Tokens fork(t.begin(),t.begin()+keep);
        grow(fork,size,rng);
        single.echo.reset();
        single.echo.extend(fork.data(),0,size);
        assert(rows(single.echo.at(size),size)==reference(fork,size));
    }
    assert(exposed>0);
}

int main() {
    stalls();
    ordinary_work();
    prefix_function();
    // Every other profile leaves the tracker unbound.
    EchoHistory off;
    const int ids[]={OPEN,100,TOOLS,EOS,OPEN,100,TOOLS,EOS,OPEN,100,TOOLS,EOS};
    off.extend(ids,0,12);
    off.reset();
    assert(!off.at(14).count);
    std::puts("echo history: ok");
}
