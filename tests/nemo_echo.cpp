// Host-only checks that t2-echo eligibility is a function of the prefix alone.
#include "../src/nemo/echo.hpp"
#include <cassert>
#include <cstdio>
#include <random>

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

// Direct quadratic definition, reading only t[0,query).
std::set<int> reference(const Tokens& t,int query) {
    struct Thought { int lo,hi; Tokens ids; };
    std::vector<Thought> done;
    std::set<int> out;
    int open=-1; size_t turn=0;
    for(int i=0;i<query;++i) {
        const bool stop=t[i]==CLOSE || t[i]==TOOLS || t[i]==EOS;
        if(stop && open>=0) {
            if(i>open+1) done.push_back({open,i,Tokens(t.begin()+open+1,t.begin()+i)});
            open=-1;
        }
        if(t[i]==OPEN) open=i;
        if(t[i]!=EOS) continue;
        for(;turn<done.size();++turn)
            for(size_t j=0;j<turn;++j) if(done[j].ids==done[turn].ids) {
                for(int r=done[turn].lo;r<done[turn].hi;++r) out.insert(r);
                break;
            }
    }
    return out;
}

void add_turn(Tokens& t,const Tokens& thought) {
    t.push_back(OPEN);
    t.insert(t.end(),thought.begin(),thought.end());
    for(int id:{CLOSE,TOOLS,500,501,EOS,7,600,8}) t.push_back(id); // action, then result
}

void repeated_turns() {
    Tokens thought(443),other;
    for(int i=0;i<443;++i) thought[i]=1000+i%97;
    other=thought; ++other.back();
    Tokens t{BOS};
    std::vector<int> start;
    for(auto* x:{&thought,&thought,&other,&thought}) { start.push_back(int(t.size())); add_turn(t,*x); }
    Fixture f(int(t.size()));
    f.echo.extend(t.data(),0,int(t.size()));
    const int size=int(t.size());
    const int eos=start[1]+444+4; // OPEN, content, CLOSE, TOOLS, name, args, EOS
    assert(t[eos]==EOS);
    // A repeat keeps its own reasoning through its action and EOS.
    assert(rows(f.echo.at(eos),eos).empty());
    auto hidden=rows(f.echo.at(eos+1),eos+1);
    assert(hidden.size()==444 && *hidden.begin()==start[1] && *hidden.rbegin()==start[1]+443);
    // One changed token is progress: only the exact repeats are hidden, never
    // the first copy, an action or a tool result.
    hidden=rows(f.echo.at(size),size);
    assert(hidden.size()==888);
    for(int r:hidden) assert((r>=start[1] && r<start[1]+444) || (r>=start[3] && r<start[3]+444));
}

void prefix_function() {
    std::mt19937 rng(906);
    const int alphabet[]={OPEN,OPEN,CLOSE,TOOLS,EOS,100,100,101};
    size_t exposed=0;
    for(int round=0;round<60;++round) {
        Tokens t{BOS};
        while(t.size()<240) t.push_back(alphabet[rng()%8]);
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
            // A right or wrong guess must neither differ nor leave a trace.
            assert(rows(single.echo.preview(t[p]),p+1)==expected[p+1]);
            Tokens wrong(t.begin(),t.begin()+p);
            wrong.push_back(t[p]==EOS ? 100 : EOS);
            assert(rows(single.echo.preview(wrong[p]),p+1)==reference(wrong,p+1));
            single.echo.extend(t.data()+p,p,1);
            single.echo.extend(t.data()+p,p,1); // decode may fall back to forward
        }
        for(int q=0;q<=size;++q)
            for(auto* f:{&bulk,&chunks,&single}) assert(rows(f->echo.at(q),q)==expected[q]);
        // A rewind rebuilds from a shorter prefix and may take another suffix.
        const int keep=int(rng()%size);
        Tokens fork(t.begin(),t.begin()+keep);
        while(fork.size()<240) fork.push_back(alphabet[rng()%8]);
        single.echo.reset();
        single.echo.extend(fork.data(),0,int(fork.size()));
        assert(rows(single.echo.at(size),size)==reference(fork,size));
    }
    assert(exposed>0);
}

int main() {
    repeated_turns();
    prefix_function();
    // Every other profile leaves the tracker unbound.
    EchoHistory off;
    const int ids[]={OPEN,100,EOS,OPEN,100,EOS};
    off.extend(ids,0,6);
    assert(!off.at(6).count && !off.preview(EOS).count);
    std::puts("echo history: ok");
}
