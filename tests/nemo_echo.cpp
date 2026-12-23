// Host-only checks that t2-echo eligibility is a function of the prefix alone.
#include "../src/nemo/echo.hpp"
#include <cassert>
#include <cstdio>
#include <random>

using namespace nemo;
using Tokens=std::vector<int>;
constexpr int BOS=1, EOS=2, OPEN=34, CLOSE=35, TOOLS=9, W=EchoHistory::window;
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

// Direct definition without hashing, reading only t[0,query).
std::set<int> reference(const Tokens& t,int query) {
    struct Thought { int lo; Tokens ids; };
    std::vector<Thought> done;
    std::set<int> out;
    int open=-1; size_t turn=0;
    for(int i=0;i<query;++i) {
        const bool stop=t[i]==CLOSE || t[i]==TOOLS || t[i]==EOS;
        if(stop && open>=0) {
            if(i>open+1) done.push_back({open,Tokens(t.begin()+open,t.begin()+i)});
            open=-1;
        }
        if(t[i]==OPEN) open=i;
        if(t[i]!=EOS) continue;
        for(;turn<done.size();++turn) {
            const auto& x=done[turn];
            const int length=int(x.ids.size()), run=std::min(length,W);
            for(int lo=0;lo+run<=length;++lo) {
                bool copied=false;
                for(size_t j=0;j<turn && !copied;++j) {
                    const auto& y=done[j].ids;
                    if(length<W) copied=y==x.ids;
                    else copied=std::search(y.begin(),y.end(),x.ids.begin()+lo,x.ids.begin()+lo+run)!=y.end();
                }
                if(copied) for(int r=0;r<run;++r) out.insert(x.lo+lo+r);
            }
        }
    }
    return out;
}

Tokens sequence(int from,int count) {
    Tokens t(count);
    for(int i=0;i<count;++i) t[i]=from+i;
    return t;
}
Tokens join(std::initializer_list<Tokens> parts) {
    Tokens t;
    for(auto& p:parts) t.insert(t.end(),p.begin(),p.end());
    return t;
}

struct Tape {
    Tokens ids{BOS};
    std::vector<int> start; // opening marker of each thought
    void turn(const Tokens& thought) {
        start.push_back(int(ids.size()));
        ids.push_back(OPEN);
        ids.insert(ids.end(),thought.begin(),thought.end());
        for(int id:{CLOSE,TOOLS,500,501,EOS,7,600,8}) ids.push_back(id); // action, then result
    }
    // Hidden rows for a query at the end, checked against the definition.
    std::set<int> hidden() const {
        const int n=int(ids.size());
        Fixture f(n);
        f.echo.extend(ids.data(),0,n);
        auto out=rows(f.echo.at(n),n);
        assert(out==reference(ids,n));
        return out;
    }
};
void expect(std::set<int>& out,int lo,int count) { for(int i=0;i<count;++i) out.insert(lo+i); }

void repeated_turns() {
    Tokens thought(443);
    for(int i=0;i<443;++i) thought[i]=1000+i%97;
    Tokens other=thought;
    ++other.back();
    Tape t;
    for(auto* x:{&thought,&thought,&other,&thought}) t.turn(*x);
    const int size=int(t.ids.size());
    Fixture f(size);
    f.echo.extend(t.ids.data(),0,size);
    const int eos=t.start[1]+444+4; // OPEN, content, CLOSE, TOOLS, name, args, EOS
    assert(t.ids[eos]==EOS);
    // A repeat keeps its own reasoning through its action and EOS.
    assert(rows(f.echo.at(eos),eos).empty());
    std::set<int> expected;
    expect(expected,t.start[1],444);
    assert(rows(f.echo.at(eos+1),eos+1)==expected);
    // Later copies too, except the one changed ID. Never the first copy, an
    // action or a tool result.
    expect(expected,t.start[2],443);
    expect(expected,t.start[3],444);
    assert(t.hidden()==expected);
}

void near_copies() {
    // Eight distinct 65-ID thoughts that differ only in the final detail.
    const Tokens shared=sequence(1000,62);
    Tape t;
    std::set<int> expected;
    for(int i=0;i<8;++i) {
        t.turn(join({shared,sequence(2000+10*i,3)}));
        if(i) expect(expected,t.start[i],1+62);
    }
    assert(t.hidden()==expected);

    // An insertion and a new beginning keep only the novel IDs eligible.
    const Tokens a=sequence(3000,100);
    const Tokens head(a.begin(),a.begin()+50), tail(a.begin()+50,a.end());
    Tape edit;
    edit.turn(a);
    edit.turn(join({head,sequence(4000,10),tail}));
    edit.turn(join({sequence(5000,40),a}));
    expected.clear();
    expect(expected,edit.start[1],1+50);
    expect(expected,edit.start[1]+1+60,50);
    expect(expected,edit.start[2]+1+40,100);
    assert(edit.hidden()==expected);
}

void not_copies() {
    // Shared text just below one window, at the start or in the middle.
    const Tokens a=sequence(3000,100);
    Tape brief;
    brief.turn(a);
    brief.turn(join({Tokens(a.begin(),a.begin()+W-2),sequence(4000,40)}));
    brief.turn(join({sequence(5000,40),Tokens(a.begin()+20,a.begin()+20+W-1),sequence(6000,40)}));
    assert(brief.hidden().empty());
    // Repetition inside one thought is still that thought's own work.
    Tape inner;
    inner.turn(join({a,a}));
    assert(inner.hidden().empty());
    // Reasoning may quote a tool result, and a result may quote reasoning.
    Tape quote;
    quote.ids.insert(quote.ids.end(),a.begin(),a.end());
    quote.turn(a);
    quote.ids.insert(quote.ids.end(),a.begin(),a.end());
    quote.turn(sequence(7000,100));
    assert(quote.hidden().empty());
}

// Thoughts built from slices of one text, mixed with malformed control order.
void grow(Tokens& t,size_t size,std::mt19937& rng) {
    const int alphabet[]={OPEN,OPEN,CLOSE,TOOLS,EOS,100,100,101};
    while(t.size()<size) {
        if(rng()%3==0) {
            for(int i=0;i<8;++i) t.push_back(alphabet[rng()%8]);
            continue;
        }
        t.push_back(OPEN);
        for(int parts=1+int(rng()%2);parts;--parts) {
            const auto slice=sequence(1000+int(rng()%4)*13,1+int(rng()%80));
            t.insert(t.end(),slice.begin(),slice.end());
        }
        t.push_back(alphabet[2+rng()%3]);
        if(rng()%2) t.push_back(EOS);
    }
    t.resize(size);
}

void prefix_function() {
    std::mt19937 rng(906);
    size_t exposed=0;
    for(int round=0;round<16;++round) {
        Tokens t{BOS};
        grow(t,320,rng);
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
        grow(fork,size,rng);
        single.echo.reset();
        single.echo.extend(fork.data(),0,size);
        assert(rows(single.echo.at(size),size)==reference(fork,size));
    }
    assert(exposed>0);
}

int main() {
    repeated_turns();
    near_copies();
    not_copies();
    prefix_function();
    // Every other profile leaves the tracker unbound.
    EchoHistory off;
    const int ids[]={OPEN,100,EOS,OPEN,100,EOS};
    off.extend(ids,0,6);
    off.reset();
    assert(!off.at(6).count && !off.preview(EOS).count);
    std::puts("echo history: ok");
}
