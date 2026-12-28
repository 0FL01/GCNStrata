#pragma once
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace nemo {
// No persistent index: a redraw, RAM donor or rewind supplies a new window.
// Only text from the current segment can vote. The query ends in the drawn
// (possibly provisional) token, then, for deeper lanes, the chosen ancestors.
struct Cascade {
    enum Rule { None, Ordinal, Binding, Consensus, Run, Rules };
    struct Pick { int id=-1; Rule rule=None; };
    struct Trial { Rule rule=None; int mtp=-1, level=0; };
    struct Score {
        long n=0,agree=0,both=0,win=0,loss=0;
        void add(bool same,bool chosen,bool original) {
            ++n; agree+=same; both+=chosen && original;
            win+=chosen && !original; loss+=!chosen && original;
        }
        void print(const char* name) const {
            std::cerr<<"cascade "<<name<<" n="<<n<<" agree="<<agree<<" both_hit="<<both
                     <<" win="<<win<<" loss="<<loss<<" other="<<n-both-win-loss<<'\n';
        }
    };
    std::array<Score,Rules> by_rule{};
    std::array<Score,3> by_level{};
    long starts=0,early=0,recovered=0;
    void resolve(Trial t,int chosen,int exact) {
        if (!t.rule || t.mtp<0) return;
        for (auto* score:{&by_rule[t.rule],&by_level[t.level]})
            score->add(chosen==t.mtp,chosen==exact,t.mtp==exact);
    }
    void report() const {
        std::cerr<<"cascade restart="<<starts<<" early_B="<<early<<" early_after_side="<<recovered<<'\n';
        const char* names[]={"none","ordinal","binding","consensus","run"};
        for (int i=1;i<Rules;++i) by_rule[i].print(names[i]);
        by_level[0].print("B"); by_level[1].print("C"); by_level[2].print("D");
    }
    static bool enabled() {
        const char* p=std::getenv("NEMO_D19_CASCADE");
        return p && p[0]=='1' && !p[1];
    }

    struct Window {
        static constexpr int limit=4096;
        std::vector<int> ids;
        Window(const std::vector<int>& history,int drawn) {
            auto end=history.end(),begin=end;
            while (begin!=history.begin() && end-begin<limit && begin[-1]>=1000) --begin;
            ids.reserve(size_t(end-begin)+3);
            ids.assign(begin,end);
            ids.push_back(drawn);
        }
    };
    // Recognise scalar slots, not arbitrary vocabulary ID arithmetic. Include
    // the space convention in the type: " x" cannot bind an unspaced name.
    struct Atom { int type=0,value=0; };
    static Atom atom(const std::string& p) {
        const size_t i=!p.empty() && p[0]==' ';
        if (p.size()!=i+1) return {};
        const char c=p[i];
        const int group=c>='0' && c<='9' ? 1 : c>='a' && c<='z' ? 2 : c>='A' && c<='Z' ? 3 : 0;
        return group ? Atom{group+int(i)*3,c} : Atom{};
    }
    // Infer a loop index from three already completed slots. Every intervening
    // token must repeat at the same phase. Lookup is precomputed once; an
    // unknown or out-of-range successor cannot enter a lane.
    std::array<std::array<int,128>,7> symbols{};
    void init(const std::vector<std::string>& pieces) {
        for (int i=1000;i<int(pieces.size());++i) {
            auto a=atom(pieces[i]);
            if (a.type) symbols[a.type][a.value]=i;
        }
    }
    // Ragged lists: require three indices with the same left delimiter
    // and right punctuation. The bodies need not repeat or have equal length.
    int list(const std::vector<int>& x,const std::vector<std::string>& pieces) const {
        const int n=int(x.size());
        const auto& anchor=pieces[x.back()];
        if (anchor.empty() || (anchor.back()!='\n' && anchor!="," && anchor!=";")) return -1;
        int close=-1,step=0,count=0;
        Atom last;
        for (int j=n-2;j>=std::max(0,n-256);--j) if (x[j]==x.back()) {
            if (j+2>=n) return -1;
            auto value=atom(pieces[x[j+1]]);
            if (!value.type) return -1;
            if (!count) {
                close=x[j+2];
                const auto& p=pieces[close];
                if (p!="." && p!=")" && p!=":" && p!=",") return -1;
                last=value;
            } else {
                if (x[j+2]!=close || value.type!=last.type) return -1;
                if (count==1) step=last.value-value.value;
                if (std::abs(step)!=1 || last.value-value.value!=count*step) return -1;
                if (count==2) return symbols[last.type][last.value+step];
            }
            ++count;
        }
        return -1;
    }
    Pick predict(const Window& window,const std::vector<std::string>& pieces) const {
        const auto& x=window.ids;
        const int n=int(x.size());
        if (int id=list(x,pieces);id>0) return {id,Ordinal};
        for (int p=2;p<=std::min(n/3,96);++p) {
            if (x[n-1]!=x[n-1-p] || x[n-p]==x[n-2*p]) continue;
            auto a=atom(pieces[x[n-3*p]]), b=atom(pieces[x[n-2*p]]), c=atom(pieces[x[n-p]]);
            if (!a.type || a.type!=b.type || b.type!=c.type || c.value-b.value!=b.value-a.value ||
                std::abs(c.value-b.value)!=1) continue;
            if (!std::equal(x.end()-p+1,x.end(),x.end()-2*p+1) ||
                !std::equal(x.end()-p+1,x.end(),x.end()-3*p+1)) continue;
            int next=symbols[a.type][2*c.value-b.value];
            if (next) return {next,Ordinal};
        }
        // Match suffixes right-to-left. One alpha-renamed scalar can recur
        // anywhere, including in the continuation. Competing templates with
        // nearly equal support veto one another. Require independent examples
        // for short contexts, never extrapolate from a lone short match.
        int best=0,token=-1,rival=0,votes=0,last=n;
        bool bound=false;
        for (int j=n-1;j>=3;--j) {
            if (x[j-1]!=x[n-1] && (x[j-2]!=x[n-2] || x[j-3]!=x[n-3])) continue;
            int from=-1,to=-1,len=0,exact=0;
            for (;len<std::min({j,n-j,32});++len) {
                int a=x[j-1-len],b=x[n-1-len];
                if (a==b) {
                    if (a==from || a==to) break;
                    ++exact;
                } else if (from<0) {
                    auto kind=atom(pieces[a]).type;
                    if (!kind || kind!=atom(pieces[b]).type) break;
                    from=a; to=b;
                } else if (a!=from || b!=to) break;
            }
            const int score=exact-(from>=0);
            if (score<3) continue;
            const int next=x[j]==from ? to : x[j];
            if (next!=token && score>best) {
                rival=best; token=next; votes=0; last=n;
            }
            if (next!=token) { rival=std::max(rival,score); continue; }
            if (score>best) { best=score; bound=from>=0; }
            if (last-j>=3) { ++votes; last=j; }
        }
        if (best<=rival+1) return {};
        if (bound && best>=5) return {token,Binding};
        if (votes>=3 || (votes>=2 && best>=4)) return {token,Consensus};
        if (best>=7) return {token,Run};
        return {};
    }
};
} // namespace nemo
