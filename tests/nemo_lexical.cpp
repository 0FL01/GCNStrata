#include "../src/nemo/lexical.hpp"
#include <cassert>
using namespace nemo::lexical;
int main() {
    constexpr int n=262144, rows=n/4;
    std::vector<unsigned char> inlex(n,1);
    inlex[1500]=0;
    std::array<int8_t,1000> controls{};
    controls[31]=-1; controls[32]=1;
    // Only deferred Engram/MI50 picks on an already masked prefix.
    // Explicit zero (including Forecast) and all other policies stay full.
    for (bool defer:{false,true}) for (bool masked:{false,true})
        for (bool graft:{false,true}) for (int foreign:{0,1,64}) {
            auto mode=defer && masked && graft && !foreign ? Pick::masked : Pick::full;
            auto* tags=graft ? &controls : nullptr;
            assert(restart(defer,masked,foreign,inlex,tags,31)==mode);
            assert(restart(defer,masked,foreign,inlex,tags,1000,n-1)==mode);
        }
    for (int stop:{32,1500}) {
        assert(restart(true,true,0,inlex,&controls,stop)==Pick::full);
        assert(restart(true,true,0,inlex,&controls,stop,31)==Pick::full);
        assert(restart(true,true,0,inlex,&controls,1000,stop)==Pick::full);
    }
    std::vector<int> ids;
    int d=0;
    for (int count:{48891,34149,32574,15458}) {
        for (int i=0;i<count;++i) ids.push_back(d*rows+int(int64_t(i)*rows/count));
        ++d;
    }
    auto packs=plan(n,ids);
    // Check full coverage, shared Q3 and Q2 restart in physical row order,
    // including the odd split rotation (move a Q2 row to Q1).
    for (bool odd:{false,true}) {
        auto x=ids;
        if (odd) *std::lower_bound(x.begin(),x.end(),2*rows)=2*rows-1;
        auto layout=plan(n,x);
        auto& b=layout.back();
        auto c=place_cold(n,x,b);
        auto& v=b.tokens;
        assert(v.size()%2==0 && std::equal(c.begin(),c.end(),v.begin()+rows/2));
        if (!odd) assert(v.size()==size_t(rows*2+b.spill+48032));
        std::vector<int> q(v.end()-rows,v.end());
        std::sort(q.begin(),q.end());
        for(int i=0;i<rows;++i) assert(q[i]==2*rows+i);
        auto& q2=layout[2];
        const auto size=v.size();
        auto order=fold_restart(n,layout);
        assert(v.size()==size+q2.spill && v.size()%2==0);
        assert(std::equal(c.begin(),c.end(),v.begin()+rows/2));
        // Every target and both full replicas must scatter to exactly the
        // same slots as the unpermuted four-quarter graph, even on ties.
        auto canonical=[&](const Bank& bank,int offset,int quarter) {
            auto map=quarter_map(bank,offset,quarter,rows);
            std::vector<int> slots(rows,-1);
            for (int j=0;j<rows;++j) slots[map[j]]=bank.tokens[offset+j];
            for (int j=0;j<rows;++j) assert(slots[j]==quarter*rows+j);
        };
        for (int i=0;i<4;++i) canonical(layout[i],layout[i].spill,i);
        canonical(layout[1],0,1);
        canonical(b,int(v.size())-rows-q2.spill,2);
        std::vector<int> joined(n/2,-1), reference;
        for (auto& bank:layout)
            reference.insert(reference.end(),bank.tokens.begin(),bank.tokens.begin()+rows/2);
        std::copy_n(layout[0].tokens.begin(),rows/2,joined.begin());
        std::copy_n(layout[1].tokens.begin(),rows/2,joined.begin()+rows/2);
        for (int j=0;j<rows;++j) {
            int id=j<rows/2 ? v[j] : v[v.size()-rows+j];
            joined[rows+order[j]]=id;
        }
        std::sort(reference.begin()+rows,reference.end());
        assert(joined==reference && std::is_sorted(joined.begin(),joined.begin()+rows));
        std::sort(joined.begin(),joined.end());
        assert(joined==x);
        auto extra=layout;
        auto priority=simplex_order(x,extra);
        for (int j=0;j<4;++j) {
            const auto& original=layout[j].tokens;
            assert(std::equal(original.begin(),original.end(),extra[j].tokens.begin()));
        }
        std::vector<int> scored;
        auto add=[&](int device,int offset,int size) {
            const auto& plane=extra[device].tokens;
            if (offset<0) offset+=int(plane.size());
            assert(offset>=0 && offset%2==0 && offset+size<=int(plane.size()));
            scored.insert(scored.end(),plane.begin()+offset,plane.begin()+offset+size);
        };
        int consumed=0;
        for (const auto& segment:simplex64::spans) {
            assert(segment.base==int(scored.size()) && segment.first==consumed);
            assert(segment.rows%(4*segment.tile)==0);
            assert(simplex64::part(segment.device).base==segment.base);
            add(segment.device,-segment.rows,segment.rows);
            consumed+=segment.rows/segment.tile*simplex64::keep;
            if (int(scored.size())==rows) assert(consumed==simplex64::fast);
        }
        assert(consumed==simplex64::through_middle);
        canonical(extra[3],int(extra[3].tokens.size())-simplex64::part(3).rows-rows-q2.spill,2);
        assert(scored==priority);
        // A physical dot must land at the same token used by the draft
        // merge. Compare the union to Mini's original global rank mask.
        std::vector<int> mini, expected;
        for (int j=0;j<n/2;++j) if (mini_c64::rank(j)) expected.push_back(x[j]);
        struct PickScore {float score; int id;};
        PickScore leaders[6];
        for (int h=0;h<3;++h) {
            auto part=simplex64::spans[h];
            auto dst=stow::scatter(scored,h,mini);
            assert(part.base==h*stow::stride && part.rows%1024==0);
            assert(std::is_sorted(mini.begin()+part.base,mini.end()));
            for (int j=0;j<part.rows;++j) {
                assert(dst[j]<part.rows);
                assert(mini[part.base+dst[j]]==scored[part.base+j]);
            }
            leaders[2*h]={7,0}; leaders[2*h+1]={7,1};
        }
        int second=-1;
        float delta=-1;
        assert(merge<3>(leaders,stow::stride,mini.data(),true,second,delta)==expected[0]);
        assert(second==expected[1] && delta==0);
        assert(merge<3>(leaders,stow::stride,mini.data(),false,second,delta)==expected[0]);
        // Both winners in the partial final wave group of the short shard.
        const int last=simplex64::spans[2].rows-1;
        leaders[4]={9,last}; leaders[5]={8,last-1};
        assert(merge<3>(leaders,stow::stride,mini.data(),true,second,delta)==mini.back());
        assert(second==mini[mini.size()-2] && delta==1);
        std::sort(mini.begin(),mini.end());
        assert(mini==expected);
        std::sort(scored.begin(),scored.end());
        assert(scored==x);
        c.insert(c.end(),x.begin(),x.end());
        std::sort(c.begin(),c.end());
        for (int i=0;i<n;++i) assert(c[i]==i);
    }
    std::vector<int> got;
    int spills=0;
    for(int i=0;i<4;++i) {
        auto& b=packs[i];
        auto& v=b.tokens;
        assert(b.spill%2==0 && int(v.size())==b.spill+rows);
        spills+=b.spill;
        assert(std::is_sorted(v.begin(),v.begin()+rows/2));
        got.insert(got.end(),v.begin(),v.begin()+rows/2);
        std::sort(v.begin()+b.spill,v.end());
        for(int j=0;j<rows;++j) assert(v[b.spill+j]==i*rows+j);
    }
    assert(spills==17504);
    struct Best { float score; int id; };
    Best best[8]={{1,0},{0,1},{5,0},{5,1},{5,0},{5,1},{5,0},{5,1}};
    int runner=-1;
    float gap=-1;
    constexpr int small=rows/2;
    // Both top scores on card 2 precede card 1 in global ID order.
    assert(merge(best,small,got.data(),true,runner,gap)==got[2*small]);
    assert(runner==got[2*small+1] && gap==0);
    auto joined=got;
    std::sort(joined.begin()+rows,joined.end());
    Best hosts[4]={{5,small},{5,small+1},{5,0},{5,1}};
    assert(merge<2>(hosts,rows,joined.data(),true,runner,gap)==got[2*small]);
    assert(runner==got[2*small+1] && gap==0);
    hosts[0].score=7;
    assert(merge<2>(hosts,rows,joined.data(),true,runner,gap)==got[small]);
    assert(runner==got[2*small] && gap==2);
    best[2].score=7;
    assert(merge(best,small,got.data(),true,runner,gap)==got[small]);
    assert(runner==got[2*small] && gap==2);
    assert(merge(best,rows,nullptr,true,runner,gap)==rows);
    assert(runner==rows+1 && gap==2);
    best[2].score=5;
    assert(merge(best,small,got.data(),false,runner,gap)==got[2*small]);
    best[6].id=-1;
    try { merge(best,small,got.data(),true,runner,gap); return 1; } catch(const std::runtime_error&) {}
    std::sort(got.begin(),got.end());
    assert(got==ids);
    assert(shortlist({1,0,1,1,0,1,1,1})==std::vector<int>({0,2,3,5}));
    ids.back()=ids.front();
    try { plan(n,ids); return 1; } catch(const std::runtime_error&) {}
}
