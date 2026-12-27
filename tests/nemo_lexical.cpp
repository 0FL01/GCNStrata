#include "../src/nemo/mini_fold.hpp"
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
        if (!odd) {
            constexpr int h=rows/2;
            std::vector<int> draft;
            for (auto& bank:layout)
                draft.insert(draft.end(),bank.tokens.begin(),bank.tokens.begin()+h);
            MiniFold z(layout,draft);
            for (int i=0;i<4;++i) canonical(layout[i],layout[i].spill,i);
            canonical(z.replica1,0,1);
            canonical(b,int(v.size())-rows-q2.spill,2);
            assert(std::equal(c.begin(),c.end(),v.begin()+h));
            const int* src[]={layout[0].tokens.data(),z.replica1.tokens.data(),v.data(),v.data()+v.size()-h};
            for (int j=0;j<h;++j) {
                assert(src[0][j]==draft[z.hot0[j]]);
                assert(src[2][j]==draft[3*h+z.hot3[j]]);
                assert(src[1][j]==joined[z.joined1[j]]);
                for (int k=0;k<2;++k) assert(src[2+k][j]==joined[rows+z.joined32[k*h+j]]);
            }
            // Reconstruct both grids, including the pair-aligned Q8/scale
            // offsets, and compare every slot to the old copied C64 order.
            std::vector<int> scores(rows,-1),expected;
            for (int host=0;host<2;++host) for (int r=0;r<h;r+=16) {
                int cut=z.count[2*host], i=2*host+(r>=cut);
                for (int k=0;k<16;++k) {
                    int local=r+k-(r>=cut ? cut : 0), pos=z.offset[i]+local;
                    assert(local<z.count[i] && pos<h && pos%2==local%2);
                    assert(pos/2*384==z.offset[i]*192+local/2*384);
                    assert(pos/2*96==z.offset[i]*48+local/2*96);
                    int dst=host ? h+z.mini32[r+k] : r+k;
                    assert(scores.at(dst)==-1);
                    scores[dst]=src[i][pos];
                }
            }
            for (int id:joined) if (mini_c64::rank(std::lower_bound(x.begin(),x.end(),id)-x.begin()))
                expected.push_back(id);
            assert(scores==expected && scores==z.mini);
            // On tied maxima the second shard can own the lower ID.
            struct Peak { float score; int id; } ties[4]={{1,h-1},{},{1,0},{}};
            int runner=-1;
            float gap=0;
            assert(scores[h]<scores[h-1]);
            assert(merge<2>(ties,h,scores.data(),false,runner,gap)==scores[h]);
        }
        std::sort(joined.begin(),joined.end());
        assert(joined==x);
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
