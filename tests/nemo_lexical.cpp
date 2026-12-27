#include "../src/nemo/lexical.hpp"
#include <cassert>
using namespace nemo::lexical;
int main() {
    constexpr int n=262144, rows=n/4;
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
        auto b=plan(n,x).back();
        auto c=place_cold(n,x,b);
        auto& v=b.tokens;
        assert(v.size()%2==0 && std::equal(c.begin(),c.end(),v.begin()+rows/2));
        if (!odd) assert(v.size()==size_t(rows*2+b.spill+48032));
        std::vector<int> q(v.end()-rows,v.end());
        std::sort(q.begin(),q.end());
        for(int i=0;i<rows;++i) assert(q[i]==2*rows+i);
        c.insert(c.end(),x.begin(),x.end());
        std::sort(c.begin(),c.end());
        for (int i=0;i<n;++i) assert(c[i]==i);
    }
    // D19 physical views: original draft/full untouched, target rows scored
    // exactly once, restart Q2 still pair-aligned even at an odd hot split.
    std::vector<uint8_t> ascii(n);
    for (int i=0;i<n;++i) ascii[i]=i%3!=0;
    for (int receivers:{3,4}) {
        auto hot=shortlist(ascii,receivers==3 ? 67584 : 98304);
        assert(hot.back()<3*rows && hot.back()>int(hot.size()));
        if (receivers==3) hot.back()=2*rows+1; // one Q2 row
        const int shard=int(hot.size())/receivers;
        auto banks=packs;
        auto cold=splice(n,hot,receivers,banks);
        assert(cold.size()+hot.size()==n && cold.size()%2048==0);
        for (int d=0;d<4;++d) {
            auto& v=banks[d].tokens;
            assert(v.size()%2==0 && banks[d].spill==packs[d].spill);
            assert(std::equal(packs[d].tokens.begin(),packs[d].tokens.end(),v.begin()));
            auto tail=v.end()-(d<receivers ? shard : 0);
            if (d<receivers) assert(std::equal(tail,v.end(),hot.begin()+d*shard));
            if (d==3) {
                assert(std::equal(cold.begin(),cold.end(),v.begin()+banks[d].spill));
                std::vector<int> q(tail-rows,tail);
                std::sort(q.begin(),q.end());
                for (int i=0;i<rows;++i) assert(q[i]==2*rows+i);
            }
        }
        cold.insert(cold.end(),hot.begin(),hot.end());
        std::sort(cold.begin(),cold.end());
        for (int i=0;i<n;++i) assert(cold[i]==i);
    }
    // Reconstruct a synthetic draft superset from the public mask alone.
    {
        std::vector<int> draft;
        int quarter=0;
        for (int count:{48891,34149,32574,15458}) {
            count+=int(draft.size());
            int end=++quarter*rows;
            for (int i=end-rows;i<end;++i) if (hot96_public::contains(i)) draft.push_back(i);
            for (int i=end-rows;i<end && int(draft.size())<count;++i)
                if (!hot96_public::contains(i)) draft.push_back(i);
        }
        std::sort(draft.begin(),draft.end());
        auto hot=public_prior(draft);
        assert(hot.size()==4*24576);
        auto original=plan(n,draft), banks=original;
        auto cold=splice(n,hot,4,banks);
        constexpr int lengths[]={90112,90112,90306,233220};
        for (int d=0;d<4;++d) {
            auto& v=banks[d].tokens;
            assert(int(v.size())==lengths[d]);
            assert(std::equal(original[d].tokens.begin(),original[d].tokens.end(),v.begin()));
            assert(std::equal(v.end()-24576,v.end(),hot.begin()+d*24576));
        }
        auto& v=banks[3].tokens;
        assert(banks[3].spill==17310 && cold.size()==163840);
        assert(std::equal(cold.begin(),cold.end(),v.begin()+32768));
        std::vector<int> q(v.begin()+143108,v.begin()+208644);
        std::sort(q.begin(),q.end());
        for (int i=0;i<rows;++i) assert(q[i]==2*rows+i);
        cold.insert(cold.end(),hot.begin(),hot.end());
        std::sort(cold.begin(),cold.end());
        for (int i=0;i<n;++i) assert(cold[i]==i);
        original[3].tokens[original[3].spill]++;
        try { splice(n,hot,4,original); return 1; } catch(const std::runtime_error&) {}
        draft.erase(draft.begin());
        try { public_prior(draft); return 1; } catch(const std::runtime_error&) {}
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
