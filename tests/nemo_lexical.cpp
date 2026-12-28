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
    // The primary can come from the wider restart vocabulary. Neither
    // shard is allowed to hide it, even where their ID ranges overlap.
    const std::vector<int> mini{0,7,10,3,6,9};
    for (int id=-1;id<=11;++id)
        assert(competes(mini,id)==(std::find(mini.begin(),mini.end(),id)!=mini.end()));
    assert(!competes({},0));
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
        std::sort(scored.begin(),scored.end());
        assert(scored==x);
        auto split=layout;
        auto cold=c;
        Duet::plan(split,cold);
        auto sailing=split;
        const auto reordered=sail::plan(x,sailing);
        std::vector<int> deck;
        const auto scatter=sail::compact_index(reordered,x,deck);
        for(int j=0;j<4;++j) {
            int start=sail::hot*j;
            assert(std::is_sorted(deck.begin()+start,deck.begin()+start+sail::hot));
            for(int k=0;k<sail::hot;++k) {
                assert(scatter[start+k]<sail::hot);
                assert(deck[start+scatter[start+k]]==reordered[start+k]);
            }
        }
        auto corrupt=reordered;
        corrupt.front()=corrupt.back();
        std::vector<int> empty;
        try { sail::compact_index(corrupt,x,empty); return 1; } catch(const std::runtime_error&) {}
        // Replay shortlist's actual wave indexing, including the tie order
        // of equal scores. Tile boundaries must match at BOTH horizons.
        auto wave_rows=[](const auto& spans,const auto& order) {
            std::vector<int> out;
            int receipt=0;
            for (auto part:spans) {
                assert(part.first==receipt && part.rows%(4*part.tile)==0);
                int waves=part.rows/part.tile;
                for (int wave=0;wave<waves;++wave) {
                    for (int j=0;j<part.tile/64;++j)
                        for (int lane=0;lane<64;++lane)
                            out.push_back(order.at(part.base+(j*waves+wave)*64+lane));
                    receipt+=4;
                }
                if (receipt==simplex64::fast) assert(out.size()==rows);
            }
            assert(receipt==simplex64::through_middle);
            return out;
        };
        assert(wave_rows(sail::spans,reordered)==wave_rows(simplex64::spans,priority));
        for (int j=0;j<4;++j) {
            const auto& original=split[j].tokens;
            const auto& bank=sailing[j].tokens;
            assert(bank.size()==original.size()+sail::rows(j));
            assert(std::equal(original.begin(),original.end(),bank.begin()));
            auto at=bank.begin()+original.size();
            for (auto part:sail::spans) if (part.device==j) {
                assert(std::equal(at,at+part.rows,reordered.begin()+part.base));
                at+=part.rows;
            }
            assert(at==bank.end());
        }
        assert(simplex_order(x,split)==priority);
        std::vector<int> late;
        for (int j=0;j<4;++j) {
            canonical(split[j],split[j].spill,j);
            auto& w=split[j].tokens;
            const auto stop=w.end()-simplex64::part(j).rows;
            assert(std::equal(w.begin(),w.begin()+rows/2,layout[j].tokens.begin()));
            if (j==3) {
                canonical(split[3],int(stop-w.begin())-rows-q2.spill,2);
                assert(std::equal(stop-rows/2,stop,v.end()-rows/2));
            }
            late.insert(late.end(),stop-Duet::rows(j),stop);
        }
        assert(late==cold);
        std::sort(late.begin(),late.end());
        auto want=c;
        std::sort(want.begin(),want.end());
        assert(late==want);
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
