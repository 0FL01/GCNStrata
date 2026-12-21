#include "../src/nemo/think_tokens.hpp"
#include <algorithm>
#include <cassert>
#include <vector>

constexpr bool bounded_observation() {
    constexpr nemo::ThinkTokens ids{34,35,9,4,8,7};
    nemo::Observation long_result;
    long_result.consume(ids,ids.result,489936,64);
    for(int i=489937;i<499934;++i) long_result.consume(ids,1200,i,64);
    long_result.consume(ids,ids.tool,499934,64);
    long_result.consume(ids,ids.open,499935,64);
    if(!long_result.active() || long_result.start(2048)!=497886 || long_result.end!=499934) return false;
    for(int i=1;i<=64;++i) {
        if(!long_result.active() || long_result.remaining!=65-i) return false;
        long_result.consume(ids,1200,499935+i,64);
    }
    return !long_result.active();
}
static_assert(bounded_observation());

int main() {
    // Same special IDs as the Tekken fixture in test_nemo_serve.py. The
    // runtime resolves them by spelling in the model's special-token table.
    const nemo::ThinkTokens ids{34,35,9,4,8,7};
    const std::vector<int> tokens{
        1,3,1111,4,1200,34,1201,1202,1203,1204,1205,1206,1207,1208,1209,
        8,8,1210,9,1211,8,1212,2,34,35,4,1213,1214,1215,1216,1217,1218,1219,1220,1221};
    const std::vector<int> expected{
        0,0,0,9,8,9,8,7,6,5,4,3,2,1,0,
        9,9,8,0,0,9,8,0,9,0,9,8,7,6,5,4,3,2,1,0};
    const int n=int(tokens.size());
    assert(expected.size()==tokens.size());
    // Every prefix is a possible restore point. Derive a child from the
    // verified parent even if a rejected proposal would have reset the gate.
    for(int i=n-1;i>=0;--i) {
        int parent=ids.tail(tokens.data(),i);
        assert(parent==(i?expected[i-1]:0));
        assert(ids.advance(parent,ids.open,true)==9);
        assert(ids.advance(parent,ids.tools,true)==0);
        assert(ids.advance(parent,tokens[i],true)==expected[i]);
    }
    for(int tile=1;tile<=n;++tile) {
        int phase=0;
        for(int t=0;t<n;) {
            int limit=std::min(n,(t/tile+1)*tile);
            int end=ids.run_end(tokens.data(),t,limit,phase,true);
            assert(end>t && end<=limit && phase==expected[end-1]);
            for(int j=t;j<end;++j) {
                assert(bool(expected[j])==bool(phase));
                assert(j==t || expected[j]!=9);
            }
            t=end;
        }
    }
    int phase=0;
    assert(ids.run_end(tokens.data(),0,n,phase,false)==5 && !phase);
    assert(ids.run_end(tokens.data(),5,n,phase,false)==18 && phase==1);

    // Result delimiters are not payload. A later result wins, and only an
    // immediate THINK can consume it. A closed window cannot be reopened.
    std::vector<int> rows{1,34,35,8,34,7,8,34,7,1234,8,1200,34,
                          7,1234,8,7,1200,1201,8,34,1250,35,34};
    const int base=int(rows.size());
    rows.insert(rows.end(),{7,1200,8,34});
    rows.insert(rows.end(),70,1300);
    for(int window:{32,64}) for(int split=0;split<=int(rows.size());++split) {
        nemo::Observation obs;
        for(int i=0;i<split;++i) obs.consume(ids,rows[i],i,window);
        auto rejected=obs;
        rejected.consume(ids,ids.tools,split,window);
        assert(!rejected.active());
        for(int i=split;i<int(rows.size());++i) {
            obs.consume(ids,rows[i],i,window);
            bool early=i==20 || i==21;
            assert(obs.active()==(early || (i>=base+3 && i<base+3+window)));
            if(!obs.active()) continue;
            assert(obs.begin==(early?17:base+1) && obs.end==(early?19:base+2));
            assert(obs.end<i && obs.start(2048)==obs.begin);
            for(int stop:{ids.close,ids.tools,ids.inst,ids.open,ids.tool,2}) {
                auto fork=obs;
                fork.consume(ids,stop,i+1,window);
                assert(!fork.active());
            }
        }
    }
}
