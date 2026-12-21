#include "../src/nemo/think_tokens.hpp"
#include <algorithm>
#include <cassert>
#include <vector>

int main() {
    // Same special IDs as the Tekken fixture in test_nemo_serve.py. The
    // runtime resolves them by spelling in the model's special-token table.
    const nemo::ThinkTokens ids{34,35,9,4,8};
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
}
