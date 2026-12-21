// g++ -std=c++17 tests/nemo_feedback.cpp -o ...
#include "../src/nemo/think.hpp"
#include <cassert>
#include <vector>

int main() {
    // Synthetic V15 controls from test_nemo_serve.py. Ordinary content IDs
    // never stand for controls, even when they spell the same text.
    const nemo::ThinkTokens ids{34,35,9,4,7,8};
    nemo::ThinkPhase phase;
    std::vector<int> prefix;
    auto consume=[&](int id) {
        prefix.push_back(id);
        phase=ids.advance(phase,id,true);
    };
    auto thought=[&](bool eligible) {
        for(int i=1;i<=600;++i) {
            consume(i==1 ? ids.open : 1000);
            assert(phase.late(true)==(eligible && i>128));
        }
    };
    consume(ids.inst_end);
    thought(false);
    for(int round=1;round<=6;++round) {
        consume(ids.tools);
        consume(ids.tools);
        consume(2);
        for(int j=0;j<2;++j) {
            consume(ids.result);
            consume(1010);
            assert(!phase.late(true));
            consume(ids.result_end);
        }
        assert(phase.multiplier()==(round<4 ? 1.f+.25f*(round-1) : 1.75f));
        thought(true);
        // A rejected close cannot change the accepted child's parent.
        assert(!ids.advance(phase,ids.close,true).late(true));
        assert(ids.advance(phase,1000,true).late(true));
        thought(true); // reopened
        consume(ids.close);
        assert(!phase.late(true));
    }
    consume(ids.inst_end);
    thought(false);
    assert(!phase.rounds);
    // Reconstruct from installed IDs at each cut in the first batch.
    // A replacement thought before the first result closes must stay inert.
    for(int cut=601;cut<=610;++cut) {
        nemo::ThinkPhase restored;
        for(int j=0;j<cut;++j) restored=ids.advance(restored,prefix[j],true);
        restored=ids.advance(restored,ids.open,true);
        for(int i=0;i<128;++i) restored=ids.advance(restored,1000,true);
        assert(restored.late(true)==(cut==607 || cut==610));
    }
}
