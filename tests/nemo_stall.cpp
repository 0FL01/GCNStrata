#include "../src/nemo/stall.hpp"
#include <cassert>
#include <vector>

namespace {
constexpr nemo::ThinkTokens controls{10,11,12};
struct Prefix {
    nemo::Stall stall;
    int age=0;
    int push(int id) {
        age=controls.age(age,id);
        return stall.push(age,id);
    }
};

int repeat(int gap,int n,const std::vector<int>& gram,int boundary=0) {
    Prefix p;
    p.push(controls.open);
    int level=0;
    for(int i=0;i<n;++i) {
        int j=i-(n-6);
        int id=j>=0 ? gram[j] : (j+gap>=0 && j+gap<6) ? gram[j+gap] : 4000+i;
        if(boundary && j==-1) id=boundary;
        assert(!level);
        level=p.push(id);
    }
    return level;
}
} // namespace

int main() {
    std::vector<int> gram{1700,1701,1702,1703,1704,1705};
    assert(!repeat(32,191,gram));
    assert(repeat(32,192,gram)==32);
    assert(!repeat(31,192,gram));
    assert(repeat(250,1024,gram)==32);
    assert(!repeat(251,1024,gram));
    assert(!repeat(64,192,{1010,1011,1012,1013,1014,1015}));
    assert(!repeat(64,192,{1700,1701,1702,1700,1701,1702}));
    for(int id:{controls.open,controls.close,controls.tools,2,999}) assert(!repeat(64,512,gram,id));

    Prefix p;
    std::vector<int> history{1500,controls.open,controls.close,controls.open,999};
    for(int id:history) p.push(id);
    for(int i=0;i<2048;++i) {
        // A persistent loop must not refresh its pulse on every hit.
        int token=2000+i%48, offset=(i-191)%128;
        int expected=i<191 || offset>=32 ? 0 : 32-offset;
        Prefix rejected=p;
        assert(!rejected.push(controls.close));
        assert(!rejected.push(token));
        Prefix proposal=p;
        assert(proposal.push(token)==expected);
        assert(p.push(token)==expected);
        if(expected) {
            for(int id:{controls.open,controls.close,controls.tools,2,999}) {
                Prefix cut=p;
                assert(!cut.push(id));
                assert(!cut.push(2000+(i+1)%48));
            }
        }
        history.push_back(token);
        if(i%127==0 || expected) {
            Prefix restored;
            restored.age=restored.stall.restore(controls,history.data(),history.size());
            assert(restored.age==p.age);
            assert(restored.stall.ring==p.stall.ring);
            assert(restored.stall.remaining==p.stall.remaining);
            assert(restored.stall.length==p.stall.length);
        }
    }
    history.push_back(controls.close);
    history.push_back(2000);
    assert(!p.stall.restore(controls,history.data(),history.size()));
    assert(!p.stall.length && !p.stall.remaining);
}
