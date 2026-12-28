// Policy of NEMO_D19_AXLE: single decisions, then one restart through eight
// visits of unit blocks. This is a model of queues, not of GPU time.
#include "../src/nemo/axle.hpp"
#include "../src/nemo/architecture.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <deque>
#include <vector>
using namespace nemo;
using axle::Bid;
using axle::far;
using axle::pick;

struct Lane { long rank; double born; bool drawn; int issued=0; double done=0; int k=0; };
struct Result { double first, last, blocks; };

// Lanes are issued by the rules of axle_step: two (three) outstanding blocks,
// a bid only once its producer has issued everything. Time in blocks.
static Result drive(std::vector<Lane> lanes,bool reserving) {
    const auto& laps=architecture::laps;
    struct Flight { int lane, upto; double end; };
    std::deque<Flight> flights[4];
    double busy[4]={}, blocks=0;
    const int n=int(lanes.size());
    std::vector<int> retired(n);
    std::vector<double> landed(n);
    for (double t=0;t<400;t+=1./32) {
        for (auto& q:flights) while (!q.empty() && q.front().end<=t) {
            retired[q.front().lane]=q.front().upto;
            q.pop_front();
        }
        for (int g=0;g<4;++g) for (;;) {
            std::vector<Bid> bids;
            std::vector<int> who;
            for (int i=0;i<n;++i) {
                auto& l=lanes[i];
                if (l.issued==8 || l.issued%4!=g || l.born>t) continue;
                // One FIFO per visit: the previous lane has left it.
                if (i && lanes[i-1].issued<=l.issued) continue;
                const bool here=l.k || retired[i]>=laps[l.issued];
                bids.push_back(Bid{l.rank,here ? 0 : std::max(1,laps[l.issued]-retired[i]),l.drawn,true});
                who.push_back(i);
            }
            const int k=pick(bids.data(),int(bids.size()),int(flights[g].size()),far,reserving);
            if (k<0) break;
            auto& l=lanes[who[k]];
            const double from=std::max(busy[g],std::max(t,l.k ? 0. : landed[who[k]]));
            // A gated entry waits on the queue for its producer.
            busy[g]=from+1;
            ++blocks;
            ++l.k;
            flights[g].push_back(Flight{who[k],laps[l.issued]+l.k,busy[g]});
            if (laps[l.issued]+l.k==laps[l.issued+1]) {
                landed[who[k]]=busy[g];
                l.done=busy[g];
                l.k=0;
                ++l.issued;
            }
        }
    }
    for (auto& l:lanes) assert(l.issued==8); // nothing may wait for ever
    return Result{lanes.front().done,lanes.back().done,blocks};
}

int main() {
    // Nothing to do, one lane, and both credit limits.
    assert(pick(nullptr,0,0,far,true)==-1);
    Bid one[]={ {10,0,false,true} };
    assert(pick(one,1,1,far,true)==0 && pick(one,1,2,far,true)==-1);
    one[0].drawn=true;
    assert(pick(one,1,2,0,true)==0 && pick(one,1,3,far,true)==-1); // never held for its own head

    // A proposal in front of the drawn token: only what ends before it lands.
    Bid two[]={ {14,0,false,true}, {10,1,true,true} };
    assert(pick(two,2,0,far,true)==1);  // gate instead of starting a block
    two[1].gate=false;
    assert(pick(two,2,0,far,true)==-1); // or leave the card idle
    two[1].gap=2;
    assert(pick(two,2,0,far,true)==0 && pick(two,2,1,far,true)==-1);
    two[1].gap=1;
    assert(pick(two,2,0,far,false)==0); // mode 2 does not reserve
    // Between proposals break even, and never gate.
    Bid three[]={ {14,0,false,true}, {12,1,false,true} };
    assert(pick(three,2,0,far,true)==0 && pick(three,2,1,far,true)==-1);
    // The head of the drawn token.
    assert(pick(one,1,0,0,true)==0);
    one[0].drawn=false;
    assert(pick(one,1,0,0,true)==-1 && pick(one,1,0,1,true)==0 && pick(one,1,1,1,true)==-1);
    assert(pick(one,1,1,0,false)==0);

    // Order around the lanes at 2*pos: rival 12, its child 14, third lane 16.
    assert(axle::appraise(true,3.f)==axle::revised && axle::appraise(false,.5f)==axle::contested);
    assert(axle::appraise(false,1.f)==axle::reserve);
    static_assert(10<12+axle::revised && 12+axle::contested<14 && 14<12+axle::reserve && 12+axle::reserve<16);

    // Five lanes one visit apart: the fifth meets the first on GPU 0.
    std::vector<Lane> lanes;
    for (int i=0;i<5;++i) lanes.push_back(Lane{10+2*i,5.5*i,i==0});
    const auto on=drive(lanes,true), off=drive(lanes,false);
    std::printf("drawn lane in blocks: reserving %.2f, not %.2f, alone 44\n",on.first,off.first);
    std::printf("last lane %.2f / %.2f\n",on.last,off.last);
    assert(on.first<=44.5 && on.first<=off.first);
    assert(on.blocks==220 && off.blocks==220);
    return 0;
}
