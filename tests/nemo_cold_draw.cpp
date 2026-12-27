#include "../src/nemo/cold_draw.hpp"
#include <cassert>
#include <cstdio>
#include <limits>
#include <random>

// A provisional draw from half the vocabulary, settled by the top four of
// every tile of the other half, must equal sample_cpu on all logits, or ask
// for the full projection. Synthetic logits, no model.
struct Best { float score; int id; };
constexpr int vocab=16384, half=vocab/2, tile=128, keep=4, tiles=half/tile;
const double level=std::log(.005);

int main() {
    { // Ratio endpoints are descriptive; compare against the original mass.
        struct Row { float score; int id; } v[]={{0,0},{0,1},{0,2},{0,3},{0,4},{0,5},
                                                   {-1.67802998e-08f,6},{-.755953193f,7}};
        nemo::cold_draw::Interval z;
        z.id[0]=0; z.id[1]=7;
        nemo::cold_draw::measure=&z;
        int winner=nemo::cold_draw::draw(v,8,1);
        nemo::cold_draw::measure=nullptr;
        const double u=nemo::sampling_detail::uniform(1);
        if (winner!=0 || !z.inside(0,u) || z.inside(1,u) || !z.inside(1,1.)) return 1;
    }
    std::mt19937 rng(1812);
    std::vector<int> order(vocab), hot, cold;
    std::iota(order.begin(),order.end(),0);
    std::shuffle(order.begin(),order.end(),rng);
    hot.assign(order.begin(),order.begin()+half);
    cold.assign(order.begin()+half,order.end());
    std::sort(hot.begin(),hot.end());
    std::sort(cold.begin(),cold.end());
    // Physical cold order: Q3 tail first, then Q0/Q1 and Q2.
    std::rotate(cold.begin(),std::lower_bound(cold.begin(),cold.end(),3*vocab/4),cold.end());
    int clear=0, merged=0, dense=0, changed=0;
    std::vector<float> logits(vocab);
    auto better=[](Best a,Best b) { return a.score!=b.score ? a.score>b.score : a.id<b.id; };
    // Returns the settled ID, -1 for dense. Any certified ID must be exact.
    auto check=[&](uint64_t seed,bool special=false) {
        std::vector<Best> items;
        float peak=-std::numeric_limits<float>::infinity();
        for (int id:hot) peak=std::max(peak,logits[id]);
        for (int id:hot) if (double(logits[id])-peak>=level) items.push_back({logits[id],id});
        std::shuffle(items.begin(),items.end(),rng);
        const int n=int(items.size()), drawn=nemo::cold_draw::draw(items.data(),n,seed);
        std::vector<Best> receipt(tiles*keep);
        for (int t=0;t<tiles;++t) {
            std::vector<Best> row;
            for (int i=t;i<half;i+=tiles) row.push_back({logits[cold[i]],i});
            std::partial_sort(row.begin(),row.begin()+keep,row.end(),better);
            std::copy_n(row.begin(),keep,receipt.begin()+t*keep);
        }
        if (special) receipt[5*keep].id=-1;
        const auto v=nemo::cold_draw::settle<keep>(items.data(),n,drawn,receipt.data(),tiles*keep,cold.data(),level,seed);
        if (v.id<0) { ++dense; assert(!v.clear); return -1; }
        assert(!special && v.id==nemo::sample_cpu(logits,1,1,0,seed,.005));
        if (v.clear) { ++clear; assert(v.id==drawn); }
        else ++merged;
        changed+=v.id!=drawn;
        return v.id;
    };
    auto noise=[&] { for (auto& x:logits) x=float(int(rng()%4096))/1024-30; };
    for (int test=0;test<400;++test) {
        noise();
        for (int i=0;i<1+test%6;++i) logits[hot[rng()%half]]=float(rng()%5000)/1000;
        // None, some below or above the floor, or the peak itself is cold.
        for (int i=0;i<test%4;++i) logits[cold[rng()%half]]=float(rng()%8000)/1000-(test%3 ? 6 : 2);
        for (uint64_t seed:{uint64_t(1),uint64_t(557),uint64_t(rng())}) check(seed);
    }
    // Either side of the floor: rounding peak+log(.005) to float would admit
    // the lower neighbour.
    noise();
    logits[hot[7]]=6;
    float edge=float(6.+level);
    while (double(edge)-6<level) edge=std::nextafter(edge,7.f);
    logits[cold[9]]=std::nextafter(edge,0.f)<edge ? std::nextafter(edge,0.f) : std::nextafter(edge,-7.f);
    int before=clear;
    assert(check(906)==hot[7] && clear==before+1);
    logits[cold[9]]=edge;
    before=merged;
    assert(check(906)>=0 && merged==before+1);
    // Ties across the halves go by vocabulary ID, signed zeros included.
    noise();
    for (int i=0;i<8;++i) {
        logits[hot[i*11]]=0.f;
        logits[cold[i*13]]=-0.f;
    }
    for (uint64_t seed=1;seed<64;++seed) assert(check(seed)>=0);
    // Three survivors in a cold tile are all known; a fourth may hide a fifth.
    noise();
    logits[hot[3]]=1;
    for (int i=0;i<3;++i) logits[cold[i*tiles]]=1;
    assert(check(5)>=0);
    logits[cold[3*tiles]]=1;
    assert(check(5)==-1);
    noise();
    logits[hot[3]]=1;
    assert(check(5,true)==-1);
    assert(clear && merged && dense && changed);
    std::printf("clear=%d merged=%d dense=%d changed=%d\n",clear,merged,dense,changed);
}
