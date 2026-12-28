// Ballots of NEMO_D19_AXIS. The replay at the end uses synthetic logits and
// the assumed noise: it checks the vote, it does not estimate a hit rate.
#include "../src/nemo/axis.hpp"
#include "../src/nemo/cold_draw.hpp"
#include <cassert>
#include <cstdio>
#include <vector>
using namespace nemo;
struct Best { float score; int id; };

static axis::Ballot ask(std::vector<Best> v,double u,bool fresh=true) {
    return axis::elect(v.data(),int(v.size()),u,fresh);
}

int main() {
    // Only positions which were named have a uniform.
    axis::Draws draws;
    assert(draws.at(0)<0);
    draws.first=41;
    draws.add(7); draws.add(8);
    assert(draws.at(40)<0 && draws.at(43)<0);
    assert(draws.at(41)==sampling_detail::uniform(7) && draws.at(42)==sampling_detail::uniform(8));

    // The uniform names the side, argmax cannot. The gap is wide enough for a
    // clear majority of voters under the assumed noise.
    const std::vector<Best> pair{ {2.1f,20}, {.6f,10} };
    const auto low=ask(pair,.05), high=ask(pair,.97);
    assert(low.plain==20 && low.rival==10 && high.plain==20 && high.rival==10);
    assert(low.first==20 && high.first==10 && high.second==20);

    // Alone above the floor, whatever the uniform: certain, no runner.
    for (double u:{0.,.5,.999999}) {
        const auto one=ask({ {3.f,5} },u,false);
        assert(one.first==5 && one.second==-1 && one.rival==-1 && one.gap>=4 && one.margin>4);
    }
    // Input order and score ties do not matter: the lower ID ranks first.
    assert(ask({ {1.f,9}, {1.f,4} },.5).plain==4 && ask({ {1.f,4}, {1.f,9} },.5).plain==4);

    // Tiles of four, best first. The floor is about 5.3 below the peak.
    const int ids[8]={100,101,102,103,104,105,106,107};
    Best tiles[8]={ {2.f,1}, {0.f,0}, {-4.f,2}, {-5.f,3}, {5.f,6}, {-.2f,5}, {-.4f,4}, {-9.f,7} }, out[8];
    assert(axis::roster<4>(tiles,8,ids,out)==4);
    assert(out[0].id==101 && out[1].id==100 && out[2].id==106 && out[3].id==105);
    tiles[4].id=-1;
    assert(axis::roster<4>(tiles,8,ids,out)==-1);

    // Target = draft + noise, drawn by the exact host sampler.
    std::mt19937_64 rng(5);
    std::normal_distribution<float> error(0,axis::noise_fresh), spread(0,2);
    axis::Tally t;
    for (int i=0;i<4000;++i) {
        std::vector<Best> draft, target;
        for (int id=0;id<10;++id) {
            draft.push_back({spread(rng),id});
            target.push_back({draft.back().score+error(rng),id});
        }
        float peak=target[0].score, top=draft[0].score;
        for (auto& x:target) peak=std::max(peak,x.score);
        for (auto& x:draft) top=std::max(top,x.score);
        auto cut=[](std::vector<Best>& v,float best) {
            std::vector<Best> kept;
            for (auto x:v) if (double(x.score)-best>=std::log(axis::min_p)) kept.push_back(x);
            v.swap(kept);
        };
        cut(target,peak);
        cut(draft,top);
        const uint64_t seed=rng();
        const int id=cold_draw::draw(target.data(),int(target.size()),seed);
        t.add(ask(draft,sampling_detail::uniform(seed)),id);
    }
    std::printf("synthetic, of %ld: argmax %ld+%ld, vote %ld+%ld\n",t.n,t.plain,t.plain2,t.vote,t.vote2);
    assert(t.vote>t.plain && t.vote+t.vote2>t.plain+t.plain2);
    return 0;
}
