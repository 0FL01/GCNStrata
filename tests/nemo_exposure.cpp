// Host only: THINK ages and the optional exposure tally, no device or weights.
#include "../src/nemo/think.hpp"
#include <algorithm>
#include <cassert>
#include <utility>

using nemo::ThinkTokens;
using Ids=std::vector<int>;

// Same bookkeeping as Stage::adapt, starting from an arbitrary parent age.
static int dispatch(const ThinkTokens& ids,const Ids& tokens,Ids& applied,int from,int to,int age) {
    for(int i=from;i<to;++i) {
        age=ids.age(age,tokens[i]);
        applied[i]=age>ThinkTokens::hold ? age : 0;
    }
    return age;
}

int main() {
    ThinkTokens ids;
    ids.open=34; ids.close=35; ids.tools=9;
    // Prompt with one closed 100-ID thought, then a 200-ID thought and a call.
    Ids tokens{1,3,1000,4,34};
    tokens.insert(tokens.end(),99,1001);
    for(int id:{35,9,1002,2,7,1003,8}) tokens.push_back(id);
    const int prompt=int(tokens.size());
    tokens.push_back(34);
    tokens.insert(tokens.end(),199,1004);
    for(int id:{9,1005,32,1006,2}) tokens.push_back(id); // THINK closed by the call
    Ids applied(tokens.size()+2);

    // Chunk boundaries inside both thoughts must not change the result.
    int age=0;
    for(int from=0,to;from<int(tokens.size());from=to) {
        to=std::min(int(tokens.size()),from+37);
        age=dispatch(ids,tokens,applied,from,to,age);
    }
    applied[tokens.size()]=77; // an uncommitted draft beyond the cursor
    auto all=nemo::measure_exposure(ids,tokens,applied,0,prompt);
    assert(all.input.think==100 && all.input.steered==36 && all.input.full==0);
    assert(all.output.think==200 && all.output.steered==136 && all.output.full==9);
    assert(!all.mismatched);

    // Reuse up to the prompt end recomputes no earlier thought. Reuse inside
    // it charges only the replayed rows, still aged from the opening ID.
    auto warm=nemo::measure_exposure(ids,tokens,applied,prompt,prompt);
    assert(!warm.input.think && !warm.input.steered && warm.output.steered==136 && !warm.mismatched);
    auto replay=nemo::measure_exposure(ids,tokens,applied,94,prompt);
    assert(replay.input.think==10 && replay.input.steered==10 && !replay.mismatched);

    // A lost parent age silently drops steering until the next THINK.
    Ids lost=applied;
    dispatch(ids,tokens,lost,prompt+100,int(tokens.size()),0);
    auto bad=nemo::measure_exposure(ids,tokens,lost,prompt,prompt);
    assert(bad.output.think==200 && bad.output.steered==36 && bad.mismatched==100);

    // Reopening restarts the age, as the decode path assumes.
    assert(ids.age(150,34)==1 && ids.age(0,1000)==0 && !ids.age(150,35) && !ids.age(150,2));

    using Range=std::pair<int,int>;
    for(Range range:{Range(-1,prompt),Range(prompt+1,prompt),Range(0,int(tokens.size())+1)}) {
        bool rejected=false;
        try { (void)nemo::measure_exposure(ids,tokens,applied,range.first,range.second); }
        catch(const std::runtime_error&) { rejected=true; }
        assert(rejected);
    }
}
