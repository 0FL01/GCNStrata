#include "../src/nemo/runtime/steady.hpp"
#include <cassert>

// Fail while constructing C's task, after B was published.
struct BadLaunch {
    BadLaunch()=default;
    BadLaunch(const BadLaunch&) { throw 4; }
    int operator()() const { return 0; }
};

static void exercise(nemo::SteadyLanes* lanes) {
    std::thread::id bid,cid;
    for (int i=0;i<256;++i) {
        const int error=i%5;
        int second=-1,third=-1,caught=0;
        auto b=[&] {
            if (lanes && i) assert(bid==std::this_thread::get_id());
            bid=std::this_thread::get_id();
            second=i;
            if (error==2) throw 2;
        };
        auto c=[&] {
            if (lanes && i) assert(cid==std::this_thread::get_id());
            cid=std::this_thread::get_id();
            third=i;
            if (error==3) throw 3;
            return i;
        };
        try {
            if (error==4) {
                BadLaunch bad;
                nemo::run_steady(lanes,b,bad,[]{assert(false);});
            } else {
                int result=nemo::run_steady(lanes,b,c,[&]{if (error==1) throw 1;});
                assert(result==i);
            }
        } catch (int e) { caught=e; }
        assert(caught==error && second==i && third==(error==4 ? -1 : i));
        if (lanes) assert(bid!=cid);
    }
}

int main() {
    exercise(nullptr);
    nemo::SteadyLanes lanes;
    exercise(&lanes);
    for (int i=0;i<32;++i) {
        std::future<int> result;
        {
            nemo::SteadyLanes temporary;
            auto job=[i]{return i;};
            result=temporary.c.issue(job);
        }
        assert(result.get()==i);
    }
}
