// t2-renew rules on the host: committed marks through every way a row is written, and the
// gate against a direct count. The device kernels call the same functions.
#include "../src/nemo/renew.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace nemo;
using Ids=std::vector<int>;

static const ThinkTokens think{34,35,9};

// Ages by definition, independent of any tile.
static Ids ages(const Ids& ids) {
    Ids out;
    int age=0;
    for(int id:ids) {
        if(id==34) age=1;
        else if(id==35 || id==9 || id==2) age=0;
        else if(age) ++age;
        out.push_back(age);
    }
    return out;
}

// Stage 1's rows. Stale capacity is poisoned: nothing may read past its own prefix.
struct Rows {
    Ids known, fired;
    explicit Rows(int ctx): known(ctx,-77), fired(ctx,3) {}
    // As Stage::mark and mark_rows, then one gate decision per THINK row and block.
    void step(const Ids& ids,int pos,int n,int parent) {
        std::vector<renew::Segment> runs;
        int at=0;
        for(const auto& x:renew::segments(think,ids.data()+pos,n,parent)) {
            assert(x.at==at && x.count>0);
            at+=x.count;
            const int from=pos+x.at, before=from ? known[from-1] : 0;
            for(int i=0;i<x.count;++i) {
                known[from+i]=renew::tally(before,x.age,i);
                fired[from+i]=0;
            }
            if(x.age) runs.push_back(x);
        }
        assert(at==n);
        for(const auto& run:runs) for(int i=0;i<run.count;++i) {
            const int row=pos+run.at+i;
            // Any function of the causal prefix will do for a decision here.
            const int seen=known[row]*7+(run.age+i)*3+row;
            fired[row]|=(seen%3==0 ? 1 : 0)|(seen%5==0 ? 2 : 0);
        }
    }
};

static Ids random_ids(std::mt19937& rng,int n) {
    const int pool[]={34,35,9,2};
    Ids ids(n);
    for(int& id:ids) id=rng()%12 ? 1000+int(rng()%50) : pool[rng()%4];
    return ids;
}

static void same(const Rows& a,const Rows& b,int n) {
    assert(std::equal(a.known.begin(),a.known.begin()+n,b.known.begin()));
    assert(std::equal(a.fired.begin(),a.fired.begin()+n,b.fired.begin()));
}

static void marks() {
    std::mt19937 rng(77120);
    for(int trial=0;trial<400;++trial) {
        const int n=1+int(rng()%600);
        const Ids ids=random_ids(rng,n), age=ages(ids);
        auto parent=[&](int pos) { return pos ? age[pos-1] : 0; };
        Rows cold(n+2);
        for(int i=0;i<n;++i) cold.step(ids,i,1,parent(i)); // decode, one row at a time

        // Against the definition.
        int outside=0;
        for(int i=0;i<n;++i) {
            outside+=!age[i];
            assert(cold.known[i]==outside);
            assert(renew::withheld(cold.known.data(),i)==(age[i]>0));
            if(!age[i]) assert(!cold.fired[i]);
        }
        for(int j=0;j<8;++j) {
            const int row=int(rng()%n);
            if(!age[row]) continue;
            // Rows in front of this thought, its opening ID excluded.
            for(int i=0;i<=row;++i) assert(renew::past(i,row+1,age[row])==(i<=row-age[row]));
            int kept=0;
            for(int i=0;i<=row;++i) kept+=!(renew::past(i,row+1,age[row]) && age[i]);
            assert(kept==cold.known[row]+age[row]);
        }

        // Prefill in arbitrary tiles.
        Rows tiles(n+2);
        auto prefill=[&](Rows& r,int from,int to) {
            for(int i=from;i<to;) {
                const int size=std::min(to-i,1+int(rng()%256));
                r.step(ids,i,size,parent(i));
                i+=size;
            }
        };
        prefill(tiles,0,n);
        same(cold,tiles,n);

        // Pipelined decode: each verified row, then a draft child that may be wrong and
        // may open or close a thought. Its row is always replaced.
        Rows pipe(n+2);
        for(int i=0;i<n;++i) {
            pipe.step(ids,i,1,parent(i));
            Ids draft=ids;
            draft.push_back(0);
            draft[i+1]=random_ids(rng,1)[0];
            pipe.step(draft,i+1,1,age[i]);
            // Only the committed prefix is reported, never the draft behind it.
            assert(renew::activated(pipe.fired.data(),i+1)==renew::activated(cold.fired.data(),i+1));
        }
        same(cold,pipe,n);

        // Another branch overwrites the suffix; rewind keeps the prefix and replays. A
        // cancelled prefill stops between tiles and leaves the same prefix.
        const int keep=int(rng()%(n+1));
        Ids other=ids;
        const Ids suffix=random_ids(rng,n-keep);
        std::copy(suffix.begin(),suffix.end(),other.begin()+keep);
        Rows branch=cold;
        if(keep<n) branch.step(other,keep,n-keep,parent(keep));
        const int stop=keep+int(rng()%(n-keep+1));
        prefill(branch,keep,stop);
        same(cold,branch,stop);
        prefill(branch,stop,n);
        same(cold,branch,n);

        // A RAM donor restores known as it restores KV, but no telemetry.
        Rows donor(n+2);
        std::copy_n(cold.known.begin(),keep,donor.known.begin());
        prefill(donor,keep,n);
        assert(std::equal(cold.known.begin(),cold.known.begin()+n,donor.known.begin()));
        assert(renew::activated(donor.fired.data()+keep,n-keep)==renew::activated(cold.fired.data()+keep,n-keep));
    }
    const int bits[]={0,1,2,3};
    assert(renew::activated(bits,4)==4 && !renew::activated(bits,0));
}

static void gate() {
    using namespace renew;
    assert(bit(14)==1 && bit(19)==2 && !bit(12) && !bit(7));
    // Every split of a full selection, as crowding adds it.
    for(int past=0;past<=reads;++past) for(int now:{0,1,past-1,past,past+1,reads-past}) {
        if(now<0 || past+now>reads) continue;
        assert(leading(past+now*current_vote)==(past>now ? past : 0));
    }
    // n rows: known outside THINK, age in the current thought, the rest earlier ones.
    assert(!opens(0,reads-1,100000,reads));      // no full second read
    assert(opens(0,reads,100000,reads));
    assert(!opens(98000,1000,100000+0,reads-1)); // under 2048 rows of history
    assert(!opens(40000,10000,100000,1024));     // exactly its share of the context
    assert(opens(40000,10000,100000,1025));
    assert(!opens(40000,10000,100000,0));        // closed by the current thought
    // Full context, almost all of it earlier thoughts.
    assert(opens(1024,1024,500000,reads));
    assert(!opens(1024,1024,500000,reads*99/100));
    std::mt19937 rng(4419);
    for(int i=0;i<200000;++i) {
        const int n=reads+1+int(rng()%497000), age=1+int(rng()%n), known=int(rng()%(n-age+1)), crowd=int(rng()%(reads+1));
        const int prior=n-known-age;
        const bool share=__int128(crowd)*n>__int128(reads)*prior;
        assert(opens(known,age,n,crowd)==(n-prior>=reads && prior>=reads && share));
    }
}

int main() {
    marks();
    gate();
    std::puts("renew: marks and gate");
}
