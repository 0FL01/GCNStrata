#include "../src/nemo/first.hpp"
#include <cassert>
int main() {
    nemo::first::Eight<512> set;
    int related[9]={};
    for (int i=0,n=0;i<262144 && n<9;++i) if(set.find(i)==0) related[n++]=i;
    assert(related[8]);
    for (int j=0;j<8;++j) set.publish(related[j],set.find(related[j]));
    set.publish(related[0],set.find(related[0]));
    int evicted=set.find(related[8]);
    assert(set.hit(related[1],evicted));
    set.entries[evicted]={};
    assert(!set.hit(related[8],evicted) && !set.hit(related[1],evicted));
    set.publish(related[8],set.find(related[8]));
    for (int j=0;j<9;++j) assert(set.hit(related[j],set.find(related[j]))==(j!=1));
    set.clear();
    for (int j=0;j<9;++j) assert(!set.hit(related[j],set.find(related[j])));
    nemo::first::Tags table;
    // A provisional token collides with the previous occupant. Cancellation
    // before publication leaves neither ID live; after publication a rejected
    // proposal is still reusable independent of its position or GDP banks.
    int other=1;
    while (other<262144 && table.index(other)!=table.index(0)) ++other;
    assert(other<262144);
    table.publish(0);
    table.evict(other);
    assert(!table.hit(0) && !table.hit(other));
    table.publish(other);
    assert(table.hit(other) && !table.hit(0));
    table.clear();
    for (int i=0;i<262144;++i) {
        assert(!table.hit(i));
        if (int old=table.id[table.index(i)]) {
            assert(table.hit(old-1));
            table.evict(i);
            assert(!table.hit(old-1));
        }
        table.publish(i);
        assert(table.hit(i));
    }
    int n=0;
    for (int i=0;i<262144;++i) n+=table.hit(i);
    assert(n==nemo::first::slots);
    table.clear();
    for (int i=0;i<262144;++i) assert(!table.hit(i));
}
