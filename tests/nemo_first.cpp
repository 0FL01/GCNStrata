#include "../src/nemo/first.hpp"
#include <cassert>
int main() {
    nemo::first::Tags table;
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
