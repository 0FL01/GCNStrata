#include <cassert>
#include <algorithm>
#include <array>
#include <vector>
#include "../src/nemo/runtime/quill.hpp"
int main() {
    Quill q;
    std::vector<int> v{1001,1002,1003,1004,1005,1006,1007,1008,2001,2002,2003,7,1001,1002,1003,1004,1005};
    assert(q.extend(v,1006,{1007,1008,0},2)==(Quill::Run{2001,-1,-1}));
    assert(q.extend(v,1006,{1007,1009,0},2)[0]<0);
    v.push_back(1006);
    assert(q.extend(v,1007,{1008,0,0},1)==(Quill::Run{2001,2002,-1}));
    v.push_back(1007);
    assert(q.extend(v,1008,{},0)==(Quill::Run{2001,2002,2003}));
    q.clear(); v[0]++; assert(q.extend(v,1008,{},0)[0]<0);
    q.clear(); v[0]--; v[9]=42;
    assert(q.extend(v,1008,{},0)==(Quill::Run{2001,-1,-1}));
    q.clear(); v[2]=v[14]=42; assert(q.extend(v,1008,{},0)[0]<0);
}
