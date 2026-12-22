#include "../src/nemo/lexical.hpp"
#include <cassert>
using namespace nemo::lexical;
int main() {
    constexpr int n=262144, rows=n/4;
    std::vector<int> ids;
    int d=0;
    for (int count:{48891,34149,32574,15458}) {
        for (int i=0;i<count;++i) ids.push_back(d*rows+int(int64_t(i)*rows/count));
        ++d;
    }
    auto packs=plan(n,ids);
    std::vector<int> got;
    int spills=0;
    for(int i=0;i<4;++i) {
        auto& b=packs[i];
        auto& v=b.tokens;
        assert(b.spill%2==0 && int(v.size())==b.spill+rows);
        spills+=b.spill;
        assert(std::is_sorted(v.begin(),v.begin()+rows/2));
        got.insert(got.end(),v.begin(),v.begin()+rows/2);
        std::sort(v.begin()+b.spill,v.end());
        for(int j=0;j<rows;++j) assert(v[b.spill+j]==i*rows+j);
    }
    assert(spills==17504);
    std::sort(got.begin(),got.end());
    assert(got==ids);
    assert(shortlist({1,0,1,1,0,1,1,1})==std::vector<int>({0,2,3,5}));
    ids.back()=ids.front();
    try { plan(n,ids); return 1; } catch(const std::runtime_error&) {}
}
