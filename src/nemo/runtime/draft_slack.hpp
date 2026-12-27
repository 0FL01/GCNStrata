#pragma once
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace nemo {
// Host receipts in ms, relative to a common wave origin. Do not count thread
// joins or commit overhead as usable time. This is a ceiling: another S0
// would also compete with the A head for GPU 0 bandwidth and scratch banks.
struct DraftSlack {
    struct Bucket {
        std::vector<double> b2, c0, joint, s0, spare;
        void add(double a,double b,double start,double c) {
            const double last=std::max({a,b,c});
            b2.push_back(last-b);
            c0.push_back(last-c);
            joint.push_back(last-std::max(b,c));
            s0.push_back(c-start);
            spare.push_back((last-c)-(c-start));
        }
        void report(int hit,int masked) {
            if (b2.empty()) return;
            std::cerr<<"d19_slack_ms hit="<<hit<<" masked="<<masked<<" n="<<b2.size();
            auto emit=[](const char* name,std::vector<double>& v) {
                std::sort(v.begin(),v.end());
                const size_t n=v.size();
                std::cerr<<' '<<name<<"_p05="<<v[(n-1)/20]<<' '<<name<<"_median="<<(v[(n-1)/2]+v[n/2])/2;
            };
            emit("b2",b2); emit("c0",c0); emit("joint",joint); emit("s0",s0); emit("spare",spare);
            std::cerr<<'\n';
        }
    } waves[2][2];
    const bool enabled=[] {
        const char* p=std::getenv("D19_SLACK");
        return p && p[0]=='1' && !p[1];
    }();
    void clear() { for (auto& row:waves) for (auto& wave:row) wave={}; }
    ~DraftSlack() {
        if (enabled) for (int h:{0,1}) for (int m:{0,1}) waves[h][m].report(h,m);
    }
};
} // namespace nemo
