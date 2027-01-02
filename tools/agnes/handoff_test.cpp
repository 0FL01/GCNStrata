#include "../../src/agnes/handoff.hpp"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
using U=uint64_t;
static U mix(U a,U b) { return (a^(b+0x9e3779b97f4a7c15ull+(a<<6)+(a>>2)))*0xbf58476d1ce4e5b9ull; }
int main() {
    constexpr int N=4,K=7,End=3000,Size=End+K+2;
    std::vector<U> truth(Size),tape(Size);
    std::vector<std::array<U,N>> want(Size),state(Size);
    truth[0]=1;
    for(int p=0;p+1<Size;++p) {
        U x=truth[p];
        for(int g=0;g<N;++g) x=want[p+1][g]=mix(want[p][g],x);
        truth[p+1]=x;
    }
    std::array<U,2*N> box{};
    U out=0;
    const int us[N]={45,63,43,41};
    agnes::Handoff<N> rows(3,[&](int g,const agnes::Handoff<N>::Row& r) {
        const int p=r.base+r.index;
        U& x=box[(r.epoch&1)*N+r.index%N];
        if(!g) x=tape[p];
        std::this_thread::sleep_for(std::chrono::microseconds(us[g]+mix(p,g)%20));
        x=state[p+1][g]=mix(state[p][g],x);
        if(g==N-1) out=x;
    });
    std::mt19937 rng(8539);
    U anchor=1;
    int pos=0,bad=0;
    while(pos<End) {
        tape[pos]=anchor;
        rows.begin(pos,K+1);
        for(int i=1;i<=K;++i) tape[pos+i]=rng()%100<55?truth[pos+i]:0;
        rows.publish();
        int kept=0;
        rows.run([&](int i) {
            bad+=out!=truth[pos+i+1];
            anchor=out; kept=i+1;
            return i<K && out==tape[pos+i+1];
        });
        pos+=kept;
    }
    rows.drain();
    std::printf("bad=%d overlapped=%d\n",bad,rows.overlaps());
    return bad || !rows.overlaps();
}
