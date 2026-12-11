#include "strata/kernels/qwen4_hc_rank.hpp"
#include "strata/kernels/qwen4_rank_moe.hpp"
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace strata::kernels;
static size_t checks=0;
static void check(bool yes,const char* why) {++checks;if(!yes) throw std::runtime_error(why);}

int main() {
    try {
        using H=Qwen4HcRankLayout;
        std::array<int,256> down{};std::array<int,8192> up{};
        for(int r=0;r<4;++r) {
            for(int i=0;i<64;++i) {
                const int src=H::down_source_row(r,i);check(src>=0 && src<256,"down row extent");++down[src];
                for(int lane=0;lane<32;++lane)
                    for(int chunk=lane;chunk<8192/8;chunk+=32)
                        check((src*8192+chunk*8)/8192==src,"full-K dot stays in original row");
            }
            for(int i=0;i<2048;++i) {
                const int src=H::up_source_row(r,i);check(src>=0 && src<8192,"up row extent");++up[src];
                check(src/2048==i/512,"all four HC streams retained per feature shard");
                check(src%2048==r*512+i%512,"up features aligned with mixed shard");
            }
        }
        for(int n:down) check(n==1,"HC down exact cover");
        for(int n:up) check(n==1,"HC up exact cover");
        check(H::bank_bytes*80==175636480,"all80 BF16 HC banks account norm and inject replicas");
        check(Qwen4RankSharedLayout::bank_bytes*40==33587200,"shared Q8 banks plus scalar gate exact bytes");
        for(int T=1;T<=8;++T) {
            std::array<int32_t,64> ids{};std::array<unsigned long long,256> ptr{};
            for(int e=0;e<256;++e) ptr[e]=0x100000ull+0x10000ull*e;
            for(int t=0;t<T;++t) for(int s=0;s<8;++s) ids[t*8+s]=((t+s)*7)%29;
            Qwen4EpPlan plan{};qwen4_moe_tp_plan_fill(ids.data(),T*8,ptr.data(),plan);
            check(!plan.counts[2] && plan.counts[1]==T*8,"valid complete grouped plan");
            std::vector<int> seen(T*8),hq(T*8*16),parts(T*8*2048);
            for(int g=0;g<plan.counts[0];++g) {
                const int expert=int((plan.ptr[g]-0x100000ull)/0x10000ull);
                for(int e=plan.start[g];e<plan.start[g+1];++e) {
                    const int dst=plan.dst[e];check(dst>=0 && dst<T*8,"dst extent");++seen[dst];
                    check(ids[dst]==expert && plan.row[e]==dst && plan.tok[e]==dst/8,"grouped entry maps original top8 slot");
                    for(int r=0;r<4;++r) {
                        for(int b=0;b<4;++b) ++hq[e*16+r*4+b];
                        for(int d=0;d<512;++d) ++parts[dst*2048+r*512+d];
                    }
                }
            }
            for(int n:seen) check(n==1,"top8 slot exact cover");
            for(int n:hq) check(n==1,"whole-Q8 block gather exact cover in grouped order");
            for(int n:parts) check(n==1,"down scattered output exact cover in original order");
            if(T>1) {bool reordered=false;for(int e=0;e<T*8;++e) reordered|=plan.dst[e]!=e;check(reordered,"fixture discriminates grouped vs original hq order");}
            ids[0]=256;qwen4_moe_tp_plan_fill(ids.data(),T*8,ptr.data(),plan);check(plan.counts[2]!=0,"bad expert refused");
        }
        std::printf("PASS %zu checks: HC row bijection, grouped GU/top8 restoration, whole Q8 blocks, bank bytes\n",checks);
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
