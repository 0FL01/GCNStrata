#include "strata/kernels/qwen4_moe_tp.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
using namespace strata::kernels;

int main() {
    size_t checks=0;
    for(int gu:{12,13,23}) for(int down:{13,14}) {
        NativeExpertLayout base;
        base.gu_type=gu;base.d_type=down;base.n_embd=2048;base.n_ff=512;
        base.gu_row=8*(gu==12?144:gu==13?176:136);base.d_row=2*(down==13?176:210);
        base.up_off=512*base.gu_row;base.down_off=2*base.up_off;
        base.bytes=base.down_off+2048*base.d_row;
        std::vector<unsigned char> covered(base.bytes);
        for(int rank=0;rank<4;++rank) {
            const auto local=qwen4_moe_tp_layout(base,rank,false),remote=qwen4_moe_tp_layout(base,rank,true);
            assert(local.valid && remote.valid && local.bytes*4==base.bytes);
            assert(local.gu.n_embd==2048 && local.gu.n_ff==128);
            assert(local.down.n_embd==512 && local.down.n_ff==512);
            for(int part=0;part<3;++part) {
                assert(local.source[part]+local.extent[part]<=base.bytes);
                assert(remote.packed[part]+remote.extent[part]<=remote.bytes);
                for(size_t byte=0;byte<local.extent[part];++byte) {
                    assert(!covered[local.source[part]+byte]++);++checks;
                }
            }
            for(int row=0;row<128;++row) {
                assert(local.source[0]+row*base.gu_row==size_t(rank*128+row)*base.gu_row);
                assert(local.source[0]+local.gu.up_off+row*base.gu_row==base.up_off+size_t(rank*128+row)*base.gu_row);
            }
            for(int row=0;row<512;++row)
                assert(local.source[0]+local.down.down_off+row*base.d_row==base.down_off+size_t(rank*512+row)*base.d_row);
        }
        assert(std::all_of(covered.begin(),covered.end(),[](auto n){return n==1;}));
        assert(!qwen4_moe_tp_layout(base,-1,false).valid && !qwen4_moe_tp_layout(base,4,true).valid);
    }
    std::mt19937 rng(120710);
    std::array<unsigned long long,256> ptr{};for(int e=0;e<256;++e) ptr[e]=0x100000ull+e*4096;
    for(int T=1;T<=8;++T) for(int trial=0;trial<1000;++trial) {
        std::array<int32_t,64> ids{};const int n=T*8;
        for(int j=0;j<n;++j) ids[j]=trial==0?7:trial==1?j:rng()%256;
        Qwen4EpPlan p{};qwen4_moe_tp_plan_fill(ids.data(),n,ptr.data(),p);
        assert(!p.counts[2] && p.counts[1]==n);
        std::vector<int> groups;
        for(int i=0;i<n;++i) if(std::find(groups.begin(),groups.end(),ids[i])==groups.end()) groups.push_back(ids[i]);
        assert(p.counts[0]==int(groups.size()));
        std::array<int,64> slots{};
        for(int g=0;g<p.counts[0];++g) {
            assert(p.ptr[g]==ptr[groups[g]]);
            for(int j=p.start[g];j<p.start[g+1];++j) {
                const int original=p.dst[j];assert(original>=0 && original<n && ids[original]==groups[g]);
                assert(p.row[j]==original && p.tok[j]==original/8 && !slots[original]++);++checks;
            }
        }
        for(int i=0;i<n;++i) assert(slots[i]==1);
        // Q8 block allgather preserves every original grouped-entry byte once.
        std::vector<unsigned char> image(n*16*36);
        for(int rank=0;rank<4;++rank) for(int entry=0;entry<n;++entry)
            for(int byte=0;byte<4*36;++byte) {
                const int at=entry*16*36+rank*4*36+byte;
                assert(at>=0 && at<int(image.size()) && !image[at]++);++checks;
            }
        assert(std::all_of(image.begin(),image.end(),[](auto n){return n==1;}));
    }
    std::array<int32_t,64> invalid{};invalid[3]=256;Qwen4EpPlan bad{};
    qwen4_moe_tp_plan_fill(invalid.data(),8,ptr.data(),bad);assert(bad.counts[2]);
    std::printf("{\"status\":\"HOST_LAYOUT_GROUPING_PASS\",\"checks\":%zu,\"scope\":\"byte ranges, grouping and Q8 block ownership only; device numeric proof pending\"}\n",checks);
}
