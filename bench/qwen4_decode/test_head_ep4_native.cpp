#include "strata/core/qwen4_head_ep4_native_policy.hpp"
#include "strata/core/qwen4_head_ep4_profile.hpp"
#include "strata/core/qwen4_ep4_exchange.hpp"
#include "strata/kernels/qwen4_split32_layout.hpp"
#include <array>
#include <cstdio>
#include <stdexcept>
namespace N=strata::core::head_ep4_native;
void check(bool v,const char* s){if(!v)throw std::runtime_error(s);}
int main(){try{
    size_t cases=0;std::string e;N::Request request;
    using G=strata::core::Qwen4HeadEp4GdnProfile;
    G profile=G::Legacy;
    check(strata::core::qwen4_head_ep4_gdn_profile_parse("rows2-commit64",profile)&&profile==G::Rows2Commit64,"explicit R2 profile");
    check(!strata::core::qwen4_head_ep4_gdn_profile_parse("rows2",profile)&&profile==G::Rows2Commit64,"invalid name changed selected profile");
    check(std::string(strata::core::qwen4_head_ep4_math(profile))!=strata::core::kQwen4HeadEp4PhaseMath,"session math identity alias");
    for(int t:{0,1,2,3,8,9,512}){
        check(strata::core::qwen4_head_ep4_gdn_rows2(profile,t)==(t>=1&&t<=8),"R2 narrow/bulk boundary");
        check(!strata::core::qwen4_head_ep4_gdn_rows2(G::Legacy,t),"legacy dispatch changed");++cases;
    }
    check(strata::core::qwen4_head_ep4_gdn_profile_parse("legacy",profile)&&profile==G::Legacy&&
          strata::core::qwen4_head_ep4_math(profile)==strata::core::kQwen4HeadEp4PhaseMath,"legacy identity changed");
    check(!strata::core::qwen4_head_ep4_gdn_profile_valid(G(2))&&strata::core::qwen4_head_ep4_math(G(2))==nullptr,"unknown profile admitted");
    using E=strata::core::Qwen4HeadEp4ExpertProfile;E expert=E::Phase8To31;
    check(strata::core::qwen4_head_ep4_expert_profile_parse("original",expert)&&expert==E::Original,"explicit original bank profile");
    check(!strata::core::qwen4_head_ep4_expert_profile_parse("original-ish",expert)&&expert==E::Original,"unknown bank changed profile");
    check(strata::core::qwen4_head_ep4_expert_profile_parse("original-split32",expert)&&expert==E::OriginalSplit32,"explicit Split32 bank profile");
    for(G g:{G::Legacy,G::Rows2Commit64}){
        check(std::string(strata::core::qwen4_head_ep4_math(g,E::Original))!=strata::core::qwen4_head_ep4_math(g,E::Phase8To31),"original/Phase session math alias");
        check(std::string(strata::core::qwen4_head_ep4_math(g,E::OriginalSplit32))!=strata::core::qwen4_head_ep4_math(g,E::Original),"Split32/original session math alias");
        check(strata::core::qwen4_head_ep4_math(g,E(3))==nullptr,"unknown expert bank math admitted");++cases;}
    check(std::string(strata::core::qwen4_head_ep4_math(G::Legacy,E::Original))!=strata::core::qwen4_head_ep4_math(G::Rows2Commit64,E::Original),"original GDN numerical profiles alias");
    namespace S=strata::kernels::qwen4_split32;
    check(S::BankBytes==125829120,"Split32 resident bank census");
    uint32_t rng=906;std::array<uint8_t,352> row{};
    for(int test=0;test<256;++test){
        for(uint8_t& x:row){rng=1664525u*rng+1013904223u;x=uint8_t(rng>>24);}
        for(int rank=0;rank<4;++rank){const auto b=S::pack_down128(row.data(),rank);
            const auto* original=row.data()+(rank/2)*176;
            check(std::memcmp(&b.d,original,2)==0&&std::memcmp(&b.minimum,original+2,2)==0,"Split32 original FP16 scales");
            // Decode from the original strides and packed Down128 separately.
            for(int j=0;j<128;++j){const int i=(rank%2)*128+j;
                const int lo=(original[48+i/64*32+i%32]>>(4*(i/32%2)))&15;
                const int hi=(original[16+i%32]>>(i/32))&1;
                const int packed_lo=(b.low[j/64*32+j%32]>>(4*(j/32%2)))&15;
                const int packed_hi=(b.high[j%16]>>(4*(j%32/16)+j/32))&1;
                check((lo|(hi<<4))==(packed_lo|(packed_hi<<4)),"Split32 lossless Down symbol");}
            for(int g=0;g<4;++g){const int i=(rank%2)*4+g;
                const int expected_scale=i<4?original[4+i]%64:original[8+i]%16+16*(original[i]>>6);
                const int expected_min=i<4?original[8+i]%64:(original[8+i]>>4)+16*(original[4+i]>>6);
                check(b.scale[g]==expected_scale&&b.mins[g]==expected_min,"Split32 original Down scale/min");}
            ++cases;
        }
    }
    using T=strata::core::Qwen4HeadEp4Transport;T transport=T::Baseline;
    check(strata::core::qwen4_head_ep4_transport_parse("push8",transport)&&transport==T::ChunkPush8,"explicit push8 transport");
    check(!strata::core::qwen4_head_ep4_transport_parse("push",transport)&&transport==T::ChunkPush8,"unknown transport changed selection");
    check(!strata::core::qwen4_head_ep4_transport_valid(T(2))&&strata::core::qwen4_head_ep4_transport_name(T(2))==nullptr,"unknown transport admitted");
    using X=strata::core::Qwen4EP4Exchange;
    for(int t:{1,8,9,512}){
        check(X::ready_bytes(t,X::Transport::Baseline)==512,"baseline ready census changed");
        check(X::ready_bytes(t,X::Transport::ChunkPush8)==size_t(t<=8?4128:512),"narrow push8 ready census");++cases;}
    check(N::request("GEN 8 temperature=0 top_k=40 top_p=0.9 min_p=0.1 seed=2 turn_at=0 ckpt=0 cvec=1 1,2,3",16,request,e),"greedy neutral options");
    check(request.max_new==8&&request.ids==std::vector<int32_t>({1,2,3}),"parsed request");
    for(const auto* line:{"GEN 0 1","GEN 16 1","GEN 1 248320","GEN 1 1,","GEN 1 1,,2","GEN 1 -1","GEN 1 1 2",
        "GEN 1 temperature=1 1","GEN 1 temperature=nan 1","GEN 1 penalty_repeat=1.1 1","GEN 1 top_k=4 top_k=5 1",
        "GEN 1 1 top_k=4","GEN 1 pin=1 1","GEN 1 turn_at=1 1","GEN 9223372036854775808 1","GENI 1 1"}){
        check(!N::request(line,16,request,e),"malformed or unsupported request admitted");++cases;
    }
    check(N::reusable({1,2},{1,2,3})==2&&N::reusable({1,2},{1,2})==0&&N::reusable({1,2},{1,3})==0,"live prefix/anchor policy");
    // Independent target automaton: true continuation is 100+i. Deliberately
    // corrupt one draft at every frontier; positions after it are irrelevant.
    for(int t=1;t<=8;++t)for(int frontier=0;frontier<t;++frontier)for(int cap=1;cap<=t;++cap)for(int stop=-1;stop<t;++stop){
        std::vector<int32_t> input{42},pick;for(int j=0;j<t;++j){pick.push_back(100+j);if(j+1<t)input.push_back(j==frontier?999:100+j);}
        const auto eos=stop<0?std::vector<int32_t>{}:std::vector<int32_t>{100+stop};auto d=N::decide(input,pick,cap,eos);
        std::vector<int32_t> expected;int accepted=0;
        for(int i=0;i<cap&&i<t;++i){const int target=100+i;expected.push_back(target);if(i+1<t&&input[size_t(i+1)]==target)++accepted;
            if(i==stop||i+1==t||input[size_t(i+1)]!=target)break;}
        check(d.output==expected&&d.keep==int(expected.size())&&d.accepted==accepted,"prefix/bonus/EOS/cap automaton");
        check(d.eos==(stop>=0&&std::find(expected.begin(),expected.end(),100+stop)!=expected.end()),"EOS verdict");
        // The consumed target sequence is exactly the prior anchor followed by
        // every emitted token except the final pending anchor.
        for(int i=1;i<d.keep;++i)check(input[size_t(i)]==expected[size_t(i-1)],"commit/output alignment");
        ++cases;
    }
    std::printf("HEAD_EP4_NATIVE_CPU_PASS cases=%zu\n",cases);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
