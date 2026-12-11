#include "strata/core/qwen4_head_ep4_runtime.hpp"
#include "strata/kernels/qwen4_phase_trace.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <vector>

namespace C=strata::core;
using Runtime=C::Qwen4HeadEp4Runtime;
using Mode=C::Qwen4HeadEp4Mode;
using Profile=C::Qwen4HeadEp4GdnProfile;
namespace {
void need(bool value,const std::string& why){if(!value)throw std::runtime_error(why);}
std::vector<int32_t> span(const std::vector<int32_t>& ids,int first,int n){
    need(first>=0&&n>0&&size_t(first+n)<=ids.size(),"input extent");return {ids.begin()+first,ids.begin()+first+n};
}
double median(std::vector<double> x){need(!x.empty(),"nonempty timing samples");std::sort(x.begin(),x.end());return x[x.size()/2];}
uint64_t hash_bytes(const void* data,size_t n){uint64_t h=1469598103934665603ull;const auto* p=static_cast<const unsigned char*>(data);for(size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ull;}return h;}
struct Proof{std::array<uint64_t,4> state;std::vector<float> logits;std::vector<int32_t> picks;};
std::vector<float> all_logits(Runtime& runtime,int t,std::string& error){
    std::vector<float> result,row;
    for(int i=0;i<t;++i){need(runtime.copy_logits(i,row,error),error);result.insert(result.end(),row.begin(),row.end());}
    return result;
}
void prefix(Runtime& runtime,const std::vector<int32_t>& ids){
    std::string e;C::Qwen4HeadEp4Result r;need(runtime.reset(e),e);
    need(runtime.run(span(ids,0,32),Mode::PromptG32,r,e),e);need(runtime.commit(32,e),e);
}
struct Sample{double body,verifier_host,complete_host;};
Sample measured(Runtime& runtime,const std::vector<int32_t>& input,std::vector<int32_t>& picks){
    std::string e;C::Qwen4HeadEp4Result r;const auto start=std::chrono::steady_clock::now();
    need(runtime.run(input,Mode::VerifierG16,r,e),e);need(runtime.commit(int(input.size()),e),e);
    const auto finish=std::chrono::steady_clock::now();picks=r.picks;
    Sample sample{r.body_us,r.host_us,std::chrono::duration<double,std::micro>(finish-start).count()};
    need(std::isfinite(sample.body)&&sample.body>0&&std::isfinite(sample.verifier_host)&&sample.verifier_host>0&&
         std::isfinite(sample.complete_host)&&sample.complete_host>0,"finite complete runtime timing");return sample;
}
}
int main(int argc,char** argv){
    setvbuf(stdout,nullptr,_IONBF,0);
    try{
        bool expert_pair=false,transport_pair=false,compact_pair=false,one_block=false,check_hc=false,push8=false;
        while(argc>1){const std::string flag=argv[1];
            if(flag=="--expert-banks"){need(!expert_pair,"duplicate expert pair flag");expert_pair=true;}
            else if(flag=="--transport"){need(!transport_pair,"duplicate transport pair flag");transport_pair=true;}
            else if(flag=="--compact-routed-pair"){need(!compact_pair,"duplicate compact route pair flag");compact_pair=true;}
            else if(flag=="--original-one-block"){need(!one_block,"duplicate single block flag");one_block=true;}
            else if(flag=="--hc-check"){need(!check_hc,"duplicate HC check flag");check_hc=true;}
            else if(flag=="--push8"){need(!push8,"duplicate push8 flag");push8=true;}
            else break;
            --argc;++argv;
        }
        need(int(expert_pair)+int(transport_pair)+int(compact_pair)+int(one_block)<=1,"choose one cost comparison");
        need(!push8||one_block||compact_pair,"--push8 fixes transport for a single block or a compact routed pair");
        need(!check_hc||one_block||transport_pair||compact_pair,"HC selection must be fixed within a process");
        need(argc>=8,"usage: qwen4_head_ep4_runtime_cost_probe [--expert-banks|--transport|--compact-routed-pair|--original-one-block] [--hc-check] [--push8] PACK PLE CONTEXT BULK IDS_TEXT SAMPLES_PER_BLOCK GGUF...");
        C::Qwen4HeadEp4Options options;options.pack=argv[1];options.ple_shard=argv[2];options.max_context=std::stoi(argv[3]);options.bulk_rows=std::stoi(argv[4]);
        options.check_hc=check_hc;
        const int cycles=std::stoi(argv[6]);need(cycles>=3&&cycles<=16,"bounded samples per ABBA block");for(int i=7;i<argc;++i)options.shards.push_back(argv[i]);
        std::ifstream in(argv[5]);need(bool(in),"actual input fixture");std::vector<int32_t> ids;int64_t id=0;while(in>>id){need(id>=0&&id<248320,"token vocabulary");ids.push_back(int32_t(id));}need(in.eof()&&ids.size()>=40,"fixture through prefix32 plus eight verifier rows");
        const bool same_math_pair=transport_pair||compact_pair;
        const char* baseline=compact_pair?"original-rows2-rectangular":one_block?"original-rows2":transport_pair?"original-rows2-baseline":expert_pair?"phase8-31-rows2":"legacy";
        const char* candidate_name=compact_pair?"original-rows2-compact":transport_pair?"original-rows2-push8":expert_pair||one_block?"original-rows2":"rows2-commit64";
        const char* baseline_math=one_block||same_math_pair?C::kQwen4HeadEp4Rows2OriginalMath:expert_pair?C::kQwen4HeadEp4Rows2PhaseMath:C::kQwen4HeadEp4PhaseMath;
        const char* candidate_math=expert_pair||same_math_pair||one_block?C::kQwen4HeadEp4Rows2OriginalMath:C::kQwen4HeadEp4Rows2PhaseMath;
        std::printf("{\"kind\":\"runtime_cost_identity\",\"baseline_math\":\"%s\",\"candidate_math\":\"%s\",\"block_order\":[\"%s\"",baseline_math,candidate_math,baseline);
        if(!one_block)std::printf(",\"%s\",\"%s\",\"%s\"",candidate_name,candidate_name,baseline);
        std::printf("],\"context\":%d,\"bulk_rows\":%d,\"prefix\":32,\"samples_per_block\":%d,\"full40_weights_coexist\":false,\"bulk_dma\":false,\"hc_check\":%s,\"single_block_transport\":\"%s\",\"compact_routed_pair\":%s,\"capture_and_prefix_reset_excluded\":true,\"keeps_all_input_rows\":true,\"full_state_prerequisite_required\":true,\"phase_observer_enabled\":%s}\n",
            options.max_context,options.bulk_rows,cycles,check_hc?"true":"false",push8?"push8":"baseline",compact_pair?"true":"false",strata::kernels::qwen4_phase_trace_requested()?"true":"false");
        std::map<int,std::array<std::array<std::vector<double>,3>,2>> samples;
        std::map<int,Proof> same_math_reference;
        for(int block=0;block<(one_block?1:4);++block){const bool candidate=block==1||block==2;
            options.gdn_profile=expert_pair||same_math_pair||one_block||candidate?Profile::Rows2Commit64:Profile::Legacy;
            options.expert_profile=same_math_pair||one_block||(expert_pair&&candidate)?C::Qwen4HeadEp4ExpertProfile::Original:C::Qwen4HeadEp4ExpertProfile::Phase8To31;
            options.transport=(one_block||compact_pair?push8:transport_pair&&candidate)?C::Qwen4HeadEp4Transport::ChunkPush8:C::Qwen4HeadEp4Transport::Baseline;
            options.compact_routed=compact_pair&&candidate;
            Runtime runtime;std::string e;need(runtime.init(options,e),e);
            for(int t:{1,2,3,8}){const auto input=span(ids,32,t);std::vector<int32_t> reference_picks;
                prefix(runtime,ids);measured(runtime,input,reference_picks);std::array<uint64_t,4> reference_state{};need(runtime.state_digest(reference_state,e),e);
                const auto reference_logits=all_logits(runtime,t,e);
                if(same_math_pair){if(block==0)same_math_reference.emplace(t,Proof{reference_state,reference_logits,reference_picks});
                    else{const auto& proof=same_math_reference.at(t);need(reference_state==proof.state&&reference_picks==proof.picks&&reference_logits.size()==proof.logits.size()&&std::memcmp(reference_logits.data(),proof.logits.data(),reference_logits.size()*4)==0,"cross-arm state/head/picks differ");}}
                for(int warm=0;warm<2;++warm){prefix(runtime,ids);std::vector<int32_t> picks;measured(runtime,input,picks);need(picks==reference_picks,"warm own trajectory differs");}
                for(int cycle=0;cycle<cycles;++cycle){prefix(runtime,ids);std::vector<int32_t> picks;const auto s=measured(runtime,input,picks);need(picks==reference_picks,"timed own trajectory differs");
                    samples[t][candidate][0].push_back(s.body);samples[t][candidate][1].push_back(s.verifier_host);samples[t][candidate][2].push_back(s.complete_host);
                    std::printf("{\"kind\":\"runtime_sample\",\"block\":%d,\"profile\":\"%s\",\"T\":%d,\"cycle\":%d,\"body_gpu_us\":%.6f,\"verifier_host_us\":%.6f,\"complete_host_us\":%.6f}\n",block,candidate?candidate_name:baseline,t,cycle,s.body,s.verifier_host,s.complete_host);}
                std::array<uint64_t,4> state{};need(runtime.state_digest(state,e),e);const auto logits=all_logits(runtime,t,e);
                need(state==reference_state&&logits.size()==reference_logits.size()&&std::memcmp(logits.data(),reference_logits.data(),logits.size()*4)==0,"clean full40 state/head replay differs");
                need(runtime.position()==32+t&&runtime.accepted_tokens()==span(ids,0,32+t),"clean complete commit frontier");
                int accepted=0;need(runtime.accepted_taps(accepted)!=nullptr&&accepted==t,"accepted tap extent after complete commit");
                std::printf("{\"kind\":\"runtime_replay\",\"block\":%d,\"T\":%d,\"all40_state\":true,\"all_full_original_head\":true,\"all_picks\":true,\"accepted_frontier_and_tap_extent\":true,\"tap_values_compared\":false,\"state_digest\":[\"%016llx\",\"%016llx\",\"%016llx\",\"%016llx\"],\"all_logits_fnv\":\"%016llx\",\"picks_fnv\":\"%016llx\"}\n",block,t,
                    (unsigned long long)state[0],(unsigned long long)state[1],(unsigned long long)state[2],(unsigned long long)state[3],
                    (unsigned long long)hash_bytes(logits.data(),logits.size()*4),(unsigned long long)hash_bytes(reference_picks.data(),reference_picks.size()*4));
            }
            // The full40 allocation set is destroyed and globally drained here
            // before the next ABBA block can load another numerical profile.
        }
        for(const auto& [t,x]:samples){
            if(one_block){need(x[0][0].size()==size_t(cycles)&&x[1][0].empty(),"complete single-block inventory");
                std::printf("{\"kind\":\"runtime_cost_single\",\"T\":%d,\"samples\":%d,\"median\":\"upper_middle\",\"body_gpu_us\":%.6f,\"verifier_host_us\":%.6f,\"complete_host_us\":%.6f}\n",t,cycles,median(x[0][0]),median(x[0][1]),median(x[0][2]));continue;}
            need(x[0][0].size()==size_t(2*cycles)&&x[1][0].size()==size_t(2*cycles),"complete ABBA block inventory");
            std::printf("{\"kind\":\"runtime_cost\",\"T\":%d,\"samples_per_arm\":%d,\"median\":\"upper_middle\",\"legacy_body_us\":%.6f,\"candidate_body_us\":%.6f,\"legacy_verifier_host_us\":%.6f,\"candidate_verifier_host_us\":%.6f,\"legacy_complete_host_us\":%.6f,\"candidate_complete_host_us\":%.6f,\"body_ratio\":%.9f,\"complete_host_ratio\":%.9f}\n",
                t,cycles*2,median(x[0][0]),median(x[1][0]),median(x[0][1]),median(x[1][1]),median(x[0][2]),median(x[1][2]),median(x[1][0])/median(x[0][0]),median(x[1][2])/median(x[0][2]));}
        std::printf("{\"kind\":\"closure\",\"status\":\"%s\",\"own_replay\":true,\"clean_abba_blocks\":%s,\"cross_transport_state_head_picks\":%s,\"cross_compact_state_head_picks\":%s,\"cross_process_fingerprints_available\":true,\"AgentOps_speed_qualified\":false,\"quality_qualified\":false,\"capacity_filled\":false}\n",
            one_block?"PASS_FULL40_SINGLE_BLOCK_COST_SCREEN":transport_pair?"PASS_FULL40_TRANSPORT_COST_SCREEN":compact_pair?"PASS_FULL40_COMPACT_ROUTED_COST_SCREEN":expert_pair?"PASS_FULL40_EXPERT_BANK_COST_SCREEN":"PASS_FULL40_GDN_COST_SCREEN",
            one_block||strata::kernels::qwen4_phase_trace_requested()?"false":"true",transport_pair?"true":"false",compact_pair?"true":"false");return 0;
    }catch(const std::exception& e){std::fprintf(stderr,"head_ep4_runtime_cost_probe: %s\n",e.what());return 1;}
}
