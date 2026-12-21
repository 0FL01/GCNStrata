#pragma once
#include "../graph.hpp"
#include <fstream>
namespace nemo {
#include "../pinned_alloc.hpp"
using Tokens = std::vector<int>;
#include "../state/checkpoint.hpp"
#include "speculation.hpp"
// Lab-only, in-process SHA-256 via Linux AF_ALG. No files or raw state IPC.
const bool state_test=[] {
    const char* p=std::getenv("NEMO_STATE_TEST");
    return p && p[0]=='1' && !p[1];
}();

// Only these data describe the current prefix. Scores are either on
// the host (winner == -1) or owned by the last target projection.
struct CommittedState {
    Tokens tokens;
    std::vector<float> scores;
    std::deque<Checkpoint> snapshots;
    float* previous=nullptr;
    int device_winner=-1; // set only while latest scores are device-owned
    CommittedState(): scores(vocab) {}
};

namespace snapshot { std::string sha(const void*,size_t); }
struct Session : CommittedState, SpeculativeSlots {
    int ctx;
    std::string recipe="off";
    ActionPolicy action{"off"};
    uint64_t answer_visits=0, tool_visits=0, action_changed=0;
    ExitPolicy exit_policy{"off"};
    uint64_t probes=0, near_exits=0, raised=0, lowered=0;
    void head_stats() {
        if(action.enabled)
            std::cerr<<recipe<<" answers="<<answer_visits<<" tools="<<tool_visits<<" changed="<<action_changed<<'\n';
        answer_visits=tool_visits=action_changed=0;
        if(exit_policy.enabled && std::getenv("NEMO_EXIT_STATS"))
            std::cerr<<recipe<<" probes="<<probes<<" near="<<near_exits<<" raised="<<raised<<" lowered="<<lowered<<'\n';
        probes=near_exits=raised=lowered=0;
    }
    int cut=architecture::split2;
    int split2() const {return cut;}
    void configure(const std::string& name) {
        if(!tokens.empty() || !snapshots.empty() || trace) throw std::runtime_error("depth change requires empty session and split head");
        ExitPolicy policy(name);
        ActionPolicy next_action(name);
        Depth depth((policy.enabled || next_action.enabled)?"off":name,ctx);
        if(next_action.enabled) {
            const auto& ids=stages[3]->global.model.think;
            if(!split || ids.open<0 || ids.close<0 || ids.tools<0 || ids.inst<0 || ids.results<0 ||
               inst_end<0 || tool_end<0) throw std::runtime_error("answer requires split head and turn tokens");
        }
        if(policy.enabled) {
            const auto& ids=stages[3]->global.model.think;
            if(!split || ids.open<0 || ids.close<0 || ids.close>=vocab || ids.tools<0)
                throw std::runtime_error("exit requires split head and THINK tokens");
            if(policy.mix) split->prepare_exit(*stages[3]);
        }
        if(depth.brake && !split_head) throw std::runtime_error("THINK brake requires the split target head");
        cut=architecture::split2;
        if(depth.lo>=cuts[2] && depth.lo<cuts[2]+cut)
            cut=std::max(cut,depth.hi+1-cuts[2])+depth.extra();
        for(auto& stage:stages) stage->configure(depth);
        head_stats();
        action=next_action;
        exit_policy=policy;
        recipe=name;
        if(depth.steer) {
            auto path=std::getenv("NEMO_STEER");
            std::array<float,wide> delta;
            std::ifstream input(path?path:"",std::ios::binary);
            if(!input.read(reinterpret_cast<char*>(delta.data()),sizeof(delta)) || input.peek()!=EOF ||
               !std::all_of(delta.begin(),delta.end(),[](float v){return std::isfinite(v);}))
                throw std::runtime_error("expected finite FP32 NEMO_STEER");
            auto sha=snapshot::sha(delta.data(),sizeof(delta));
            if(sha.size()!=64) throw std::runtime_error("effort vector SHA failed");
            recipe+=":"+sha;
            std::cerr<<"edge0_sha256="<<sha<<'\n';
            stages[1]->select();
            HIP_OK(hipMemcpy(stages[1]->direction,delta.data(),sizeof(delta),hipMemcpyHostToDevice));
        }
    }
    std::array<std::unique_ptr<Stage>,4> stages;
    int chunk=8192, micro=tile_rows;
    double* cdf_host=nullptr;
    std::unique_ptr<SplitHead> split;
    std::unique_ptr<DraftHead> draft_head;
    std::unique_ptr<Lookahead> draft;
    top_detail::Best* top_buffer=nullptr;
    // Tool-call arguments are where agent clients re-serialize the model's
    // output (compact JSON). The first [ARGS] of a reply gets a checkpoint so
    // the next prompt restores past the reasoning instead of to the previous
    // prompt end.
    int args_id=-1,inst_end=-1,tool_end=-1;
    int early_anchor=0;
    PromptAnchors anchors;
    explicit Session(Model& m, int cap): ctx(cap), args_id(m.args_token()),inst_end(m.inst_end()),tool_end(m.tool_end()) {
        if (std::getenv("NEMO_CHUNK")) chunk=std::stoi(std::getenv("NEMO_CHUNK"));
        if (chunk<1 || chunk>16384) throw std::runtime_error("invalid NEMO_CHUNK");
        if (std::getenv("NEMO_MICRO")) micro=std::stoi(std::getenv("NEMO_MICRO"));
        if (micro<1 || (micro>128 && micro!=tile_rows)) throw std::runtime_error("invalid NEMO_MICRO");
        int n=0;
        HIP_OK(hipGetDeviceCount(&n));
        if (n!=4) throw std::runtime_error("expected four visible GPUs");
        // TB: NEMO_PAR_LOAD=1 builds the four stages concurrently (one host
        // thread per GPU: independent PCIe links, per-thread device context).
        // Weights and their device layout are identical to the serial path.
        if (std::getenv("NEMO_PAR_LOAD")) {
            std::array<std::exception_ptr,4> err{};
            std::vector<std::thread> threads;
            for (int d=0; d<4; ++d) threads.emplace_back([&,d] {
                try { stages[d]=std::make_unique<Stage>(m,d,ctx); } catch (...) { err[d]=std::current_exception(); }
            });
            for (auto& t:threads) t.join();
            for (auto& e:err) if (e) std::rethrow_exception(e);
        } else for (int d=0; d<4; ++d) stages[d]=std::make_unique<Stage>(m,d,ctx);
        if (split_head) split=std::make_unique<SplitHead>(m,stages);
        // The draft projects over GPUs 0, 1 and 3; GPU 2 runs the target meanwhile.
        if (split && use_mtp) draft_head=std::make_unique<DraftHead>(m,stages,split.get());
        if (use_mtp) {
            auto& owner=*stages[0];
            owner.select();
            draft=std::make_unique<Lookahead>(m,ctx,owner,*stages[3],draft_head.get());
            // Unsplit Lookahead construction finishes on device 3.
            owner.select();
            if (!trace) draft->mtp.work=draft->layer.alloc(tile_rows*3*width);
        }
        if (pipe3) for (int d=0;d<3;++d) stages[d]->ring_init();
        if(auto loop=std::getenv("NEMO_LOOP")) configure(loop);
        if (!split) {
            stages[3]->select();
            top_buffer=static_cast<top_detail::Best*>(stages[3]->global.reserve(topk_detail::scratch_bytes(vocab)));
        }
        batch=std::max(pipe3 ? 3 : 2,chunk); // slot_edge uses position % 3
        const size_t words=3*batch*wide+(draft?(batch+1)*width:(state_test?width:0));
        constexpr size_t extra=topk_detail::host_bytes;
        static_assert(topk_detail::host_bytes>=cdf_detail::host_bytes);
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&pinned),words*4+extra,hipHostMallocPortable));
        cdf_host=reinterpret_cast<double*>(pinned+words);
        if (draft || state_test) previous=pinned+3*batch*wide;
    }
    ~Session() {
        head_stats();
        std::cerr<<"GD checks="<<checks<<" dis="<<dis<<" wins="<<wins<<" kept="<<kept<<" alt_ms="<<alt_t/std::max(1,wins)<<"\n";
        if (pinned) (void)hipHostFree(pinned);
        if (time_chain && rsn) std::cerr<<"pipe3 restart n="<<rsn<<" x: S0 "<<rs[0]/rsn<<" S1 "<<rs[1]/rsn<<" S2 "<<rs[2]/rsn<<" S3 "<<rs[3]/rsn<<" head "<<rs[4]/rsn<<" total "<<rs[5]/rsn<<'\n';
        if (time_chain && p3n) std::cerr<<"pipe3 steady n="<<p3n<<" A: S3 "<<p3[0]/p3n<<" head "<<p3[1]/p3n<<" | B: S1 "<<p3[2]/p3n<<" S2 "<<p3[3]/p3n<<" | C: draft "<<p3[4]/p3n<<" S0 "<<p3[5]/p3n<<" | total "<<p3[6]/p3n<<'\n';
    }
    // Copy drafts at long context: the most recent continuation of the last
    // 12 tokens (context + id + B's draft) replaces the steady chained MTP
    // proposal when it exists. Direct-mapped table: a collision only loses an
    // opportunity, the 12-token equality check rules out false matches.
    // Proposals only; every token is still verified by the unchanged sampler.
    std::vector<int> ac_last=std::vector<int>(1<<19,-1);
    int ac_indexed=12;
    static unsigned ac_key(const int* p) {
        unsigned h=0;
        for (int j=0;j<12;++j) h=h*16777619u+unsigned(p[j]);
        return (h^(h>>16))&((1u<<19)-1);
    }
    int ac_copy(int id,int next) {
        int n=int(tokens.size());
        if (n<long_gate) return -1;
        for (;ac_indexed<n;++ac_indexed)
            ac_last[ac_key(tokens.data()+ac_indexed-12)]=ac_indexed;
        int k[12];
        std::copy_n(tokens.data()+n-10,10,k);
        k[10]=id; k[11]=next;
        int i=ac_last[ac_key(k)];
        return i>=12 && i<n && std::equal(k,k+12,tokens.data()+i-12) ? tokens[i] : -1;
    }

    void backup_primary(int pos,bool save) {
        using namespace dsa_detail;
        auto& st=*stages[0]; st.select();
        for(auto& b:st.blocks) if(b->dsa){
            auto copy=[&](float* ptr,int stride){
                HIP_OK(hipMemcpyAsync(ptr+(pos+save)*stride,ptr+(pos+!save)*stride,stride*sizeof(float),hipMemcpyDeviceToDevice,st.stream));
            };
            copy(b->dsa->cache,b->l.caches.front().count); copy(b->dsa->index,index_stride);
        }
        HIP_OK(hipStreamSynchronize(st.stream));
    }

    // The serve loop replies with a sampled token before decoding it; the
    // draft verdict for that token is recorded first, so counters still
    // describe every verified token in the reply that returns it.
    void observe(int id) {
        if (draft && tentative>=0) { draft->observe(tentative==id); observed=true; }
    }
    // A derived cache, never a second token cursor. Rewind, RAM restore and
    // SL all discard before replacing IDs. Rebuild lazily after installation.
    size_t phase_prefix=0;
    int age=-1;
    bool think_phase() {
        if(!stages[1]->depth.think && !exit_policy.enabled) return false;
        const auto& ids=stages[1]->global.model.think;
        while(phase_prefix<tokens.size()) age=think_age(ids,age,tokens[phase_prefix++]);
        return age>=0;
    }
    void discard() {
        action.discard();
        phase_prefix=0;
        age=-1;
        if (pipe3) for (int d=0;d<3;++d) stages[d]->flush_spec();
        reset_proposal();
    }
    void resolve(int pos, bool hit, bool recover);
    void decode(int id,bool ranked);
    void forward(const int* ids,int count);
#include "../state/committed.hpp"
    void materialize() {
        stages[3]->select();
        if (split) split->gather(scores.data());
        else HIP_OK(hipMemcpy(scores.data(),stages[3]->logits,vocab*4,hipMemcpyDeviceToHost));
        for (float f:scores) if (!std::isfinite(f)) throw std::runtime_error("nonfinite logits");
        device_winner=-1;
    }
    void commit(const int* ids, int count, int projected=-1, int step=1) {
        stages[3]->select();
        if (draft) std::copy_n(previous+count*width,width,previous);
        else if (state_test) HIP_OK(hipMemcpy(previous,stages[3]->hidden+((count-1)%step)*width,
                                               width*4,hipMemcpyDeviceToHost));
        if (projected>=0) device_winner=projected;
        else if (split) device_winner=split->project(stages[3]->hidden+((count-1)%step)*width,stages[3]->stream);
        else if (top_buffer) device_winner=top_detail::argmax(stages[3]->logits,top_buffer,stages[3]->stream);
        else materialize();
        tokens.insert(tokens.end(),ids,ids+count);
        // This is the one publication point for Pipe3 hits, restarts, bulk
        // prefill and target-only. Restores already own adjusted scores.
        const auto& controls=stages[3]->global.model.think;
        if(action.active(tokens.data(),int(tokens.size()),controls,inst_end,tool_end)) {
            ++answer_visits;
            if(tokens.back()==controls.tools) ++tool_visits;
            const int first=device_winner;
            device_winner=split->second_action(*stages[3],(count-1)%step,action);
            action_changed+=device_winner!=first;
        }
        const float brake=stages[1]->depth.brake;
        const int close=stages[1]->global.model.think.close;
        if(brake && think_phase()) {
            const float bonus=brake_bonus(age,brake);
            if(bonus) device_winner=split->adjust_close(device_winner,close,[bonus](float raw,float peak) {
                return brake_score(raw,peak,bonus);
            });
        }
        if(exit_policy.enabled && think_phase() && exit_policy.probe(age,device_winner,close)) {
            ++probes;
            device_winner=split->adjust_close(device_winner,close,[&](float raw,float peak) {
                if(!exit_policy.near(raw,peak)) return raw;
                ++near_exits;
                const float second=exit_policy.mix ?
                    split->second_close(*stages[3],(count-1)%step,state_test?&raw:nullptr) : raw;
                const float score=exit_policy.correct(raw,second);
                raised+=score>raw;
                lowered+=score<raw;
                return score;
            });
        }
        if (draft_head) draft_head->note(ids,count);
    }
    // One-time warm-up after load: the first integer-path prefill pays ~0.5 s
    // of lazy runtime setup. Leaves the session exactly as the R command does.
    void warmup() {
        if (ctx<336) return;
        Tokens ids(320);
        for (int i=0;i<int(ids.size());++i) ids[i]=1000+(i*7919)%100000;
        begin_prompt(ids);
        while (!advance(ids)) {}
        // Also exercise sampling, speculative decode and short-prompt prefill.
        for (int i=0;i<16;++i) {
            const int id=sample(0.6,0.95,32,1234+i,0.02);
            decode(id,topk_detail::supported(0.6,0.95,32,0.02));
        }
        Tokens short_ids(ids.begin(),ids.begin()+42);
        begin_prompt(short_ids);
        while (!advance(short_ids)) {}
        for (int i=0;i<4;++i) decode(sample(0,1,0,7,0),false);
        rewind(0);
        if (draft) { draft->reset_policy(); draft->attempts=draft->accepted=0; }
    }
    int begin_prompt(const Tokens& ids) {
        int common=int(std::mismatch(tokens.begin(),tokens.end(),ids.begin(),ids.end()).first-tokens.begin());
        rewind(common);
        return int(tokens.size());
    }
    bool advance(const Tokens& ids) {
        if (tokens.size()<ids.size()) {
            int pos=int(tokens.size());
            // Keep a cancellation point on medium continuations even
            // when bulk prompts opt into a deeper pipeline.
            int remaining=int(ids.size())-pos;
            int n=std::min({chunk,remaining,16384-pos%16384});
            // Avoid draining all four stages every 1K on a nearly full
            // chunk. Leave one cancellable suffix of at most 1K; align the
            // preceding tiles to micro so the KV pipeline ends on a full row.
            if (n==remaining && n<chunk && n>1024)
                n=n<=2048 ? 1024 : ((n-1024+micro-1)/micro)*micro;
            auto anchor=std::upper_bound(anchors.begin(),anchors.end(),pos);
            if(anchor!=anchors.end()) n=std::min(n,*anchor-pos);
            forward(ids.data()+pos,n);
            if (tokens.size()%16384==0 || (anchor!=anchors.end() && *anchor==pos+n)) save();
        }
        if (tokens.size()<ids.size()) return false;
        if (pipe3 && tokens.size()>=long_gate) (void)ac_copy(-1,-1);
        save();
        return true;
    }
    int sample(double temp, double p, int k, uint64_t seed, double min_p) {
        if (device_winner>=0) {
            const bool ready=split && std::exchange(split->ranked,false);
            if (!temp || k==1) return device_winner;
            // Restored checkpoints have host scores only. Never read a stale
            // projection, including the shared draft/target SplitHead buffers.
            if (topk_detail::supported(temp,p,k,min_p)) {
                auto* host=reinterpret_cast<top_detail::Best*>(cdf_host);
                auto& tail=*stages[3];
                const cdf_detail::Shard shard{tail.device,tail.stream,tail.logits,top_buffer};
                int id=split ? topk_detail::sample(split->shards(),host,scores,temp,p,k,seed,min_p,ready)
                             : topk_detail::sample(std::array{shard},host,scores,temp,p,k,seed,min_p);
                if (id>=0) return id;
            }
            if (temp>0 && !k && p==1 && !min_p) {
                int id;
                if (split) id=split->sample_full(device_winner,cdf_host,temp,seed);
                else {
                    auto& tail=*stages[3];
                    const cdf_detail::Shard shard{tail.device,tail.stream,tail.logits,top_buffer};
                    id=cdf_detail::sample(std::array{shard},0,cdf_host,temp,seed);
                }
                if (id>=0) return id;
            }
            materialize();
        }
        return sample_cpu(scores,temp,p,k,seed,min_p);
    }
};

#include "prefill.hpp"
#include "decode.hpp"
} // namespace nemo
