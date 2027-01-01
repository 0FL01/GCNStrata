#pragma once
#include <atomic>
#include <functional>
#include <sys/prctl.h>
#include "../graph.hpp"
#include "semantic_copy.hpp"
#include <fstream>
namespace nemo {
#include "../pinned_alloc.hpp"
using Tokens = std::vector<int>;
#include "../state/checkpoint.hpp"
#include "speculation.hpp"
#include "helix.hpp"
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

enum class Profile { Off, T1, T2, T2Think };
inline Profile read_profile() {
    const char* value=std::getenv("NEMO_PROFILE");
    const std::string_view name=value ? value : "off";
    if(name=="off") return Profile::Off;
    if(name=="t1") return Profile::T1;
    if(name=="t2") return Profile::T2;
    if(name=="t2-think") return Profile::T2Think;
    throw std::runtime_error("invalid NEMO_PROFILE");
}
namespace snapshot { std::string sha(const void*,size_t); }
struct Session : CommittedState, SpeculativeSlots {
    // Immutable for the entire graph, including every RAM donor.
    const Profile profile=read_profile();
    std::string digest_recipe;
    void configure_depth(const ThinkTokens& ids) {
        if(trace || ids.open<0 || ids.close<0 || ids.tools<0)
            throw std::runtime_error("NEMO_PROFILE requires split head and THINK controls");
        auto path=std::getenv("NEMO_STEER");
        std::array<float,wide> delta;
        std::ifstream input(path?path:"",std::ios::binary);
        if(!input.read(reinterpret_cast<char*>(delta.data()),sizeof(delta)) || input.peek()!=EOF || input.bad() ||
           !std::all_of(delta.begin(),delta.end(),[](float v){return std::isfinite(v);}))
            throw std::runtime_error("expected finite FP32 NEMO_STEER");
        const bool t2=profile!=Profile::T1;
        if(state_test) {
            // Preserve D11 D/J comparability. Y changes the draw, not the target.
            auto sha=snapshot::sha(delta.data(),sizeof(delta));
            if(sha.size()!=64) throw std::runtime_error("effort vector SHA failed");
            digest_recipe=t2 ? "12:12:2:1:0.5:steer:-1" : "12:12:1:0:0:steer:-1";
            digest_recipe+=":route-ramp1:"+sha;
        }
        stages[1]->configure_depth(delta.data(),t2);
    }
    int ctx;
    std::array<std::unique_ptr<Stage>,4> stages;
    int chunk=8192, micro=tile_rows;
    double* cdf_host=nullptr;
    std::unique_ptr<SplitHead> split;
    std::unique_ptr<DraftHead> draft_head;
    std::unique_ptr<Lookahead> draft;
    Baton baton; // queues of the verified token, opened after every stream exists
    std::unique_ptr<ColdHead> cold; // borrows split
    bool defer=false;               // the current command uses the deferred policy
    bool defers(double temp,double p,int k,double min_p) {
        // Tool declaration/result through the end of the session: only
        // ordinary Pipe3, never a partial S1 restart or Helix age offset.
        if(bread::feedback && think_phase())return false;
        // The sharpened profile needs the full projection's margin.
        return cold && !split->margin_host && temp==1 && p==1 && !k && min_p==ColdHead::min_p;
    }
    void whole();
    int guess(double temp,double p,int k,uint64_t seed,double min_p);
    template<class Reply> int decode_open(int id,uint64_t seed,Reply reply);
    void restore_primary(int id);
    // Helix: eligible masked .005 draws run on their
    // own pipeline. All else lands it first and sees ordinary Pipe3 state.
    std::unique_ptr<Helix> helix; // borrows stages, split, draft and baton
    bool helix_ready(int id);
    bool helix_resume(int id);
    template<class Reply> int helix_open(int id,uint64_t seed,Reply reply,bool drawn=false);
    void helix_land() {
        if (!helix || !helix->live) return;
        reset_proposal();
        helix->stop(int(tokens.size())); // rethrows a failed worker
    }
    // Resize only at a drained command boundary. On expansion preserve even
    // staged Pipe3 rows. Shrink only after a short P has finished donor
    // selection and rewound to a committed prefix, not on every rewind.
    bool primary_room(size_t limit,bool trim=false) {
        const auto& home=*stages[0];
        const bool grow=limit>Stage::half_rows;
        if (!home.second_table || grow==bool(home.extension) ||
            (!grow && (!trim || limit>Stage::half_rows/2))) return false;
        if (!grow && tokens.size()>limit) throw std::logic_error("primary shrink before rewind");
        helix_land();
        for (auto& stage:stages) stage->resize_primary(grow,grow ? Stage::half_rows : tokens.size());
        return true;
    }
    top_detail::Best* top_buffer=nullptr;
    // Tool-call arguments are where agent clients re-serialize the model's
    // output (compact JSON). The first [ARGS] of a reply gets a checkpoint so
    // the next prompt restores past the reasoning instead of to the previous
    // prompt end.
    int args_id=-1,inst_end=-1,tool_end=-1;
    int early_anchor=0;
    PromptAnchors anchors;
    std::unique_ptr<SemanticCopy> semantic;
    explicit Session(Model& m, int cap): ctx(cap), args_id(m.args_token()),inst_end(m.inst_end()),tool_end(m.tool_end()) {
        if (std::getenv("NEMO_ENGRAM") && profile!=Profile::Off)
            throw std::runtime_error("Engram V3 requires profile off");
        if (pipe3 && !m.pieces.empty())
            semantic=std::make_unique<SemanticCopy>(m.pieces,inst_end,tool_end,args_id);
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
        if (stages[0]->tile && std::getenv("NEMO_CHAIN_TIMES"))
            std::cerr<<"d13 embed=1 target_bytes="<<tile_rows*Stage::row_bytes<<"\n";
        // Filtered English generation can overlap the exact cold projection
        // only with reversible steps on a masked Engram path.
        const bool overlap=pipe3 && mi50_plan() && stages[0]->graft;
        const bool spiral=overlap && split_head && use_mtp && profile==Profile::Off;
        if (split_head) split=std::make_unique<SplitHead>(m,stages,overlap,spiral);
        // The draft borrows immutable target planes; Q1 and Q2 also have restart replicas.
        if (split && use_mtp) draft_head=std::make_unique<DraftHead>(m,stages,split.get());
        if (use_mtp) {
            auto& owner=*stages[0];
            owner.select();
            draft=std::make_unique<Lookahead>(m,ctx,owner,*stages[3],draft_head.get());
            // Unsplit Lookahead construction finishes on device 3.
            owner.select();
            if (!trace) draft->mtp.work=draft->layer.alloc(tile_rows*3*width);
        }
        if (spiral && !(overlap && split && draft_head && profile==Profile::Off)) throw std::runtime_error(helix_bad_path);
        // A provisional restart needs a spare stage-0 bank beside B and C.
        if (pipe3) for (int d=0;d<3+int(spiral);++d)
            stages[d]->ring_init(spiral ? Helix::banks(d) : !d && overlap ? 4 : 3);
        if (pipe3 && mi50_plan()) {
            std::array<Baton::Streams,4> streams;
            for (int d=0;d<4;++d)
                streams[d]={stages[d]->stream,stages[d]->fork->stream,split->part[d].stream,draft_head->part[d].stream};
            baton.open(streams);
        }
        if (overlap) cold=std::make_unique<ColdHead>(*stages[ColdHead::owner],*split);
        if (spiral) {
            if (!baton.on) throw std::runtime_error(helix_bad_path);
            cold->relocate(*stages[1]);
            // One exact MTP mirror on the last card; only the common, shifted
            // prefix may be reused across a same-lineage active rewind.
            helix=std::make_unique<Helix>(m,ctx,stages,*split,*draft_head,*draft,baton);
            stages[0]->rotate=true;
        }
        if (bread::enabled() && (profile!=Profile::Off || m.tool_end()!=8 || m.think.open!=34 ||
            m.think.close!=35 || m.think.tools!=9)) throw std::runtime_error("unexpected Commit vocabulary or profile");
        if(bread::feedback && (m.pieces.size()<9 || m.pieces[5]!="[AVAILABLE_TOOLS]" || m.pieces[7]!="[TOOL_RESULTS]"))
            throw std::runtime_error("unexpected R1P controls");
        if(profile!=Profile::Off) configure_depth(m.think);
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
        // Unwinding a failed draw can bypass stop(). Worker counters are
        // deliberately non-atomic and may only be inspected after join.
        if (helix && time_chain) {
            helix->join();
            helix->report();
        }
        helix.reset(); // joins its threads while every stream still exists
        // An engine error can unwind with copies and kernels still queued.
        // Paired drafts borrow stage 0's streams, so destroying Lookahead's own
        // stream does not drain them. Fence every GPU before the pinned edges
        // and the draft's host staging rows are released.
        for (auto& stage:stages) if (stage) {
            (void)hipSetDevice(stage->device);
            (void)hipDeviceSynchronize();
        }
        std::cerr<<"GD checks="<<checks<<" dis="<<dis<<" wins="<<wins<<" kept="<<kept<<" alt_ms="<<alt_t/std::max(1,wins)<<"\n";
        if (pinned) (void)hipHostFree(pinned);
        if (time_chain && forks) std::cerr<<"pipe3 forks="<<forks
                                        <<" leads="<<leads<<" resumed="<<resumed
                                        <<" reseed="<<seeds<<" used="<<seed_hits
                                        <<" hot_primary="<<hot_primary<<" hot_recover="<<hot_recover
                                        <<" hot_miss="<<hot_miss<<" redrawn="<<redrawn<<'\n';
        if (time_chain && rsn) std::cerr<<"pipe3 restart n="<<rsn<<" x: S0 "<<rs[0]/rsn<<" S1 "<<rs[1]/rsn<<" S2 "<<rs[2]/rsn<<" S3 "<<rs[3]/rsn<<" head "<<rs[4]/rsn<<" total "<<rs[5]/rsn<<'\n';
        if (time_chain && p3n) std::cerr<<"pipe3 steady n="<<p3n<<" A: S3 "<<p3[0]/p3n<<" head "<<p3[1]/p3n<<" | B: S1 "<<p3[2]/p3n<<" S2 "<<p3[3]/p3n<<" | C: draft "<<p3[4]/p3n<<" S0 "<<p3[5]/p3n<<" | total "<<p3[6]/p3n<<'\n';
        if (time_chain && baton.on) std::cerr<<"baton steady_S3=queued restart_S3=head_receipt stages="<<baton.early<<" late="<<baton.late<<" heads="<<baton.heads<<" late="<<baton.head_late<<'\n';
        if (time_chain && cold) {
            cold->report();
            std::cerr<<"pipe3 masked_restart="<<int(draft_head->used_joined)<<'\n';
        }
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
    // Derived only from committed IDs. Rewind invalidates before RAM can
    // replace even an equal-length prefix with an interior donor endpoint.
    size_t phase_prefix=0;
    int phase=0;
    int think_phase() {
        if(profile==Profile::Off && !bread::enabled()) return 0;
        const auto& ids=stages[1]->global.model.think;
        while(phase_prefix<tokens.size()) phase=bread::next(ids,phase,tokens[phase_prefix++]);
        return phase;
    }
    // Derived exclusively from committed IDs. Never advance this cursor
    // for a candidate. An equal-length RAM replacement also calls discard.
    engram::Context suffix{};
    size_t suffix_prefix=0;
    engram::Context committed_suffix() {
        while (suffix_prefix<tokens.size()) {
            stages[0]->graft->push(suffix,tokens[suffix_prefix]);
            ++suffix_prefix;
        }
        return suffix;
    }
    // A P/K may have more input than one cancellable advance can commit.
    // While S3 drains, S0..2 can compute up to 3/2/1 tiles of the next advance.
    // Keep its exact prefix and tile width until the caller sends C or X.
    int lead=0, lead_count=0;
    size_t lead_issues=0, lead_used=0, lead_drop=0;
    std::array<int,3*tile_rows> predicted;
    void discard_proposals() {
        if (pipe3) for (int d=0;d<3;++d) stages[d]->flush_spec();
        reset_proposal();
    }
    void discard(bool same_history=false) {
        helix_land();
        if (helix && !same_history) helix->forget(); // GPU 0 MTP rows may be replaced next
        if (lead) { lead=0; ++lead_drop; }
        if (semantic) semantic->discard();
        suffix={}; suffix_prefix=0;
        phase_prefix=0;
        phase=0;
        discard_proposals();
    }
    void resolve(int pos, bool hit, bool recover, bool hold=false);
    bool decode(int id,bool ranked,double hint_b=-1,double hint_c=-1,const std::function<bool()>* confirm=nullptr);
    std::function<void(const float*,const int*,int,int)> redirect;
    void forward(const int* ids,int count,int following=0);
#include "../state/committed.hpp"
    void materialize() {
        whole();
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
        if (cold) {
            // First use of the deferred kernels. Warm-up text is mostly
            // foreign: open the lexical window by hand, then restore it.
            const int window=draft_head->foreign;
            // Enter a real masked segment. Rewind below restores the
            // causal cursor, just as on a prompt change in serving.
            if (int(tokens.size())<ctx) {
                const auto& words=stages[0]->graft->model.pieces;
                decode(int(std::find(words.begin(),words.end(),"[THINK]")-words.begin()),true);
            }
            defer=true;
            for (int i=0;i<8 && int(tokens.size())<ctx;++i) {
                draft_head->foreign=0;
                const uint64_t seed=4321+i;
                const int id=guess(1,1,0,seed,ColdHead::min_p);
                if (id>=0) (void)decode_open(id,seed,[](int){});
                else decode(sample(1,1,0,seed,ColdHead::min_p),true);
            }
            helix_land(); // drafts read the lexical window restored below
            if (helix) helix->reset_counts();
            defer=false;
            // Observed before the counter reset, not a feature flag. Never
            // log IDs or application traffic, even in a diagnostic build.
            if (const auto& bank=stages[0]->memo)
                std::cerr<<"mi50 warmup masked_restart="<<int(draft_head->used_joined)
                         <<" gdp_hits="<<bank->hits<<" gdp_fills="<<bank->fills<<'\n';
            draft_head->used_joined=false;
            draft_head->foreign=window;
            cold->drawn=cold->clear=cold->merged=cold->dense=cold->rejected=cold->repaired=0;
            cold->wait_ms=0; cold->waits=0;
        }
        begin_prompt(short_ids);
        while (!advance(short_ids)) {}
        for (int i=0;i<4;++i) decode(sample(0,1,0,7,0),false);
        // A two-token append dispatches distinct Q8 panels on every GPU.
        // Pay their lazy setup before READY, not on the first short edit.
        if (mi50_plan()) {
            Tokens tail=tokens;
            tail.insert(tail.end(),ids.begin(),ids.begin()+2);
            begin_prompt(tail);
            while (!advance(tail)) {}
        }
        rewind(0);
        if (draft) { draft->reset_policy(); draft->attempts=draft->accepted=0; }
    }
    int begin_prompt(const Tokens& ids) {
        int common=int(std::mismatch(tokens.begin(),tokens.end(),ids.begin(),ids.end()).first-tokens.begin());
        rewind(common);
        return int(tokens.size());
    }
    int tile_step(int count) const {
        // Bound pipeline drain on short continuations; keep earlier tiles
        // equal so hidden[row] and the KV consumer agree on the last row.
        int step=micro;
        if (count>=32 && count<8*micro) {
            const int cap=std::min(micro, count<=192 ? 32 : count<1024 ? 64 : 128);
            int tiles=(count+cap-1)/cap;
            step=std::min(cap,16*((count+16*tiles-1)/(16*tiles)));
        }
        return step;
    }
    int quota(int pos, int remaining) const {
        // Keep a cancellation point on medium continuations even
        // when bulk prompts opt into a deeper pipeline.
        int n=std::min({chunk,remaining,16384-pos%16384});
        // Avoid draining all four stages every 1K on a nearly full
        // chunk. Leave one cancellable suffix of at most 1K; align the
        // preceding tiles to micro so the KV pipeline ends on a full row.
        if (n==remaining && n<chunk && n>1024)
            n=n<=2048 ? 1024 : ((n-1024+micro-1)/micro)*micro;
        auto anchor=std::upper_bound(anchors.begin(),anchors.end(),pos);
        if(anchor!=anchors.end()) n=std::min(n,*anchor-pos);
        return n;
    }
    bool advance(const Tokens& ids) {
        if (tokens.size()<ids.size()) {
            int pos=int(tokens.size());
            auto anchor=std::upper_bound(anchors.begin(),anchors.end(),pos);
            const int remaining=int(ids.size())-pos;
            const int n=quota(pos,remaining);
            const int following=remaining>n ? quota(pos+n,remaining-n) : 0;
            forward(ids.data()+pos,n,following);
            if (tokens.size()%16384==0 || (anchor!=anchors.end() && *anchor==pos+n)) save();
        }
        if (tokens.size()<ids.size()) return false;
        if (semantic) semantic->sync(tokens);
        if (pipe3 && tokens.size()>=long_gate) (void)ac_copy(-1,-1);
        save();
        return true;
    }
    int sample(double temp, double p, int k, uint64_t seed, double min_p) {
        if (device_winner>=0) {
            whole();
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
                if (split && split->current && temp==1) {
                    id=unit_draw::pick(split->unit,sampling_detail::uniform(seed));
                    if (id>=0) { ++split->direct; return id; }
                    ++split->fallback;
                }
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
