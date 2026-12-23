#pragma once
#include "../graph.hpp"
#include <fstream>
#include <functional>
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
    // Research refinement of t2 only: fixed holds the route of its probe, memory
    // also changes its input, exit evaluates it both ways, deep starts it late in
    // the thought, steady drops it and doses T1's shift, reread keeps it and adds a
    // second attention read elsewhere, ready changes only the THINK sampler and firm
    // only the one outside THINK, circuit
    // keeps it and repeats five later blocks, ground keeps it and rebalances attention
    // reads inside THINK, broad keeps it and widens them in long thoughts about large
    // tool results, asked keeps it and adds the request to what the model reads as it writes,
    // hindsight keeps it and adds a learned step behind block 21 in turns it reads as detours,
    // finish drops it for thoughts that follow through on work,
    // outset and outset-returns extend T2 to some openings, adrift and retrace keep it and
    // enlarge T1's shift, the others replace it.
    const loop::Mode loop_mode=loop::read(std::getenv("NEMO_LOOP"));
    const loop::Exit loop_exit=loop::read_exit(loop_mode,std::getenv("NEMO_LOOP_EXIT"));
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
            if(loop_mode!=loop::Mode::Off) digest_recipe=loop::recipe(loop_mode,loop_exit);
            digest_recipe+=":route-ramp1:"+sha;
        }
        const bool probe=t2 && (loop_mode==loop::Mode::Off || loop_mode==loop::Mode::Fixed ||
                                loop_mode==loop::Mode::Exit || loop_mode==loop::Mode::Memory ||
                                loop_mode==loop::Mode::Deep || loop_mode==loop::Mode::Reread ||
                                loop_mode==loop::Mode::Circuit || loop_mode==loop::Mode::Ground ||
                                loop_mode==loop::Mode::Adrift || loop_mode==loop::Mode::Renew ||
                                loop_mode==loop::Mode::Retrace ||
                                loop::carries(loop_mode) || loop::samples(loop_mode));
        stages[1]->configure_depth(delta.data(),probe);
        stages[1]->configure_loop(loop::samples(loop_mode) ? loop::Mode::Off : loop_mode,loop_exit,ctx);
        if(loop_mode==loop::Mode::Hindsight) {
            // read and write (9216 each), bias. Zeros are the bypass.
            std::vector<float> file(2*size_t(wide)+1);
            std::ifstream source(std::getenv("NEMO_LOOP_ADAPTER"),std::ios::binary);
            const auto bytes=std::streamsize(file.size()*sizeof(float));
            if(!source.read(reinterpret_cast<char*>(file.data()),bytes) || source.peek()!=EOF || source.bad() ||
               !std::all_of(file.begin(),file.end(),[](float v){return std::isfinite(v);}))
                throw std::runtime_error("expected finite FP32 NEMO_LOOP_ADAPTER");
            if(state_test) {
                const auto sha=snapshot::sha(file.data(),size_t(bytes));
                if(sha.size()!=64) throw std::runtime_error("adapter SHA failed");
                digest_recipe+=":adapter:"+sha;
            }
            stages[1]->configure_adapter(file);
        }
    }
    int ctx;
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
        if (loop_mode!=loop::Mode::Off && profile!=Profile::T2) throw std::runtime_error("NEMO_LOOP requires NEMO_PROFILE=t2");
        if ((loop_mode==loop::Mode::Hindsight)!=(std::getenv("NEMO_LOOP_ADAPTER")!=nullptr))
            throw std::runtime_error("NEMO_LOOP_ADAPTER belongs to NEMO_LOOP=hindsight");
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
        m.think.acts=loop_mode==loop::Mode::Reread; // before any ID is folded
        m.think.returns=loop_mode==loop::Mode::Returns;
        if(loop::opens(loop_mode)) {
            if(tool_end<0 || inst_end<0) throw std::runtime_error("NEMO_LOOP=outset requires block controls");
            m.think.result=tool_end;
            m.think.user=inst_end;
        }
        if(loop_mode==loop::Mode::Broad) {
            if(tool_end<0) throw std::runtime_error("NEMO_LOOP=broad requires block controls");
            m.think.result=tool_end;
            m.think.ingests=true;
        }
        if(loop_mode==loop::Mode::Asked) {
            if(tool_end<0 || inst_end<0 || m.think.request<0) throw std::runtime_error("NEMO_LOOP=asked requires block controls");
            m.think.result=tool_end;
            m.think.user=inst_end;
            m.think.asks=true;
        }
        if(loop_mode==loop::Mode::Hindsight) {
            if(args_id<0) throw std::runtime_error("NEMO_LOOP=hindsight requires block controls");
            m.think.args=args_id;
            m.think.redirects=true;
        }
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
    // Derived only from committed IDs. Rewind invalidates before RAM can
    // replace even an equal-length prefix with an interior donor endpoint.
    size_t phase_prefix=0;
    int phase=0;
    loop::Work work;     // of the same prefix as phase; only modes that carry it read it
    int think_phase() {
        if(profile==Profile::Off) return 0;
        const auto& ids=stages[1]->global.model.think;
        while(phase_prefix<tokens.size()) {
            const int id=tokens[phase_prefix++];
            phase=ids.age(phase,id);
            if(loop::carries(loop_mode)) work=ids.work(work,phase,id);
        }
        return phase;
    }
    void discard() {
        phase_prefix=0;
        phase=0;
        work={};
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
    // Lab only (hazard.hpp), set around advance: sees all hiddens of a prompt chunk.
    std::function<void(const int*,int)> tape;
    void commit(const int* ids, int count, int projected=-1, int step=1) {
        if (tape) tape(ids,count);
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
