#pragma once
#include "block.hpp"
#include "draft.hpp"
#include "gdn.hpp"
#include "sample.hpp"
#include "store.hpp"
#include <algorithm>
#include <chrono>
#include <deque>
#include <iostream>
#include <numeric>
#include <utility>

namespace agnes {
using Clock=std::chrono::steady_clock;
using Tokens=std::vector<int>;
inline double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
inline bool eos(int id) { return id==248044 || id==248046; }
constexpr int TapWidth=5*H;
constexpr size_t QsaRing=12*128*sizeof(float);

// Host-coherent transfers for short verification windows, SDMA for bulk.
__global__ void relay(float4* dst,const float4* src,int n) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<n) dst[i]=src[i];
}
inline void transfer(hipStream_t stream,float* dst,const float* src,int n,hipMemcpyKind kind) {
    if(n<=8*TapWidth) {
        relay<<<(n+1023)/1024,256,0,stream>>>(reinterpret_cast<float4*>(dst),reinterpret_cast<const float4*>(src),n/4);
        check(hipGetLastError());
    } else check(hipMemcpyAsync(dst,src,4*n,kind,stream));
}
__global__ void broadcast(const float* x,float* hc) {
    int j=threadIdx.x+blockIdx.x*256,r=blockIdx.y;
    float v=x[r*H+j];
    for(int s=0;s<4;s++) hc[r*HC+s*H+j]=v;
}

// Each microbatch has its own baton until all four devices have consumed it.
// A stage owns a single persistently allocated recurrent/KV state per logical
// layer and consumes batons in chronological order.
struct Packet {
    int pos=0,n=0;
    float *hc=nullptr,*taps=nullptr,*embed=nullptr,*ngram=nullptr;
    Packet()=default;
    Packet(const Packet&)=delete;
    ~Packet(){ if(hc) (void)hipHostFree(hc); }
    void allocate() {
        void* p=nullptr;
        check(hipHostMalloc(&p,MAX_BATCH*(HC+TapWidth+2*H)*4,hipHostMallocPortable|hipHostMallocCoherent));
        hc=static_cast<float*>(p);
        taps=hc+MAX_BATCH*HC; embed=taps+MAX_BATCH*TapWidth; ngram=embed+MAX_BATCH*H;
    }
};

enum class Boundary { Prompt, Prefill, Decode };
struct Snapshot {
    int pos;
    std::vector<char> data;
    Boundary kind=Boundary::Prompt;
};

struct Request {
    Tokens ids;
    int limit,k,draft;
    uint64_t seed;
    float temp,p;
    explicit Request(std::istream& s,int ctx,int maxdraft) {
        int n;
        require(bool(s>>limit>>seed>>temp>>k>>p>>draft>>n) && n>0 && n<ctx && limit>0 &&
                limit<=ctx-n && temp>=0 && temp<=2 && k>=0 && k<=V && p>0 && p<=1 &&
                draft>=0 && draft<=maxdraft,"request options");
        ids.resize(n);
        for(int& id:ids) require(bool(s>>id) && id>=0 && id<TokensUsed,"token ID");
        s>>std::ws; require(s.eof(),"extra tokens");
    }
};

struct Stats {
    int generated=0,accepted=0,offered=0,steps=0;
    double pp=0,decode=0,draft=0,verify=0,commit=0;
};

class Pipeline {
    int capacity,batch;
    Tables tables;
    std::array<Device,Cards> dev;
    std::array<Packet,Cards> packets;
    std::array<Pack,Layers> layers;
    Pack draft,head;
    Mat lm{};
    std::array<void*,Layers> state{};
    void *ple_state=nullptr,*draft_state=nullptr;
    std::deque<Snapshot> snapshots;
    Tokens history;
    bool drafting=false;
    int tap_delta=0,split=0;
    bool shared_draw=false;
    Marks phase[2];
    bool profiling=false;
    static constexpr int head_gpu=Cards-1;
    Run run(int gpu,int pos,int n,bool verify=false) {
        auto& d=dev[gpu]; d.select();
        return {d.stream,d.tmp,pos,n,verify};
    }
    void initialise(const fs::path& root,int maxdraft) {
        int count=0;
        check(hipGetDeviceCount(&count));
        require(count==Cards,"card count");
        for(int g=0;g<Cards;g++) {
            Device& d=dev[g];
            d.init(g);
            packets[g].allocate();
            for(int i=0;i<Layers;i++) if(owner(i)==g) {
                if(i==physical(i)) {
                    std::string name=std::string("layer")+(i<10?"0":"")+std::to_string(i);
                    layers[i].load(d,root,name); layers[i].layer(i);
                    progress("loaded "+name);
                }
                if(i%4==3) {
                    // Every complete row is written before visibility, including
                    // the pool key. Only the raw boundary ring needs clearing.
                    state[i]=d.alloc(qsa_bytes(capacity)); d.kv+=qsa_bytes(capacity);
                    check(hipMemsetAsync(state[i],0,QsaRing,d.stream));
                } else {
                    state[i]=d.alloc(gdn_bytes(),true); d.other+=gdn_bytes();
                }
            }
            if(!g) {
                ple_state=d.alloc(ple_bytes(),true); d.other+=ple_bytes();
            }
            if(g==head_gpu) {
                head.load(d,root,"head");
                head.hyper("model.language_model.hyper_connection_mixer.",true);
                head.expect("lm_head.weight",V,H); lm=head.at("lm_head.weight");
                if(maxdraft) {
                    draft.load(d,root,"draft");
                    for(int i=0;i<5;i++) {
                        auto p="layers."+std::to_string(i)+".";
                        for(auto k:{"input_layernorm.weight","post_attention_layernorm.weight"}) draft.vec(p+k,H);
                        for(auto k:{"attention_conv.base_kernel","mlp_conv.base_kernel"}) draft.vec(p+k,4*H);
                        for(auto k:{"self_attn.q_norm.weight","self_attn.k_norm.weight"}) draft.vec(p+k,128);
                    }
                    draft.vec("hidden_norm.weight",H); draft.vec("norm.weight",H);
                    draft_state=d.alloc(draft_bytes(),true);
                }
            }
            d.sync(); d.report();
        }
        history.reserve(capacity);
    }
    void fill(Packet& p,const Tokens& ids,int pos,int n) {
        require(pos>=0 && n>0 && n<=MAX_BATCH && pos+n<=int(ids.size()) && pos+n<=capacity,"pipeline range");
        p.pos=pos; p.n=n;
        tables.lookup(ids.data(),pos,n,p.embed,p.ngram);
    }
    void submit(int g,Packet& p,bool verify,int earlier=0) {
        Run r=run(g,p.pos,p.n,verify);
        r.earlier=earlier;
        require(!earlier || (verify && earlier>0 && earlier+p.n<=8),"verification split");
        Device& d=dev[g];
        bool taps=drafting && p.pos<DRAFT_LIMIT;
        if(!g) {
            broadcast<<<dim3(H/256,p.n),256,0,r.stream>>>(p.embed,d.hc);
            check(hipGetLastError());
        } else transfer(r.stream,d.hc,p.hc,p.n*HC,hipMemcpyHostToDevice);
        for(int i=0;i<Layers;i++) if(owner(i)==g) {
            auto& w=layers[physical(i)];
            if(i==1) {
                auto t=r;
                auto* ple_in=t.tmp.take(p.n*H);
                transfer(t.stream,ple_in,p.ngram,p.n*H,hipMemcpyHostToDevice);
                ple(t,w.view(),d.hc,ple_state,ple_in);
            }
            r.marks=profiling && (i==2 || i==3) ? &phase[i-2] : nullptr;
            block(r,w.view(),i,d.hc,state[i],capacity,w.gu,w.down);
            if(taps) for(int j=0;j<5;++j) if(i==DRAFT_TAPS[j]+tap_delta) tap(r,d.hc,p.taps,j);
        }
        if(g<head_gpu) transfer(r.stream,p.hc,d.hc,p.n*HC,hipMemcpyDeviceToHost);
        if(g==head_gpu && taps) {
            transfer(r.stream,d.taps+earlier*TapWidth,p.taps,p.n*TapWidth,hipMemcpyHostToDevice);
            if(!verify) draft_append(r,draft.view(),draft_state,d.taps);
        }
    }
    void forward(const Tokens& ids,int pos,int n,bool verify) {
        Packet& p=packets[0];
        fill(p,ids,pos,n);
        for(int g=0;g<Cards;g++) {
            submit(g,p,verify);
            if(g<head_gpu) dev[g].sync();
        }
    }
    // Stream-order barriers between waves protect even a reused host packet.
    // An abort must drain all in-flight stages before returning a valid prefix.
    template<class Stopped,class Report>
    void prefill(const Tokens& ids,int end,Stopped stopped,Report report) {
        int next=int(history.size());
        int issued=0,done=0;
        for(int wave=0;next<end || done<issued;++wave) {
            if(next<end && !stopped()) {
                int n=std::min(batch,end-next);
                fill(packets[issued%Cards],ids,next,n);
                next+=n; issued++;
            } else end=next;
            int lo=std::max(0,wave-issued+1),hi=std::min(Cards-1,wave);
            for(int g=hi;g>=lo;--g) submit(g,packets[(wave-g)%Cards],false);
            for(int g=lo;g<=hi;++g) { dev[g].select(); dev[g].sync(); }
            if(hi==Cards-1 && lo<=hi) {
                const Packet& p=packets[done%Cards];
                require(int(history.size())==p.pos,"pipeline order");
                history.insert(history.end(),ids.begin()+p.pos,ids.begin()+p.pos+p.n);
                done++; report();
            }
        }
    }
    float* project(Run& r,int first=0) {
        auto& d=dev[head_gpu];
        auto* hidden=r.tmp.take(r.n*H);
        mixer(r,head.view("model.language_model."),d.hc+first*HC,hidden);
        auto* logits=r.tmp.take(r.n*V);
        linear(r,lm,hidden,logits);
        return logits;
    }
    void predict(const Request& req,int pos,int n,int draw,int* ids) {
        Run r=run(head_gpu,pos,n);
        auto* logits=project(r);
        sample(r,logits,req.temp,req.k,req.p,req.seed,draw,ids);
    }
    // Two packets share one reversible journal. Send the second packet
    // through GPUs 0..2 concurrently with the first on 1..3. Omit its
    // last stage, mixer and head when an earlier mismatch proves it dead.
    void verify_pair(const Request& req,int pos,int width,int draw,int* target) {
        auto& first=packets[0]; auto& second=packets[1];
        fill(first,history,pos,split);
        submit(0,first,true);
        fill(second,history,pos+split,width-split);
        auto wait=[&](int i) { dev[i].select(); dev[i].sync(); };
        for(int g=1;g<Cards;++g) {
            wait(g-1);
            submit(g,first,true);
            if(g>1) wait(g-2);
            submit(g-1,second,true,split);
        }
        predict(req,pos,split,draw,target);
        wait(head_gpu-1);
        for(int i=0;i<split;++i)
            if(target[i]!=history[pos+1+i] || eos(target[i])) return;
        submit(head_gpu,second,true,split);
        predict(req,pos+split,width-split,draw+split,target+split);
    }
    void append_taps(int pos,int n) {
        if(!drafting || !n || pos>=DRAFT_LIMIT) return;
        auto r=run(head_gpu,pos,n);
        draft_append(r,draft.view(),draft_state,dev[head_gpu].taps);
        dev[head_gpu].sync();
    }
    void checkpoint(Snapshot& s,bool restore) {
        size_t bytes=42*gdn_snapshot_bytes()+14*QsaRing+ple_bytes();
        bool draft_active=drafting && s.pos<DRAFT_LIMIT;
        if(draft_active) bytes+=draft_history_bytes();
        if(!restore) s.data.resize(bytes);
        require(s.data.size()==bytes,"checkpoint extent");
        size_t offset=0;
        for(int g=0;g<Cards;g++) {
            Device& d=dev[g]; d.select();
            auto copy=[&](void* p,size_t n) {
                char* host=s.data.data()+offset; offset+=n;
                if(restore) check(hipMemcpyAsync(p,host,n,hipMemcpyHostToDevice,d.stream));
                else check(hipMemcpyAsync(host,p,n,hipMemcpyDeviceToHost,d.stream));
            };
            for(int i=0;i<Layers;++i) if(owner(i)==g) {
                if(i%4==3) copy(state[i],QsaRing);
                else {
                    void* t=d.tmp.ptr;
                    if(!restore) gdn_save(d.stream,s.pos,state[i],t);
                    copy(t,gdn_snapshot_bytes());
                    if(restore) gdn_restore(d.stream,s.pos,state[i],t);
                }
            }
            if(g==0) copy(ple_state,ple_bytes());
            if(g==head_gpu && draft_active) copy(draft_state,draft_history_bytes());
            d.sync();
        }
        require(offset==bytes,"checkpoint copy");
    }
    void save(Boundary kind) {
        if(history.empty() || (!snapshots.empty() && size_t(snapshots.back().pos)==history.size())) return;
        // An extended thought must not evict the cache for the actual turn.
        // At most 12 compact checkpoints share append-only KV and complete pools.
        int slots=kind==Boundary::Prompt?6:kind==Boundary::Decode?2:4;
        auto same=[&](const Snapshot& s){return s.kind==kind;};
        if(std::count_if(snapshots.begin(),snapshots.end(),same)>=slots)
            snapshots.erase(std::find_if(snapshots.begin(),snapshots.end(),same));
        snapshots.push_back(Snapshot{int(history.size()),{},kind});
        checkpoint(snapshots.back(),false);
    }
    int reuse(const Tokens& ids,bool want_draft) {
        if(drafting!=want_draft) { reset(); drafting=want_draft; }
        size_t n=std::min(history.size(),ids.size()-1);
        size_t lcp=std::mismatch(history.begin(),history.begin()+n,ids.begin()).first-history.begin();
        if(lcp<history.size()) {
            while(!snapshots.empty() && size_t(snapshots.back().pos)>lcp) snapshots.pop_back();
            if(snapshots.empty()) reset();
            else {
                checkpoint(snapshots.back(),true);
                history.resize(snapshots.back().pos);
            }
        }
        return int(history.size());
    }
public:
    void proof();
    void options(int tile,int shift,int reg,int shared,int cut) {
        require(tile>0 && tile<=MAX_BATCH && shift>=-1 && shift<=1 && reg>=0 && reg<=3 && (shared==0 || shared==1),"test options");
        require(cut>=0 && cut<8,"split size");
        reset(); batch=tile; tap_delta=shift; shared_draw=bool(shared); split=cut;
        if(reg==3) setenv("AGNES_PAIRS","1",1); else unsetenv("AGNES_PAIRS");
        setenv("AGNES_MOE",reg==2?"sdot8":reg?"register":"postdot",1);
    }
    void profile(int width,int rounds) {
        require(width>0 && width<=MAX_BATCH && rounds>0 && rounds<=64 && width*rounds<=capacity,"profile");
        reset(); drafting=false;
        dev[0].select();
        for(auto& p:phase) for(auto& e:p.event) check(hipEventCreate(&e));
        Tokens ids(width*rounds);
        for(size_t i=0;i<ids.size();++i) ids[i]=(i*199+17)%V;
        double us[2][Marks::Phases]={};
        profiling=true;
        for(int i=0;i<rounds;i++) {
            forward(ids,i*width,width,width<=8); dev[head_gpu].sync();
            dev[0].select();
            for(int j=0;j<2;j++) for(int k=1;k<Marks::Phases;k++) {
                float ms=0;
                check(hipEventElapsedTime(&ms,phase[j].event[k-1],phase[j].event[k]));
                us[j][k]+=ms*1000./rounds;
            }
        }
        profiling=false;
        for(auto& p:phase) for(auto& e:p.event) check(hipEventDestroy(e));
        for(int j=0;j<2;j++) {
            std::cout<<"PROFILE "<<j+2<<' '<<width;
            for(int k=1;k<Marks::Phases;k++) std::cout<<' '<<us[j][k];
            std::cout<<std::endl;
        }
        reset(); progress("profile width "+std::to_string(width));
    }
    Pipeline(const fs::path& root,int context,int maxdraft,int tile,bool lock):
        capacity(context),batch(tile),tables(root,lock) {
        initialise(root,maxdraft);
        tables.prepare(lock);
    }
    void reset() {
        history.clear(); snapshots.clear();
        for(int g=0;g<Cards;g++) {
            Device& d=dev[g]; d.select();
            for(int i=0;i<Layers;++i) if(owner(i)==g)
                check(hipMemsetAsync(state[i],0,i%4==3?QsaRing:gdn_bytes(),d.stream));
            if(g==0) check(hipMemsetAsync(ple_state,0,ple_bytes(),d.stream));
            d.sync();
        }
    }
    template<class Stopped> Stats generate(const Request& req,Stopped stopped) {
        Stats stats;
        auto start=Clock::now();
        int n=int(req.ids.size());
        int reused=reuse(req.ids,req.draft!=0);
        auto report=[&] {
            std::cout<<"P "<<reused<<' '<<history.size()-reused<<std::endl;
            progress("prefill "+std::to_string(history.size()));
        };
        while(int(history.size())<n-1 && !stopped()) {
            int end=std::min(n-1,int(history.size())+16384);
            prefill(req.ids,end,stopped,report);
            if(int(history.size())==end) save(end==n-1?Boundary::Prompt:Boundary::Prefill);
        }
        if(stopped()) { stats.pp=seconds(start); return stats; }
        forward(req.ids,n-1,1,false);
        int anchor;
        predict(req,n-1,1,0,&anchor);
        history.push_back(req.ids.back()); report();
        stats.pp=seconds(start);
        start=Clock::now();
        auto emit=[&](int id) {
            ++stats.generated;
            std::cout<<"T "<<id<<std::endl;
            if(!(stats.generated%128)) progress("generated "+std::to_string(stats.generated));
        };
        emit(anchor);
        while(stats.generated<req.limit && !eos(anchor) && !stopped()) {
            const int pos=int(history.size());
            int proposals[8]={anchor},target[8];
            int wanted=std::min(req.draft+1,req.limit-stats.generated);
            auto begin=Clock::now();
            int offered=0;
            if(wanted>1 && pos<DRAFT_LIMIT-1) {
                auto r=run(head_gpu,pos,wanted);
                Proposal q{req.temp,req.p,req.k,req.seed,uint64_t(stats.generated)};
                offered=draft_propose(r,draft.view(),draft_state,lm,tables.words,anchor,proposals+1,shared_draw?&q:nullptr);
            }
            stats.draft+=seconds(begin); begin=Clock::now();
            // Temporary rows are contiguous after the committed prefix. Only
            // the matching prefix becomes history. In particular a mismatch
            // ID is the NEXT anchor, not a row already processed by the model.
            history.insert(history.end(),proposals,proposals+1+offered);
            if(split && offered>=split) verify_pair(req,pos,offered+1,stats.generated,target);
            else {
                forward(history,pos,offered+1,offered!=0);
                predict(req,pos,offered+1,stats.generated,target);
            }
            stats.verify+=seconds(begin); begin=Clock::now();
            int accepted=0;
            for(;accepted<offered;++accepted) {
                if(target[accepted]!=proposals[accepted+1] || eos(target[accepted])) break;
            }
            int keep=accepted+1;
            history.resize(pos+keep);
            if(offered) append_taps(pos,keep);
            stats.offered+=offered; stats.accepted+=accepted; ++stats.steps;
            anchor=target[accepted];
            for(int j=0;j<keep;++j) emit(target[j]);
            stats.commit+=seconds(begin);
            if(history.size()/2048!=size_t(pos)/2048) save(Boundary::Decode);
        }
        stats.decode=seconds(start);
        return stats;
    }
    void evaluate(const Tokens& ids,const Tokens& positions,std::ostream& out) {
        reset(); drafting=false;
        int next=0;
        for(int p=0;p<int(ids.size());) {
            int n=std::min(batch,int(ids.size())-p);
            forward(ids,p,n,false);
            while(next<int(positions.size()) && positions[next]<p+n) {
                int row=positions[next++];
                auto r=run(head_gpu,row,1);
                auto* logits=project(r,row-p);
                std::vector<float> y(V);
                check(hipMemcpyAsync(y.data(),logits,V*4,hipMemcpyDeviceToHost,r.stream));
                dev[head_gpu].sync(); out.write(reinterpret_cast<char*>(y.data()),V*4);
            }
            dev[head_gpu].sync(); p+=n;
        }
        reset();
    }
};
} // namespace agnes
