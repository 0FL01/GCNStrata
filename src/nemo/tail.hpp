#pragma once
#include "block.hpp"

extern "C" const unsigned char nemo_loop_data[];
extern "C" bool nemo_loop_adapter(const unsigned char*,size_t);

#include "hyperloop.hpp"
#include <fstream>

namespace nemo::hyperloop {
// Tiny calibration adapter: predict the signed full-loop response amplitude
// directly from entry. No second history; read all of x before correcting it.
__global__ void amplitude(const float* x,const float* w,float* out) {
    int t=threadIdx.x;
    x+=blockIdx.x*width; w+=(blockIdx.x%3)*width;
    float ss=0, dot=0;
#pragma unroll
    for(int i=t;i<width;i+=256) {
        float a=x[i];
        ss=fmaf(a,a,ss);
        dot=fmaf(a,w[i],dot);
    }
    ss=plane_detail::reduce_first(ss);
    dot=plane_detail::reduce_first(dot);
    __shared__ float a[4], b[4];
    if(!(t&63)) { a[t>>6]=ss; b[t>>6]=dot; }
    __syncthreads();
    if(!t) out[blockIdx.x]=(b[0]+b[1]+b[2]+b[3])*rsqrtf((a[0]+a[1]+a[2]+a[3])/width+1e-5f);
}
__global__ void inject(const float* in,float* out,const float* w,const float* a,float mu,float g) {
    const int j=blockIdx.x*256+threadIdx.x, i=blockIdx.y*wide+j;
    float score=mu;
    if(g!=0.f) {
        a+=3*blockIdx.y;
        score=w[2*wide]+a[0]+a[1]+a[2];
        if(g!=1.f) score=fmaf(g,score-mu,mu);
    }
    out[i]=fmaf(score,w[wide+j],in[i]);
}
// Contrast learned on matched deployments. The offline fit supplies the
// centre, standardisation and signed half-shift. Never write into tool names,
// arguments, prompt payload, THINK delimiters or the final answer directly.
__global__ void policy(float* r,const float* w,const float* scores,unsigned long long* fired) {
    const int j=blockIdx.x*256+threadIdx.x, i=blockIdx.y*wide+j;
    scores+=blockIdx.y*3;
    const float z=w[2*wide]+scores[0]+scores[1]+scores[2];
    // A witness is positive evidence only. Leave unrelated activations
    // untouched instead of teaching a global negative/submit bias.
    if(fired) {
        if(!(z>0.f)) return;
        if(!j) atomicAdd(fired,1ull);
    }
    r[i]=fmaf(tanhf(z),w[wide+j],r[i]);
}
} // namespace nemo::hyperloop

namespace nemo {
struct Tail {
    static constexpr int first=38;
    static constexpr float mu=40.61172036f; // Equal mass for the 18 TRAIN windows, not dev.
    static_assert(architecture::pattern.substr(64)=="*EMEM-M-" && architecture::cuts[3]<=first);
    static_assert(width==3072 && wide==9216);
    float *scales, *predictor, *scores;

    using Blocks=std::vector<std::unique_ptr<Block>>;
    std::string mode;
    RouteFactor factor=RouteFactor::Full;
    bool router() const { return mode=="route" || factor!=RouteFactor::Full; }
    bool learned=false;
    unsigned long long* fired=nullptr;
    // Keep the original learned amplitude on its native data domain, but
    // do not edit the observation, the turn decision marker or the patch.
    bool thoughts() const { return learned || mode=="reason"; }
    bool evidence() const { return mode=="ground" || mode=="work" || thoughts(); }
    std::array<int,1000> source{};
    int advance(int current,int id) const { return unsigned(id)<source.size() ? source[id] : current; }
    size_t modified=0, observed=0;
    // Modify only selected contiguous runs in-place. The mixer still sees
    // the whole original tile, not a series of independently advanced calls.
    int condition(float* r,const int* ids,int n,int state,hipStream_t stream) {
        observed+=n;
        int start=-1;
        for(int i=0;i<=n;++i) {
            if(i<n) state=advance(state,ids[i]);
            bool enabled=i<n && (thoughts() ? state && ids[i]>=1000 : (state!=0)==(mode=="ground"));
            if(enabled && start<0) start=i;
            if(!enabled && start>=0) {
                int rows=i-start;
                float* x=r+start*wide;
                hyperloop::amplitude<<<3*rows,256,0,stream>>>(x,predictor,scores);
                if(learned) hyperloop::policy<<<dim3(wide/256,rows),256,0,stream>>>(x,predictor,scores,fired);
                else hyperloop::inject<<<dim3(wide/256,rows),256,0,stream>>>(x,x,predictor,scores,mu,1.f);
                HIP_OK(hipGetLastError());
                modified+=rows;
                start=-1;
            }
        }
        return state;
    }
    int cut=-2; // teacher-forced only, armed on empty state after R
    // A cold-only suffix intervention. History depth and current readout
    // depth are independent choices. Before cut, just build the history.
    int splice_mask=0; // deep history components: matrix 1, conv 2, DSA KV+index 4
    bool behind() const { return mode=="splice" || mode=="ll" || mode=="ld" || mode=="dl" || mode=="dd"; }
    float *shadow=nullptr;
    struct Backup { Span live; float* copy; float* lite; int bit; };
    std::vector<Backup> backups;
    bool crossover() const { return mode=="past" || mode=="tip"; }
    std::unique_ptr<Hyperloop> dual;
    float *entry, *gate_shortcut=nullptr;
    int start=0, remaining=0;
    std::ofstream pairs;
    void capture(const float* out,int pos,int n,hipStream_t stream) {
        if(!remaining || pos+n<=start) return;
        if(pos>start) throw std::runtime_error("tail capture gap");
        int take=std::min(n+pos-start,remaining);
        std::vector<float> rows(size_t(take)*wide*2);
        for(int i=0;i<2;++i)
            HIP_OK(hipMemcpyAsync(rows.data()+i*take*wide,(i?out:entry)+(start-pos)*wide,
                                  size_t(take)*wide*4,hipMemcpyDeviceToHost,stream));
        HIP_OK(hipStreamSynchronize(stream));
        for(int i=0;i<take;++i) for(int j:{i,i+take})
            pairs.write(reinterpret_cast<const char*>(rows.data()+j*wide),wide*4);
        start+=take;remaining-=take;
        if(!remaining) pairs.close();
        if(!pairs) throw std::runtime_error("tail capture failed");
    }
    Tail(Layer& global,Blocks& blocks) {
        if (!std::getenv("NEMO_STATE_TEST") || !std::getenv("NEMO_D17_TAIL"))
            throw std::runtime_error("tail diagnostic only");
        mode=std::getenv("NEMO_D17_TAIL");
        if(mode=="weight") factor=RouteFactor::Weight;
        if(mode=="member") factor=RouteFactor::Member;
        if(mode=="auto") factor=RouteFactor::Auto;
        learned=mode=="policy" || mode=="witness";
        if(mode=="witness") {
            fired=static_cast<unsigned long long*>(global.reserve(sizeof(*fired)));
            HIP_OK(hipMemset(fired,0,sizeof(*fired)));
        }
        if(mode!="base" && mode!="scale" && mode!="lite" && mode!="inject" && mode!="dual" && mode!="student" &&
           !router() && mode!="content" && mode!="constant" && mode!="centered" &&
           mode!="reads" && mode!="carry" && !crossover() && !behind() && !evidence())
            throw std::runtime_error("wrong tail mode");
        if(thoughts()) {
            const int open=global.model.think.open;
            if(unsigned(open)>=source.size()) throw std::runtime_error("missing THINK");
            // All controls terminate payload spans; no history beyond the
            // committed ID stream. Rewind invalidates the Session phase.
            source[open]=1;
        } else if(evidence()) {
            const auto& pieces=global.model.pieces;
            if(pieces.size()<source.size()) throw std::runtime_error("missing scope IDs");
            int found=0;
            for(int i=0;i<int(source.size());++i) if(pieces[i]=="[INST]" || pieces[i]=="[TOOL_RESULTS]") {
                source[i]=1; ++found;
            }
            if(found!=2) throw std::runtime_error("missing source boundaries");
        }
        // The pinned safetensors image precedes the raw [projection, direction, bias].
        // Only step_scale[8,3] is needed from the bridge (header + gate precede it).
        constexpr size_t bridge=9492944, count=2*wide+1;
        if(!nemo_loop_adapter(nemo_loop_data,bridge+count*sizeof(float)))
            throw std::runtime_error("Hyperloop Lite: adapter SHA256 mismatch");
        entry=global.alloc(tile_rows*wide);
        if(router() || mode=="content" || mode=="reads") gate_shortcut=global.alloc(tile_rows*width);
        if(mode=="dual" || behind()) {
            dual=std::make_unique<Hyperloop>(global);
            if(behind()) shadow=global.alloc(wide);
            for(auto& b:blocks) if(b->idx>=first) {
                auto& l=b->l;
                if(b->gdp) {l.state(l.states.at(0).count); l.state(l.states.at(1).count);}
                if(b->dsa) {l.cache(l.caches.at(0).count); l.cache(l.caches.at(1).count);}
                if(mode=="splice") {
                    if(b->gdp) {l.state(l.states.at(0).count); l.state(l.states.at(1).count);}
                    if(b->dsa) {l.cache(l.caches.at(0).count); l.cache(l.caches.at(1).count);}
                }
                if(behind() && b->gdp) for(int j:{2,3}) {
                    auto h=l.states.at(j);
                    auto* lite=mode=="splice"?l.states.at(j+2).ptr:nullptr;
                    backups.push_back({h,global.alloc(h.count),lite,j==2?2:1});
                }
            }
        }
        scales=global.alloc(8*3);
        predictor=global.alloc(count);
        scores=global.alloc(3*tile_rows);
        HIP_OK(hipMemcpy(scales,nemo_loop_data+368+wide*sizeof(float),8*3*sizeof(float),hipMemcpyHostToDevice));
        if(learned || mode=="student") {
            std::vector<float> w(count);
            auto file=std::getenv("NEMO_D17_STUDENT");
            std::ifstream in(file?file:"",std::ios::binary);
            if(!in.read(reinterpret_cast<char*>(w.data()),count*4) || in.peek()!=EOF || in.bad())
                throw std::runtime_error("invalid predictor");
            HIP_OK(hipMemcpy(predictor,w.data(),count*4,hipMemcpyHostToDevice));
        } else HIP_OK(hipMemcpy(predictor,nemo_loop_data+bridge,count*sizeof(float),hipMemcpyHostToDevice));
    }
    void pass(Blocks& blocks,float* r,int pos,int n,hipStream_t s,Fork* fork,bool second,bool scale,
              const float* gate_r=nullptr,const float* read_r=nullptr,int deep=7) {
        Pending tmp;
        auto* pending=n==1 && !scale && !dual ? &tmp : nullptr;
        int sub=0;
        for(int i=first-architecture::cuts[3];i<int(blocks.size());++i) {
            auto& b=*blocks[i];
            if(dual) {
                auto bank=[&](int bit){return !second?0:((deep&bit)?2:4);};
                if(b.gdp) {b.gdp->history=b.l.states[bank(2)].ptr; b.gdp->matrix=b.l.states[bank(1)+1].ptr;}
                if(b.dsa) {b.dsa->cache=b.l.caches[bank(4)].ptr; b.dsa->index=b.l.caches[bank(4)+1].ptr;}
            }
            const float* gr=b.idx==first?gate_r:nullptr;
            b.run(r,pos,n,s,n==1?fork:nullptr,pending,scale?scales+3*sub:nullptr,gr,gr?gate_shortcut:nullptr,
                  b.idx==first?read_r:nullptr,b.idx==first?factor:RouteFactor::Full);
            sub+=int(bool(b.mixer))+int(bool(b.ffn));
        }
        flush(r,tmp,s);
        HIP_OK(hipGetLastError());
    }
    // Diagnostic only. Advance three *pure* histories on the same tokens:
    // unscaled pass one (0), scaled Dual (2), scaled Lite (4). A mixed read
    // must not contaminate either successor, not even on later output IDs.
    void splice(Blocks& blocks,float* r,int pos,int n,hipStream_t s,Fork* fork) {
        for(int i=0;i<n;) {
            int t=pos+i;
            const bool read=cut>=0 && t>=cut;
            int m=read?1:(cut<0?n:std::min(n-i,cut-t));
            float* row=r+i*wide;
            HIP_OK(hipMemcpyAsync(entry,row,size_t(m)*wide*4,hipMemcpyDeviceToDevice,s));
            pass(blocks,row,t,m,s,fork,false,false);
            dual->bridge(entry,row,m,s);
            hyperloop::amplitude<<<3*m,256,0,s>>>(entry,predictor,scores);
            hyperloop::inject<<<dim3(wide/256,m),256,0,s>>>(entry,entry,predictor,scores,mu,1.f);
            if(read) {
                HIP_OK(hipMemcpyAsync(shadow,entry,wide*4,hipMemcpyDeviceToDevice,s));
                auto source=[&](const Backup& h){return (splice_mask&h.bit)?h.live.ptr:h.lite;};
                for(auto& h:backups)
                    HIP_OK(hipMemcpyAsync(h.copy,source(h),h.live.count*4,hipMemcpyDeviceToDevice,s));
                pass(blocks,shadow,t,1,s,fork,true,true,nullptr,nullptr,splice_mask);
                for(auto& h:backups)
                    HIP_OK(hipMemcpyAsync(source(h),h.copy,h.live.count*4,hipMemcpyDeviceToDevice,s));
            }
            // Each owner independently replaces KV/index at t before reading it.
            pass(blocks,row,t,m,s,fork,true,true);
            pass(blocks,entry,t,m,s,fork,true,true,nullptr,nullptr,0);
            // Keep prompt-visible hidden Lite for every mask (same MTP prefix).
            HIP_OK(hipMemcpyAsync(row,read?shadow:entry,size_t(m)*wide*4,hipMemcpyDeviceToDevice,s));
            i+=m;
        }
    }
    void behind_rows(Blocks& blocks,float* r,int pos,int n,hipStream_t s,Fork* fork) {
        if(cut==-1) throw std::runtime_error("missing history/readout frontier");
        if(mode=="splice") return splice(blocks,r,pos,n,s,fork);
        const bool deep_history=mode[0]=='d';
        // Both graphs need a causal, *uncorrected* first history. Never use
        // the scaled Lite state for bridge inference. Pass 2 owns bank 2/3.
        int prefix=cut==-2?n:std::clamp(cut-pos,0,n);
        if(prefix) {
            HIP_OK(hipMemcpyAsync(entry,r,size_t(prefix)*wide*4,hipMemcpyDeviceToDevice,s));
            pass(blocks,r,pos,prefix,s,fork,false,false);
            if(deep_history) dual->bridge(entry,r,prefix,s);
            else {
                hyperloop::amplitude<<<3*prefix,256,0,s>>>(entry,predictor,scores);
                hyperloop::inject<<<dim3(wide/256,prefix),256,0,s>>>(entry,r,predictor,scores,mu,1.f);
            }
            pass(blocks,r,pos,prefix,s,fork,true,true);
        }
        // Measured positions are serial, including a forced multirow replay.
        // Readout writes its own K/V at t, attending to exactly H[0:t]. To
        // publish the other depth, roll back GDP only and overwrite slot t
        // (never read a future slot). Keep the first readout for logits/MTP.
        for(int i=prefix;i<n;++i) {
            auto* row=r+i*wide;
            HIP_OK(hipMemcpyAsync(entry,row,wide*4,hipMemcpyDeviceToDevice,s));
            pass(blocks,row,pos+i,1,s,fork,false,false);
            const bool cross=mode[0]!=mode[1];
            if(mode[1]=='d' || cross) dual->bridge(entry,row,1,s);
            if(mode[1]=='l' || cross) {
                hyperloop::amplitude<<<3,256,0,s>>>(entry,predictor,scores);
                hyperloop::inject<<<wide/256,256,0,s>>>(entry,cross?shadow:row,predictor,scores,mu,1.f);
            }
            if(cross) for(auto& h:backups)
                HIP_OK(hipMemcpyAsync(h.copy,h.live.ptr,h.live.count*4,hipMemcpyDeviceToDevice,s));
            float* visible=cross && deep_history ? shadow : row;
            pass(blocks,visible,pos+i,1,s,fork,true,true);
            if(!cross) continue;
            for(auto& h:backups)
                HIP_OK(hipMemcpyAsync(h.live.ptr,h.copy,h.live.count*4,hipMemcpyDeviceToDevice,s));
            pass(blocks,deep_history?row:shadow,pos+i,1,s,fork,true,true);
            if(visible!=row) HIP_OK(hipMemcpyAsync(row,visible,wide*4,hipMemcpyDeviceToDevice,s));
        }
    }
    void run(Blocks& blocks,float* r,int pos,int n,hipStream_t s,Fork* fork) {
        if(behind()) return behind_rows(blocks,r,pos,n,s,fork);
        const float *gate_r=nullptr, *read_r=nullptr;
        // The crossover may not depend on batch size; the probe explicitly
        // supplies the final decision position and appends exactly one row.
        if(crossover() && cut!=-2) { // -2 only during native warmup
            if(cut<0 || (pos<cut ? pos+n>cut : (pos!=cut || n!=1)))
                throw std::runtime_error("invalid counterfactual partition");
            if((pos<cut)==(mode=="tip")) {
                pass(blocks,r,pos,n,s,fork,false,false);
                return;
            }
        }
        if(dual || mode=="base" || evidence()) {
            if(dual || remaining) HIP_OK(hipMemcpyAsync(entry,r,size_t(n)*wide*4,hipMemcpyDeviceToDevice,s));
            pass(blocks,r,pos,n,s,fork,false,false);
            capture(r,pos,n,s);
            if(!dual) return;
            dual->bridge(entry,r,n,s);
        } else if(mode!="scale") {
            // All four content cells have the original first gate. The MoE
            // shortcut for compression and the DSA projection read together;
            // only r survives to mixer->add, shared FFN and subsequent blocks.
            const bool retain_base=router() || mode=="reads";
            const float g=mode=="constant" ? 0.f : (mode=="centered" ? 0.5f : 1.f);
            if(mode=="content" || mode=="carry") HIP_OK(hipMemcpyAsync(entry,r,size_t(n)*wide*4,hipMemcpyDeviceToDevice,s));
            if(g!=0.f) hyperloop::amplitude<<<3*n,256,0,s>>>(r,predictor,scores);
            hyperloop::inject<<<dim3(wide/256,n),256,0,s>>>(r,retain_base?entry:r,predictor,g!=0.f?scores:nullptr,mu,g);
            HIP_OK(hipGetLastError());
            if(router() || mode=="content") gate_r=entry;
            if(mode=="reads") { gate_r=r; read_r=entry; }
            if(mode=="carry") read_r=entry; // gate and compression both read X
        }
        const bool use_scale=mode=="scale" || mode=="lite" || mode=="dual" || mode=="student";
        pass(blocks,r,pos,n,s,fork,true,use_scale,gate_r,read_r);
    }
};
} // namespace nemo
