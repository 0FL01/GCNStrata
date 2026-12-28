#pragma once
// Included by nemo-route. Real B15..18, independent of production scheduling.
// First 8 heads stay with the routed bank. Last 16 live on a second card,
// including their own recurrent state. Only X and the gated rows travel.
namespace span_probe {
using namespace nemo;
using namespace nemo::gdp_detail;
constexpr int local_heads=8, remote_heads=heads-local_heads;
constexpr int layers=4, frames=16;

// One-shot coherent slots. No cyclic reuse/acknowledgement: both streams
// must drain before the host resets the slots. Per-thread release/acquire
// publishes exactly that lane's stripe. Timeout invalidates the entire run;
// a timed-out lane never reads an unpublished word, nor retries indefinitely.
template<int N> struct alignas(64) Mail {
    float data[N];
    unsigned ready[256];
    unsigned failed;
};
struct Edge { Mail<width> input; Mail<remote_heads*dv> result; };

template<int N> __global__ void send_row(Mail<N>* m,const float* x) {
    const int t=threadIdx.x;
#pragma unroll
    for(int i=t;i<N;i+=256) m->data[i]=x[i];
    __hip_atomic_store(m->ready+t,1u,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
}
template<int N> __global__ void recv_row(Mail<N>* m,float* x) {
    const int t=threadIdx.x;
    bool ok=false;
    for(int i=0;i<8192;++i) {
        if(__hip_atomic_load(m->ready+t,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)) {
            ok=true;
            break;
        }
    }
    if(!ok) __hip_atomic_store(&m->failed,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_SYSTEM);
#pragma unroll
    for(int i=t;i<N;i+=256) x[i]=ok ? m->data[i] : 0.f;
}

struct Planes { const void *q,*k,*v,*d,*b,*g; };
// Local Q8 planes retain their full strides. Beta and decay round up to
// whole CTAs; ignored local rows land in unused space, not in the peer slot.
template<int H> constexpr int padded=((H+15)/16)*16;
template<int H> constexpr int projected_rows=H*(dk+steps*dk+steps*dv+dv)+padded<H>+padded<H*steps>;
template<int H,int M=H> __global__ void project_heads(Planes w,const float* x,float* raw) {
    static_assert(M>=H);
    int i=blockIdx.x*q8i::fused_rows;
    const void* p;
    float* y;
    int rows;
    if(i<H*dk) { p=w.q; y=raw; rows=M*dk; }
    else if((i-=H*dk)<H*steps*dk) { p=w.k; y=raw+nq; rows=M*steps*dk; }
    else if((i-=H*steps*dk)<H*steps*dv) { p=w.v; y=raw+nq+nk; rows=M*steps*dv; }
    else if((i-=H*steps*dv)<padded<H>) { p=w.d; y=raw+channels; rows=M; }
    else if((i-=padded<H>)<padded<H*steps>) { p=w.b; y=raw+channels+heads; rows=M*steps; }
    else { i-=padded<H*steps>; p=w.g; y=raw+token_words-nv; rows=M*dv; }
    q8i::fused<true>(p,x,y,rows,i);
}

template<int H> void part(Planes w,GDPRecurrence& a,float* raw,const float* x,hipStream_t s) {
    static_assert(H==8 || H==16);
    constexpr int rows=projected_rows<H>;
    project_heads<H,(H==local_heads ? heads : H)><<<rows/16,512,0,s>>>(w,x,raw);
    head_step<<<H,1024,0,s>>>(a.matrix,a.matrix,a.history,a.history,raw,a.cq,a.ck,a.cv,
        raw+channels,raw+channels+heads,a.a_log,a.dt_bias,raw+token_words-nv,a.norm,a.output);
}

Planes slice(Layer& l,int first,int count) {
    const auto& model=l.model;
    auto plane=[&](const char* name,int per)->const void* {
        auto key=l.prefix+name;
        size_t stride=per*(width/32)*sizeof(QBlock);
        if(!model.is_q8(key) || model.bytes(key)!=stride*heads) throw std::runtime_error("GDP extent");
        auto src=static_cast<const unsigned char*>(model.data(key))+first*stride;
        auto v=q8i::convert(src,count*stride,width,count*per);
        void* p=l.reserve(v.size());
        HIP_OK(hipMemcpy(p,v.data(),v.size(),hipMemcpyHostToDevice));
        return p;
    };
    return {plane("gdp_q.weight",dk),plane("gdp_k.weight",steps*dk),plane("gdp_v.weight",steps*dv),
       plane("gdp_decay.weight",1),plane("gdp_beta.weight",steps),plane("gdp_gate.weight",dv)};
}

struct Helper {
    Layer l;
    GDPRecurrence a{};
    Planes w;
    float *x,*raw;
    Helper(Model& model,int idx):l(model,"blk."+std::to_string(idx)+".",1) {
        w=slice(l,local_heads,remote_heads);
        a.cq=l.f32("gdp_q_conv.weight")+4*local_heads*dk;
        a.ck=l.f32("gdp_k_conv.weight")+4*local_heads*steps*dk;
        a.cv=l.f32("gdp_v_conv.weight")+4*local_heads*steps*dv;
        a.a_log=l.f32("gdp_a_log.weight")+local_heads;
        a.dt_bias=l.f32("gdp_dt_bias.weight")+local_heads;
        a.norm=l.f32("gdp_o_norm.weight")+local_heads*dv;
        a.history=l.state(3*channels);
        a.matrix=l.state(remote_heads*dv*dk);
        a.output=l.alloc(remote_heads*dv);
        raw=l.alloc(token_words);
        x=l.alloc(width);
    }
    void issue(Edge* e,hipStream_t s) {
        recv_row<<<1,256,0,s>>>(&e->input,x);
        part<remote_heads>(w,a,raw,x,s);
        send_row<<<1,256,0,s>>>(&e->result,a.output);
        HIP_OK(hipGetLastError());
    }
};

void owner_step(Block& b,float* r,Pending& p,Fork& f,hipStream_t s,Edge* e) {
    auto& g=*b.gdp;
    pending_norm(r,p,b.mixer->read,b.mixer->gain,b.x,b.sc_read,b.sc_gain,b.shortcut,s,b.moe?f.ready:nullptr);
    send_row<<<1,256,0,s>>>(&e->input,b.x);
    if(b.moe) { f.start(); f.route(*b.moe,b.shortcut); }
    part<local_heads>({g.wq,g.wk,g.wv,g.wd,g.wb,g.wg},g,g.slot,b.x,s);
    recv_row<<<1,256,0,s>>>(&e->result,g.output+local_heads*dv);
    q8i::launch_prefetch<nv/32,4,2>(g.wo,g.output,b.y,width,s);
    p={b.y,nullptr,b.mixer->write,b.mixer->retain};
    if(b.moe) {
        pending_norm(r,p,b.ffn->read,b.ffn->gain,b.x,nullptr,nullptr,nullptr,s);
        b.moe->finish(b.x,b.y,s,f.done,false);
        p={b.y,b.moe->routed,b.ffn->write,b.ffn->retain};
    }
    HIP_OK(hipGetLastError());
}

void reset(Layer& l) {
    for(auto span:l.states) HIP_OK(hipMemset(span.ptr,0,span.count*sizeof(float)));
}
using Words=std::vector<unsigned>;
void append(Words& dst,const float* src,size_t n) {
    size_t i=dst.size();
    dst.resize(i+n);
    HIP_OK(hipMemcpy(dst.data()+i,src,n*sizeof(float),hipMemcpyDeviceToHost));
    for(;i<dst.size();++i) if((dst[i]&0x7f800000u)==0x7f800000u) throw std::runtime_error("nonfinite span");
}
// Canonical order within each history plane, then the transposed matrix.
void snapshot(Words& out,GDPRecurrence& g,int main,int peer,Helper* h) {
    auto collect=[&](float* GDPRecurrence::*field,int offset,int per) {
        HIP_OK(hipSetDevice(main));
        append(out,g.*field+offset,(h?local_heads:heads)*per);
        if(h) {
            HIP_OK(hipSetDevice(peer));
            append(out,h->a.*field+offset,remote_heads*per);
        }
    };
    for(int t=0;t<3;++t) {
        collect(&GDPRecurrence::history,t*channels,dk);
        collect(&GDPRecurrence::history,t*channels+nq,steps*dk);
        collect(&GDPRecurrence::history,t*channels+nq+nk,steps*dv);
    }
    collect(&GDPRecurrence::matrix,0,dv*dk);
}

int run(const char* path,int main,int peer) {
    if(main==peer || !mi50_plan() || trace) throw std::runtime_error("need distinct owner/helper, NEMO_DECODE_PLAN=mi50 and no trace");
    Model model(path);
    HIP_OK(hipSetDevice(peer));
    hipStream_t hs,s;
    HIP_OK(hipStreamCreateWithFlags(&hs,hipStreamNonBlocking));
    std::array<std::unique_ptr<Helper>,layers> helpers;
    for(int j=0;j<layers;++j) helpers[j]=std::make_unique<Helper>(model,15+j);
    HIP_OK(hipSetDevice(main));
    HIP_OK(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
    Fork f;
    Layer pool(model,"",1);
    float *scratch=pool.alloc(scratch_words),*buf=pool.alloc(3*tile_rows*width),*r=pool.alloc(frames*wide);
    std::array<std::unique_ptr<Block>,layers> blocks;
    for(int j=0;j<layers;++j) blocks[j]=std::make_unique<Block>(model,15+j,1,scratch,buf);
    Edge* mail=nullptr;
    constexpr size_t bytes=sizeof(Edge)*frames*layers;
    HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&mail),bytes,hipHostMallocPortable|hipHostMallocCoherent|hipHostMallocMapped));
    auto alias=[&](int device) {
        HIP_OK(hipSetDevice(device));
        void* p=nullptr;
        HIP_OK(hipHostGetDevicePointer(&p,mail,0));
        return static_cast<Edge*>(p);
    };
    Edge *remote=alias(peer),*local=alias(main);
    std::vector<float> input(frames*wide);
    std::mt19937 rng(1937);
    for(float& v:input) v=std::uniform_real_distribution<float>(-1.f,1.f)(rng);
    Words reference;
    auto trial=[&](bool split) {
        std::memset(mail,0,bytes);
        HIP_OK(hipSetDevice(peer));
        for(auto& h:helpers) reset(h->l);
        HIP_OK(hipDeviceSynchronize());
        HIP_OK(hipSetDevice(main));
        for(auto& b:blocks) reset(b->l);
        HIP_OK(hipMemcpy(r,input.data(),input.size()*sizeof(float),hipMemcpyHostToDevice));
        HIP_OK(hipDeviceSynchronize());
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        for(int t=0;t<frames;++t) {
            Pending p;
            float* row=r+t*wide;
            if(split) {
                HIP_OK(hipSetDevice(peer));
                for(int j=0;j<layers;++j) helpers[j]->issue(remote+t*layers+j,hs);
                HIP_OK(hipSetDevice(main));
            }
            for(int j=0;j<layers;++j) {
                if(split) owner_step(*blocks[j],row,p,f,s,local+t*layers+j);
                else blocks[j]->step(row,t,s,&f,p);
            }
            flush(row,p,s);
            HIP_OK(hipGetLastError());
        }
        HIP_OK(hipStreamSynchronize(s));
        if(split) {
            HIP_OK(hipSetDevice(peer));
            HIP_OK(hipStreamSynchronize(hs));
            HIP_OK(hipSetDevice(main));
        }
        const double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/frames;
        if(split) for(int i=0;i<frames*layers;++i) {
            if(mail[i].input.failed || mail[i].result.failed)
                throw std::runtime_error("mail timeout at edge "+std::to_string(i)+(mail[i].input.failed?" input":" result"));
        }
        Words actual;
        append(actual,r,frames*wide);
        for(int j=0;j<layers;++j) snapshot(actual,*blocks[j]->gdp,main,peer,split?helpers[j].get():nullptr);
        if(reference.empty()) reference=actual;
        if(actual!=reference) {
            auto it=std::mismatch(actual.begin(),actual.end(),reference.begin(),reference.end());
            throw std::runtime_error("span mismatch at word "+std::to_string(it.first-actual.begin()));
        }
        return us;
    };
    trial(false);
    trial(true);
    std::vector<double> base,span;
    for(int i=0;i<18;++i) {
        const bool split=(i%4==1 || i%4==2);
        double us=trial(split);
        (split?span:base).push_back(us);
        std::printf("%s B15..18 %.2f us/chain\n",split?"span":"base",us);
    }
    std::sort(base.begin(),base.end());
    std::sort(span.begin(),span.end());
    std::printf("owner=%d helper=%d words=%zu exact median_us=%.2f->%.2f saved_us=%.2f ratio=%.4f\n",
                main,peer,reference.size(),base[4],span[4],base[4]-span[4],span[4]/base[4]);
    HIP_OK(hipSetDevice(peer));
    HIP_OK(hipStreamDestroy(hs));
    for(auto& h:helpers) h.reset();
    HIP_OK(hipSetDevice(main));
    HIP_OK(hipStreamDestroy(s));
    HIP_OK(hipHostFree(mail));
    return 0;
}
} // namespace span_probe
