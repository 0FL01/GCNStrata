// Same-position aliases, not two causal tokens. Synthetic GDP+MoE fork from
// normalized mixer/shortcut inputs to the two deferred FFN rows. See silo.md.
#include "../../src/nemo/graph.hpp"

namespace silo {
using namespace nemo;
namespace g = nemo::gdp_detail;
namespace m = nemo::moe_detail;
namespace q = nemo::q8i;
using q::I;
using q::F;
using m::Words;
constexpr int H=m::hidden, L=m::latent, P=m::picks, E=m::experts;
constexpr int A=g::nv*g::dk, B=3*g::channels, R=g::token_words;

// One read of each weight block. Two unrelated scale and dot chains. Issue
// VMEM before the LDS barrier; encode either in CTA or once per projection.
// Stride nine words: all 32 banks for each dword read of a half wave.
struct Group { unsigned h[8]; float scale; };
static_assert(sizeof(Group)==36);
__device__ __forceinline__ void digit(const F* x,Group* a,int i) {
    unsigned h; float s;
    q::byte_digits(x[i],h,s);
    a[i/8].h[i%8]=h;
    if (!(i%8)) a[i/8].scale=s;
}
__global__ void encode_pair(const F* x,Group* a) {
    digit(x,a,blockIdx.x*128+threadIdx.x);
}
struct Front { const I *q,*k,*v,*d,*b,*gate; };

template<int K,int N,bool Pre,bool GDP=false,bool Act=false>
__global__ void __launch_bounds__(N) twin(const I* w,const F* x,const Group* packed,float* y,int rows,Front f) {
    constexpr int steps=(K+31)/32;
    int t=threadIdx.x, l=t%32, base=blockIdx.x*(N/32), stride=rows;
    if constexpr (GDP) {
        static_assert(K==96 && N==512);
        stride=R;
        if (base<g::nq) { w=f.q; rows=g::nq; }
        else if (base<g::nq+g::nk) { base-=g::nq; y+=g::nq; w=f.k; rows=g::nk; }
        else if (base<g::channels) {
            base-=g::nq+g::nk; y+=g::nq+g::nk; w=f.v; rows=g::steps*g::nv;
        } else {
            base-=g::channels; y+=g::channels;
            if (base<g::decay_span) { w=f.d; rows=g::heads; }
            else if (base<g::decay_span+g::beta_span) {
                base-=g::decay_span; y+=g::heads; w=f.b; rows=g::steps*g::heads;
            } else {
                base-=g::decay_span+g::beta_span; y+=(1+g::steps)*g::heads; w=f.gate; rows=g::nv;
            }
        }
    }
    int row=base+t/32, count=rows*K;
    I lo[steps],hi[steps]; __half ds[steps];
#pragma unroll
    for (int j=0;j<steps;++j) {
        int k=l+j*32, i=row*K+k;
        if (row<rows && k<K) {
            lo[j]=w[i]; hi[j]=w[i+count]; ds[j]=reinterpret_cast<const __half*>(w+2*count)[i];
        }
    }
    __shared__ Group a[2*K];
    if constexpr (Pre) {
        for (int i=t;i<18*K;i+=N) reinterpret_cast<unsigned*>(a)[i]=reinterpret_cast<const unsigned*>(packed)[i];
    } else {
        for (int i=t;i<16*K;i+=N) digit(x,a,i);
    }
    __syncthreads();
    if (row>=rows) return;
    float z[2]={};
#pragma unroll
    for (int j=0;j<steps;++j) {
        int k=l+32*j;
        if (k<K) {
            float d=__half2float(ds[j]);
#pragma unroll
            for (int b=0;b<2;++b) {
                const Group& u=a[b*K+k];
                I p,r;
                __builtin_memcpy(&p,u.h,16); __builtin_memcpy(&r,u.h+4,16);
                z[b]=q::update(lo[j],hi[j],d,p,r,u.scale,z[b]);
            }
        }
    }
#pragma unroll
    for (int b=0;b<2;++b) {
        float out=q::leader_sum<true>(z[b]);
        if (!l) y[b*stride+row]=Act ? m::activate(out) : out;
    }
}

// Ten independent picks per alias, not rank-aligned. Each owner writes its
// original slot; row zero also owns matched slots of row one. No compaction,
// host readback or inter-CTA ordering. Both Up and Down use the same map.
__global__ void select_pair(const float* logits,const float* bias,int* ids,float* weights,int* mate) {
    int t=threadIdx.x,b=t/64;
    m::select_row<false>(logits+b*E,bias,ids+b*P,weights+b*P,t%64);
    __syncthreads();
    if (t<P) {
        int found=-1;
#pragma unroll
        for (int j=P;j<2*P;++j) if (ids[t]==ids[j]) found=j;
        mate[t]=found;
    } else if (t<2*P) {
        int found=-1;
#pragma unroll
        for (int j=0;j<P;++j) if (ids[t]==ids[j]) found=j;
        mate[t]=found;
    }
}

template<bool Up,int T>
__device__ __forceinline__ void expert(const Words* bank,const unsigned char* raw,unsigned bias,
                                      int expert_id,int k,int other,const m::Packed* p,float* y) {
    using S=mx_planes::Shape<Up>;
    using Panel=m::ActivationRow<S::blocks>;
    constexpr int N=m::mx_single::threads<Up>, D=S::blocks, W=S::lanes;
    int t=threadIdx.x,l=t%W,row=blockIdx.x*m::mx_single::tile<Up>+2*(t/W);
    int wave=blockIdx.x*(N/64)+__builtin_amdgcn_readfirstlane(t/64);
    auto planes=m::wave_planes<Up>(bank,expert_id*S::waves+wave);
    Words w[S::steps][2];
#pragma unroll
    for (int j=0;j<S::steps;++j)
#pragma unroll
        for (int r=0;r<2;++r) w[j][r]=bank[(expert_id*S::rows+row+r)*D+j*W+l];
    __shared__ Panel a[T];
#pragma unroll
    for (int b=0;b<T;++b) {
        int slot=b ? other : k;
        const Panel& src=reinterpret_cast<const Panel*>(p)[Up ? slot/P : slot];
        for (int i=t;i<4*D;i+=N) a[b].digit[i/D][i%D]=src.digit[i/D][i%D];
        if (t<D) a[b].scale[t]=src.scale[t];
    }
    float scale[S::steps][2];
    m::wave_scales<Up>(planes,raw,t%64,bias,scale);
    __syncthreads();
    float v[T][2]={};
#pragma unroll
    for (int j=0;j<S::steps;++j) {
        int col=l+j*W;
        int hi[T][2]={},lo[T][2]={};
#pragma unroll
        for (int i=0;i<8;++i)
#pragma unroll
            for (int r=0;r<2;++r) {
                unsigned u=m::mx_single::unpack(w[j][r][i%4]>>(i>=4 ? 4 : 0));
#pragma unroll
                for (int b=0;b<T;++b) {
                    hi[b][r]=__builtin_amdgcn_sdot4(u,a[b].digit[i/4][col][i%4],hi[b][r],false);
                    lo[b][r]=__builtin_amdgcn_sdot4(u,a[b].digit[2+i/4][col][i%4],lo[b][r],false);
                }
            }
#pragma unroll
        for (int b=0;b<T;++b)
#pragma unroll
            for (int r=0;r<2;++r) {
                float dot=float(hi[b][r]*254+lo[b][r])*a[b].scale[col];
                v[b][r]+=scale[j][r]*(0.5f*dot);
            }
        if (j+1<S::steps) __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (int b=0;b<T;++b)
#pragma unroll
        for (int r=0;r<2;++r) {
            float z=m::mx_single::reduce<W>(v[b][r]);
            if (!l) y[(b ? other : k)*S::rows+row+r]=Up ? m::activate(z) : z;
        }
}

template<bool Up>
__global__ void union_mx(m::MxBank bank,const int* ids,const int* mate,const m::Packed* p,float* y) {
    int k=blockIdx.y, other=m::uniform_load(mate+k);
    if (other>=0 && k>=P) return;
    int id=m::uniform_load(ids+k);
    auto w=static_cast<const Words*>(bank.data);
    if (other<0) expert<Up,1>(w,bank.raw,bank.bias,id,k,other,p,y);
    else expert<Up,2>(w,bank.raw,bank.bias,id,k,other,p,y);
}

__global__ void randomize(unsigned* p,int n,unsigned seed) {
    int i=blockIdx.x*256+threadIdx.x;
    if (i>=n) return;
    unsigned x=i+seed;
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16;
    p[i]=x;
}
struct Pool {
    std::vector<void*> owned;
    std::mt19937 rng{19};
    template<class T> T* alloc(size_t n) {
        void* p;
        HIP_OK(hipMalloc(&p,n*sizeof(T)));
        owned.push_back(p);
        return static_cast<T*>(p);
    }
    float* floats(int n,float gain=1.f) {
        auto p=alloc<float>(n);
        std::vector<float> h(n);
        for (auto& f:h) f=std::uniform_real_distribution<float>(-gain,gain)(rng);
        HIP_OK(hipMemcpy(p,h.data(),n*4,hipMemcpyHostToDevice));
        return p;
    }
    I* matrix(int k,int rows) {
        int blocks=k*rows/32;
        auto p=alloc<unsigned>(blocks*34/4);
        randomize<<<(8*blocks+255)/256,256>>>(p,8*blocks,rng());
        // Nonconstant finite half scales around 2^-12.
        std::vector<unsigned short> d(blocks);
        for (auto& v:d) v=0x0c00+(rng()%1024);
        HIP_OK(hipMemcpy(p+8*blocks,d.data(),2*blocks,hipMemcpyHostToDevice));
        return reinterpret_cast<I*>(p);
    }
    template<bool Up> m::MxBank bank() {
        auto p=alloc<unsigned char>(m::plane_bytes<Up>);
        constexpr int n=m::bank_blocks;
        randomize<<<4*n/256,256>>>(reinterpret_cast<unsigned*>(p),4*n,rng());
        auto tail=reinterpret_cast<unsigned*>(p+16*n);
        // Legal planes without escapes. Up base=119, interleaved deltas;
        // Down masks contain no escape marker. No flat MX fallback.
        std::vector<unsigned> h((m::plane_bytes<Up>-16*n)/4);
        for (size_t i=0;i<h.size();++i) {
            unsigned v=rng();
            if constexpr (Up) { if (i%2) v=(119u<<23)|(v&65535u); }
            else if (v==mx_planes::marker) v=0;
            h[i]=v;
        }
        HIP_OK(hipMemcpy(tail,h.data(),4*h.size(),hipMemcpyHostToDevice));
        return {p,p+16*n,mx_planes::scale_bias(119)};
    }
    ~Pool() { for (auto p:owned) (void)hipFree(p); }
};

// Out-of-place update_norm<false,false> for repeatable timing. The
// singleton oracle still uses the production in-place implementation.
__global__ void norm_pair(const float* src,float* dst,const float* u,const float* write,
                          const float* retain,const float* read,const float* gain,float* x) {
    __shared__ float sum[4];
    int t=threadIdx.x,b=blockIdx.x;
    float a[12],ss=0;
#pragma unroll
    for (int j=0;j<12;++j) {
        int i=t+256*j;
        float r[3];
#pragma unroll
        for (int k=0;k<3;++k) {
            int l=b*wide+i+k*width;
            r[k]=blend(src[l],u[b*width+i],write[k],retain[k]);
            dst[l]=r[k];
        }
        a[j]=read[0]*r[0]+read[1]*r[1]+read[2]*r[2];
        ss+=a[j]*a[j];
    }
    for (int d=32;d;d>>=1) ss+=__shfl_down(ss,d,64);
    if (!(t%64)) sum[t/64]=ss;
    __syncthreads();
    float inv=rsqrtf((sum[0]+sum[1]+sum[2]+sum[3])/width+1e-5f);
#pragma unroll
    for (int j=0;j<12;++j) x[b*width+t+256*j]=a[j]*inv*gain[t+256*j];
}

enum Mode { Single, Inline, Prepack, Union };
enum Part { FrontOnly, Main, Route, Forked };
struct Run : Pool {
    Front f{matrix(width,g::nq),matrix(width,g::nk),matrix(width,g::steps*g::nv),
            matrix(width,g::heads),matrix(width,g::steps*g::heads),matrix(width,g::nv)};
    I *wo=matrix(g::nv,width), *up=matrix(width,H), *down=matrix(H,width),
      *compress=matrix(width,L), *expand=matrix(L,width);
    m::MxBank mu=bank<true>(), md=bank<false>();
    float *parent=floats(A,.1f), *history=floats(B,.1f), *taps=floats(4*g::channels),
          *alog=floats(g::heads), *dt=floats(g::heads), *norm=floats(g::nv),
          *x=floats(2*width), *shortcut=floats(2*width), *residual=floats(2*wide),
          *write=floats(3), *retain=floats(3), *read=floats(3), *gain=floats(width),
          *gate=alloc<float>(E*width/2), *bias=floats(E,0.f), *mix=floats(L);
    unsigned* counter=alloc<unsigned>(1);
    Group *qa=alloc<Group>(256);
    struct Data {
        float *raw,*state,*hist,*out,*proj,*r,*ffn,*h,*y;
        float *logits,*weights,*z,*mh,*rows,*route;
        int *ids,*mate;
        m::Packed* packed;
        explicit Data(Pool& pool) {
            auto a=[&](int n){return pool.alloc<float>(2*n);};
            raw=a(R); state=a(A); hist=a(B); out=a(g::nv); proj=a(width);
            r=a(wide); ffn=a(width); h=a(H); y=a(width);
            logits=a(E); weights=a(P); z=a(L); mh=a(P*H); rows=a(P*L); route=a(width);
            ids=pool.alloc<int>(2*P); mate=pool.alloc<int>(2*P);
            packed=pool.alloc<m::Packed>(2*P*H/32);
        }
    } ref{*this},test{*this};
    hipStream_t s{},branch{};
    hipEvent_t ready{},done{},start{},stop{};
    Run() {
        HIP_OK(hipMemset(counter,0,4));
        const float axes[4]={1,0,0,1};
        for (int i=0;i<2;++i) HIP_OK(hipMemcpy(shortcut+i*width,axes+2*i,8,hipMemcpyHostToDevice));
        HIP_OK(hipDeviceSynchronize());
        HIP_OK(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
        HIP_OK(hipStreamCreateWithFlags(&branch,hipStreamNonBlocking));
        HIP_OK(hipEventCreateWithFlags(&ready,hipEventDisableTiming|hipEventDisableSystemFence));
        HIP_OK(hipEventCreateWithFlags(&done,hipEventDisableTiming|hipEventDisableSystemFence));
        HIP_OK(hipEventCreate(&start)); HIP_OK(hipEventCreate(&stop));
    }
    ~Run() {
        (void)hipStreamDestroy(s); (void)hipStreamDestroy(branch);
        for (auto e:{start,stop,ready,done}) (void)hipEventDestroy(e);
    }
    void overlap(int common) {
        // Real BF16 router and top-10, synthetic scores. Reverse the shared
        // ranks on purpose. The remaining 3070 shortcut entries are random.
        std::vector<unsigned short> w(E*width);
        for (int i=0;i<P;++i) {
            w[i*width]=0x4000-8*i;
            int id=i<common ? i : i+P;
            w[id*width+1]=0x4000-8*(P-1-i);
        }
        HIP_OK(hipMemcpy(gate,w.data(),w.size()*2,hipMemcpyHostToDevice));
    }
    template<int K,int N,bool Act=false>
    void pair(const I* w,const float* a,float* y,int rows,hipStream_t stream) {
        twin<K,N,false,false,Act><<<rows/(N/32),N,0,stream>>>(w,reinterpret_cast<const F*>(a),nullptr,y,rows,Front{});
    }
    void main_path(Data& d,Mode mode,Part part,int i) {
        bool one=mode==Single;
        float* raw=d.raw+i*R;
        constexpr int blocks=g::integer_rows/16;
        if (one) {
            g::project<<<blocks,512,0,s>>>(f.q,f.k,f.v,f.d,f.b,f.gate,x+i*width,raw,raw+g::channels,
                                        raw+g::channels+g::heads,raw+R-g::nv);
        } else {
            auto a=reinterpret_cast<const F*>(x);
            if (mode==Prepack) {
                encode_pair<<<12,128,0,s>>>(a,qa);
                twin<96,512,true,true><<<blocks,512,0,s>>>(nullptr,a,qa,raw,R,f);
            } else twin<96,512,false,true><<<blocks,512,0,s>>>(nullptr,a,nullptr,raw,R,f);
        }
        if (part==FrontOnly) return;
        for (int b=i;b<i+(one ? 1 : 2);++b) {
            auto t=d.raw+b*R;
            g::head_step<<<g::heads,1024,0,s>>>(parent,d.state+b*A,history,d.hist+b*B,t,
                taps,taps+4*g::nq,taps+4*(g::nq+g::nk),t+g::channels,t+g::channels+g::heads,
                alog,dt,t+R-g::nv,norm,d.out+b*g::nv);
        }
        if (one) q::launch_prefetch<48,4,2>(wo,d.out+i*g::nv,d.proj+i*width,width,s);
        else pair<48,256>(wo,d.out,d.proj,width,s);
        if (&d==&ref) {
            HIP_OK(hipMemcpyAsync(d.r+i*wide,residual+i*wide,wide*4,hipMemcpyDeviceToDevice,s));
            update_norm<false,false><<<1,256,0,s>>>(d.r+i*wide,d.proj+i*width,nullptr,write,retain,read,gain,
                                                   d.ffn+i*width,nullptr,nullptr,nullptr);
        } else norm_pair<<<one ? 1 : 2,256,0,s>>>(residual,d.r,d.proj,write,retain,read,gain,d.ffn);
        if (one) {
            m::activated_up(up,d.ffn+i*width,d.h+i*H,width,H,s);
            q::project(down,d.h+i*H,d.y+i*width,H,width,1,s);
        } else {
            pair<96,256,true>(up,d.ffn,d.h,H,s);
            pair<128,256>(down,d.h,d.y,width,s);
        }
    }
    void route(Data& d,Mode mode,int i,hipStream_t stream) {
        if (mode==Single) {
            m::route_raw<true><<<E/4,256,0,stream>>>(gate,shortcut+i*width,d.logits+i*E,bias,d.ids+i*P,
                                                      d.weights+i*P,counter);
            q::project(compress,shortcut+i*width,d.z+i*L,width,L,1,stream);
            m::project_pair(mu,md,d.ids+i*P,d.z+i*L,d.packed,d.mh+i*P*H,d.rows+i*P*L,1,stream);
            m::mix_norm<<<1,256,0,stream>>>(d.rows+i*P*L,d.weights+i*P,mix,d.z+i*L);
            q::project(expand,d.z+i*L,d.route+i*width,L,width,1,stream);
        } else {
            m::gate_logits<true><<<dim3(E,2),64,0,stream>>>(gate,shortcut,d.logits);
            select_pair<<<1,128,0,stream>>>(d.logits,bias,d.ids,d.weights,d.mate);
            pair<96,256>(compress,shortcut,d.z,L,stream);
            if (mode==Union) {
                m::pack<L/32><<<2*L/64,64,0,stream>>>(d.z,d.packed);
                union_mx<true><<<dim3(H/m::mx_single::tile<true>,2*P),128,0,stream>>>(mu,d.ids,d.mate,d.packed,d.mh);
                m::pack<H/32><<<2*P*H/64,64,0,stream>>>(d.mh,d.packed);
                union_mx<false><<<dim3(L/m::mx_single::tile<false>,2*P),256,0,stream>>>(md,d.ids,d.mate,d.packed,d.rows);
            } else m::project_pair(mu,md,d.ids,d.z,d.packed,d.mh,d.rows,2,stream);
            m::mix_norm<<<2,256,0,stream>>>(d.rows,d.weights,mix,d.z);
            pair<24,256>(expand,d.z,d.route,width,stream);
        }
    }
    void run(Data& d,Mode mode,Part part,int i=0) {
        if (part==Route) return route(d,mode,i,s);
        if (part==Forked) {
            HIP_OK(hipEventRecord(ready,s)); HIP_OK(hipStreamWaitEvent(branch,ready,0));
            route(d,mode,i,branch);
            HIP_OK(hipEventRecord(done,branch));
        }
        main_path(d,mode,part,i);
        if (part==Forked) HIP_OK(hipStreamWaitEvent(s,done,0));
    }
    template<class T> static std::vector<T> host(const T* p,int n) {
        std::vector<T> h(n);
        HIP_OK(hipMemcpy(h.data(),p,sizeof(T)*n,hipMemcpyDeviceToHost));
        return h;
    }
    void verify(int common) {
        overlap(common);
        run(ref,Single,Forked,0); run(ref,Single,Forked,1);
        HIP_OK(hipGetLastError()); HIP_OK(hipStreamSynchronize(s));
        auto ids=host(ref.ids,2*P);
        int hits=0;
        for (int i=0;i<P;++i) for (int j=P;j<2*P;++j) hits+=ids[i]==ids[j];
        if (hits!=common) throw std::runtime_error("unexpected router intersection");
        for (Mode mode:{Inline,Prepack,Union}) {
            // Don't let an absent writer inherit correct values from a prior arm.
            HIP_OK(hipMemsetAsync(test.mh,255,2*P*H*4,s));
            HIP_OK(hipMemsetAsync(test.rows,255,2*P*L*4,s));
            HIP_OK(hipMemsetAsync(test.raw,255,2*R*4,s));
            run(test,mode,Forked);
            HIP_OK(hipGetLastError()); HIP_OK(hipStreamSynchronize(s));
            if (host(test.ids,2*P)!=ids) throw std::runtime_error("routing mismatch");
            auto equal=[&](const char* name,const float* a,const float* b,int n) {
                auto u=host(a,2*n),v=host(b,2*n);
                for (int j=0;j<2*n;++j) if (!std::isfinite(u[j]) || std::memcmp(&u[j],&v[j],4)) {
                    std::fprintf(stderr,"common=%d mode=%d %s[%d] single=%a pair=%a\n",common,int(mode),name,j,u[j],v[j]);
                    throw std::runtime_error("nonfinite or different bits");
                }
            };
#define SAME(field,n) equal(#field,ref.field,test.field,n)
            SAME(raw,R); SAME(state,A); SAME(hist,B); SAME(out,g::nv); SAME(proj,width);
            SAME(r,wide); SAME(ffn,width); SAME(h,H); SAME(y,width);
            SAME(logits,E); SAME(weights,P); SAME(mh,P*H); SAME(rows,P*L); SAME(z,L); SAME(route,width);
#undef SAME
        }
        std::printf("bitwise_ok common=%d modes=inline,prepack,union aliases=2\n",common);
    }
    double us(Mode mode,Part part,int reps) {
        for (int j=0;j<5;++j) run(test,mode,part);
        HIP_OK(hipEventRecord(start,s));
        for (int j=0;j<reps;++j) run(test,mode,part);
        HIP_OK(hipEventRecord(stop,s)); HIP_OK(hipGetLastError()); HIP_OK(hipEventSynchronize(stop));
        float ms=0;
        HIP_OK(hipEventElapsedTime(&ms,start,stop));
        return 1000.*ms/reps;
    }
    void bench(Part part,int common,int reps,std::vector<Mode> arms) {
        const char* names[]={"single","inline","prepack","union"};
        const char* parts[]={"front","main","route","fork"};
        std::vector<double> samples[4];
        for (int round=0;round<6;++round) {
            for (auto mode:arms) samples[mode].push_back(us(mode,part,reps));
            std::reverse(arms.begin(),arms.end());
        }
        double base=0;
        for (auto mode:arms) {
            auto& v=samples[mode];
            std::sort(v.begin(),v.end());
            double mid=(v[2]+v[3])/2;
            if (mode==Single) base=mid;
            // Requested unique weight bytes, not measured HBM counters.
            double bytes=0;
            if (part!=Route) bytes+=34.*96*R;
            if (part==Main || part==Forked) bytes+=34.*width*(g::nv+2*H)/32;
            if (part==Route || part==Forked) {
                int picks=mode==Single ? P : 2*P-(mode==Union ? common : 0);
                bytes+=34.*2*width*L/32+(mode==Single ? 1 : 2)*2.*width*E;
                bytes+=double(m::plane_bytes<true>+m::plane_bytes<false>)*picks/E;
            }
            std::printf("%s common=%d mode=%s median_us=%.3f min=%.3f max=%.3f ratio=%.4f delta_us=%+.3f logical_MB=%.3f logical_GBs=%.1f\n",
                        parts[part],common,names[mode],mid,v.front(),v.back(),mid/base,mid-base,bytes/1e6,bytes/mid/1e3);
        }
        std::fflush(stdout);
    }
};
} // namespace silo

int main(int argc,char** argv) try {
    using namespace silo;
    int reps=argc==2 ? std::stoi(argv[1]) : 96;
    if (argc>2 || reps<1 || reps>2000) throw std::runtime_error("usage: nemo-silo [repetitions 1..2000]");
    Run trial;
    for (int common:{0,5,10}) {
        trial.verify(common);
        if (!common) {
            trial.bench(FrontOnly,common,reps,{Single,Inline,Prepack});
            trial.bench(Main,common,reps,{Single,Inline,Prepack});
        }
        trial.bench(Route,common,reps,{Single,Inline,Union});
        trial.bench(Forked,common,reps,{Single,Inline,Prepack,Union});
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"nemo-silo: %s\n",e.what());
    return 1;
}
