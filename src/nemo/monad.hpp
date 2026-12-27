#pragma once
// Included inside namespace nemo, after moe.hpp. NEMO_D19_MONAD=1.
//
// The four dependent launches behind a single-row target mixer,
//     GDP out -> residual update + FFN norm -> shared Up -> shared Down,
// as one dispatch whose workgroups are laid out in that order. Each boundary
// otherwise costs a drain, a launch and a cold ramp of the next weights while
// the machine is half empty. Here the next phase takes the slots of the
// draining one, loads its weights into registers and only then waits for its
// input. No weight is read twice and no arithmetic changes.
//
// Progress: a group waits only for groups with a smaller index. The dispatcher
// starts groups in index order (per shader engine too), so everything waited
// for is resident or needs only slots that never wait on this dispatch. The
// wait is bounded all the same: a violation sets a host flag, which
// Session::commit turns into an engine error instead of a hung queue.
constexpr char monad_variable[]="NEMO_D19_MONAD";
constexpr char monad_usage[]="NEMO_D19_MONAD=1 requires the mi50 plan";
constexpr char monad_expired[]="D19 monad wait expired";
constexpr std::string_view monad_off="0", monad_on="1";
// Other CUs write a phase input during this dispatch. Drop this CU L1 before
// reading it, but do not drain the weights as an acquire fence would.
#if defined(__gfx906__)
#define NEMO_MONAD_REFRESH() asm volatile("buffer_wbinvl1_vol" ::: "memory")
#else
#define NEMO_MONAD_REFRESH() __threadfence()
#endif

inline bool monad_plan() {
    static const bool enabled=[] {
        const char* p=std::getenv(monad_variable);
        const std::string_view value=p ? std::string_view(p) : monad_off;
        if (value==monad_off) return false;
        if (value!=monad_on || !mi50_plan()) throw std::runtime_error(monad_usage);
        return true;
    }();
    return enabled;
}

namespace monad {
using q8i::I;
using q8i::F;
constexpr int threads=256, hidden=moe_detail::hidden, mixed=gdp_detail::nv;
constexpr int out_groups=width/16, up_groups=hidden/8, down_groups=width/8;
enum Phase { Out, Norm, Up, Down };

// Zero between launches; the last Down group clears it. Waiting waves poll
// one of several copies, 256 bytes apart, away from the arrival counters.
struct Gate {
    static constexpr int copies=16;
    unsigned count[4][64];
    unsigned open[3][copies][64];
};
static_assert(sizeof(Gate)==(4+3*Gate::copies)*256 && 3*Gate::copies<=threads);

__device__ __forceinline__ unsigned peek(const unsigned* flag) {
    return __hip_atomic_load(flag,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
}
// Wave-local: no group barrier, so a late wave whose phase is already open
// keeps its weight loads in flight across the input load and the encode.
// seen was requested before the weights and therefore returns first.
__device__ __forceinline__ void await(const unsigned* flag, unsigned seen, unsigned* fault) {
    constexpr unsigned patience=1u<<20; // about half a second
    for (unsigned n=0; !__builtin_amdgcn_readfirstlane(seen); ++n) {
        if (n==patience) {
            __hip_atomic_store(fault,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_SYSTEM);
            break;
        }
        __builtin_amdgcn_s_sleep(2);
        seen=peek(flag);
    }
    NEMO_MONAD_REFRESH();
}
// Publication order of route_raw: rows, fence, count, then the followers.
__device__ __forceinline__ bool arrive(unsigned* count, unsigned total, bool* last) {
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) *last=atomicAdd(count,1u)==total-1;
    __syncthreads();
    return *last;
}
__device__ __forceinline__ void open(Gate* gate, int phase) {
    if (threadIdx.x<Gate::copies)
        __hip_atomic_store(&gate->open[phase][threadIdx.x][0],1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
}

// q8i::prefetch with all weights in registers before the input exists.
// Lanes=16 folds the canonical lanes L and L+16 of a 48-block row into one:
// both partial sums and their first butterfly addition are unchanged, and
// no lane idles through the second stripe.
template<int K, int Lanes, class Op, bool Wait>
__device__ __forceinline__ void rows(const I* __restrict__ w, const F* x, float* y, int M, int base,
                                     I* code, float* scale, const unsigned* flag, unsigned* fault) {
    static_assert((Lanes==32 || (Lanes==16 && K==48)) && K%Lanes==0);
    constexpr int P=K/Lanes, H=(8*K+threads-1)/threads, parts=32/Lanes;
    const int t=threadIdx.x, l=t%Lanes, row=base+t/Lanes, S=M*K;
    unsigned seen=1;
    if constexpr (Wait) {
        seen=peek(flag);
        __builtin_amdgcn_sched_barrier(0);
    }
    I lo[P], hi[P];
    __half dw[P];
#pragma unroll
    for (int p=0; p<P; ++p) {
        const int j=row*K+l+p*Lanes;
        if constexpr (P==4) if (p==3) break; // hold back the last Down stripe to bound register life
        lo[p]=w[j];
        hi[p]=w[S+j];
        dw[p]=reinterpret_cast<const __half*>(w+2*S)[j];
    }
    if constexpr (Wait) {
        __builtin_amdgcn_sched_barrier(0);
        await(flag,seen,fault);
    }
    F v[H];
#pragma unroll
    for (int h=0; h<H; ++h) {
        const int i=t+h*threads;
        if (i<8*K) v[h]=x[i];
    }
#pragma unroll
    for (int h=0; h<H; ++h) {
        const int i=t+h*threads;
        if (i<8*K) {
            unsigned q;
            float s;
            q8i::byte_digits(v[h],q,s);
            reinterpret_cast<unsigned*>(code)[i]=q;
            if (!(i%8)) scale[i/8]=s;
        }
    }
    __syncthreads();
    if constexpr (P==4) {
        const int j=row*K+l+3*Lanes;
        lo[3]=w[j]; hi[3]=w[S+j];
        dw[3]=reinterpret_cast<const __half*>(w+2*S)[j];
    }
    float z[parts]={};
#pragma unroll
    for (int p=0; p<P; ++p) {
        const int k=l+p*Lanes;
        z[p%parts]=q8i::update(lo[p],hi[p],__half2float(dw[p]),code[2*k],code[2*k+1],scale[k],z[p%parts]);
    }
    float sum=z[0];
    if constexpr (Lanes==32) sum=q8i::leader_sum<true>(sum);
    else {
        sum+=z[1];
        sum+=q8i::dpp<0x128>(sum);
        sum+=q8i::dpp<0x104>(sum);
        sum+=q8i::dpp<0x4e>(sum);
        sum+=q8i::dpp<0xb1>(sum);
    }
    if (!l) y[row]=Op::out(sum);
}

// update_norm<false,false>, statement for statement (contraction included).
// Two stripes of six bound its registers below those of the Down rows; the
// first residual stripe is requested before the mixer output is complete.
template<bool Wait>
__device__ __forceinline__ void update_ffn(float* r, const float* u, const float* write, const float* retain,
                                           const float* read, const float* gain, float* y, float* sums,
                                           const unsigned* flag, unsigned* fault) {
    constexpr int half=6;
    static_assert(width==2*half*threads);
    const int tid=threadIdx.x;
    unsigned seen=1;
    if constexpr (Wait) {
        seen=peek(flag);
        __builtin_amdgcn_sched_barrier(0);
    }
    float a[2*half], ss=0;
    float keep[3], lw[3];
    float lr[half][3], lu[half];
#pragma unroll
    for (int j=0; j<half; ++j) {
#pragma unroll
        for (int k=0; k<3; ++k) lr[j][k]=r[j*256+tid+k*width];
    }
#pragma unroll
    for (int k=0; k<3; ++k) {
        keep[k]=fmaf(logistic(-retain[k]),-0.1f,1.f);
        lw[k]=logistic(write[k]);
    }
    if constexpr (Wait) await(flag,seen,fault);
#pragma unroll
    for (int h=0; h<2; ++h) {
#pragma unroll
        for (int j=0; j<half; ++j) {
            const int i=(h*half+j)*256+tid;
            lu[j]=u[i];
            if (h) {
#pragma unroll
                for (int k=0; k<3; ++k) lr[j][k]=r[i+k*width];
            }
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j=0; j<half; ++j) {
            const int n=h*half+j, i=n*256+tid;
            float v=lu[j];
            float x0=blend_with(lr[j][0],v,keep[0],lw[0]);
            float x1=blend_with(lr[j][1],v,keep[1],lw[1]);
            float x2=blend_with(lr[j][2],v,keep[2],lw[2]);
            r[i]=x0; r[i+width]=x1; r[i+2*width]=x2;
            a[n] = read[0]*x0+read[1]*x1+read[2]*x2;
            ss += a[n]*a[n];
        }
    }
    for (int d=32; d; d>>=1) ss += __shfl_down(ss,d,64);
    if (!(tid%64)) sums[tid/64]=ss;
    __syncthreads();
    float inv = rsqrtf((sums[0]+sums[1]+sums[2]+sums[3])/width + 1e-5f);
#pragma unroll
    for (int j=0; j<12; ++j) {
        const int i=j*256+tid;
        y[i]=a[j]*inv*gain[i];
    }
}

// outs is out_groups, or 0 when y already holds the mixer output.
__global__ void __launch_bounds__(threads,4)
chain(const I* __restrict__ out, const F* mix, int outs, float* y,
      float* r, const float* __restrict__ write, const float* __restrict__ retain,
      const float* __restrict__ read, const float* __restrict__ gain, float* x,
      const I* __restrict__ up, float* h, const I* __restrict__ down, Gate* gate, unsigned* fault) {
    __shared__ I code[2*(hidden/32)];
    __shared__ float scale[hidden/32];
    __shared__ float sums[4];
    __shared__ bool last;
    const int copy=blockIdx.x%Gate::copies, group=int(blockIdx.x)-outs;
    if (group<0) {
        rows<mixed/32,16,q8i::Plain,false>(out,mix,y,width,blockIdx.x*16,code,scale,nullptr,nullptr);
        if (arrive(gate->count[Out],outs,&last)) open(gate,Out);
    } else if (!group) {
        if (outs) update_ffn<true>(r,y,write,retain,read,gain,x,sums,gate->open[Out][copy],fault);
        else update_ffn<false>(r,y,write,retain,read,gain,x,sums,nullptr,nullptr);
        __threadfence();
        __syncthreads();
        open(gate,Norm);
    } else if (group<=up_groups) {
        rows<width/32,32,moe_detail::Activated,true>(up,reinterpret_cast<const F*>(x),h,hidden,(group-1)*8,
                                                     code,scale,gate->open[Norm][copy],fault);
        if (arrive(gate->count[Up],up_groups,&last)) open(gate,Up);
    } else {
        // y was last read by the norm, which every Up group has waited for.
        rows<hidden/32,32,q8i::Plain,true>(down,reinterpret_cast<const F*>(h),y,width,(group-1-up_groups)*8,
                                           code,scale,gate->open[Up][copy],fault);
        if (arrive(gate->count[Down],down_groups,&last)) {
            const int t=threadIdx.x;
            if (t<3*Gate::copies) gate->open[t/Gate::copies][t%Gate::copies][0]=0;
            if (t<4) gate->count[t][0]=0;
        }
    }
}

// out==nullptr: y already holds the mixer output.
inline void launch(const void* out, const float* mix, float* y, float* r, const float* write, const float* retain,
                   const float* read, const float* gain, float* x, const void* up, float* h, const void* down,
                   Gate* gate, unsigned* fault, hipStream_t s) {
    const int outs=out ? out_groups : 0;
    chain<<<outs+1+up_groups+down_groups,threads,0,s>>>(
        static_cast<const I*>(out),reinterpret_cast<const F*>(mix),outs,y,r,write,retain,read,gain,x,
        static_cast<const I*>(up),h,static_cast<const I*>(down),gate,fault);
    HIP_OK(hipGetLastError());
}
} // namespace monad
#undef NEMO_MONAD_REFRESH

// One per target MoE block; its stage stream serializes the launches.
struct Monad {
    monad::Gate* gate;
    unsigned* fault=nullptr; // coherent host word, written only by a broken wait
    size_t runs=0;
    explicit Monad(Layer& l): gate(reinterpret_cast<monad::Gate*>(l.alloc(sizeof(monad::Gate)/sizeof(float)))) {
        void* p=nullptr;
        HIP_OK(hipHostMalloc(&p,sizeof(unsigned),hipHostMallocPortable|hipHostMallocCoherent));
        fault=static_cast<unsigned*>(p);
        *fault=0;
    }
    Monad(const Monad&)=delete;
    Monad& operator=(const Monad&)=delete;
    ~Monad() { (void)hipHostFree(fault); }
    void assert_ready() const {
        if (*static_cast<const volatile unsigned*>(fault)) throw std::runtime_error(monad_expired);
    }
    // The routed row is folded into the next update, as after MoE::finish.
    void run(const GDP* gdp, const Residual& mixer, const Residual& ffn, const MoE& moe,
             float* r, float* x, float* y, hipStream_t s, hipEvent_t routed) {
        monad::launch(gdp?gdp->wo:nullptr,gdp?gdp->output:nullptr,y,r,mixer.write,mixer.retain,ffn.read,ffn.gain,x,
                      moe.shared_up,moe.shared_h,moe.shared_down,gate,fault,s);
        HIP_OK(hipStreamWaitEvent(s,routed,0));
        ++runs;
    }
};
