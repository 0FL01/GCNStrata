#pragma once
// Included inside nemo after moe_detail. Lab-only D13 numerical target: the
// routed expansion (moe_up_proj, 768 -> 3072) of the MoE blocks in 16..30 uses
// the original BF16 weights, stored as FP16 with one power-of-two scale per row.
//
//   NEMO_D13_FP16=<path>       sidecar; absent = unchanged Q8 arithmetic
//   NEMO_D13_KERNEL=dot2|fma   FP16 activations (default) | FP32 activations
//   NEMO_D13_AUDIT=1           price both kernels and Q8 on the live inputs
//
// Arithmetic, identical for every n, prefill, decode and replay:
// - x' = x * 2^E, E fixed per block at load (see input_exponent). dot2 rounds
//   x' once to FP16, fma keeps FP32. W' = W * 2^s is exact.
// - 32 lanes per row. Lane L folds inputs [8c, 8c+8) for c = L, L+32, L+64 in
//   ascending order into one FP32 accumulator, two (dot2) or one (fma) product
//   per operation. Then the q8i xor butterfly 16, 8, 4, 2, 1.
// - y = sum * 2^-(s+E), an exact FP32 scale outside of the subnormal range.
namespace d13 {
using moe_detail::Words;
using moe_detail::embed;
using moe_detail::latent;

struct Options { const char* path=nullptr; bool dot2=true, audit=false; };
const Options& options() {
    static const Options value=[] {
        Options o;
        o.path=std::getenv("NEMO_D13_FP16");
        const char *kernel=std::getenv("NEMO_D13_KERNEL"), *audit=std::getenv("NEMO_D13_AUDIT");
        if (!o.path && (kernel || audit)) throw std::runtime_error("NEMO_D13_* requires NEMO_D13_FP16");
        const std::string_view k=kernel?kernel:"dot2", a=audit?audit:"0";
        if ((k!="dot2" && k!="fma") || (a!="0" && a!="1")) throw std::runtime_error("invalid NEMO_D13_KERNEL or NEMO_D13_AUDIT");
        o.dot2=k=="dot2";
        o.audit=a=="1";
        return o;
    }();
    return value;
}

// The complete target set, derived from the graph rather than from the file.
constexpr std::array<int,12> blocks=[] {
    std::array<int,12> v{};
    size_t n=0;
    for (int i=16; i<=30; ++i) if (architecture::graph.blocks[i].moe) v[n++]=i;
    if (n!=v.size()) throw "D13 block census";
    return v;
}();
bool replaces(int block) {
    return options().path && std::find(blocks.begin(),blocks.end(),block)!=blocks.end();
}

// Exact file image, little endian, no padding.
struct Record { uint32_t block; int32_t exponent[embed]; uint16_t bits[embed][latent]; };
struct File { char magic[8]; Record record[blocks.size()]; };
static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
static_assert(sizeof(Record)==4+4*size_t(embed)+2*size_t(embed)*latent && sizeof(File)==56770616);

std::string sha256(const char* p, size_t n) {
    struct FD { int fd; ~FD() { if (fd>=0) ::close(fd); } };
    sockaddr_alg addr{AF_ALG,"hash",0,0,"sha256"};
    FD alg{::socket(AF_ALG,SOCK_SEQPACKET|SOCK_CLOEXEC,0)};
    if (alg.fd<0 || ::bind(alg.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr)))
        throw std::runtime_error("D13 identity requires AF_ALG sha256");
    FD op{::accept4(alg.fd,nullptr,nullptr,SOCK_CLOEXEC)};
    while (n) {
        const size_t k=std::min(n,size_t(1)<<20);
        if (::send(op.fd,p,k,MSG_MORE)!=ssize_t(k)) throw std::runtime_error("D13 sha256 update failed");
        p+=k; n-=k;
    }
    unsigned char digest[32];
    if (::read(op.fd,digest,sizeof(digest))!=sizeof(digest)) throw std::runtime_error("D13 sha256 failed");
    std::string hex;
    for (unsigned char c:digest) { hex+="0123456789abcdef"[c>>4]; hex+="0123456789abcdef"[c&15]; }
    return hex;
}

struct Sidecar {
    struct Unmap { void operator()(const File* p) const { ::munmap(const_cast<File*>(p),sizeof(File)); } };
    std::unique_ptr<const File,Unmap> file;
    std::array<int,blocks.size()> subnormal{};
    std::vector<float> value=std::vector<float>(65536); // FP16 bits -> FP32
    std::string sha;
    explicit Sidecar(const char* path) {
        const int fd=path ? ::open(path,O_RDONLY|O_CLOEXEC) : -1;
        struct stat st{};
        const bool sized=fd>=0 && !::fstat(fd,&st) && S_ISREG(st.st_mode) && st.st_size==off_t(sizeof(File));
        void* p=sized ? ::mmap(nullptr,sizeof(File),PROT_READ,MAP_PRIVATE|MAP_POPULATE,fd,0) : MAP_FAILED;
        if (fd>=0) ::close(fd);
        if (!sized) throw std::runtime_error("D13: expected a regular sidecar of 56770616 bytes");
        if (p==MAP_FAILED) throw std::runtime_error("D13: mmap failed");
        file.reset(static_cast<const File*>(p));
        if (std::memcmp(file->magic,"D13FP16",8)) throw std::runtime_error("D13: wrong magic");
        for (size_t i=0; i<blocks.size(); ++i) validate(i);
        for (int h=0; h<65536; ++h) {
            const int e=(h>>10)&31, m=h&1023;
            const float v=std::ldexp(float(e?m|1024:m),(e?e:1)-25);
            value[h]=h&0x8000 ? -v : v;
        }
        sha=sha256(reinterpret_cast<const char*>(file.get()),sizeof(File));
    }
    // A scaled BF16 number has at most eight significant bits in FP16 as
    // well. This rejects requantized, shifted, byte-swapped and nonfinite data.
    void validate(size_t i) {
        const auto& r=file->record[i];
        const auto where=" in record "+std::to_string(i)+" (block "+std::to_string(blocks[i])+")";
        if (r.block!=uint32_t(blocks[i])) throw std::runtime_error("D13: wrong block"+where);
        for (int s:r.exponent) if (s<-96 || s>96) throw std::runtime_error("D13: row exponent out of range"+where);
        unsigned wrong=0;
        int tiny=0;
        for (const auto& row:r.bits) for (const unsigned h:row) {
            const unsigned e=(h>>10)&31u, m=h&1023u, v=e?m|1024u:m, low=v&(~v+1u);
            wrong|=unsigned(e==31u) | unsigned(v>255u*low);
            tiny+=!e && m;
        }
        if (wrong) throw std::runtime_error("D13: weights are not finite scaled BF16"+where);
        subnormal[i]=tiny;
    }
    size_t index(int block) const {
        return size_t(std::find(blocks.begin(),blocks.end(),block)-blocks.begin());
    }
    // The GGUF holds the same matrix in Q8_0. A 32-value block quantized to
    // max/127 is within sqrt(32)/254 = 2.3% of its norm, plus the rounding of
    // its FP16 scale. Any wrong row, block or transpose is ~140% away.
    double q8_distance(const void* raw, const Record& r) const {
        const auto* q=static_cast<const unsigned char*>(raw);
        double error=0, total=0;
        for (int row=0; row<embed; ++row) {
            const double unit=std::ldexp(1.,-r.exponent[row]);
            double e=0, t=0;
            for (int b=0; b<latent; b+=32, q+=34) {
                uint16_t d;
                std::memcpy(&d,q,sizeof d);
                for (int j=0; j<32; ++j) {
                    const double w=value[r.bits[row][b+j]]*unit;
                    const double diff=w-double(value[d])*static_cast<signed char>(q[2+j]);
                    e+=diff*diff; t+=w*w;
                }
            }
            if (!(std::sqrt(e)<=.05*std::sqrt(t)+std::sqrt(double(latent))*std::ldexp(1.,7-25)))
                throw std::runtime_error("D13: sidecar row "+std::to_string(row)+" of block "+std::to_string(r.block)+" is not the GGUF matrix");
            error+=e; total+=t;
        }
        return std::sqrt(error/total);
    }
};
const Sidecar& sidecar() { static const Sidecar value(options().path); return value; }
// Separates D digests and snapshots of this target. Empty when disabled.
std::string recipe() {
    return options().path ? std::string("d13fp16:")+(options().dot2?"dot2:":"fma:")+sidecar().sha : std::string();
}

// The input is always mix_norm's v / rms(v) * gain, so |x_i| <= sqrt(768) *
// |gain_i|. Place this bound in (2^14, 2^15): the FP16 cast cannot overflow and
// loses relative precision only below ~2^-29 of the bound. No per-token scale.
int input_exponent(const float* gain) {
    double top=0;
    for (int i=0; i<latent; ++i) {
        if (!std::isfinite(gain[i])) throw std::runtime_error("D13: nonfinite moe_up_norm");
        top=std::max(top,std::fabs(double(gain[i])));
    }
    int k=0;
    (void)std::frexp(1.01*std::sqrt(double(latent))*top,&k);
    if (!(top>0) || k<-30 || k>45) throw std::runtime_error("D13: moe_up_norm range");
    return 15-k;
}
std::vector<float> row_scales(const int32_t* exponent, int input) {
    std::vector<float> v(embed);
    for (int i=0; i<embed; ++i) {
        const int e=exponent[i]+input;
        if (e<-126 || e>126) throw std::runtime_error("D13: output scale range");
        v[i]=std::ldexp(1.f,-e);
    }
    return v;
}

constexpr int cells=latent/8, lanes=32, steps=cells/lanes, row_pair=2, threads=512;
static_assert(cells==steps*lanes && embed%(threads/lanes*row_pair)==0);

__device__ __forceinline__ __half2 halves(unsigned v) {
    __half2 h;
    __builtin_memcpy(&h,&v,sizeof h);
    return h;
}
// V_DOT2_F32_F16: two exact FP16 products per FP32 accumulation.
struct Dot2 {
    using Cell=Words;
    static constexpr int tokens=8;
    __device__ __forceinline__ static unsigned pair(float a, float b) {
        const __half2 h=__floats2half2_rn(a,b);
        unsigned v;
        __builtin_memcpy(&v,&h,sizeof v);
        return v;
    }
    __device__ __forceinline__ static Cell cell(q8i::F a, q8i::F b) {
        return Cell{pair(a[0],a[1]),pair(a[2],a[3]),pair(b[0],b[1]),pair(b[2],b[3])};
    }
    __device__ __forceinline__ static float add(Words w, Cell x, float acc) {
#pragma unroll
        for (int k=0; k<4; ++k) acc=__builtin_amdgcn_fdot2(halves(w[k]),halves(x[k]),acc,false);
        return acc;
    }
};
// High-fidelity control: unrounded FP32 activations, one FMA per product.
struct Fma {
    struct Cell { q8i::F lo, hi; };
    static constexpr int tokens=8;
    __device__ __forceinline__ static Cell cell(q8i::F a, q8i::F b) { return Cell{a,b}; }
    __device__ __forceinline__ static float add(Words w, Cell x, float acc) {
#pragma unroll
        for (int k=0; k<4; ++k) {
            const float2 v=__half22float2(halves(w[k]));
            const q8i::F a=k<2?x.lo:x.hi;
            acc=fmaf(v.x,a[2*(k&1)],acc);
            acc=fmaf(v.y,a[2*(k&1)+1],acc);
        }
        return acc;
    }
};

// Weight-stationary: a lane holds its 2 rows x 3 cells and streams Tokens
// inputs from LDS (12/24 KiB per full tile). Issue the input load first so that its
// encoding overlaps the weight latency.
template<class Arm, int Tokens>
__global__ void __launch_bounds__(threads)
project(const Words* __restrict__ weights, const float* __restrict__ scales, const q8i::F* __restrict__ x,
        float* __restrict__ y, float gain, int n) {
    using Cell=typename Arm::Cell;
    constexpr int outputs=row_pair*Tokens, share=lanes/outputs, loads=(Tokens*cells+threads-1)/threads;
    static_assert(outputs<=lanes && lanes%outputs==0);
    __shared__ Cell input[Tokens][cells];
    const int t=threadIdx.x, lane=t%lanes, first=blockIdx.y*Tokens;
    const int row=(blockIdx.x*(threads/lanes)+t/lanes)*row_pair;
    q8i::F lo[loads], hi[loads];
#pragma unroll
    for (int i=0; i<loads; ++i) {
        const int k=t+i*threads;
        if (k<Tokens*cells) {
            // Duplicate a live token for discarded tail outputs only.
            const int token=first+k/cells, at=2*((token<n?token:first)*cells+k%cells);
            lo[i]=x[at];
            hi[i]=x[at+1];
        }
    }
    Words w[row_pair][steps];
#pragma unroll
    for (int r=0; r<row_pair; ++r)
#pragma unroll
        for (int j=0; j<steps; ++j) w[r][j]=weights[(row+r)*cells+j*lanes+lane];
    // Reduce-scatter leaves one output per `share` lanes, always this one.
    const int slot=lane/share, out=row+slot%row_pair, token=first+slot/row_pair;
    const float scale=scales[out];
#pragma unroll
    for (int i=0; i<loads; ++i) {
        const int k=t+i*threads;
        if (k<Tokens*cells) input[k/cells][k%cells]=Arm::cell(lo[i]*gain,hi[i]*gain);
    }
    __syncthreads();
    float acc[outputs]={};
#pragma unroll
    for (int i=0; i<Tokens; ++i) {
#pragma unroll
        for (int j=0; j<steps; ++j) {
            const Cell v=input[i][j*lanes+lane];
#pragma unroll
            for (int r=0; r<row_pair; ++r) acc[i*row_pair+r]=Arm::add(w[r][j],v,acc[i*row_pair+r]);
        }
        // Keep one token of LDS reads live, not all of them.
        if constexpr (Tokens>1) __builtin_amdgcn_sched_barrier(0);
    }
    const float z=q8i::scatter<lanes,outputs>(acc,lane);
    if (lane%share==0 && token<n) y[token*embed+out]=z*scale;
}

// One matrix on one device; also the entire surface used by the probe.
struct Plane {
    const Words* weights=nullptr;
    const float* scales=nullptr;
    float gain=1.f;
    static bool small(int n) { return n<4; }
    template<class Arm, int Tokens>
    void tiled(const float* x, float* y, int n, hipStream_t s) const {
        project<Arm,Tokens><<<dim3(embed/(threads/lanes*row_pair),(n+Tokens-1)/Tokens),threads,0,s>>>(
            weights,scales,reinterpret_cast<const q8i::F*>(x),y,gain,n);
        HIP_OK(hipGetLastError());
    }
    // Tile shape never changes a bit of the result.
    void run(bool dot2, const float* x, float* y, int n, hipStream_t s, bool single) const {
        if (dot2 && single) tiled<Dot2,1>(x,y,n,s);
        else if (dot2) tiled<Dot2,Dot2::tokens>(x,y,n,s);
        else if (single) tiled<Fma,1>(x,y,n,s);
        else tiled<Fma,Fma::tokens>(x,y,n,s);
    }
};

// FP64 on the exact weights and unrounded FP32 inputs. Every product is exact.
__global__ void reference(const Words* weights, const float* scales, const float* x, double* y, float gain) {
    const int row=blockIdx.x*blockDim.x+threadIdx.x;
    const float* v=x+blockIdx.y*latent;
    double acc=0;
    for (int c=0; c<cells; ++c) {
        const Words w=weights[row*cells+c];
#pragma unroll
        for (int k=0; k<4; ++k) {
            const float2 h=__half22float2(halves(w[k]));
            acc+=double(h.x)*double(v[8*c+2*k]);
            acc+=double(h.y)*double(v[8*c+2*k+1]);
        }
    }
    y[blockIdx.y*embed+row]=acc*double(scales[row])*double(gain);
}
// Same for the GGUF weights in q8i layout: isolates weight from activation loss.
__global__ void reference_q8(const q8i::I* w, const float* x, double* y) {
    constexpr int K=latent/32, S=embed*K;
    const int row=blockIdx.x*blockDim.x+threadIdx.x;
    const float* v=x+blockIdx.y*latent;
    double acc=0;
    for (int k=0; k<K; ++k) {
        const int j=row*K+k;
        const q8i::I code[2]={w[j],w[S+j]};
        const double d=__half2float(reinterpret_cast<const __half*>(w+2*S)[j]);
#pragma unroll
        for (int b=0; b<32; ++b) {
            const int q=int(unsigned(code[b/16][(b%16)/4])<<(24-8*(b%4)))>>24;
            acc+=double(q)*d*double(v[32*k+b]);
        }
    }
    y[blockIdx.y*embed+row]=acc;
}

// Synchronous lab diagnostic. Reads the live input and output, never writes them.
struct Audit {
    static constexpr int slice=16;
    static constexpr size_t span=size_t(slice)*embed;
    struct Stats {
        uint64_t tokens=0, replay=0, range=0;
        double power=0, error[4]={}, worst=0; // dot2, fma, Q8 W8A8, Q8 weights alone
        float peak=0;
    } stats;
    const void* q8;
    float* arms;    // replay, alternative kernel, Q8
    double* truth;
    std::vector<float> input=std::vector<float>(size_t(slice)*latent), used=std::vector<float>(span), got=std::vector<float>(3*span);
    std::vector<double> exact=std::vector<double>(2*span);
    explicit Audit(Layer& l) : q8(l.get("moe_up_proj.weight")), arms(l.alloc(3*span)),
                               truth(static_cast<double*>(l.reserve(2*span*sizeof(double)))) {}
    void measure(const Plane& plane, bool dot2, const float* x, const float* y, int n, hipStream_t s) {
        for (int at=0; at<n; at+=slice) {
            const int m=std::min(slice,n-at);
            const float *in=x+size_t(at)*latent, *out=y+size_t(at)*embed;
            // Replay prefill tiles as decode rows and vice versa.
            plane.run(dot2,in,arms,m,s,!Plane::small(n));
            plane.run(!dot2,in,arms+span,m,s,Plane::small(m));
            q8_batch(q8,in,arms+2*span,latent,embed,m,s);
            reference<<<dim3(embed/256,m),256,0,s>>>(plane.weights,plane.scales,in,truth,plane.gain);
            reference_q8<<<dim3(embed/256,m),256,0,s>>>(static_cast<const q8i::I*>(q8),in,truth+span);
            HIP_OK(hipGetLastError());
            HIP_OK(hipStreamSynchronize(s));
            HIP_OK(hipMemcpy(input.data(),in,size_t(m)*latent*sizeof(float),hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(used.data(),out,size_t(m)*embed*sizeof(float),hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(got.data(),arms,got.size()*sizeof(float),hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(exact.data(),truth,exact.size()*sizeof(double),hipMemcpyDeviceToHost));
            for (int t=0; t<m; ++t) tally(t,dot2,plane.gain);
        }
    }
    void tally(int t, bool dot2, float gain) {
        double power=0, top=0;
        for (size_t i=size_t(t)*embed; i<size_t(t+1)*embed; ++i) {
            const double v=exact[i], live=used[i]-v, other=got[span+i]-v, q=got[2*span+i]-v, w=exact[span+i]-v;
            power+=v*v;
            stats.error[dot2?0:1]+=live*live;
            stats.error[dot2?1:0]+=other*other;
            stats.error[2]+=q*q;
            stats.error[3]+=w*w;
            if (!(std::fabs(live)<=top)) top=std::fabs(live);
            stats.replay+=std::memcmp(&used[i],&got[i],sizeof(float))!=0;
        }
        const double relative=power>0 ? top/std::sqrt(power/embed) : top;
        if (!(relative<=stats.worst)) stats.worst=relative;
        stats.power+=power;
        ++stats.tokens;
        for (int c=0; c<latent; ++c) {
            const float a=std::fabs(input[size_t(t)*latent+c]*gain);
            if (!(a<=stats.peak)) stats.peak=a;
            stats.range+=!(a<=65504.f);
        }
    }
};

struct Expand {
    const int block;
    const bool dot2=options().dot2;
    Plane plane;
    std::unique_ptr<Audit> audit;
    uint64_t single=0, batch=0; // calls on the live path, warm-up included
    Expand(Layer& l, int index) : block(index) {
        const auto& file=sidecar();
        const size_t i=file.index(block);
        const auto& r=file.file->record[i];
        const double distance=file.q8_distance(l.model.data(l.prefix+"moe_up_proj.weight"),r);
        const int e=input_exponent(static_cast<const float*>(l.model.data(l.prefix+"moe_up_norm.weight")));
        const auto factor=row_scales(r.exponent,e);
        void *w=l.reserve(sizeof(r.bits)), *p=l.reserve(factor.size()*sizeof(float));
        HIP_OK(hipMemcpy(w,r.bits,sizeof(r.bits),hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(p,factor.data(),factor.size()*sizeof(float),hipMemcpyHostToDevice));
        plane={static_cast<const Words*>(w),static_cast<const float*>(p),std::ldexp(1.f,e)};
        if (options().audit) audit=std::make_unique<Audit>(l);
        const auto rows=std::minmax_element(r.exponent,r.exponent+embed);
        std::ostringstream o;
        o<<"d13 block="<<block<<" kernel="<<(dot2?"dot2":"fma")<<" input_exp="<<e<<" row_exp=["<<*rows.first<<','<<*rows.second
         <<"] subnormal="<<file.subnormal[i]<<" q8_distance="<<distance<<" sha256="<<file.sha<<'\n';
        std::cerr<<o.str();
    }
    void run(const float* x, float* y, int n, hipStream_t s) {
        ++(n==1 ? single : batch);
        plane.run(dot2,x,y,n,s,Plane::small(n));
        if (audit) audit->measure(plane,dot2,x,y,n,s);
    }
    // Relative RMS errors against FP64. Stays below the client's 128 bytes.
    std::string report() const {
        char line[160];
        if (!audit) std::snprintf(line,sizeof line,"D13 %d single=%llu batch=%llu audit=0",block,
                                  (unsigned long long)single,(unsigned long long)batch);
        else {
            const auto& a=audit->stats;
            // NaN must show, so test for exact zero (no samples yet).
            auto rel=[&](int k){return a.power==0 ? 0. : std::sqrt(a.error[k]/a.power);};
            std::snprintf(line,sizeof line,"D13 %d tok=%llu dot2=%.2e fma=%.2e q8=%.2e w8=%.2e worst=%.2e replay=%llu range=%llu peak=%.2e",
                          block,(unsigned long long)a.tokens,rel(0),rel(1),rel(2),rel(3),a.worst,
                          (unsigned long long)a.replay,(unsigned long long)a.range,a.peak);
        }
        return line;
    }
};
} // namespace d13
