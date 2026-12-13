// Only included in the isolated HIP build of qsa_select_bench.cpp.
#include "cuda/qsa_select.cu" // original tail, dispatch and exact ts_part, including contraction policy
#include <string>

namespace {
using namespace strata::kernels;
constexpr int N = 256, W = 2051;
using Pair = _Float16 __attribute__((ext_vector_type(2)));
struct Metadata {
    unsigned norm, residual, unsafe;
    float2 head[N*4];
};
struct Cut { float error, floor, keep; };

// [pair][padded row]. Explicitly zero half subnormals BEFORE computing
// residuals, independent of DOT2's denorm mode. A bad input invalidates
// the whole batch; sanitize only the derived representation, not the oracle.
template<bool Query>
__global__ void pack(const float4* src, int rows, int pitch, Pair* dst, Metadata* meta) {
    __shared__ Pair tile[32][65];
    const int t = threadIdx.x, first = blockIdx.x * 32, lane = t & 31;
#pragma unroll
    for (int i=0; i<32; i+=8) {
        const int r = i + t/32, row = first+r;
        const float4 v = row < rows ? src[row*32 + lane] : float4{};
        const float x[4] = {v.x,v.y,v.z,v.w};
        float nn=0, ee=0;
        Pair p[2];
#pragma unroll
        for (int j=0; j<4; ++j) {
            float a = x[j];
            if ((__float_as_uint(a)&0x7fffffffu) > 0x477fe000u) {
                atomicExch(&meta->unsafe,1u);
                a=0;
            }
            const _Float16 h = fabsf(a)<0x1p-14f ? (_Float16)0 : (_Float16)a;
            p[j/2][j%2]=h;
            float e=a-(float)h;
            nn+=a*a; ee+=e*e;
        }
        tile[r][lane*2]=p[0]; tile[r][lane*2+1]=p[1];
#pragma unroll
        for (int d=16; d; d/=2) {
            nn+=__shfl_xor(nn,d,32); ee+=__shfl_xor(ee,d,32);
        }
        if (!lane) {
            const float n=sqrtf(nn), e=sqrtf(ee);
            if constexpr (Query) meta->head[row]={n,e};
            else {
                atomicMax(&meta->norm,__float_as_uint(n));
                atomicMax(&meta->residual,__float_as_uint(e));
            }
        }
    }
    __syncthreads();
#pragma unroll
    for(int i=0;i<64;i+=8) dst[(i+t/32)*pitch+first+lane]=tile[lane][i+t/32];
}

// 128 keys x 32 queries x 4 heads. Each thread accumulates 8x8; two
// four-head outputs per key, no cross-lane reductions or approximate ReLU.
__global__ void __launch_bounds__(256) screen(const Pair* __restrict__ key, int pitch,
                    const Pair* __restrict__ query, const int* steps, float* scores, int stride) {
    __shared__ __align__(16) Pair ks[8][132], qs[8][132];
    const int t=threadIdx.x, x=(t%16)*4, y=(t/16)*8;
    const int b0=blockIdx.x*128, q0=blockIdx.y*32;
    float a[8][8]={};
#pragma unroll 1
    for(int k=0;k<64;k+=8) {
#pragma unroll
        for(int i=0;i<8;i+=2) {
            int d=i+t/128, j=t%128;
            ks[d][j]=key[(k+d)*pitch+b0+j];
            qs[d][j]=query[(k+d)*4*N+4*q0+j];
        }
        __syncthreads();
#pragma unroll 4
        for(int d=0;d<8;d++) {
            Pair u[8],v[8];
#pragma unroll
            for(int i=0;i<8;i++) {
                u[i]=qs[d][y+i]; v[i]=ks[d][x+(i%4)+(i/4)*64];
            }
#pragma unroll
            for(int i=0;i<8;i++)
#pragma unroll
                for(int j=0;j<8;j++) a[i][j]=__builtin_amdgcn_fdot2(u[i],v[j],a[i][j],false);
        }
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<2;++i) {
        const int q=q0+y/4+i, nb=steps[q*kStepCount+kStepNBid];
#pragma unroll
        for(int j=0;j<8;j++) {
            float s=0;
#pragma unroll
            for(int h=0;h<4;h++) s+=fmaxf(a[i*4+h][j],0.f);
            int b=b0+x+(j%4)+(j/4)*64;
            if(b<nb) scores[q*stride+b]=s;
        }
    }
}

// 32 bins/exponent. Clamp both tails downward, including zero. The low
// edge T of the 513th-largest bin has >=2052 complete cells above or at T
// in coarse space. Reject only coarse < T-2E; if nonpositive keep all.
__global__ void threshold(const float* scores,int stride,const int* steps,const Metadata* m,Cut* cut) {
    constexpr int bins=1024, base=111*32;
    __shared__ int hist[4][bins];
    __shared__ int total[256];
    const int t=threadIdx.x, q=blockIdx.x, nb=steps[q*kStepCount+kStepNBid];
    for(int i=t;i<4*bins;i+=256) hist[i/bins][i%bins]=0;
    __syncthreads();
    for(int b=t;b<nb;b+=256) {
        int digit=int(__float_as_uint(scores[q*stride+b])>>18)-base;
        atomicAdd(&hist[t&3][min(bins-1,max(0,digit))],1);
    }
    __syncthreads();
    int sum=0;
    for(int i=t*4;i<t*4+4;i++) for(int j=0;j<4;j++) sum+=hist[j][i];
    total[t]=sum;
    __syncthreads();
    if(t) return;
    int need=(W+3)/4, i=255;
    while(i>=0 && need>total[i]) need-=total[i--];
    int b=4*i+3;
    for(;b>0;b--) {
        for(int j=0;j<4;j++) need-=hist[j][b];
        if(need<=0) break;
    }
    float edge=b>0 ? __uint_as_float((base+b)<<18) : 0.f;
    const float kn=__uint_as_float(m->norm), ke=__uint_as_float(m->residual);
    float qn=0, qe=0;
    for(int h=0;h<4;h++) {float2 v=m->head[4*q+h]; qn+=v.x; qe+=v.y;}
    // Cauchy: ||k-kh|| ||q|| + (||k||+||k-kh||) ||q-qh||.
    // FP32 RN gamma(256)<1.53e-5 covers either chain (even two adds per
    // DOT2, plus ReLU sum); allow 2e-4 on BOTH norm products. 1% inflation
    // covers norm tree, sqrt and endpoint rounding. Absolute floor covers
    // FP32 FTZ: 128 terms below sqrt(FLT_MIN) times max norm < 1e-10.
    float e=1.01f*(ke*qn+(kn+ke)*qe+2e-4f*(kn*qn+(kn+ke)*(qn+qe)))+1e-9f;
    cut[q]={e,edge,m->unsafe ? 0.f : fmaxf(0.f,edge-2.001f*e)};
}

// CTA-local candidate list. Only retained blocks fetch FP32 keys. Preserve
// ts_part and the 16,8,4,2,1 tree; list order does not affect output order.
constexpr int Chunk=1024;
__global__ void refine(const float4* pooled,const float4* query,const int* steps,
                       const Cut* cut,float* scores,int stride) {
    __shared__ int ids[Chunk], count;
    int t=threadIdx.x, q=blockIdx.y, b0=blockIdx.x*Chunk;
    const int nb=steps[q*kStepCount+kStepNBid];
    if(!t) count=0;
    __syncthreads();
    for(int b=b0+t;b<b0+Chunk && b<nb;b+=256) {
        if(scores[q*stride+b]>=cut[q].keep) ids[atomicAdd(&count,1)]=b;
        else scores[q*stride+b]=0.f;
    }
    __syncthreads();
    if(!count) return;
    int lane=t&31;
    float4 v[4];
#pragma unroll
    for(int h=0;h<4;h++) v[h]=query[q*128+h*32+lane];
    for(int i=t/32;i<count;i+=8) {
        int b=ids[i];
        float4 k=pooled[b*32+lane];
        float s=0;
#pragma unroll
        for(int h=0;h<4;h++) {
            float d=ts_part(k,v[h]);
#pragma unroll
            for(int j=16;j;j/=2) d+=__shfl_xor(d,j,32);
            s+=d>0.f?d:0.f;
        }
        if(!lane) scores[q*stride+b]=s;
    }
}

void require(bool ok,const char* why) {
    if(!ok) {std::fprintf(stderr,"FAIL: %s\n",why); std::exit(2);}
}
void check(hipError_t err) {require(err==hipSuccess,hipGetErrorString(err));}
template<class T> T* alloc(size_t n) {
    T* p=nullptr;
    check(hipMalloc(&p,n*sizeof(T)));
    return p;
}
template<class T> std::vector<T> download(T* p,size_t n) {
    std::vector<T> v(n);
    check(hipMemcpy(v.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));
    return v;
}
template<class T> std::vector<T> read(const std::string& path,size_t n) {
    std::vector<T> v(n);
    FILE* f=std::fopen(path.c_str(),"rb");
    require(f && fread(v.data(),sizeof(T),n,f)==n && fgetc(f)==EOF && !ferror(f),"frame length/read");
    require(!fclose(f),"frame close");
    return v;
}
struct Frame {
    std::vector<int> steps,ids;
    std::vector<float> q,k,dead;
    int active=0, end=0;
    bool invalid=false, all=false;
    explicit Frame(const std::string& name) {
        bool synth=name.starts_with(':');
        if(!synth) {
            steps=read<int>(name+"/steps.i32",N*4);
            ids=read<int>(name+"/ids.i32",N*W);
            q=read<float>(name+"/q_idx.f32",N*512);
            dead=read<float>(name+"/idx_dead.f32",128);
        } else {
            for(int i=0;i<N;i++) {
                int n=32771-N+i+1;
                steps.insert(steps.end(),{n-1,n,n/4,W});
            }
        }
        for(int i=0;i<N;i++) {
            auto st=&steps[i*4];
            require(st[0]>=W && st[0]<350000 && st[1]==st[0]+1 && st[2]==st[1]/4 &&
                    st[3]==W && (!i || st[0]==end),"step contract");
            end=st[1]; active=st[2]+1;
            if(!synth) for(int j=0;j<W;j++) {
                int cell=ids[i*W+j];
                require(cell>=0 && cell<end && (!j || cell>ids[i*W+j-1]),"captured ids");
            }
        }
        require(active>=4097 && active<=87501,"long scorer extent");
        if(!synth) {k=read<float>(name+"/pooled.f32",active*128); return;}
        q.resize(N*512); k.resize(active*128); dead.resize(128);
        std::mt19937 rng(7);
        std::normal_distribution<float> rand(0,1);
        for(auto* v:{&q,&k,&dead}) for(auto& x:*v) x=rand(rng);
        if(name==":ties" || name==":zero" || name==":near") {
            all=true;
            std::fill(q.begin(),q.end(),1.f);
            std::fill(k.begin(),k.end(),name==":zero" ? 0.f : 1.f);
            if(name==":near") for(auto& x:k) x+=1e-5f*rand(rng);
        } else if(name==":small") {
            for(auto& x:k) x*=1e-5f;
        } else if(name==":nan") {k[23]=NAN; invalid=all=true;}
        else if(name==":inf") {q[123]=-INFINITY; invalid=all=true;}
        else if(name==":range") {k[127]=65505; invalid=all=true;}
        else if(name==":tail") {dead[3]=NAN; dead[4]=INFINITY;}
        else require(name==":iid","synthetic name");
    }
};

// GPU event batches for uninterrupted chains; separate stage measurements
// are diagnostic only. Alternate order, warm both paths before measuring.
template<class F> float timed(int reps,F f) {
    hipEvent_t start,stop;
    check(hipEventCreate(&start)); check(hipEventCreate(&stop));
    check(hipEventRecord(start));
    for(int r=0;r<reps;r++) f();
    check(hipEventRecord(stop)); check(hipEventSynchronize(stop));
    float ms=0;
    check(hipEventElapsedTime(&ms,start,stop));
    check(hipEventDestroy(start)); check(hipEventDestroy(stop));
    return ms*1000/reps;
}
void run(const Frame& f,int stride,int reps,bool force) {
    require(stride>=f.active && stride<=100000,"score pitch");
    setenv("STRATA_GFX906_SCORES_LONG","1",1);
    setenv("STRATA_SCORES_THREAD","1",1);
    unsetenv("STRATA_TOPK_OLD"); unsetenv("STRATA_TOPK_REG_MIN_BLOCKS"); unsetenv("STRATA_TOPK_STREAM");
    require(scores_thread_arch()==3,"requires gfx906 wave64");
    int device=0, runtime=0;
    char pci[32]{};
    check(hipGetDevice(&device)); check(hipRuntimeGetVersion(&runtime));
    check(hipDeviceGetPCIBusId(pci,sizeof(pci),device));
    printf("device=%d pci=%s target=gfx906 runtime=%d scores_long=1 queries=%d start=%d\n",
           device,pci,runtime,N,f.steps[0]);
    const auto shape=qsa_real_shapes();
    const int pitch=(f.active-1+127)/128*128, size=stride*N;
    auto key=up(f.k), q=up(f.q), dead=up(f.dead);
    auto steps=up(f.steps), refids=alloc<int>(N*W), ids=alloc<int>(N*W);
    auto ref=alloc<float>(size), sc=alloc<float>(size);
    auto kh=alloc<Pair>(pitch*64), qh=alloc<Pair>(N*4*64);
    auto m=alloc<Metadata>(1);
    auto cut=alloc<Cut>(N);
    bool coop=false;
    auto select=[&](float* s,int* out) {
        coop=qsa_block_topk_prefill_cooperative(s,steps,N,stride,W,shape,out,nullptr,f.active,true,true);
        if(!coop && force) block_topk_wide_scan_kernel<false,false><<<N,TK_T>>>(s,steps,stride,W,out);
        else if(!coop) qsa_block_topk(s,steps,N,stride,W,shape,out,nullptr,f.active);
    };
    auto exact=[&]{qsa_block_scores(key,dead,q,steps,N,stride,shape,ref,nullptr,f.active);};
    auto packing=[&]{
        check(hipMemsetAsync(m,0,offsetof(Metadata,head)));
        pack<false><<<pitch/32,256>>>((float4*)key,f.active-1,pitch,kh,m);
        pack<true><<<4*N/32,256>>>((float4*)q,4*N,4*N,qh,m);
    };
    auto coarse=[&]{screen<<<dim3(pitch/128,N/32),256>>>(kh,pitch,qh,steps,sc,stride);};
    auto bound=[&]{threshold<<<N,256>>>(sc,stride,steps,m,cut);};
    auto rescore=[&]{
        refine<<<dim3((f.active-2+Chunk)/Chunk,N),256>>>((float4*)key,(float4*)q,steps,cut,sc,stride);
    };
    auto tail=[&]{block_scores_tail_kernel<<<N,32>>>(dead,q,steps,stride,sc);};
    auto finish=[&]{rescore(); tail();};
    auto baseline=[&]{exact(); select(ref,refids);};
    auto candidate=[&]{packing(); coarse(); bound(); finish(); select(sc,ids);};
    check(hipMemset(ref,0xa5,size*4)); check(hipMemset(sc,0xa5,size*4));
    check(hipMemset(ids,0xff,N*W*4)); check(hipMemset(refids,0xff,N*W*4));
    baseline(); packing(); coarse(); bound();
    check(hipGetLastError());
    auto approx=download(sc,size);
    auto bounds=download(cut,N);
    bool unsafe=download(m,1)[0].unsafe;
    finish(); select(sc,ids);
    auto a=download(ref,size), b=download(sc,size);
    auto want=download(refids,N*W), got=download(ids,N*W);
    require(f.ids.empty() || f.ids==want,"capture/oracle cells");
    require(want==got,"screen/oracle cells");
    require(!f.invalid || unsafe,"unsafe pack not detected");
    int pairs=0,kept=0,full=0;
    double max_ratio=0;
    unsigned long long hash=14695981039346656037ull;
    for(int i=0;i<N;i++) {
        int nb=f.steps[i*4+2], count=0;
        const auto c=bounds[i];
        require(std::isfinite(c.error) && c.error>0 && std::isfinite(c.keep),"bound");
        for(int j=0;j<W;j++) {
            int id=got[i*W+j];
            require(id>=0 && id<f.steps[i*4+1] && (!j || id>got[i*W+j-1]),"cell order");
            require(id/4==nb || approx[i*stride+id/4]>=c.keep,"rejected winner");
            hash=(hash^unsigned(id))*1099511628211ull;
        }
        for(int j=0;j<stride;j++) {
            int p=i*stride+j;
            if(j>nb) {
                unsigned bits; memcpy(&bits,&b[p],4);
                require(bits==0xa5a5a5a5u && !memcmp(&a[p],&b[p],4),"pitch guard");
                continue;
            }
            if(j<nb) {
                require(std::isfinite(approx[p]),"coarse nonfinite");
                if(!unsafe) {
                    double ratio=std::abs(double(a[p])-approx[p])/c.error;
                    require(ratio<=1.,"interval violation");
                    max_ratio=std::max(max_ratio,ratio);
                }
                if(approx[p]<c.keep) {
                    require(!unsafe && b[p]==0 && double(a[p])<double(c.floor)-c.error,"unsafe rejection");
                    continue;
                }
                count++;
            }
            require(!memcmp(&a[p],&b[p],4),"retained/tail score bits");
        }
        full+=count==nb; kept+=count; pairs+=nb;
    }
    require(!(unsafe || f.all) || kept==pairs,"expected full refinement");
    printf("end=%d active=%d pitch=%d packed_pitch=%d scratch_bytes=%zu selector=%s unsafe=%d full_rows=%d kept=%d pairs=%d max_error_ratio=%.6g digest=%016llx\n",
           f.end,f.active,stride,pitch,(pitch+4*N)*64*sizeof(Pair)+sizeof(Metadata)+N*sizeof(Cut),
           coop?"coop":force?"coop-lab":"stock",unsafe,full,kept,pairs,max_ratio,hash);
    for(int i=0;i<2;i++) {baseline(); candidate();}
    check(hipDeviceSynchronize());
    for(int i=0;i<4;i++) {
        float base,test;
        if(i%2) {test=timed(reps,candidate); base=timed(reps,baseline);}
        else {base=timed(reps,baseline); test=timed(reps,candidate);}
        printf("round=%d reps=%d baseline_us=%.3f dot2_us=%.3f\n",i,reps,base,test);
    }
    require(download(ids,N*W)==got && download(refids,N*W)==want,"repeat cells");
    auto repeat=download(sc,size);
    require(!memcmp(b.data(),repeat.data(),size*4),"repeat scores");
    auto limits=download(cut,N);
    require(!memcmp(limits.data(),bounds.data(),N*sizeof(Cut)),"repeat cuts");
    // Separate event pass: retain the true predecessor of every stage.
    hipEvent_t mark[9];
    float us[8]={};
    for(auto& e:mark) check(hipEventCreate(&e));
    for(int rep=0;rep<reps;rep++) {
        check(hipEventRecord(mark[0]));
        exact(); check(hipEventRecord(mark[1]));
        select(ref,refids); check(hipEventRecord(mark[2]));
        packing(); check(hipEventRecord(mark[3]));
        coarse(); check(hipEventRecord(mark[4]));
        bound(); check(hipEventRecord(mark[5]));
        rescore(); check(hipEventRecord(mark[6]));
        tail();
        check(hipEventRecord(mark[7]));
        select(sc,ids); check(hipEventRecord(mark[8]));
        check(hipEventSynchronize(mark[8]));
        for(int j=0;j<8;j++) {
            float ms=0;
            check(hipEventElapsedTime(&ms,mark[j],mark[j+1]));
            us[j]+=ms*1000/reps;
        }
    }
    for(auto& e:mark) check(hipEventDestroy(e));
    check(hipGetLastError());
    printf("exact_tail_us=%.3f select_us=%.3f pack_meta_us=%.3f screen_us=%.3f threshold_us=%.3f "
           "refine_us=%.3f tail_us=%.3f final_select_us=%.3f PASS\n",
           us[0],us[1],us[2],us[3],us[4],us[5],us[6],us[7]);
}
} // namespace
int main(int argc,char** argv) {
    require(argc>=2 && argc<=5,"dot2 FRAME|:iid|:ties|:zero|:near|:small|:nan|:inf|:range|:tail [reps|--check] [pitch|0=active] [coop]");
    Frame f(argv[1]);
    if(argc>2 && !strcmp(argv[2],"--check")) {
        printf("host_only end=%d active=%d queries=%d captured=%d\n",f.end,f.active,N,!f.ids.empty());
        return 0;
    }
    int reps=argc>2?atoi(argv[2]):5, pitch=argc>3?atoi(argv[3]):87502;
    require(reps>0 && reps<=1000 && (argc<5 || !strcmp(argv[4],"coop")),"arguments");
    run(f,pitch?pitch:f.active,reps,argc==5);
}
