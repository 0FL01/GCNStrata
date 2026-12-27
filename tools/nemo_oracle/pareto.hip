// D17 lab, not linked to inference. Compare the projected dimensions used on
// the current prefill critical path; input encoding is charged in every arm.
#include "../../src/nemo/memory.hpp"

namespace nemo::precision {
// Full tiles: keep only one live weight panel and overlap a single activation
// read per lane. Unlike 8a12ea0f, do not double the weight VGPRs. The lone
// barrier publishes the next activation panel and retires the previous reader.
// Halves own different tokens but identical sets of output rows.
template<int R, int T, int W, bool Ahead>
__global__ void __launch_bounds__(64 * W)
stripe(const Words* __restrict__ weights, const float* __restrict__ scales,
       const Words* __restrict__ act, const float* __restrict__ inv_x,
       float* __restrict__ y, int cells, int out) {
    static_assert(R*T == 32 && W*2 == T);
    __shared__ Words xx[Ahead ? 2 : 1][32*T];
    const int id=threadIdx.x, l=id%32;
    const int base=32*blockIdx.x+(id/32)*R, first=blockIdx.y*T;
    const Words* w=weights+base*cells+l;
    const Words* x=act+(first+id/32)*cells+l;
    float a[16]={}, b[16]={};
    Words pending{};
    if constexpr(Ahead) pending=*x;
#pragma unroll 1
    for(int k=0;k<cells;k+=32){
        Words* panel=xx[Ahead ? (k>>5)&1 : 0];
        Words u[R];
#pragma unroll
        for(int r=0;r<R;++r) u[r]=w[k+r*cells];
        panel[id]=Ahead ? pending : x[k];
        __syncthreads();
        if constexpr(Ahead) if(k+32<cells) pending=x[k+32];
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for(int t=0;t<T;++t){
            Words v=panel[t*32+l];
#pragma unroll
            for(int r=0;r<R;++r){
                const int i=(t*R+r)%16;
                if(t<T/2) a[i]=dot_cell(u[r],v,a[i]);
                else b[i]=dot_cell(u[r],v,b[i]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr(!Ahead) __syncthreads();
    }
    // First XOR 16 exchanges opposite halves, leaving 16 accumulators per
    // lane. Single contiguous scatter instead of two masked output writes.
#pragma unroll
    for(int i=0;i<16;++i){
        const bool hi=l&16;
        const float other=hi ? a[i] : b[i];
        a[i]=(hi ? b[i] : a[i])+__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(other),(16<<10)|31));
    }
    float z=q8i::scatter<16,16>(a,l);
    int dst=base+l%R, tok=first+l/R;
    y[tok*out+dst]=(z*scales[dst])*inv_x[tok];
}
}

namespace {
using namespace nemo;
using namespace nemo::precision;
constexpr int N=256;
template<typename T> T* allocate(int n){
    T* p=nullptr;
    HIP_OK(hipMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));
    return p;
}

void measure(int in,int out,int n,hipStream_t s){
    constexpr int copies=8;
    std::mt19937 rng(in+out);
    std::vector<float> x(in*n);
    std::vector<uint16_t> w(in*out*copies);
    for(auto& f:x) f=float(int(rng()%65535)-32767)/8192;
    for(auto& h:w) h=(rng()&0x8000)|((116+rng()%10)<<7)|(rng()&127);
    auto conv=convert_bf16(w.data(),w.size()*sizeof(uint16_t),in,out*copies,"oracle");
    auto dx=allocate<float>(x.size()),dy=allocate<float>(n*out),scale=allocate<float>(out*copies);
    auto dw=allocate<uint16_t>(w.size());
    auto dq=allocate<unsigned char>(size_t(in)*out*copies/32*34);
    HIP_OK(hipMemset(dq,0x33,size_t(in)*out*copies/32*34));
    HIP_OK(hipMemcpy(dw,conv.fp16.data(),w.size()*2,hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(scale,conv.inv_scales.data(),out*copies*4,hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dx,x.data(),x.size()*4,hipMemcpyHostToDevice));
    auto launch=[&](int variant,int bank){
        Matrix m{reinterpret_cast<const Words*>(dw+bank*out*in),scale+bank*out};
        if(variant==0) return precision::project(m,dx,dy,in,out,n,s);
        if(variant==1) return q8i::project(dq+size_t(bank)*in*out/32*34,dx,dy,in,out,n,s);
        const auto e=encode(dx,in,n,s);
        switch(variant){
        case 2: return launch_batch<2,16,4>(m,e,dy,out,s);
        case 3: return launch_batch<4,8,4>(m,e,dy,out,s);
        case 4: stripe<2,16,8,false><<<dim3(out/32,n/16),512,0,s>>>(m.weights,m.scales,e.act,e.inv_x,dy,e.cells,out);break;
        case 5: stripe<2,16,8,true><<<dim3(out/32,n/16),512,0,s>>>(m.weights,m.scales,e.act,e.inv_x,dy,e.cells,out);break;
        case 6: stripe<4,8,4,true><<<dim3(out/32,n/8),256,0,s>>>(m.weights,m.scales,e.act,e.inv_x,dy,e.cells,out);break;
        }
    };
    constexpr int variants=7;
    for(int c=0;c<copies;++c){
        std::vector<float> ref(out*n),values(out*n);
        for(int v=0;v<variants;++v){
            HIP_OK(hipMemsetAsync(dy,0xff,out*n*4,s));launch(v,c);
            HIP_OK(hipGetLastError());HIP_OK(hipStreamSynchronize(s));
            HIP_OK(hipMemcpy(values.data(),dy,n*out*4,hipMemcpyDeviceToHost));
            if(!v){
                for(float x:values) if(!std::isfinite(x)) throw std::runtime_error("invalid reference");
                ref=values;
            } else if(v!=1 && std::memcmp(ref.data(),values.data(),out*n*4)) {
                throw std::runtime_error("diverged: "+std::to_string(v));
            }
        }
    }
    hipEvent_t start,stop;HIP_OK(hipEventCreate(&start));HIP_OK(hipEventCreate(&stop));
    constexpr int rounds=variants*2;
    float samples[variants][rounds];
    for(int r=-1;r<rounds;++r) for(int j=0;j<variants;++j){
        int v=r<0?j:((r+j*3)%variants);
        HIP_OK(hipEventRecord(start,s));
        constexpr int work=copies*4;
        for(int t=0;t<work;++t) launch(v,t%copies);
        HIP_OK(hipEventRecord(stop,s));HIP_OK(hipEventSynchronize(stop));
        float ms;HIP_OK(hipEventElapsedTime(&ms,start,stop));
        if(r>=0) samples[v][r]=ms*1000/work;
    }
    printf("%d %d %d verified %d panels (usec min/median/max):\n",in,out,n,copies);
    for(int v=0;v<variants;++v){
        auto& ys=samples[v];std::sort(ys,ys+rounds);
        printf("%d %.3f %.3f %.3f\n",v,ys[0],(ys[rounds/2-1]+ys[rounds/2])/2,ys[rounds-1]);
    }
    fflush(stdout);
    HIP_OK(hipEventDestroy(start));HIP_OK(hipEventDestroy(stop));
    for(void* p:std::array<void*,5>{dx,dy,scale,dw,dq}) HIP_OK(hipFree(p));
}
}
int main(){
    HIP_OK(hipSetDevice(1));
    q8i::BatchStream owner;auto stream=owner.open();
    for(int n:{N,64}){
        measure(3072,768,n,stream);measure(768,3072,n,stream);
        if(n==N){measure(3072,512,n,stream);measure(3072,256,n,stream);measure(3072,128,n,stream);}
    }
}
