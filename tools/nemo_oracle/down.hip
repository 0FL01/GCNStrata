// H5MX1 G32 vs column payload G4. Probe only: synthetic activations at
// measured sparsity; use two rows per dword and retain the G32 exponents.
#include "../../src/nemo/graph.hpp"
using nemo::check;
using namespace nemo::moe_detail;
using Panel=ActivationRow<128>;

// A wave issues 4 independent 64B requests at each quartet. 16 waves
// own 32 output rows, so transpose only final per-lane sums via LDS.
template<bool Skip>
__global__ void column(const unsigned* __restrict__ bank,const unsigned* __restrict__ scale,
                       const Panel* __restrict__ rows,float* y) {
    const int t=threadIdx.x, k=t/16,r=t%16;
    int tile=blockIdx.x;
    const Panel& x=rows[tile/24];
    const unsigned e=scale[tile*1024+t];
    float a=0,b=0;
#pragma unroll
    for(int j=0;j<2;j++) {
        const int col=k+j*64;
        int hi=0,lo=0,hi1=0,lo1=0;
#pragma unroll
        for(int q=0;q<8;q++) {
            unsigned u=x.digit[q/4][col][q%4], v=x.digit[q/4+2][col][q%4];
            if(!Skip || (u|v)) {
                unsigned w=bank[((tile*2+j)*8+q)*1024+t];
                unsigned wa=mx_single::unpack(w),wb=mx_single::unpack(w>>4);
                hi=__builtin_amdgcn_sdot4(wa,u,hi,false);
                lo=__builtin_amdgcn_sdot4(wa,v,lo,false);
                hi1=__builtin_amdgcn_sdot4(wb,u,hi1,false);
                lo1=__builtin_amdgcn_sdot4(wb,v,lo1,false);
            }
        }
        a+=byte_scale((e>>(j*16))&255)*(0.5f*(float(hi*254+lo)*x.scale[col]));
        b+=byte_scale((e>>(j*16+8))&255)*(0.5f*(float(hi1*254+lo1)*x.scale[col]));
    }
    __shared__ float2 sum[16][65];sum[r][k]={a,b};__syncthreads();
    auto s=sum[t/64][t%64];a=mx_single::reduce<64>(s.x);b=mx_single::reduce<64>(s.y);
    if(!(t%64)) {y[tile*32+t/32]=a;y[tile*32+t/32+1]=b;}
}

__global__ void convert(const Words* bank,unsigned* dst) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    int k=(i/16)%64,r=i%16,q=i/1024%8,j=i/8192%2,row=i/16384*32+r*2;
    auto get=[&](int row){return (bank[row*128+j*64+k][q%4]>>(q>=4 ? 4:0))&0x0f0f0f0fu;};
    dst[i]=get(row)|(get(row+1)<<4);
}
template<class T> T* device(size_t n) {void* ptr;HIP_OK(hipMalloc(&ptr,n*sizeof(T)));return static_cast<T*>(ptr);}
int main() try {
    constexpr int sets=12, n=sets*picks, blocks=n*latent*128;
    auto* w=device<Words>(blocks);auto* alt=device<unsigned>(blocks*4);
    auto* scales=device<unsigned>(blocks/4);auto* x=device<Panel>(n);auto* ids=device<int>(n);
    auto* y=device<float>(picks*latent);auto* h=device<float>(n*hidden);
    auto* m=device<Words>(bank_blocks+blocks/64); // place scale masks at H5MX1 offset
    std::mt19937 rng(906);std::vector<unsigned> host(blocks*4);
    for(auto& u:host) u=rng();
    HIP_OK(hipMemcpy(w,host.data(),host.size()*4,hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(m,w,host.size()*4,hipMemcpyDeviceToDevice));
    HIP_OK(hipMemset(m+bank_blocks,0,blocks/4));HIP_OK(hipMemset(scales,119,blocks));
    convert<<<blocks/64,256>>>(w,alt);
    std::vector<float> act(n*hidden);
    std::vector<int> index(n);std::iota(index.begin(),index.end(),0);
    HIP_OK(hipMemcpy(ids,index.data(),n*4,hipMemcpyHostToDevice));
    MxBank bank(m,(unsigned char*)scales,nemo::mx_planes::scale_bias(119));
    auto launch=[&](int mode,int i){
        int b=i*picks;
        if(!mode)launch_planes<false>(bank,ids+b,reinterpret_cast<Packed*>(x+b),y,1,0);
        else if(mode==1)column<false><<<picks*24,1024>>>(alt+b*latent*512,scales+b*latent*32,x+b,y);
        else column<true><<<picks*24,1024>>>(alt+b*latent*512,scales+b*latent*32,x+b,y);
    };
    for(int density:{18,9}) {
        for(auto& f:act)f=int(rng()%100)<density?float(rng()%1000)/100.f:0;
        HIP_OK(hipMemcpy(h,act.data(),act.size()*4,hipMemcpyHostToDevice));
        pack<128><<<n*hidden/64,64>>>(h,reinterpret_cast<Packed*>(x));
        std::vector<float> ref(picks*latent),out(ref.size());
        for(int i=0;i<sets;i++) for(int v=0;v<3;v++) {
            launch(v,i);HIP_OK(hipMemcpy(out.data(),y,out.size()*4,hipMemcpyDeviceToHost));
            if(!v)ref=out;else if(memcmp(ref.data(),out.data(),out.size()*4))throw std::runtime_error("column mismatch");
        }
        if(std::getenv("D14_COUNTERS"))continue;
        hipEvent_t a,b;HIP_OK(hipEventCreate(&a));HIP_OK(hipEventCreate(&b));
        for(int r=0;r<6;r++)for(int j=0;j<3;j++) {
            int v=(j+r)%3;HIP_OK(hipEventRecord(a,0));
            for(int i=0;i<sets*12;i++)launch(v,i%sets);
            HIP_OK(hipEventRecord(b,0));HIP_OK(hipEventSynchronize(b));float ms;
            HIP_OK(hipEventElapsedTime(&ms,a,b));printf("%d %d %.3f\n",density,v,1000*ms/(sets*12));
        }
    }
    puts("exact");return 0;
} catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
