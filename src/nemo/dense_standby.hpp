#pragma once
// S1 can work on the masked restart token before waiting for its S0 edge.
// The two devices reproduce the original 32 lanes of Down in alternating
// G32 blocks, not contiguous halves of K. They only meet for the last XOR1.
namespace parity {
constexpr int E=moe_detail::embed, H=moe_detail::dense;
constexpr int K=H/64, N=512;
static_assert(E==3072 && H==12288 && K==192);
__global__ void down(const q8i::I* __restrict__ w,const q8i::F* __restrict__ x,float* y) {
    __shared__ q8i::I a[2*K];
    __shared__ float scale[K];
    int i=threadIdx.x, l=i%16, row=blockIdx.x*(N/16)+i/16;
#pragma unroll
    for(int j=i;j<8*K;j+=N) {
        unsigned digit; float s;
        q8i::byte_digits(x[j],digit,s);
        reinterpret_cast<unsigned*>(a)[j]=digit;
        if (!(j%8)) scale[j/8]=s;
    }
    __syncthreads();
    constexpr int S=K*E;
    float z=0;
#pragma unroll 4
    for(int j=l;j<K;j+=16) {
        const int off=row*K+j;
        float d=__half2float(reinterpret_cast<const __half*>(w+2*S)[off]);
        z=q8i::update(w[off],w[S+off],d,a[2*j],a[2*j+1],scale[j],z);
    }
#pragma unroll
    for(int u=8;u;u>>=1) z+=__shfl_xor(z,u,64);
    if(!l)y[row]=z;
}
__global__ void finish(float* out,const float* odd) {
    int i=blockIdx.x*256+threadIdx.x;
    out[i]+=odd[i];
}
struct Half {
    const void* up;
    const q8i::I* w;
    void load(Layer& storage,int block,int p) {
        auto split=[&](bool project){
            const auto key="blk."+std::to_string(block)+(project ? ".ffn_up.weight" : ".ffn_down.weight");
            const size_t bytes=storage.model.bytes(key)/2;
            if(bytes!=size_t(E)*K*34)throw std::runtime_error("dense extent");
            const auto* raw=static_cast<const unsigned char*>(storage.model.data(key));
            std::vector<unsigned char> half(bytes);
            size_t stride=project ? size_t(E)*34 : 34;
            for(size_t j=0;j<bytes;j+=stride)
                std::memcpy(half.data()+j,raw+2*j+p*stride,stride);
            auto data=q8i::convert(half.data(),bytes,project?E:H/2,project?H/2:E);
            void* dst=storage.reserve(bytes);
            HIP_OK(hipMemcpy(dst,data.data(),bytes,hipMemcpyHostToDevice));
            return dst;
        };
        up=split(true);
        w=static_cast<const q8i::I*>(split(false));
    }
    void run(const float* x,float* h,float* y,hipStream_t stream) const {
        q8i::launch_prefetch<96,8,3,moe_detail::Activated>(up,x,h,H/2,stream);
        HIP_OK(hipGetLastError());
        down<<<E*16/N,N,0,stream>>>(w,reinterpret_cast<const q8i::F*>(h),y);
        HIP_OK(hipGetLastError());
    }
};
}
struct DenseStandby {
    static constexpr int E=parity::E;
    struct Pair {
        parity::Half even{},odd{};
        hipEvent_t input{}, result{};
    } pair[2];
    hipStream_t peer{};
    float *box=nullptr, *x=nullptr, *h=nullptr, *y=nullptr;
    long calls=0;
    DenseStandby()=default;
    DenseStandby(const DenseStandby&)=delete;
    ~DenseStandby() {
        for (auto& p:pair) for (auto e:{p.input,p.result}) if (e) (void)hipEventDestroy(e);
        if (box) (void)hipHostFree(box);
    }
    void open(Layer& local,Layer& storage,hipStream_t stream) {
        peer=stream;
        HIP_OK(hipSetDevice(0));
        HIP_OK(hipHostMalloc(reinterpret_cast<void**>(&box),E*2*sizeof(float),
                             hipHostMallocPortable|hipHostMallocCoherent));
        for (int i=0;i<2;++i) {
            HIP_OK(hipEventCreateWithFlags(&pair[i].input,hipEventDisableTiming));
            pair[i].even.load(local,1+2*i,0);
        }
        HIP_OK(hipSetDevice(1));
        x=storage.alloc(E); h=storage.alloc(parity::H/2); y=storage.alloc(E);
        for(int i=0;i<2;++i) {
            HIP_OK(hipEventCreateWithFlags(&pair[i].result,hipEventDisableTiming));
            pair[i].odd.load(storage,1+2*i,1);
        }
    }
    void run(Block& b,hipStream_t s) {
        auto& p=pair[(b.idx-1)/2];
        ++calls;
        move_rows(box,b.x,E,hipMemcpyDeviceToHost,s);
        HIP_OK(hipEventRecord(p.input,s));
        p.even.run(b.x,b.dense->h,b.y,s);
        HIP_OK(hipSetDevice(1));
        HIP_OK(hipStreamWaitEvent(peer,p.input,0));
        move_rows(x,box,E,hipMemcpyHostToDevice,peer);
        p.odd.run(x,h,y,peer);
        move_rows(box+E,y,E,hipMemcpyDeviceToHost,peer);
        HIP_OK(hipEventRecord(p.result,peer));
        HIP_OK(hipSetDevice(0));
        HIP_OK(hipStreamWaitEvent(s,p.result,0));
        parity::finish<<<E/256,256,0,s>>>(b.y,box+E);
        HIP_OK(hipGetLastError());
    }
};
