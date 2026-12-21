#pragma once
// Lab G only. Position lives in the caller's seed stream, not in the counter.
namespace race_detail {
struct Noise { uint64_t seed=0; double amplitude=0; };
struct Forecast { Noise next, child; };
struct Win { double score; int id; };

// Philox4x32-10, key=seed, counter=(global token ID,0,0,0).
// Take 52 bits of words 0:1. Every midpoint, including 1-2^-53, is
// representable in FP64. No rounded endpoint or FP32 upper-tail clipping.
__host__ __device__ inline double uniform(uint64_t seed, uint32_t id) {
    uint32_t a=id,b=0,c=0,d=0,k0=uint32_t(seed),k1=uint32_t(seed>>32);
#pragma unroll
    for (int i=0;i<10;++i) {
        uint64_t x=uint64_t(a)*0xd2511f53u, y=uint64_t(c)*0xcd9e8d57u;
        a=uint32_t(y>>32)^b^k0;
        b=uint32_t(y);
        c=uint32_t(x>>32)^d^k1;
        d=uint32_t(x);
        k0+=0x9e3779b9u;
        k1+=0xbb67ae85u;
    }
    return (double((uint64_t(a)<<20)|(b>>12))+0.5)*0x1p-52;
}
__host__ __device__ inline Win better(Win a, Win b) {
    return (a.score>b.score || (a.score==b.score && a.id<b.id)) ? a : b;
}
__device__ Win fold(Win a) {
#pragma unroll
    for (int d=32;d;d>>=1)
        a=better(a,{__shfl_xor(a.score,d,64),__shfl_xor(a.id,d,64)});
    return a;
}
__global__ void reduce(const float* raw, Win* out, int base, const int* lex, Noise noise) {
    int t=threadIdx.x;
    Win winner{-__builtin_inf(),vocab};
#pragma unroll
    for (int j=0;j<2;++j) {
        int i=blockIdx.x*512+t+j*256;
        int id=lex ? lex[i] : base+i;
        double score=double(raw[i])-noise.amplitude*log(-log(uniform(noise.seed,id)));
        winner=better(winner,isfinite(score) ? Win{score,id} : Win{__builtin_inf(),-1});
    }
    winner=fold(winner);
    if (!(t%64)) out[blockIdx.x*4+t/64]=winner;
}
__global__ void finish(Win* parts, int n) {
    Win winner=parts[threadIdx.x];
    for (int i=64;i<n;i+=64) winner=better(winner,parts[i+threadIdx.x]);
    winner=fold(winner);
    if (!threadIdx.x) parts[n]=winner;
}
constexpr size_t scratch(int rows) { return (rows/128+1)*sizeof(Win); }
void launch(const float* scores, int rows, int base, const int* lex, Noise noise,
            top_detail::Best* picks, Win* host, hipStream_t stream) {
    auto* out=reinterpret_cast<Win*>(picks);
    reduce<<<rows/512,256,0,stream>>>(scores,out,base,lex,noise);
    HIP_OK(hipGetLastError());
    finish<<<1,64,0,stream>>>(out,rows/128);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpyAsync(host,out+rows/128,sizeof(Win),hipMemcpyDeviceToHost,stream));
}
int result(const Win* host) {
    Win winner=host[0];
    for (int i=0;i<4;++i) {
        if (host[i].id<0 || host[i].id>=vocab) throw std::runtime_error("invalid race scores");
        winner=better(winner,host[i]);
    }
    return winner.id;
}
} // namespace race_detail
