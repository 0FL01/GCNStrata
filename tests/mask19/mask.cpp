// Standalone B8 attention diagnostic. Only the GPU binary accesses HIP.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <random>
#ifdef GPU
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#endif
constexpr bool kQ4Lite=true;
constexpr int kWindow=2048,kBlock=8,kChunk=32,kH=128,kQHeads=16,kKVHeads=2,
              kGroupsPerKV=2,kMaxParts=65,kKV=256,Q=2048,B=8,W=2048,H=128;
#include "kernels.inc"
using F=std::vector<float>;
using Half=std::vector<_Float16>;
void check(bool ok,const char* why){if(!ok){fprintf(stderr,"FAIL %s\n",why);exit(1);}}
struct Input {
    F q=F(B*Q), k=F(B*kKV), v=F(B*kKV), history_k, history_v;
    int n;
    int64_t p;
    Input(int count,int64_t pos): history_k(count*kKV),history_v(count*kKV),n(count),p(pos){
        std::mt19937 rng(5619+count);
        for(auto a:{&q,&k,&v,&history_k,&history_v})for(float& x:*a)x=float(int(rng()%2049)-1024)/512;
        // Large, distinct boundary values expose even one dropped key. Nonzero
        // random Q/K and remaining dimensions exercise nonuniform softmax.
        for(int i=0;i<n;++i)for(int h=0;h<2;++h){
            int j=(2*i+h)*H;
            int oldest=std::max(0,n-W);
            if(i>=oldest && i<oldest+8)history_v[j+i-oldest]=32;
            if(i>=n-2)history_v[j+8+n-1-i]=-32;
        }
    }
};
// No ring indexing, kernel masks, tile order or provisional state in the oracle.
F oracle(const Input& a,bool shared){
    F out(B*Q);
    for(int r=0;r<B;r++)for(int h=0;h<16;h++){
        int first=std::max(0,a.n-W+(shared?0:r+1));
        double sum[H]={},z=0;
        double weights[W+B],peak=-INFINITY;
        for(int j=first;j<=a.n+r;j++){
            auto k=(j<a.n?a.history_k.data()+j*kKV:a.k.data()+(j-a.n)*kKV)+(h/8)*H;
            double dot=0;
            for(int d=0;d<H;d++)dot+=double((_Float16)(a.q[r*Q+h*H+d]/std::sqrt(128.0)))*double((_Float16)k[d]);
            weights[j-first]=dot; peak=std::max(peak,dot);
        }
        for(int j=first;j<=a.n+r;j++){
            auto v=(j<a.n?a.history_v.data()+j*kKV:a.v.data()+(j-a.n)*kKV)+(h/8)*H;
            double w=std::exp(weights[j-first]-peak); z+=w;
            for(int d=0;d<H;d++)sum[d]+=w*double((_Float16)v[d]);
        }
        for(int d=0;d<H;d++)out[r*Q+h*H+d]=sum[d]/z;
    }
    return out;
}
#ifdef GPU
#define HIP(x) do { auto err=(x); if(err!=hipSuccess){fprintf(stderr,"%s: %s\n",#x,hipGetErrorString(err));exit(2);} } while(0)
template<class T> struct Buf {
    T* p;
    Buf(size_t n,const void* src=nullptr){HIP(hipMalloc((void**)&p,n*sizeof(T)));if(src)HIP(hipMemcpy(p,src,n*sizeof(T),hipMemcpyHostToDevice));}
    ~Buf(){HIP(hipFree(p));}
};
#endif
F evaluate(const Input& a,bool shared,int tail,bool stale_first=false){
    int64_t lo=start_pos(a.p-a.n,a.p,shared&&!stale_first);
    int n=a.p-lo;
    int expected=std::min(a.n,W-int(!shared||stale_first));
    check(n==expected,"first");
    Half kc((W+tail)*kKV,17),vc((W+tail)*kKV,-17);
    for(int j=std::max(0,a.n-tail-W);j<a.n;j++){
        int slot=j>=a.n-tail?W+j-a.n+tail:(a.p-a.n+j)%W;
        for(int d=0;d<kKV;d++){
            kc[slot*kKV+d]=a.history_k[j*kKV+d];vc[slot*kKV+d]=a.history_v[j*kKV+d];
        }
    }
    F out(B*Q);
#ifdef GPU
    int parts=(n+B+31)/32;
    Buf<float> q(B*Q,a.q.data()),k(B*kKV,a.k.data()),v(B*kKV,a.v.data()),part(4*parts*32*130),dst(B*Q);
    Buf<__half> ck(kc.size(),kc.data()),cv(vc.size(),vc.data());
    if(tail)attend3_part_kernel<true><<<dim3(4,parts),256>>>(q.p,k.p,v.p,ck.p,cv.p,lo,n,B,part.p,tail,true,shared);
    else attend3_part_kernel<false><<<dim3(4,parts),256>>>(q.p,k.p,v.p,ck.p,cv.p,lo,n,B,part.p,0,true,shared);
    HIP(hipGetLastError());
    attention_merge<<<dim3(4,32),128>>>(part.p,parts,32,dst.p);
    HIP(hipGetLastError());HIP(hipMemcpy(out.data(),dst.p,out.size()*sizeof(float),hipMemcpyDeviceToHost));
#else
    // CPU semantic model: use the literal production first, slot and mask
    // expressions, FP32 reductions. Not an emulation of gfx906 instructions.
    F keys((n+B)*kKV),vals(keys.size());
    for(int j=0;j<n+B;j++){
        int s=tail?slot_of<true>(lo,j,n,tail):slot_of<false>(lo,j,n,0);
        for(int i=0;i<kKV;i++){
            keys[j*kKV+i]=j<n?kc[s*kKV+i]:(_Float16)a.k[(j-n)*kKV+i];
            vals[j*kKV+i]=j<n?vc[s*kKV+i]:(_Float16)a.v[(j-n)*kKV+i];
        }
    }
    for(int r=0;r<B;r++)for(int h=0;h<16;h++){
        float q[H],m=-INFINITY,z=0,w[W+B];
        for(int d=0;d<H;d++)q[d]=(_Float16)(a.q[r*Q+h*H+d]*0.08838834764831845f);
        for(int j=0;j<n+B;j++){
            float dot=0;
            for(int d=0;d<H;d++)dot+=q[d]*keys[j*kKV+h/8*H+d];
            w[j]=visible(j,n+B,n,4*r+h%4,shared)?dot:-INFINITY;m=std::max(m,w[j]);
        }
        auto y=&out[r*Q+h*H];
        for(int j=0;j<n+B;j++){
            float e=std::exp(w[j]-m);z+=e;
            for(int d=0;d<H;d++)y[d]+=e*vals[j*kKV+h/8*H+d];
        }
        for(int d=0;d<H;d++)y[d]/=z;
    }
#endif
    return out;
}
float delta(const F& a,const F& b){
    float worst=0;
    for(size_t i=0;i<a.size();i++){
        check(std::isfinite(a[i])&&std::isfinite(b[i]),"nonfinite");
        worst=std::max(worst,std::abs(a[i]-b[i]));
    }
    return worst;
}
int main(){
#ifdef GPU
    hipDeviceProp_t prop{};HIP(hipGetDeviceProperties(&prop,0));
    check(!strncmp(prop.gcnArchName,"gfx906",6),"expected gfx906");puts("GPU gfx906");
#else
    puts("CPU semantics only");
#endif
    int cases=0,isolated=0;
    float worst=0;
    for(int n:{0,17,2047,2048,2049,4099}){
        Input a(n,n==4099?349001:n);
        F per=oracle(a,false),shared=oracle(a,true);
        float stale=0,err=0;
        for(bool full:{false,true}){
            auto& ref=full?shared:per;
            auto base=evaluate(a,full,0);
            if(full&&n>=W)stale=delta(base,evaluate(a,true,0,true));
            for(int tail=0;tail<=std::min(2,n);tail++){
                auto got=tail?evaluate(a,full,tail):base;
                check(!memcmp(base.data(),got.data(),B*Q*sizeof(float)),"spare differs");
                err=std::max(err,delta(got,ref));++cases;
                for(int pos=1;pos<B;pos++){
                    auto changed=a;
                    for(int i=pos*kKV;i<(pos+1)*kKV;i++){
                        changed.k[i]*=-5;changed.v[i]+=32;
                    }
                    auto y=evaluate(changed,full,tail);
                    check(!memcmp(y.data(),got.data(),pos*Q*sizeof(float)),"future leak");
                    check(memcmp(y.data()+pos*Q,got.data()+pos*Q,Q*sizeof(float)),"ineffective perturbation");
                    isolated+=pos;
                }
            }
        }
        printf("n=%d p=%lld first=%lld/%lld max_abs=%.9g policy_delta=%.9g stale_first_delta=%.9g\n",n,(long long)a.p,(long long)start_pos(a.p-n,a.p,false),(long long)start_pos(a.p-n,a.p,true),err,delta(per,shared),stale);
        check(n<W||stale>1e-5,"stale first not detected");worst=std::max(worst,err);
    }
    check(worst<2e-5,"FP64 mismatch");
    printf("PASS cases=%d isolated_query_rows=%d max_abs=%.9g\n",cases,isolated,worst);
}
