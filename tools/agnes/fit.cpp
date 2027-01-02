// Offline U3/U4 packer, x86 AVX2/FMA. Work independently on output rows.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace {
using u16=uint16_t;
using u32=uint32_t;
using V=__m256;
inline V all(float x) { return _mm256_set1_ps(x); }
inline float sum(V f) {
    __m128 s=_mm_add_ps(_mm256_extractf128_ps(f,1),_mm256_castps256_ps128(f));
    s=_mm_add_ps(s,_mm_movehl_ps(s,s));
    return _mm_cvtss_f32(_mm_add_ss(s,_mm_shuffle_ps(s,s,0x55)));
}
inline V load(const u16* p) {
    auto t=_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(t,16));
}
inline u16 bf16(float x) {
    u32 t; std::memcpy(&t,&x,4);
    return (t+0x7fff+((t>>16)&1))>>16;
}
inline float fp32(u16 v) { float x; u32 t=u32(v)<<16; std::memcpy(&x,&t,4); return x; }
void transform(float* x, const u16* w, const float* mul, int n, int h) {
    const V inv=all(1.f/std::sqrt(float(h)));
    for (int j=0;j<n;j+=8) {
        V a=load(w+j)/_mm256_loadu_ps(mul+j);
        if(h>1) {
            a=_mm256_addsub_ps(_mm256_permute_ps(a,0xb1),a);
            a=_mm256_permute_ps(a,0xb1);
            // addsub(odd,even) even lane is odd-even; negate for even-odd.
            a=_mm256_xor_ps(a,_mm256_setr_ps(0,-0.f,0,-0.f,0,-0.f,0,-0.f));
            V b=_mm256_permute_ps(a,0x4e);
            a=_mm256_blend_ps(a+b,b-a,0xcc);
            b=_mm256_permute2f128_ps(a,a,1);
            a=_mm256_blend_ps(a+b,b-a,0xf0);
        }
        _mm256_store_ps(x+j,a);
    }
    for(int k=8;k<h;k*=2) for(int j=0;j<n;j+=2*k) for(int l=j;l<j+k;l+=8) {
        V a=_mm256_load_ps(x+l),b=_mm256_load_ps(x+l+k);
        _mm256_store_ps(x+l,a+b); _mm256_store_ps(x+l+k,a-b);
    }
    if(h>1) for(int j=0;j<n;j+=8) _mm256_store_ps(x+j,_mm256_load_ps(x+j)*inv);
}
struct Choice { V q, p; float cost; int state; };
// Four candidate lattices for the *same* eight weights. No low-bit drop.
template<int Bits,int S> inline Choice candidate(V z) {
    constexpr float s=float(1<<(S>>1)),a=float(S&1);
    V q=_mm256_round_ps(z*all(0.5f/s)-all(a*0.5f),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    constexpr int half=1<<(Bits-1);
    q=_mm256_max_ps(all(-half),_mm256_min_ps(all(half-1),q));
    V p=q*all(2*s)+all(a*s), e=z-p;
    return {q,p,sum(e*e),S};
}
template<int Bits> inline Choice choose(V z) {
    auto a=candidate<Bits,0>(z),b=candidate<Bits,1>(z),c=candidate<Bits,2>(z),d=candidate<Bits,3>(z);
    auto lo=a.cost<=b.cost?a:b, hi=c.cost<=d.cost?c:d;
    return lo.cost<=hi.cost?lo:hi;
}
template<int Bits> inline u32 low4(__m128i codes) {
    codes=_mm_and_si128(codes,_mm_set1_epi32((1<<Bits)-1));
    __m128i z=_mm_setzero_si128();
    return _mm_cvtsi128_si32(_mm_packus_epi16(_mm_packs_epi32(codes,z),z));
}
struct Planes { u32 *base; size_t count; uint8_t* state; };
template<int Bits> inline void store(Planes t,int j, const u32* v, unsigned states) {
    if constexpr(Bits==4) {
        // One little-endian word per G8, first four columns in high nibbles.
        for(int g=0;g<4;g++) t.base[g*t.count+j]=(v[2*g]<<4)|v[2*g+1];
    } else {
        t.base[j]=(v[0]<<5)|(v[1]<<2)|(v[6]&0x03030303);
        t.base[t.count+j]=(v[2]<<5)|(v[3]<<2)|(v[7]&0x03030303);
        t.base[2*t.count+j]=(v[4]<<5)|(v[5]<<2)|((v[6]&0x04040404)>>2)|((v[7]&0x04040404)>>1);
    }
    t.state[j]=states;
}
// Coarse scale search, followed by alternating group assignment and row LSQ.
// A small optional correction restores the RMS lost to the LSQ projection.
template<int Bits> float fit(const float* x,int n,Planes out,u16& scale,float shrink, float* recon) {
    V e=all(0);
    for(int i=0;i<n;i+=8) { V v=_mm256_load_ps(x+i); e+=v*v; }
    float energy=sum(e);
    if(!std::isfinite(energy)) return -1;
    float rms=std::max(std::sqrt(energy/n),1.e-20f);
    float best=1.e30f,alpha=0;
    constexpr float u3[]={.18f,.205f,.23f,.255f,.28f,.31f};
    constexpr float u4[]={.09f,.10f,.11f,.12f,.13f,.14f,.155f,.175f};
    for(int k=0;k<(Bits==3?6:8);k++) {
        float f=Bits==3?u3[k]:u4[k];
        float a=rms*f; V inv=all(1.f/a);
        float cost=0;
        for(int i=0;i<n;i+=8) cost+=choose<Bits>(_mm256_load_ps(x+i)*inv).cost;
        cost*=a*a;
        if(cost<best) { best=cost; alpha=a; }
    }
    V xx=all(0),yy=all(0);
    if constexpr(Bits==4) {
        // Reassign all groups at the LSQ optimum before the final compensated fit.
        for(int i=0;i<n;i+=8) {
            V w=_mm256_load_ps(x+i), p=choose<Bits>(w*all(1.f/alpha)).p;
            xx+=w*p; yy+=p*p;
        }
        float norm=sum(yy);
        if(norm>0) alpha=sum(xx)/norm;
        xx=yy=all(0);
    }
    unsigned states=0; u32 v[8];
    for(int i=0;i<n;i+=8) {
        V w=_mm256_load_ps(x+i);
        auto c=choose<Bits>(w*all(1.f/alpha));
        xx+=w*c.p; yy+=c.p*c.p;
        auto ints=_mm256_cvttps_epi32(c.q);
        int g=(i/8)%4;
        v[2*g]=low4<Bits>(_mm256_castsi256_si128(ints));
        v[2*g+1]=low4<Bits>(_mm256_extracti128_si256(ints,1));
        states|=c.state<<(2*g);
        if(g==3) { store<Bits>(out,i/32,v,states); states=0; }
        if(recon) _mm256_storeu_ps(recon+i,c.p);
    }
    float norm=sum(yy), dot=sum(xx);
    float coeff=norm>0?(dot/norm)*(1-shrink)+std::sqrt(energy/norm)*shrink:0;
    scale=bf16(coeff);
    coeff=fp32(scale);
    if(recon) for(int i=0;i<n;i++) recon[i]*=coeff;
    return std::max(0.f,energy+coeff*(norm*coeff-2*dot));
}

template<int Bits> double pack(const u16* src, int experts, int rows, int n, const float* mul,
                            int stride, int rotation, float compensation, void* dst, float* recon) {
    if(experts<1||experts>512||rows<1||rows>2560||n<32||n>2560||n%32||
       (rotation!=1&&rotation!=128&&rotation!=512)||n%rotation) return -1;
    size_t count=size_t(experts)*rows*n/32;
    auto codes=static_cast<u32*>(dst);
    auto state=reinterpret_cast<uint8_t*>(codes+count*Bits);
    auto scales=state+count;
    double error=0;
    int bad=0;
#pragma omp parallel for reduction(+:error,bad) schedule(static)
    for(int r=0;r<experts*rows;r++) {
        alignas(32) float x[2560];
        size_t off=size_t(r)*n, j=off/32;
        transform(x,src+off,mul+(r/rows)*stride,n,rotation);
        u16 scale=0;
        float err=fit<Bits>(x,n,{codes+j,count,state+j},scale,
                            compensation,recon?recon+off:nullptr);
        std::memcpy(scales+2*r,&scale,sizeof(scale));
        bad+=!(err>=0); error+=err;
    }
    return bad?-1:error;
}
}

extern "C" double agnes_fit(const u16* src, int experts, int rows, int n, const float* mul,
                            int stride, int rotation, float compensation, void* dst, float* recon) {
    return pack<3>(src,experts,rows,n,mul,stride,rotation,compensation,dst,recon);
}

extern "C" double agnes_fit4(const u16* src, int experts, int rows, int n, const float* mul,
                            int stride, int rotation, float compensation, void* dst, float* recon) {
    return pack<4>(src,experts,rows,n,mul,stride,rotation,compensation,dst,recon);
}
