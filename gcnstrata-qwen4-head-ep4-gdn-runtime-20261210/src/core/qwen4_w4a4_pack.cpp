#include "strata/kernels/qwen4_w4a4_expert.hpp"
#include <bit>
#include <cmath>
#include <cstring>

namespace strata::kernels {
namespace {
bool layout_ok(const NativeExpertLayout& L) {
    return L.gu_type==12 && L.d_type==13 && L.n_embd==2048 && L.n_ff==512 &&
        L.gu_row==1152 && L.d_row==352 && L.up_off==589824 && L.down_off==1179648 &&
        L.bytes==kQwen4W4A4OriginalExpertBytes && L.tail_off==0;
}
float fp16(const uint8_t* p) {
    const uint32_t h=uint32_t(p[0])|(uint32_t(p[1])<<8),sign=(h&0x8000u)<<16;
    uint32_t exponent=(h>>10)&31u,mantissa=h&1023u,bits;
    if(exponent==0){
        if(!mantissa)bits=sign;
        else{int shift=0;while(!(mantissa&1024u)){mantissa<<=1;++shift;}
            bits=sign|(uint32_t(113-shift)<<23)|((mantissa&1023u)<<13);}
    }else if(exponent==31)bits=sign|0x7f800000u|(mantissa<<13);
    else bits=sign|((exponent+112u)<<23)|(mantissa<<13);
    return std::bit_cast<float>(bits);
}
float mul(float a,float b){volatile float r=a*b;return r;}
float sub(float a,float b){volatile float r=a-b;return r;}
template<class T> void store(uint8_t* p,T x){std::memcpy(p,&x,sizeof x);}
}

bool qwen4_w4a4_pack_expert_v1(const void* source,size_t source_bytes,
        const NativeExpertLayout& L,void* destination,size_t destination_bytes,std::string& error) {
    error.clear();
    if(!source || !destination || !layout_ok(L) || source_bytes!=L.bytes || destination_bytes!=kQwen4W4A4ExpertBytes){
        error="W4A4 midpoint pack requires exact original Q4_K/Q5_K N2048/FF512 and exact destination extent";return false;
    }
    if constexpr(std::endian::native!=std::endian::little){error="W4A4 midpoint pack requires little-endian storage";return false;}
    const auto s=reinterpret_cast<uintptr_t>(source),d=reinterpret_cast<uintptr_t>(destination);
    if((d>=s&&d-s<source_bytes)||(s>d&&s-d<destination_bytes)){
        error="W4A4 midpoint source/destination overlap";return false;
    }
    const auto* src=static_cast<const uint8_t*>(source);auto* dst=static_cast<uint8_t*>(destination);
    for(int matrix=0;matrix<2;++matrix){
        const bool down=matrix==1;const int rows=down?2048:1024,groups=down?16:64;
        uint8_t* out=dst+(down?kQwen4W4A4GuBytes:0);
        const size_t ao=down?kQwen4W4A4DownAOffset:kQwen4W4A4GuAOffset;
        const size_t bo=down?kQwen4W4A4DownBOffset:kQwen4W4A4GuBOffset;
        for(int row=0;row<rows;++row){
            const auto* wr=down?src+1179648+size_t(row)*352:
                src+(row<512?0:589824)+size_t(row%512)*1152;
            for(int group=0;group<groups;++group){
                const int j=group&7;const auto* block=wr+size_t(group/8)*(down?176:144);
                const auto* sc=block+4;
                const int scale=j<4?(sc[j]&63):((sc[j+4]&15)|((sc[j-4]>>6)<<4));
                const int minimum=j<4?(sc[j+4]&63):((sc[j+4]>>4)|((sc[j]>>6)<<4));
                const float block_d=fp16(block),block_m=fp16(block+2);
                if(!std::isfinite(block_d)||!std::isfinite(block_m)){
                    error="W4A4 midpoint found nonfinite original block scale";return false;
                }
                const float a=mul(block_d,float(scale)),m=mul(block_m,float(minimum));
                const size_t index=size_t(row)*groups+group;
                store(out+ao+index*4,down?mul(2.0f,a):a);
                store(out+bo+index*4,sub(mul(down?16.5f:8.0f,a),m));
                const auto* qs=block+(down?48:16)+32*(j/2);
                for(int word=0;word<4;++word){
                    uint32_t packed=0;
                    for(int i=0;i<8;++i){
                        const int k=word*8+i;int q=(qs[k]>>(4*(j&1)))&15;
                        if(down){q|=((block[16+k]>>j)&1)<<4;q>>=1;}
                        packed|=uint32_t((q-8)&15)<<(4*i);
                    }
                    store(out+index*16+word*4,packed);
                }
            }
        }
    }
    return true;
}
} // namespace strata::kernels
