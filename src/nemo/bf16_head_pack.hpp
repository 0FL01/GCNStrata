#pragma once
// Included inside nemo; tests supply the same standard library headers.
namespace head_pack {
// One wave reads the same 256 columns from two rows. Preserve the low
// BF16 byte verbatim, including the low exponent bit. In the high byte
// store sign and a 3-bit delta from the group's minimum (mask 0x87).
// Rotate the second row's codes by four across the *whole* lane word:
// 0x87878787 and 0x78787878 are disjoint. A single alignbit undoes it.
struct Bank {
    std::vector<uint32_t> low, descriptor, exceptions, code;
    explicit Bank(size_t pairs): low(pairs*128),descriptor(pairs*2),code(pairs*64) {}
    static constexpr uint32_t escape=0xffffffffu;
    static unsigned range(const uint16_t* w) {
        unsigned lo=127,hi=0;
        for(int i=0;i<256;++i) {
            unsigned e=(w[i]>>8)&127;
            lo=std::min(lo,e);
            hi=std::max(hi,e);
        }
        return hi-lo<=7 ? lo*0x01010101u : escape;
    }
    void encode(size_t pair,const uint16_t* a,const uint16_t* b,bool stripe=false) {
        const uint32_t base0=range(a),base1=range(b);
        const bool wide=base0==escape || base1==escape;
        const size_t offset=exceptions.size();
        // Even when both groups overflow we only need one extra dword:
        // the regular code plane supplies all four high bytes of row 0.
        descriptor[pair*2]=wide ? escape : base0;
        descriptor[pair*2+1]=wide ? uint32_t(offset) : base1;
        if(wide) exceptions.resize(offset+64);
        for(int lane=0;lane<64;++lane) {
            uint32_t l0=0,l1=0,h0=0,h1=0;
            for(int j=0;j<4;++j) {
                unsigned x=a[lane*4+j], y=b[lane*4+j];
                l0|=(x&255)<<(8*j);
                l1|=(y&255)<<(8*j);
                h0|=(x>>8)<<(8*j);
                h1|=(y>>8)<<(8*j);
            }
            const size_t k=stripe ? (pair/2*64+lane)*2+(pair%2) : pair*64+lane;
            low[k*2]=l0;
            low[k*2+1]=l1;
            if(wide) {
                code[k]=h0;
                exceptions[offset+lane]=h1;
            } else {
                // No borrow across bytes: each exponent is >= its base.
                uint32_t d=h1-base1;
                code[k]=(h0-base0)|(d<<4)|(d>>28);
            }
        }
    }
};
} // namespace head_pack
