#pragma once
// Included inside nemo; tests supply the same standard library headers.
namespace head_pack {
// Each group is one wave of 64 lanes, four adjacent weights per lane.
// A min exponent fits in one byte. Larger descriptors select an exact
// exponent record. Bit patterns (including signed zero) are never rounded.
struct Bank {
    std::vector<uint32_t> fraction, descriptor, exceptions;
    std::vector<uint16_t> delta;
    explicit Bank(size_t groups): fraction(groups*64),descriptor(groups),delta(groups*64) {}
    void encode(size_t group,const uint16_t* w) {
        unsigned lo=255,hi=0;
        for(int i=0;i<256;++i) {
            unsigned e=(w[i]>>7)&255;
            lo=std::min(lo,e);
            hi=std::max(hi,e);
        }
        const bool wide=hi-lo>15;
        const size_t offset=exceptions.size();
        descriptor[group]=wide ? 256+offset/64 : lo;
        if(wide) exceptions.resize(offset+64);
        for(int lane=0;lane<64;++lane) {
            uint32_t m=0,e=0;
            for(int j=0;j<4;++j) {
                unsigned v=w[lane*4+j];
                // Rotate sign to bit zero, mantissa to bits 1..7.
                m|=(((v&127)<<1)|(v>>15))<<(8*j);
                e|=((v>>7)&255)<<(8*j);
            }
            fraction[group*64+lane]=m;
            if(wide) exceptions[offset+lane]=e;
            else {
                uint32_t d=e-lo*0x01010101u;
                // Low byte: lanes' elements 0 and 1; high byte: 2 and 3.
                d|=d>>4;
                delta[group*64+lane]=(d&255)|((d>>8)&0xff00);
            }
        }
    }
};
} // namespace head_pack
