#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
#include "../src/nemo/bf16_head_pack.hpp"

int main() {
    // Every payload in both rows and both formats; then range 7 vs 8
    // (high exponent bits), with either or both rows escaping.
    head_pack::Bank bank(1024),quad(1024);
    uint16_t w[2][256];
    size_t escaped=0;
    for(int g=0;g<1024;++g) {
        int mode=g/128;
        for(int r=0;r<2;++r) for(int i=0;i<256;++i) {
            int j=r ? 255-i : i;
            unsigned e=(g+37*r)%128;
            if(mode==2 || mode==3) e=(e+17*j)%128;
            if(mode>=4) e=e%120+j%((mode&(1<<r)) ? 9 : 8);
            w[r][i]=(((g/128+j+r)&1)<<15)|(e<<8)|j;
        }
        size_t pair=g;
        bank.encode(pair,w[0],w[1]);
        quad.encode(pair,w[0],w[1],true);
        auto a=bank.descriptor[2*pair], b=bank.descriptor[2*pair+1];
        bool wide=mode==2 || mode==3 || mode>=5;
        assert((a==head_pack::Bank::escape)==wide);
        if(wide) {
            assert(b==escaped*64);
            ++escaped;
        }
        for(int lane=0;lane<64;++lane) {
            int k=g*64+lane;
            uint32_t code=bank.code[k];
            uint32_t hi[2]={wide ? code : (code&0x87878787u)+a,
                wide ? bank.exceptions[b+lane] : (((code>>4)|(code<<28))&0x87878787u)+b};
            for(int r=0;r<2;++r) for(int j=0;j<4;++j) {
                unsigned l=(bank.low[2*k+r]>>(8*j))&255;
                unsigned h=(hi[r]>>(8*j))&255;
                assert((h<<8|l)==w[r][4*lane+j]);
            }
        }
    }
    assert(bank.exceptions.size()==escaped*64);
    assert(bank.descriptor==quad.descriptor && bank.exceptions==quad.exceptions);
    for(int p=0;p<1024;++p) for(int lane=0;lane<64;++lane) {
        int a=p*64+lane,b=(p/2*64+lane)*2+p%2;
        assert(bank.code[a]==quad.code[b]);
        for(int j=0;j<2;++j) assert(bank.low[2*a+j]==quad.low[2*b+j]);
    }
}
