#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
#include "../src/nemo/bf16_head_pack.hpp"

int main() {
    // Cover every BF16 payload on the narrow and exception paths, with
    // exact range 15, constant exponent, and range 16 at the boundary.
    head_pack::Bank bank(1024);
    uint16_t w[256];
    for(int g=0;g<1024;++g) {
        for(int i=0;i<256;++i) {
            unsigned e=g%256;
            if(g/256==1) e=(e+17*i)%256;
            if(g/256>=2) e=(e%240)+i%(g/256==2 ? 16 : 17);
            w[i]=((i&128)<<8)|(e<<7)|(i&127);
        }
        bank.encode(g,w);
        auto base=bank.descriptor[g];
        assert((base>=256)==bool((g/256)%2));
        for(int i=0;i<256;++i) {
            int k=g*64+i/4, j=i%4;
            unsigned m=(bank.fraction[k]>>(8*j))&255;
            unsigned e=base<256 ? base+((bank.delta[k]>>(4*j))&15)
                : (bank.exceptions[(base-256)*64+i/4]>>(8*j))&255;
            assert(((m&1)<<15 | e<<7 | m>>1)==w[i]);
        }
    }
    assert(bank.exceptions.size()==512*64);
}
