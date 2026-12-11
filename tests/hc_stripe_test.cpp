// CPU only: c++ -std=c++20 -Iinclude -fsanitize=undefined tests/hc_stripe_test.cpp
#include "strata/core/hc_planes.hpp"
#include <cassert>
#include <cstdio>

namespace hc = strata::core::hc_planes;

static void bank(int k, int rows) {
    const int n=k*rows, blocks=n/32;
    std::vector<uint8_t> in(blocks*34), out;
    for (int j=0; j<blocks; ++j) {
        in[34*j]=uint8_t(j);
        in[34*j+1]=uint8_t((j>>8)&0xfb);
        for (int b=0;b<32;++b) in[34*j+2+b]=uint8_t((j*13)^(j>>8)^b);
    }
    assert(hc::split_q8(in.data(),k,rows,out) && out.size()==in.size());
    for (int row=0; row<rows; ++row) for (int g=0; g<k/32; ++g) {
        const int j=row*(k/32)+g;
        assert(!std::memcmp(&out[n+j*2], &in[34*j], 2));
        for (int b=0; b<32; ++b) {
            // Independent address from the global int loads in hc_down_stripe.
            const int at=k==8192 ? (row*2048+(b/16)*1024+g*4)*4+b%16 : j*32+b;
            assert(out[at]==in[j*34+2+b]);
        }
    }
    const auto saved=out;
    for (int bad : {0x7c,0x7e,0xfc,0xff}) {
        in[34*(blocks-1)+1]=uint8_t(bad);
        assert(!hc::split_q8(in.data(),k,rows,out) && out==saved);
    }
    assert(!hc::split_q8(in.data(),k,rows-1,out) && out==saved);
}

int main() {
    assert(hc::parse(nullptr)==hc::Off && hc::parse("0")==hc::Off);
    assert(hc::parse("a16")==hc::A16 && hc::parse("a8down")==hc::Invalid);
    bank(8192,256); bank(8192,4); bank(256,8192);
    for (int n=1;n<=4096;++n) {
        int first=0;
        while (first<n) {
            auto [t,groups,count]=hc::next_group(n-first);
            assert(t>=1 && t<=4 && groups>=1 && t*groups==count && count<=n-first);
            assert(count*(2*(8192+256)+5*4)<=n*8192*4);
            first+=count;
        }
        assert(first==n);
    }
    for (int t=1;t<=4;++t) for (int y : {0,1,4096/t-1}) for (int r=0;r<t;++r)
        for (int g=0;g<256;++g) for (int b=0;b<32;++b) {
            int row=y*t+r;
            assert(hc::stripe(row*8192+32*g+b)==(row*2048+(b/16)*1024+g*4)*4+b%16);
        }
    std::puts("hc_stripe_test: PASS");
}
