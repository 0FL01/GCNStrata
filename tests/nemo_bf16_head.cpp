#include <algorithm>
#include <cassert>
#include <cstdint>
#include <future>
#include <stdexcept>
#include <thread>
#include <vector>
#include "../src/nemo/bf16_head_pack.hpp"

int main() {
    // Every payload in both rows and both formats; then range 7 vs 8
    // (high exponent bits), with either or both rows escaping.
    head_pack::Bank bank(1024);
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

    // Uneven chunks; repeated and out-of-bank IDs; sparse, all and no escapes.
    constexpr size_t n=38,rows=47,width=3072;
    std::vector<uint16_t> raw(rows*width);
    int order[n];
    for(size_t i=0;i<n;++i) order[i]=(46-2*(i%20));
    head_pack::Bank actual(n*6);
    for(const int* ids : {static_cast<const int*>(order),static_cast<const int*>(nullptr)}) {
        for(int mode:{1,2,0}) {
            for(size_t i=0;i<raw.size();++i) raw[i]=(i*2654435761u)&0x87ff;
            if(mode) for(size_t i=0;i<raw.size();i+=256) {
                if(mode==2 || i/256%11==0) raw[i+255]=0x7fff;
            }
            head_pack::Bank expected(n*6);
            for(size_t i=0;i<n;i+=2) {
                auto a=raw.data()+(ids ? ids[i] : i)*width;
                auto b=raw.data()+(ids ? ids[i+1] : i+1)*width;
                for(size_t g=0;g<12;++g) expected.encode(i*6+g,a+256*g,b+256*g);
            }
            actual.encode_rows(raw.data(),n,ids,rows);
            assert(actual.low==expected.low && actual.code==expected.code);
            assert(actual.descriptor==expected.descriptor && actual.exceptions==expected.exceptions);
        }
    }
    head_pack::Bank(0).encode_rows(nullptr,0);
    auto reject=[&](size_t count,const int* ids) {
        try { actual.encode_rows(raw.data(),count,ids,rows); }
        catch(const std::runtime_error&) { return; }
        assert(false);
    };
    reject(n-1,nullptr);
    reject(n-2,nullptr);
    for(int id:{-1,int(rows)}) {
        order[n-1]=id;
        reject(n,order);
    }
}
