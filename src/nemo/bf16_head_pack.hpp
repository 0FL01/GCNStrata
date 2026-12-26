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
    void encode(size_t pair,const uint16_t* a,const uint16_t* b) {
        encode(pair,a,b,exceptions);
    }
    void encode(size_t pair,const uint16_t* a,const uint16_t* b,std::vector<uint32_t>& spill) {
        const uint32_t base0=range(a),base1=range(b);
        const bool wide=base0==escape || base1==escape;
        const size_t offset=spill.size();
        // Even when both groups overflow we only need one extra dword:
        // the regular code plane supplies all four high bytes of row 0.
        descriptor[pair*2]=wide ? escape : base0;
        descriptor[pair*2+1]=wide ? uint32_t(offset) : base1;
        if(wide) spill.resize(offset+64);
        for(int lane=0;lane<64;++lane) {
            uint32_t l0=0,l1=0,h0=0,h1=0;
            for(int j=0;j<4;++j) {
                unsigned x=a[lane*4+j], y=b[lane*4+j];
                l0|=(x&255)<<(8*j);
                l1|=(y&255)<<(8*j);
                h0|=(x>>8)<<(8*j);
                h1|=(y>>8)<<(8*j);
            }
            const size_t k=pair*64+lane;
            low[k*2]=l0;
            low[k*2+1]=l1;
            if(wide) {
                code[k]=h0;
                spill[offset+lane]=h1;
            } else {
                // No borrow across bytes: each exponent is >= its base.
                uint32_t d=h1-base1;
                code[k]=(h0-base0)|(d<<4)|(d>>28);
            }
        }
    }
    // ids index the full vocabulary, not the physical bank (which may repeat rows).
    void encode_rows(const uint16_t* raw,size_t n,const int* ids=nullptr,size_t raw_rows=262144) {
        constexpr size_t width=3072,groups=width/256;
        if(n%2 || n>262144 || descriptor.size()!=n*groups || (n && !raw) ||
           raw_rows>262144 || (!ids && n>raw_rows)) throw std::runtime_error("invalid BF16 bank");
        auto row=[&](size_t i) {
            size_t id=ids ? size_t(ids[i]) : i;
            if(id>=raw_rows) throw std::runtime_error("invalid BF16 row");
            return raw+id*width;
        };
        const size_t workers=std::min<size_t>({8,n/2,std::max(1u,std::thread::hardware_concurrency())});
        auto start=[&](size_t t) { return n/2*t/workers; };
        std::vector<std::vector<uint32_t>> local(workers);
        std::vector<std::future<void>> jobs;
        for(size_t t=0;t<workers;++t) jobs.push_back(std::async(std::launch::async,[&,t] {
            std::vector<uint32_t> spill;
            for(size_t i=start(t);i<start(t+1);++i) {
                const auto *a=row(2*i), *b=row(2*i+1);
                for(size_t g=0;g<groups;++g) encode(i*groups+g,a+g*256,b+g*256,spill);
            }
            local[t].swap(spill);
        }));
        size_t total=0;
        for(size_t t=0;t<workers;++t) {
            jobs[t].get();
            total+=local[t].size();
        }
        // Even all-wide, 262144*12/2*64 words fit in uint32_t.
        exceptions.clear();
        exceptions.reserve(total);
        for(size_t t=0;t<workers;++t) {
            if(local[t].empty()) continue;
            for(size_t p=start(t)*groups;p<start(t+1)*groups;++p)
                if(descriptor[2*p]==escape) descriptor[2*p+1]+=uint32_t(exceptions.size());
            exceptions.insert(exceptions.end(),local[t].begin(),local[t].end());
        }
    }
};
} // namespace head_pack
