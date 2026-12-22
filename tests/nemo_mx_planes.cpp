// H5MX1 physical wave geometry and row encoding.
#include "../src/nemo/mx_codec.hpp"
#include <algorithm>
#include <vector>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
using namespace nemo::mx_planes;

// Addresses as written in the projection kernels: a wave owns pairs of rows,
// a lane reads block lane + j*lanes of rows row and row+1. Two experts.
template<bool Up> static void layout() {
    using S = Shape<Up>;
    constexpr int expert = S::rows*S::blocks;
    std::vector<int> seen(2*expert);
    for (int wave = 0; wave < 2*S::waves; ++wave)
        for (int k = 0; k < 64; ++k) {
            const int row = wave*S::wave_rows + 2*(k/S::lanes), lane = k%S::lanes;
            for (int j = 0; j < S::steps; ++j) for (int r = 0; r < 2; ++r) {
                const int index = (row+r)*S::blocks + lane + j*S::lanes;
                const int s = S::slot(j, r);
                assert(s >= 0 && s < S::groups && index < 2*expert);
                assert(S::logical(wave*S::groups + s, k) == index);
                ++seen[index];
            }
        }
    for (int n : seen) assert(n == 1);
}

// Independently check the packed Up words as consumed by the device.
static void rows() {
    unsigned char e[24]{};
    UpRow row{};
    assert(!pack_row(e,row));
    for (unsigned base=1; base<=254; ++base) {
        for (int j=0; j<24; ++j) for (unsigned delta=0; delta<=4; ++delta) {
            std::fill_n(e,24,base);
            e[j]=static_cast<unsigned char>(base+delta);
            const bool ok=pack_row(e,row);
            assert(ok==(delta<=3 && base+delta<=254));
            if (!ok) continue;
            assert((row.b & 0x807f0000u)==0);
            for (int i=0; i<24; ++i) {
                unsigned bits=i<16 ? row.a >> (4*(i%8)+2*(i/8)) : row.b >> (2*(i-16));
                assert((row.b>>23)+(bits&3)==e[i]);
            }
        }
    }
    std::mt19937 rng(906);
    for (int n=0;n<10000;++n) {
        for (auto& x:e) x=119+(rng()&3);
        assert(pack_row(e,row));
        for (int k=0;k<8;++k) {
            unsigned b=row.b>>23;
            assert(b+((row.a>>(4*k))&3)==e[k]);
            assert(b+((row.a>>(4*k+2))&3)==e[k+8]);
            assert(b+((row.b>>(2*k))&3)==e[k+16]);
        }
    }
}

int main() {
    layout<true>(); layout<false>(); rows();
    for (unsigned base:{119u,120u}) for (unsigned code=0;code<4;++code) {
        const unsigned a=code&1 ? 0x40800000 : 0x40000000;
        const unsigned b=code&2 ? 0x40800000 : 0x3f800000;
        assert(a+b+scale_bias(base)==(base+code)<<23);
    }
    std::puts("H5MX1 wave addresses, row boundaries and scale offsets exact");
}
