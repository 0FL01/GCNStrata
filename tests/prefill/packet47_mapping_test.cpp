// Standalone: c++ -std=c++17 -O2 -Wno-unknown-pragmas packet47_mapping_test.cpp
// Run the actual address calculations with unique logical word/block tags.
#include <algorithm>
#include <cassert>
#include <vector>

struct alignas(16) int4 { int x, y, z, w; };
struct half2 { float lo, hi; }; // scale tags, not half conversion
float __low2float(half2 d) { return d.lo; }
float __high2float(half2 d) { return d.hi; }
#define __device__
#define __forceinline__ inline
#include "../../src/prefill/moe_mmq_packet47.cuh"
#undef __device__
#undef __forceinline__

static constexpr int blocks = 512 * 64;

template<int nth>
void check_load() {
    std::vector<int4> qs;
    std::vector<half2> scales;
    for (int b = 0; b < blocks; ++b) {
        scales.push_back({float(b), float(blocks + b)});
        for (int w = 8*b; w < 8*b + 8; w += 2)
            qs.push_back({w, w+1, 8*blocks+w, 8*blocks+w+1});
    }
    for (int tile = 0; tile < 8; ++tile) for (int k = 0; k < 64; k += 8) {
        std::vector<int> tx(128*65, -1);
        std::vector<float> df(128*8+32, -1);
        for (int tid = 0; tid < nth; ++tid)
            packet47_load<nth>(qs.data(), scales.data(), tx.data(), df.data(), tid, tile*64, k);
        for (int i = 0; i < 128; ++i) {
            const int row = tile*64 + i%64 + (i >= 64 ? 512 : 0);
            for (int b = 0; b < 8; ++b) {
                const int block = row*64 + k + b;
                assert(df[i*8+i/4+b] == block);
                for (int w = 0; w < 8; ++w) assert(tx[i*65+b*8+w] == block*8+w);
            }
            assert(tx[i*65+64] == -1);
            if (i%4 == 3) assert(df[i*8+i/4+8] == -1);
        }
    }
}

template<int J, int waves = 8>
void check_write() {
    constexpr int ld = 1031;
    int ids[J];
    for (int j = 0; j < J; ++j) ids[j] = J-1-j;
    for (int left : {1, J-1, J, J+1}) {
        std::vector<float> dst(ld*J, -1);
        for (int tile = 0; tile < 8; ++tile) for (int tid = 0; tid < waves*64; ++tid) {
            float sum[2*J/waves];
            // Tag GGML DP4A registers by flat CTA row and sorted column.
            for (int r = 0; r < 2*J/waves; ++r)
                sum[r] = (r/2*waves + tid/64)*1024 + tile*128 + r%2*64 + tid%64;
            packet47_write<J,waves>(sum, ids, dst.data(), ld, left, tile*64, tid%64, tid/64);
        }
        for (int col = 0; col < J; ++col) for (int row = 0; row < ld; ++row) {
            const int j = J-1-col;
            const int r = row%512;
            const int tag = j*1024 + (r/64)*128 + (row/512)*64 + r%64;
            assert(dst[col*ld+row] == (j < left && row < 1024 ? tag : -1));
        }
    }
}

int main() {
    check_load<256>(); check_load<512>();
    check_write<8>(); check_write<16,4>(); check_write<24>(); check_write<32>();
    check_write<40>(); check_write<48>(); check_write<64>(); check_write<80>();
    check_write<96>(); check_write<112>(); check_write<128>();
}
