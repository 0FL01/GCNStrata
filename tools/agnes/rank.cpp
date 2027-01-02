// CPU calibration helper: decode one sealed SQ3 expert for error measurement.
#include <cstdint>
#include <cstring>
#include <immintrin.h>

extern "C" void expand(const uint32_t* codes, int e, int rows, int cols, float* dst) {
    const size_t cells=size_t(rows)*cols/32, all=512*cells;
    auto state=reinterpret_cast<const uint8_t*>(codes+3*all);
    auto scales=reinterpret_cast<const uint16_t*>(state+all);
    const uint32_t mask=0x07070707;
    for(int row=0; row<rows; ++row) {
        uint32_t u=uint32_t(scales[e*rows+row])<<16;
        float step; std::memcpy(&step,&u,4);
        for(int k=0;k<cols/32;++k) {
            size_t i=e*cells+row*(cols/32)+k;
            uint32_t a=codes[i],b=codes[all+i],c=codes[2*all+i],d=state[i];
            uint32_t word[8]={a>>5,a>>2,b>>5,b>>2,c>>5,c>>2,
                             (a&0x03030303)|((c&0x01010101)<<2), (b&0x03030303)|((c&0x02020202)<<1)};
            for(int j=0;j<4;++j) {
                __m128i pack=_mm_set_epi32(0,0,(word[2*j+1]&mask)^0x04040404,(word[2*j]&mask)^0x04040404);
                __m256i q=_mm256_cvtepu8_epi32(pack);
                q=_mm256_add_epi32(_mm256_slli_epi32(q,1),_mm256_set1_epi32(int((d>>(2*j))&1)-8));
                float scale=step*float(1<<((d>>(2*j+1))&1));
                _mm256_storeu_ps(dst+row*cols+k*32+j*8,_mm256_mul_ps(_mm256_cvtepi32_ps(q),_mm256_set1_ps(scale)));
            }
        }
    }
}
