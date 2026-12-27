#pragma once
// Included in single_attend. One wave per round, not per (round pair,
// four heads). One selected ID now feeds every K and V read in a lane.
// The two half-CTAs share the 32 V rows via an LDS transpose: a producer
// writes four 64-channel stripes and a consumer reads eight rounds.
__global__ __launch_bounds__(512) void exchange(const float* __restrict__ q,
        const float* __restrict__ cache, const int* __restrict__ ids, float* __restrict__ out) {
    constexpr int width = 8;
    static_assert(heads%width==0 && rounds==8 && row_slots<true> == 132);
    __shared__ Q4 panel[width][64];
    __shared__ unsigned value[rounds][4][64];
    __shared__ float scale[2][tile], score[width][tile];
    __shared__ Q4 prob[2][tile];
    const int t = threadIdx.x, wave = t>>6, lane = t&63, g = lane>>4, quad = lane&15;
    const int part = blockIdx.y, h0 = blockIdx.x*width, pos = 4*wave+g;
    const int id = ids[part*tile+pos];
    Q4 mine, scales;
    __builtin_memcpy(&mine,q+h0*dim+4*t,sizeof(Q4));
    const float* row = cache+id*row_slots<true>;
    Raw<true> k[4], v[4];
#pragma unroll
    for (int j=0; j<4; ++j) {
        k[j].load(row,4*quad+64*j);
        v[j].load(row,dim+4*quad+64*j);
    }
    __builtin_memcpy(&scales,row+128,sizeof(Q4));
    __builtin_amdgcn_sched_barrier(0);
    panel[wave][lane] = mine;
#pragma unroll
    for (int j=0; j<4; ++j) value[wave][j][lane] = v[j].word;
    if (!quad) {
        scale[0][pos] = scales[2];
        scale[1][pos] = scales[3];
    }
    __syncthreads();

    float dot[width] = {};
#pragma unroll
    for (int j=0; j<4; ++j) {
        const Q4 key = k[j].widen(scales[j/2]);
#pragma unroll
        for (int b=0; b<width; b+=4) {
            // Bound the live query window to four float4s, including across
            // stripes. These empty instructions do not round a partial dot.
            int col = 16*j+quad;
            const int prev = b^4;
            if (j || b) asm("" : "+v"(col) : "v"(dot[prev]), "v"(dot[prev+1]),
                                             "v"(dot[prev+2]), "v"(dot[prev+3]));
#pragma unroll
            for (int h=b; h<b+4; ++h) {
                const Q4 a = panel[h][col];
#pragma unroll
                for (int z=0; z<4; ++z) dot[h] += a[z]*key[z];
            }
        }
    }
#pragma unroll
    for (int h=0; h<width; ++h) dot[h] = sum_row_leader(dot[h])*0.0625f;
    if (!quad) {
#pragma unroll
        for (int h=0; h<width; ++h) score[h][pos] = dot[h];
    }
    __syncthreads();
    auto* head = reinterpret_cast<Head*>(out+data)+h0*parts+part;
    if (t<width*tile) {
        const int h = t/tile, i = t%tile;
        const float s = score[h][i];
        float peak = fmaxf(-3.402823466e38f,s);
#pragma unroll
        for (int d=tile/2; d; d>>=1) peak = fmaxf(peak,__shfl_xor(peak,d,64));
        reinterpret_cast<float*>(prob[h/4])[4*i+h%4] = expf(s-peak);
        if (!i) head[h*parts].peak = peak;
    }
    __syncthreads();
    if (t<width*4) {
        const int h = t/4;
        float mass = 0;
#pragma unroll
        for (int r=0; r<rounds; ++r) mass += prob[h/4][4*r+(t&3)][h%4];
        mass += __shfl_xor(mass,1,64);
        mass += __shfl_xor(mass,2,64);
        if (!(t&3)) head[h*parts].mass = mass;
    }

    // Wave w consumes 32 channels of every head. Two adjacent lanes share
    // a packed V word, each widening its own pair only once for all heads.
    float acc[width][2] = {};
#pragma unroll
    for (int r=0; r<rounds; ++r) {
        const int i = 4*r+g;
        const unsigned word = value[r][wave/2][16*g+8*(wave&1)+quad/2] >> (16*(quad&1));
        const unsigned bytes = (word&255u) | ((word&0xff00u)<<8);
        const unsigned bits = ((bytes&0x007f007fu)<<7) | ((bytes&0x00800080u)<<8);
        using H2 = Element __attribute__((ext_vector_type(2)));
        H2 pair;
        __builtin_memcpy(&pair,&bits,sizeof(pair));
        const float s = 256.f*scale[wave/4][i];
        const float a = float(pair[0])*s, b = float(pair[1])*s;
        int col = i;
        if (r) asm("" : "+v"(col) : "v"(acc[0][0]), "v"(acc[4][0]));
#pragma unroll
        for (int h=0; h<width; ++h) {
            const float p = prob[h/4][col][h%4];
            acc[h][0] += p*a;
            acc[h][1] += p*b;
        }
    }
    // Same two residue folds, distributing two heads to each residue.
    const bool b0 = g&1, b1 = g&2;
#pragma unroll
    for (int h=0; h<2; ++h) {
        float result[2];
#pragma unroll
        for (int z=0; z<2; ++z) {
            float half[2];
#pragma unroll
            for (int j=0; j<2; ++j) {
                const float lo = acc[2*j+h][z], hi = acc[4+2*j+h][z];
                half[j] = (b0 ? hi : lo)+__int_as_float(__builtin_amdgcn_ds_swizzle(
                        __float_as_int(b0 ? lo : hi),(16<<10)|31));
            }
            result[z] = (b1 ? half[1] : half[0])+__shfl_xor(b1 ? half[0] : half[1],32,64);
        }
        const int dst = h0+4*int(b0)+2*int(b1)+h;
        __builtin_memcpy(out+(dst*parts+part)*dim+32*wave+2*quad,result,sizeof(result));
    }
}
