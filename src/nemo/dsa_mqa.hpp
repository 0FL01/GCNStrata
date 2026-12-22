#pragma once

// Included inside nemo::dsa_detail. Only sparse rows: all tiles
// are full, and merge consumes the same per-head partials as attend<true>.
template<bool compressed>
__global__ __launch_bounds__(64) void attend_mqa(const float* q, const float* cache,
                                                 const int* ids, float* partial) {
    constexpr int group = 4;
    static_assert(heads % group == 0 && dim == 256 && tile == 32 && top % tile == 0 && top > tile);
    constexpr int tiles = top/tile, rounds = tile/4;
    const int row = blockIdx.z, part = blockIdx.y, h0 = blockIdx.x * group;
    const int lane = threadIdx.x, d = (lane & 15)*4;
    ids += row*top + part*tile + (lane >> 4);
    q += (row*heads + h0)*dim;
    partial += ((row*heads + h0)*tiles + part)*stride;

    // Four 16-lane dots per head. Interleave independent heads, never
    // channels within a dot or keys within a value accumulation.
    int offsets[rounds];
    float p[rounds][group], mx[group];
#pragma unroll
    for (int h = 0; h < group; ++h) mx[h] = -3.402823466e38f;
#pragma unroll
    for (int r = 0; r < rounds; ++r) {
        offsets[r] = ids[4*r];
        float dot[group] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto k = read_kv<compressed>(cache,offsets[r],d+64*j);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const float key = float(k[z]);
#pragma unroll
                for (int h = 0; h < group; ++h) dot[h] += q[h*dim+d+64*j+z] * key;
            }
        }
#pragma unroll
        for (int h = 0; h < group; ++h) {
            p[r][h] = sum<16>(dot[h]) * 0.0625f;
            mx[h] = fmaxf(mx[h], p[r][h]);
        }
    }
#pragma unroll
    for (int h = 0; h < group; ++h) {
        float m = mx[h];
        m = fmaxf(m, __shfl_xor(m, 16, 64));
        m = fmaxf(m, __shfl_xor(m, 32, 64));
        float mass = 0;
#pragma unroll
        for (int r = 0; r < rounds; ++r) {
            p[r][h] = expf(p[r][h] - m);
            mass += p[r][h];
        }
        mass += __shfl_xor(mass, 16, 64);
        mass += __shfl_xor(mass, 32, 64);
        if (!lane) {
            partial[h*tiles*stride+dim] = m;
            partial[h*tiles*stride+dim+1] = mass;
        }
    }

    // Keep only four output channels per head live through the eight
    // gathers. Each gathered vector is loaded and widened once per wave.
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        float acc[group][4] = {};
#pragma unroll
        for (int r = 0; r < rounds; ++r) {
            const auto v = read_kv<compressed>(cache,offsets[r],dim+d+64*j);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const float value = float(v[z]);
#pragma unroll
                for (int h = 0; h < group; ++h) acc[h][z] += p[r][h] * value;
            }
        }
#pragma unroll
        for (int h = 0; h < group; ++h) {
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                float a = acc[h][z];
                a += __shfl_xor(a, 16, 64);
                a += __shfl_xor(a, 32, 64);
                if (lane < 16) partial[h*tiles*stride+d+64*j+z] = a;
            }
        }
    }
}

// Decode-only E4M3 gather. One query has just 256 waves on the stock path.
// Fetch K up front and all four stripes of each V during scoring, not
// one group per output stripe after the softmax. Keep the 16-lane dot tree,
// the four-way value reduction and the 32-key merge ABI exactly as above.
struct PackedQuartet {
    unsigned bits;
    __device__ __forceinline__ void load(const float* p) { __builtin_memcpy(&bits,p,4); }
    __device__ __forceinline__ float unpack(int z, float scale) const {
        unsigned b = (bits>>(8*z))&255u;
        unsigned short v = ((b&128u)<<8) | ((b&127u)<<7);
        _Float16 h;
        __builtin_memcpy(&h,&v,2);
        return float(h)*(256.f*scale);
    }
};

template<int Group>
__global__ __launch_bounds__(64) void gather_mqa(const float* __restrict__ q, const float* __restrict__ cache,
                                                  const int* __restrict__ ids, float* __restrict__ partial) {
    static_assert(Group==2 || Group==4);
    constexpr int tiles=top/tile, rounds=tile/4;
    const int lane=threadIdx.x, part=blockIdx.y, head=blockIdx.x*Group;
    int col=lane&15;
#if defined(__gfx906__)
    col=gdp_detail::dpp_column(col);
#endif
    const int d=4*col;
    q+=head*dim;
    partial+=(head*tiles+part)*stride;
    ids+=part*tile+lane/16;
    int offsets[rounds];
#pragma unroll
    for(int r=0;r<rounds;++r) offsets[r]=ids[4*r]*row_slots<true>;
    KV4 query[Group][4];
#pragma unroll
    for(int h=0;h<Group;++h)
#pragma unroll
        for(int j=0;j<4;++j) __builtin_memcpy(&query[h][j],q+h*dim+d+64*j,sizeof(KV4));
    PackedQuartet key[rounds][4], value[rounds][4];
    KV4 scale[rounds];
#pragma unroll
    for(int r=0;r<rounds;++r) {
        const float* row=cache+offsets[r];
        __builtin_memcpy(&scale[r],row+128,sizeof(KV4));
#pragma unroll
        for(int j=0;j<4;++j) key[r][j].load(row+col+16*j);
    }
    __builtin_amdgcn_sched_barrier(0);
    float p[rounds][Group],mx[Group];
#pragma unroll
    for(int h=0;h<Group;++h) mx[h]=-3.402823466e38f;
#pragma unroll
    for(int r=0;r<rounds;++r) {
        // Trade the four live keys for four values while scoring this row.
#pragma unroll
        for(int j=0;j<4;++j) value[r][j].load(cache+offsets[r]+64+col+16*j);
        float dot[Group]={};
#pragma unroll
        for(int j=0;j<4;++j) {
#pragma unroll
            for(int z=0;z<4;++z) {
                const float k=key[r][j].unpack(z,scale[r][j/2]);
#pragma unroll
                for(int h=0;h<Group;++h) dot[h]+=query[h][j][z]*k;
            }
        }
#pragma unroll
        for(int h=0;h<Group;++h) {
            p[r][h]=gdp_detail::column_sum(dot[h])*0.0625f;
            mx[h]=fmaxf(mx[h],p[r][h]);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for(int h=0;h<Group;++h) {
        float m=mx[h];
        m=fmaxf(m,__shfl_xor(m,16,64));
        m=fmaxf(m,__shfl_xor(m,32,64));
        float mass=0;
#pragma unroll
        for(int r=0;r<rounds;++r) {
            p[r][h]=expf(p[r][h]-m);
            mass+=p[r][h];
        }
        mass+=__shfl_xor(mass,16,64);
        mass+=__shfl_xor(mass,32,64);
        if(!lane) { partial[h*tiles*stride+dim]=m; partial[h*tiles*stride+dim+1]=mass; }
    }
#pragma unroll
    for(int j=0;j<4;++j) {
        float acc[Group][4]={};
#pragma unroll
        for(int r=0;r<rounds;++r) {
#pragma unroll
            for(int z=0;z<4;++z) {
                const float v=value[r][j].unpack(z,scale[r][2+j/2]);
#pragma unroll
                for(int h=0;h<Group;++h) acc[h][z]+=p[r][h]*v;
            }
        }
#pragma unroll
        for(int h=0;h<Group;++h) {
#pragma unroll
            for(int z=0;z<4;++z) {
                float a=acc[h][z];
                a+=__shfl_xor(a,16,64);
                a+=__shfl_xor(a,32,64);
                if(lane<16) partial[h*tiles*stride+d+64*j+z]=a;
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

inline int gather_group() {
    static const int mode=[] {
        const char* p=std::getenv("NEMO_D13_GATHER");
        if (!p) return 0;
        if (std::string_view(p)=="2") return 2;
        if (std::string_view(p)=="4") return 4;
        throw std::runtime_error("invalid NEMO_D13_GATHER");
    }();
    return mode;
}
inline void launch_gather(int g,const float* q,const float* cache,const int* ids,float* parts,hipStream_t s) {
    if(g==2) gather_mqa<2><<<dim3(heads/2,top/tile),64,0,s>>>(q,cache,ids,parts);
    else if(g==4) gather_mqa<4><<<dim3(heads/4,top/tile),64,0,s>>>(q,cache,ids,parts);
    else throw std::runtime_error("invalid MQA group");
}
