#include "plane63_unpack.cuh"
namespace {
constexpr int p63_gu_tiles = 1024 * 2048 / 4096;
constexpr int p63_tiles = p63_gu_tiles + 2048 * 512 / 4096;
// Keep the Q8_0 slot and tile pitches. Only read 3328 bytes per tile;
// no cross-CTA relocation and no second copy of the resident experts.
struct alignas(16) Plane63 {
    uint2 core[256];
    unsigned patch[256];
    half2 d[64];
    unsigned char unused[1024];
};
static_assert(sizeof(Plane63) == 128 * sizeof(block_q8_0));

// Ref writes the same quantized model back to ordinary Q8_0, without
// using the plane layout or unpacker. Both readers keep the signed scale.
template<bool Ref>
__global__ void plane63_convert(const uint8_t* const* bank, int mode) {
    const int t = threadIdx.x, p = t / 4, u = 8 * (t % 4);
    const int b = (p / 4) * 8 + p % 4;
    auto* tile = const_cast<uint8_t*>(bank[blockIdx.y]) + sizeof(Plane63) * blockIdx.x;
    auto* raw = reinterpret_cast<block_q8_0*>(tile);
    const half2 d = __halves2half2(raw[b].d,raw[b+4].d);
    unsigned core[2] = {}, patch = 0;
#pragma unroll
    for (int g=0; g<4; g++) {
        auto* src = raw[b+4*(g/2)].qs+u+4*(g%2);
        int best=-1, index=0, fine=0;
#pragma unroll
        for (int i=0; i<4; i++) {
            const int w = src[i];
            const int a = min(7,__float2int_rn(float(w)/16)) * 16;
            const int c = min(31,__float2int_rn(float(w)/4)) * 4;
            const int gain = (w-a)*(w-a) - (w-c)*(w-c);
            if (gain>best) { best=gain; index=i; fine=c; }
            const unsigned v = unsigned(mode==1?c:a)&255u;
            if constexpr (Ref) src[i] = mode==1?c:a;
            core[g%2] |= (v>>4) << (8*i+4*(g/2));
            if (mode==1) patch |= ((v>>2)&3u) << (8*i+2*g);
        }
        if constexpr (Ref) { if (mode==2) src[index]=fine; }
        if (mode==2) patch |= ((unsigned(fine)&252u)|index) << (8*g);
    }
    if constexpr (!Ref) {
        __syncthreads();
        auto* out = reinterpret_cast<Plane63*>(tile);
        out->core[t] = make_uint2(core[0],core[1]);
        out->patch[t] = patch;
        if (!u) out->d[p] = d;
    }
}

struct Plane63X {
    int a,b,c,d;
    float lo,hi;
    __device__ __forceinline__ Plane63X(const block_q8_1* x, int lane) {
        x += lane / 4;
        const int j = 2 * (lane & 3);
        a = get_int_b4(x->qs,j); b = get_int_b4(x->qs,j+1);
        c = get_int_b4(x[4].qs,j); d = get_int_b4(x[4].qs,j+1);
        lo = __low2float(x->ds); hi = __low2float(x[4].ds);
    }
    template<int Mode>
    __device__ __forceinline__ void add(float2& acc, const Plane63& tile, int stripe, int lane) const {
        const int t = stripe*16+lane;
        const auto w = plane63::unpack<Mode>(tile.core[t], Mode==3 ? 0u : tile.patch[t]);
        const auto s = tile.d[stripe*4+lane/4];
        const int v = ggml_cuda_dp4a(int(w.y),b,ggml_cuda_dp4a(int(w.x),a,0));
        const int z = ggml_cuda_dp4a(int(w.w),d,ggml_cuda_dp4a(int(w.z),c,0));
        acc.x += __low2float(s) * lo * float(v);
        acc.y += __high2float(s) * hi * float(z);
    }
};

template<int Mode, int Threads>
__global__ void __launch_bounds__(Threads) plane63_gu(const int32_t* ids, const int32_t* resident, int slots,
        const uint8_t* cache, const unsigned long long* offsets, size_t stride, const block_q8_1* x,
        const uint8_t** resolved, block_q8_1* hq, volatile uint32_t* error, const uint8_t* const* sources) {
    const int t = threadIdx.x, lane = t&15, entry = blockIdx.y, first = blockIdx.x*32;
    const int id = ids[entry], slot = unsigned(id)<256 ? resident[id] : -1;
    const auto* ptr = slot>=0 && slot<slots ? cache + (offsets ? offsets[slot] : slot*stride) : nullptr;
    if (ptr && (!sources || ptr!=sources[id])) ptr = nullptr;
    if (!first && !t) {
        resolved[entry] = ptr;
        if (!ptr) { *error = 1; __threadfence_system(); }
    }
    if (!ptr) return;
    const auto* tiles = reinterpret_cast<const Plane63*>(ptr);
    __shared__ uint32_t staged[64 * 9];
    __shared__ float gate[32], up[32];
    auto* words = reinterpret_cast<const uint32_t*>(x + (entry/8)*64);
    for (int i=t; i<64*9; i+=Threads) staged[i] = words[i];
    __syncthreads();
    auto* act = reinterpret_cast<const block_q8_1*>(staged);
#pragma unroll
    for (int j=t/16; j<32; j+=Threads/16) {
        float2 g={}, u={};
        const int r = first+j;
#pragma unroll
        for (int k=0; k<8; k++) {
            const Plane63X a(act+8*k,lane);
            a.add<Mode>(g,tiles[r/2],8*(r&1)+k,lane);
            a.add<Mode>(u,tiles[256+r/2],8*(r&1)+k,lane);
        }
        float gv = expert_writer_sum<true,16>(g.x+g.y);
        float uv = expert_writer_sum<true,16>(u.x+u.y);
        if (!lane) { gate[j]=gv; up[j]=uv; }
    }
    __syncthreads();
    if (t<32) {
#pragma clang fp contract(off)
        const float g = gate[t];
        const float h = (g / (1.0f + __expf(-g))) * up[t];
        q8_1_store(h,hq,entry*512+first+t);
    }
}

template<int Mode, int Rows>
__global__ void __launch_bounds__(256) plane63_down(const uint8_t* const* resolved,const block_q8_1* hq,float* parts) {
    const int entry = blockIdx.y, lane = threadIdx.x&15;
    const auto* ptr = resolved[entry];
    if (!ptr) return;
    const auto* tiles = reinterpret_cast<const Plane63*>(ptr) + p63_gu_tiles + blockIdx.x*Rows*2;
    const Plane63X a(hq+entry*16,lane), b(hq+entry*16+8,lane);
    const int stripe = threadIdx.x/16;
#pragma unroll
    for (int i=0; i<Rows; ++i) {
        float2 acc={};
        const auto& tile = tiles[i*2+stripe/8];
        a.add<Mode>(acc,tile,2*(stripe%8),lane);
        b.add<Mode>(acc,tile,2*(stripe%8)+1,lane);
        const float v = expert_writer_sum<true,16>(acc.x+acc.y);
        if (!lane) parts[entry*2048+(blockIdx.x*Rows+i)*16+stripe] = v;
    }
}
} // namespace

bool qwen4_plane63_pack(const uint8_t* const* src, int slots, int mode, bool ref, void* stream) {
    auto s = static_cast<cudaStream_t>(stream);
    const dim3 grid(p63_tiles,slots);
    if (ref) plane63_convert<true><<<grid,256,0,s>>>(src,mode);
    else plane63_convert<false><<<grid,256,0,s>>>(src,mode);
    return cudaGetLastError()==cudaSuccess && cudaStreamSynchronize(s)==cudaSuccess;
}
