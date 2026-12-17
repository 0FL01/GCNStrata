// gfx906 experiment: one 4352 B tile is 4096 signed codes + 128 FP16
// scales. A lane reads K[8*l:8*l+8] and K[128+8*l:...] together. Thus
// two SDOT4s per half, no unaligned halfword reconstruction, and
// identical Direct reduction order in the unfused-scale control.
namespace {
constexpr int b62_gu_tiles = 1024 * 2048 / 4096;
constexpr int b62_tiles = b62_gu_tiles + 2048 * 512 / 4096;
struct alignas(16) Byte62 {
    uint4 q[256];
    half2 d[64];
};
static_assert(sizeof(Byte62) == 128 * sizeof(block_q8_0));

// One CTA owns the entire tile and reads it before any in-place write.
// Fold: GU only, one scale shared by sister 32s. Keep the larger block
// unmodified, round the other once. Repeat the scale for the MMQ loader.
__global__ void byte62_convert(const uint8_t* const* bank, bool fold) {
    const int t = threadIdx.x, p = t / 4, u = 2 * (t % 4);
    const int b = (p / 4) * 8 + p % 4;
    auto* tile = const_cast<uint8_t*>(bank[blockIdx.y]) + sizeof(Byte62) * blockIdx.x;
    const auto* raw = reinterpret_cast<const block_q8_0*>(tile);
    const auto& a = raw[b];
    const auto& c = raw[b + 4];
    half2 d = __halves2half2(a.d,c.d);
    uint4 q = make_uint4(get_int_b2(a.qs,u), get_int_b2(a.qs,u+1), get_int_b2(c.qs,u), get_int_b2(c.qs,u+1));
    if (fold && blockIdx.x < b62_gu_tiles) {
        const float x = __low2float(d), y = __high2float(d);
        const float s = fmaxf(fabsf(x),fabsf(y));
        auto* codes = reinterpret_cast<int8_t*>(&q);
        for (int j=0; j<16; j++) {
            float v = float(codes[j]) * (j < 8 ? x : y);
            codes[j] = s ? max(-127,min(127,__float2int_rn(v / s))) : 0;
        }
        d = make_half2(__float2half(s),__float2half(s));
    }
    __syncthreads();
    auto* out = reinterpret_cast<Byte62*>(tile);
    out->q[t] = q;
    if (!u) out->d[p] = d;
}

// Use original FP32 inputs, not dequantized Xq. Private to routed GU;
// the shared branch still sees the original Q8_1 image.
__global__ void byte62_x64(const float* x, block_q8_1* out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float a = x[i], b = x[i+128];
    float m = fmaxf(fabsf(a),fabsf(b));
#pragma unroll
    for (int o=16; o; o>>=1) m = fmaxf(m,__shfl_xor_sync(0xffffffffu,m,o,32));
    const float d = q8_1_finite(m / 127.f);
    out[i/32].qs[i%32] = q8_1_quant(a,d,m);
    out[i/32+4].qs[i%32] = q8_1_quant(b,d,m);
    if (!(i&31)) out[i/32].ds = out[i/32+4].ds = q8_1_ds(d,0);
}

struct Byte62X {
    int a,b,c,d;
    float lo,hi;
    __device__ __forceinline__ Byte62X(const block_q8_1* x, int lane) {
        x += lane / 4;
        const int j = 2 * (lane & 3);
        a = get_int_b4(x->qs,j); b = get_int_b4(x->qs,j+1);
        c = get_int_b4(x[4].qs,j); d = get_int_b4(x[4].qs,j+1);
        lo = __low2float(x->ds); hi = __low2float(x[4].ds);
    }
    // Two independent lane-strided streams until XOR16. Fold instead
    // forms a single signed 16-term integer dot using the paired scale.
    template<bool Fold>
    __device__ __forceinline__ void add(float2& acc, const Byte62& tile, int stripe, int lane) const {
        const auto w = tile.q[stripe*16+lane];
        const auto s = tile.d[stripe*4+lane/4];
        const int v = ggml_cuda_dp4a(int(w.y),b,ggml_cuda_dp4a(int(w.x),a,0));
        const int z = ggml_cuda_dp4a(int(w.w),d,ggml_cuda_dp4a(int(w.z),c,Fold?v:0));
        if constexpr (Fold) acc.x += __low2float(s) * lo * float(z);
        else {
            acc.x += __low2float(s) * lo * float(v);
            acc.y += __high2float(s) * hi * float(z);
        }
    }
};

template<bool Fold, int Threads>
__global__ void __launch_bounds__(Threads) byte62_gu(const int32_t* ids, const int32_t* resident, int slots,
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
    const auto* tiles = reinterpret_cast<const Byte62*>(ptr);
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
            const Byte62X a(act+8*k,lane);
            a.add<Fold>(g,tiles[r/2],8*(r&1)+k,lane);
            a.add<Fold>(u,tiles[256+r/2],8*(r&1)+k,lane);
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

template<int Rows>
__global__ void __launch_bounds__(256) byte62_down(const uint8_t* const* resolved,const block_q8_1* hq,float* parts) {
    const int entry = blockIdx.y, lane = threadIdx.x&15;
    const auto* ptr = resolved[entry];
    if (!ptr) return;
    const auto* tiles = reinterpret_cast<const Byte62*>(ptr) + b62_gu_tiles + blockIdx.x*Rows*2;
    const Byte62X a(hq+entry*16,lane), b(hq+entry*16+8,lane);
    const int stripe = threadIdx.x/16;
#pragma unroll
    for (int i=0; i<Rows; ++i) {
        float2 acc={};
        const auto& tile = tiles[i*2+stripe/8];
        a.add<false>(acc,tile,2*(stripe%8),lane);
        b.add<false>(acc,tile,2*(stripe%8)+1,lane);
        const float v = expert_writer_sum<true,16>(acc.x+acc.y);
        if (!lane) parts[entry*2048+(blockIdx.x*Rows+i)*16+stripe] = v;
    }
}
} // namespace

bool qwen4_byte62_pack(const uint8_t* const* src, int slots, bool fold, void* stream) {
    auto s = static_cast<cudaStream_t>(stream);
    byte62_convert<<<dim3(b62_tiles,slots),256,0,s>>>(src,fold);
    return cudaGetLastError()==cudaSuccess && cudaStreamSynchronize(s)==cudaSuccess;
}

static block_q8_1* byte62_xbuf(void* scratch) {
    return reinterpret_cast<block_q8_1*>(static_cast<uint8_t*>(scratch)+512);
}
void qwen4_byte62_x(const float* x, void* scratch, int tokens, void* stream) {
    byte62_x64<<<tokens*8,128,0,static_cast<cudaStream_t>(stream)>>>(x,byte62_xbuf(scratch));
    check("byte62/x64");
}
