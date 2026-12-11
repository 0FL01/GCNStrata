// Included inside strata::kernels next to direct512_down and q8_1_store.
namespace {
using Dot8Vec = unsigned __attribute__((ext_vector_type(4)));
using Dot8AB = _Float16 __attribute__((ext_vector_type(2)));
struct Dot8Input {
    Dot8Vec hi[64], lo[64];
    float2 dx[64];
};
static_assert(sizeof(Dot8Input)==kDot8InputBytes);

// One pass directly from the immutable Q4_K slots, with no staging bank.
// A thread owns all 32 nibbles of a G32. Reject nonfinite affine metadata
// before any graph can observe the sidecar. Host checked all 256 slots.
__global__ void dot8_pack(const int32_t* resident, const uint8_t* cache,
                          const unsigned long long* offsets, uint8_t* bank, uint32_t* error) {
    const int e=blockIdx.y, g=blockIdx.x*256+threadIdx.x, j=g&7;
    const int slot=resident[e];
    if (unsigned(slot)>=2560) { atomicExch(error,1u); return; }
    const auto& b=reinterpret_cast<const block_q4_K*>(cache+offsets[slot])[g/8];
    uint8_t sc,mn;
    get_scale_min_k4(j,b.scales,sc,mn);
    const float a=__low2float(b.dm)*sc;
    const float z=8.f*a-__half2float(__high2half(b.dm))*mn;
    Dot8AB ab={_Float16(a),_Float16(z)};
    if (!isfinite(float(ab.x)) || !isfinite(float(ab.y))) { atomicExch(error,1u); return; }
    auto* dst=bank+size_t(e)*kDot8GuBytes;
    reinterpret_cast<Dot8AB*>(dst+65536*16)[g]=ab;
    Dot8Vec codes={};
    const auto* q=b.qs+32*(j/2);
#pragma unroll
    for (int i=0;i<32;i++) {
        unsigned c=((q[i]>>(4*(j&1)))&15)^8;
        codes[i/8] |= c<<(4*(i&7));
    }
    reinterpret_cast<Dot8Vec*>(dst)[g]=codes;
}

// One logical warp per G32, no replication across routes. Keep the 9-bit signed value intact until splitting.
__global__ void dot8_prepare(const float* x, Dot8Input* out) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int lane = i & 31, group = (i >> 5) & 63;
    auto& dst = out[i >> 11];
    float v = x[i], p = v, m = -v;
#pragma unroll
    for (int j=16; j; j>>=1) {
        p = fmaxf(p, __shfl_xor_sync(0xffffffffu,p,j));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu,m,j));
    }
    float d = p > m ? -fmaxf(p/136.f,m/119.f) : fmaxf(m/136.f,p/119.f);
    int q = d == 0 ? 0 : int(rintf(v/d));
    q = max(-136,min(119,q));
    const int h = (q+136)/16 - 8, l = q-16*h;
    unsigned a = unsigned(h&15) << (4*(lane&7));
    unsigned b = unsigned(l&15) << (4*(lane&7));
    int sum = q;
#pragma unroll
    for (int j=1; j<=16; j*=2) {
        sum += __shfl_xor_sync(0xffffffffu,sum,j);
        if (j<8) {
            a |= __shfl_xor_sync(0xffffffffu,a,j);
            b |= __shfl_xor_sync(0xffffffffu,b,j);
        }
    }
    if (!(lane&7)) {
        reinterpret_cast<unsigned*>(dst.hi)[group*4+lane/8] = a;
        reinterpret_cast<unsigned*>(dst.lo)[group*4+lane/8] = b;
    }
    if (!lane) dst.dx[group] = make_float2(d,float(sum));
}

__device__ __forceinline__ int dot8_plane(Dot8Vec w, Dot8Vec x) {
    int s = 0;
#pragma unroll
    for (int i=0;i<4;i++)
        asm("v_dot8_i32_i4 %0, %1, %2, %0":"+v"(s):"v"(w[i]),"v"(x[i]));
    return s;
}

template<int Op> __device__ __forceinline__ float dot8_add(float s) {
    return s + __builtin_bit_cast(float,__builtin_amdgcn_mov_dpp(__builtin_bit_cast(int,s),Op,15,15,false));
}

// Four waves, each lane owns one G32. Only lane 63 consumes the final
// row_bcast:31, following row_bcast:15 and a 16-lane butterfly.
__global__ void __launch_bounds__(256) dot8_gu(const int32_t* ids, const int32_t* resident,
        const uint8_t* cache, const unsigned long long* offsets, const uint8_t* bank, const Dot8Input* inputs,
        const uint8_t** resolved, block_q8_1* hq, volatile uint32_t* error) {
    __shared__ float hidden[32];
    int tid=threadIdx.x, lane=tid&63, entry=blockIdx.y, first=32*blockIdx.x;
    int id=ids[entry], slot=unsigned(id)<256 ? resident[id] : -1;
    const bool valid=unsigned(slot)<2560;
    if (!tid && !first) {
        resolved[entry]=valid ? cache+offsets[slot] : nullptr;
        if (!valid) { *error=1; __threadfence_system(); }
    }
    if (!valid) return;
    const auto* base=bank+size_t(id)*kDot8GuBytes;
    const auto& x=inputs[entry/8];
    Dot8Vec hi=x.hi[lane], lo=x.lo[lane];
    float2 dx=x.dx[lane];
#pragma unroll 1
    for (int j=tid/64; j<32; j+=4) {
#pragma clang fp contract(off)
        float s[2];
#pragma unroll
        for (int k=0;k<2;k++) {
            int i=(first+j+512*k)*64+lane;
            Dot8Vec w=reinterpret_cast<const Dot8Vec*>(base)[i];
            Dot8AB ab=reinterpret_cast<const Dot8AB*>(base+65536*16)[i];
            int z=16*dot8_plane(w,hi)+dot8_plane(w,lo);
            float v=fmaf(float(ab.x),float(z),float(ab.y)*dx.y)*dx.x;
            v=dot8_add<0xb1>(v);
            v=dot8_add<0x4e>(v);
            v=dot8_add<0x124>(v);
            v=dot8_add<0x128>(v);
            v=dot8_add<0x142>(v);
            s[k]=dot8_add<0x143>(v);
        }
        if (lane==63) hidden[j]=(s[0]/(1.f+__expf(-s[0])))*s[1];
    }
    __syncthreads();
    if (tid<32) q8_1_store(hidden[tid],hq,entry*512+first+tid);
}
} // namespace

bool qwen4_dot8_pack(const int32_t* resident, const uint8_t* cache, const unsigned long long* offsets,
                     uint8_t* bank, uint32_t* error, void* stream) {
    dot8_pack<<<dim3(256,256),256,0,static_cast<cudaStream_t>(stream)>>>(resident,cache,offsets,bank,error);
    return cudaGetLastError()==cudaSuccess;
}

void qwen4_dot8_prepare(const float* x, int tokens, void* prepared, void* stream) {
    dot8_prepare<<<tokens*8,256,0,static_cast<cudaStream_t>(stream)>>>(x,static_cast<Dot8Input*>(prepared));
    check("dot8/prepare");
}

void native_qwen4_dot8(const int32_t* ids, int tokens, const int32_t* resident, const uint8_t* cache,
                       const unsigned long long* offsets, const uint8_t* bank, const void* prepared,
                       void* scratch, float* parts, uint32_t* error, void* stream) {
    auto s=static_cast<cudaStream_t>(stream);
    int entries=tokens*8;
    auto** resolved=static_cast<const uint8_t**>(scratch);
    auto* hq=reinterpret_cast<block_q8_1*>(static_cast<float*>(scratch)+3*entries*512);
    dot8_gu<<<dim3(16,entries),256,0,s>>>(ids,resident,cache,offsets,bank,
        static_cast<const Dot8Input*>(prepared),resolved,hq,error);
    check("dot8/gu_hq");
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedGuDone,stream);
    qwen4_phase_trace_expert_mark(Q4Phase::RoutedHqDone,stream);
    direct512_down<12><<<dim3(256,entries),256,0,s>>>(resolved,hq,parts);
    check("dot8/down");
}
