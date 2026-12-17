// Included inside nemo after q8_plane.hpp. Same Q8 planes, no activation packing.
namespace batch_detail {
using plane_detail::Inputs;
using plane_detail::Octet;
using Quad = float __attribute__((ext_vector_type(4)));

const bool use_dpp = [] {
    const char* mode = std::getenv("NEMO_Q8_DPP");
    return mode && std::string(mode) == "1";
}();

const bool ping42 = [] {
    const char* gdp = std::getenv("NEMO_GDP_PING");
    const char* mode = std::getenv("NEMO_PING42");
    return planes && gdp && std::string(gdp) == "1" && mode && std::string(mode) == "1";
}();

// Four wave64s share a 512-column X panel. In the 8x8 tile each wave
// reuses two weight octets across eight tokens, and each X octet feeds
// eight rows. Separate float4 planes keep adjacent LDS accesses contiguous.
template<bool Dpp, int Rows, int Tokens, bool Full, int Waves = 4>
__global__ void __launch_bounds__(64 * Waves) project(const Octet* __restrict__ q,
        const __half* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int cols, int out, int n) {
    // Ping: eight waves consume 8 tokens x 16 rows. Alternate two 16 KiB
    // panels: the publish barrier for step i also retires readers of i-1.
    constexpr bool ping = Waves == 8;
    static_assert(!ping || (Tokens == 8 && Rows == 2));
    // The only partial ping tile is MoE expand: full M/N, K = 512 + 256.
    // Keep all 64 producers through both barriers, even though only lanes
    // 0..31 consume the final panel. The other lanes retain their first sum.
    if constexpr (ping && !Full) cols = 768 / 8;
    __shared__ Quad panels[ping ? 2 : 1][Tokens][2][64];
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int owner = ping ? __builtin_amdgcn_readfirstlane(wave) : wave;
    const int row = (blockIdx.x * Waves + owner) * Rows;
    const int first = blockIdx.y * Tokens;
    float acc[Tokens][Rows] = {};

    for (int base = 0; base < cols; base += 64) {
        auto& panel = panels[ping ? ((base / 64) & 1) : 0];
        const int k = base + lane;
        Octet weights[Rows];
        float scales[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (Full || (k < cols && row+r < out)) {
                int i = (row+r)*cols + k;
                weights[r] = q[i];
                scales[r] = __half2float(d[i/4]);
            }
        }
        if constexpr (ping) {
            // One wave loads one token as two contiguous 1 KiB spans.
            // Even/odd lanes supply lo/hi; skew hi by 4 quads (16 banks).
            const int t = first + wave;
            const Quad* src = reinterpret_cast<const Quad*>(x + t*cols + base);
            const Quad left = src[lane];
            Quad right;
            if (Full || base == 0) right = src[lane+64];
            const int half_id = lane & 1;
            const int slot = (lane >> 1) ^ (half_id << 2);
            panel[wave][half_id][slot] = left;
            if (Full || base == 0) panel[wave][half_id][slot+32] = right;
        } else {
            // Issue X loads before waiting for readers of the old panel.
            Inputs a[Tokens/4];
#pragma unroll
            for (int j = 0; j < Tokens/4; ++j) {
                int t = first + wave + 4*j;
                a[j] = (Full || (t < n && k < cols)) ? x[t*cols+k] : Inputs{};
            }
            if (base) __syncthreads();
#pragma unroll
            for (int j = 0; j < Tokens/4; ++j) {
                panel[wave+4*j][0][lane] = a[j].lo;
                panel[wave+4*j][1][lane] = a[j].hi;
            }
        }
        __syncthreads();
        if (!Full && (k >= cols || row >= out)) continue;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            Inputs v;
            v.lo = panel[t][0][lane];
            v.hi = panel[t][1][ping ? (lane ^ 4) : lane];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (!Full && row+r >= out) continue;
                float dot = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    dot = fmaf(float(weights[r][j]), v[j], dot);
                acc[t][r] = fmaf(scales[r], dot, acc[t][r]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (!Full && first+t >= n) continue;
            if (!Full && row+r >= out) continue;
            float sum = acc[t][r];
            if constexpr (Dpp) {
                sum = plane_detail::reduce_first(sum);
            } else {
                for (int delta = 32; delta; delta >>= 1)
                    sum += __shfl_down(sum, delta, 64);
            }
            if (!lane) y[(first+t)*out + row+r] = sum;
        }
    }
}

template<bool Dpp>
void launch(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    const int cols = in/8;
    auto* q = static_cast<const Octet*>(w);
    auto* d = reinterpret_cast<const __half*>(q + size_t(out)*cols);
    auto* a = reinterpret_cast<const Inputs*>(x);
    // Reuse GDP's exact descending wave tree and double-buffered panel for
    // dense/shared FFN, route, DSA and MTP. Leave tiny gates and tails alone.
    if (ping42 && n >= 8 && n%8 == 0 && out >= 128 && out%16 == 0) {
        if (in%512 == 0) {
            project<true,2,8,true,8><<<dim3(out/16,n/8),512,0,s>>>(q,d,a,y,cols,out,n);
            return;
        }
        if (in == 768 && out == 3072) {
            project<true,2,8,false,8><<<dim3(out/16,n/8),512,0,s>>>(q,d,a,y,cols,out,n);
            return;
        }
    }
    if (out >= 128 && cols%64 == 0 && out%8 == 0 && n%8 == 0) {
        project<Dpp,2,8,true><<<dim3(out/8,n/8),256,0,s>>>(q,d,a,y,cols,out,n);
    } else {
        project<Dpp,1,4,false><<<dim3((out+3)/4,(n+3)/4),256,0,s>>>(q,d,a,y,cols,out,n);
    }
}
} // namespace batch_detail

void q8_batch(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    if (n == 1) return q8_plane(w,x,y,in,out,s);
    if (batch_detail::use_dpp) batch_detail::launch<true>(w,x,y,in,out,n,s);
    else batch_detail::launch<false>(w,x,y,in,out,n,s);
}
