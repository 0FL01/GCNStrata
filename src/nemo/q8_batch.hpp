// Included inside nemo after q8_plane.hpp. Same Q8 planes, no activation packing.
namespace batch_detail {
using plane_detail::Inputs;
using plane_detail::Octet;
using Quad = float __attribute__((ext_vector_type(4)));

const bool use_dpp = [] {
    const char* mode = std::getenv("NEMO_Q8_DPP");
    return mode && std::string(mode) == "1";
}();

// Each wave shares its weight octets across Tokens. Four waves reuse one
// 512-column X panel; eight waves alternate two panels for 16x8 tiles.
enum class Tile { Guarded, Full, DoubleBuffered, Expand768 };

template<Tile Mode>
constexpr bool double_buffered = Mode == Tile::DoubleBuffered || Mode == Tile::Expand768;

template<bool Dpp, int Rows, int Tokens, Tile Mode>
__global__ void __launch_bounds__(double_buffered<Mode> ? 512 : 256)
project(const Octet* __restrict__ q,
        const __half* __restrict__ d, const Inputs* __restrict__ x,
        float* __restrict__ y, int cols, int out, int n) {
    constexpr bool Full = Mode == Tile::Full || Mode == Tile::DoubleBuffered;
    constexpr bool buffered = double_buffered<Mode>;
    constexpr int Waves = buffered ? 8 : 4;
    static_assert(!buffered || (Tokens == 8 && Rows == 2));
    // MoE expand has full token and row tiles, but K = 512 + 256.
    // All lanes publish the tail; only lanes 0..31 add to their sums.
    if constexpr (Mode == Tile::Expand768) cols = 768 / 8;
    __shared__ Quad panels[buffered ? 2 : 1][Tokens][2][64];
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int owner = buffered ? __builtin_amdgcn_readfirstlane(wave) : wave;
    const int row = (blockIdx.x * Waves + owner) * Rows;
    const int first = blockIdx.y * Tokens;
    float acc[Tokens][Rows] = {};

    for (int base = 0; base < cols; base += 64) {
        // Publishing panel i also retires readers of panel i-1 before reuse.
        auto& panel = panels[buffered ? ((base / 64) & 1) : 0];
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
        if constexpr (buffered) {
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
            v.hi = panel[t][1][buffered ? (lane ^ 4) : lane];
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

const bool pipe52 = std::getenv("NEMO_PIPE52") != nullptr;

// One K step ahead in VGPRs. The next X slab stays private until after
// the current dot products, so no next-step VMEM dependency in those dots.
__global__ void __launch_bounds__(512) project52(const Octet* __restrict__ q,
        const __half* __restrict__ d, const Quad* __restrict__ x,
        float* __restrict__ y, int cols, int out) {
    __shared__ Quad panels[2][8][2][64];
    const int lane = threadIdx.x % 64;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
    const int row = blockIdx.x * 16 + 2 * wave, first = blockIdx.y * 8;
    const int half_id = lane & 1, slot = (lane >> 1) ^ (half_id << 2);
    const Quad* src = x + 2 * ((first + wave) * cols) + lane;
    float acc[8][2] = {};
    struct Stage {
        Quad left, right;
        Octet weights[2];
        __half scales[2];
    };
    auto fetch = [&](int base) {
        Stage a;
        a.left = src[2*base];
        a.right = src[2*base + 64];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int i = (row+r)*cols + base + lane;
            a.weights[r] = q[i];
            a.scales[r] = d[i/4];
        }
        return a;
    };
    auto publish = [&](int bank, const Stage& a) {
        panels[bank][wave][half_id][slot] = a.left;
        panels[bank][wave][half_id][slot+32] = a.right;
        __syncthreads(); // also retires readers of the opposite bank
    };
    auto consume = [&](int bank, const Stage& a) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            Inputs v;
            v.lo = panels[bank][t][0][lane];
            v.hi = panels[bank][t][1][lane ^ 4];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float dot = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    dot = fmaf(float(a.weights[r][j]), v[j], dot);
                acc[t][r] = fmaf(__half2float(a.scales[r]), dot, acc[t][r]);
            }
        }
    };

    int bank = 0;
    Stage cur = fetch(0);
    publish(bank, cur);
#pragma unroll 1
    for (int base = 64; base < cols; base += 64) {
        Stage next = fetch(base);
        __builtin_amdgcn_sched_barrier(0); // issue VMEM before current LDS reads
        consume(bank, cur);
        __builtin_amdgcn_sched_barrier(0); // defer waits for the next panel until here
        bank ^= 1;
        publish(bank, next);
        cur = next;
    }
    consume(bank, cur); // drain without a speculative out-of-range load
#pragma unroll
    for (int t = 0; t < 8; ++t) {
#pragma unroll
        for (int r = 0; r < 2; ++r)
            acc[t][r] = plane_detail::reduce_first(acc[t][r]);
    }
    if (!lane) {
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            y[(first+t)*out + row] = acc[t][0];
            y[(first+t)*out + row+1] = acc[t][1];
        }
    }
}

template<bool Dpp>
void launch(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    const int cols = in/8;
    auto* q = static_cast<const Octet*>(w);
    auto* d = reinterpret_cast<const __half*>(q + size_t(out)*cols);
    auto* a = reinterpret_cast<const Inputs*>(x);
    if (planes && n >= 8 && n%8 == 0 && out >= 128 && out%16 == 0) {
        if (in%512 == 0) {
            if (pipe52 && in >= 1024) {
                project52<<<dim3(out/16,n/8),512,0,s>>>(q,d,reinterpret_cast<const Quad*>(a),y,cols,out);
                return;
            }
            project<true,2,8,Tile::DoubleBuffered><<<dim3(out/16,n/8),512,0,s>>>(q,d,a,y,cols,out,n);
            return;
        }
        if (in == 768 && out == 3072) {
            project<true,2,8,Tile::Expand768><<<dim3(out/16,n/8),512,0,s>>>(q,d,a,y,cols,out,n);
            return;
        }
    }
    if (out >= 128 && cols%64 == 0 && out%8 == 0 && n%8 == 0) {
        project<Dpp,2,8,Tile::Full><<<dim3(out/8,n/8),256,0,s>>>(q,d,a,y,cols,out,n);
    } else {
        project<Dpp,1,4,Tile::Guarded><<<dim3((out+3)/4,(n+3)/4),256,0,s>>>(q,d,a,y,cols,out,n);
    }
}
} // namespace batch_detail

void q8_batch(const void* w, const float* x, float* y, int in, int out, int n, hipStream_t s) {
    if (n == 1) return q8_plane(w,x,y,in,out,s);
    if (batch_detail::use_dpp) batch_detail::launch<true>(w,x,y,in,out,n,s);
    else batch_detail::launch<false>(w,x,y,in,out,n,s);
}
